"""Train on Exercise 2 trajectories with the existing text-ranking tool protocol."""

import argparse
from functools import partial
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.core.sft.training import train
from grounded_llm.tasks.exercise_graph import open_graph

from experiments.map_encoder_sft.src import text_tool_protocol as probe


def exercise_episode(record, directory):
    return probe.Episode(record, env=open_graph(directory / record["exercise_graph"]))


class ToolRoutes(Dataset):
    deterministic_augmentation = True

    def __init__(self, source, tokenizer, maximum_tokens):
        self.directory = source.parent
        self.rows = json.loads((source / "dataset.json").read_text())["rows"]
        self.tokenizer = tokenizer
        self.maximum_tokens = maximum_tokens

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        episode = exercise_episode(row, self.directory)
        examples = []
        for action in row["reference_actions"]:
            messages = episode.observe("rank", {})
            choice = episode.step.candidate_actions.index(action) + 1
            if choice not in episode.best:
                raise ValueError(f"{row['trajectory_id']}: demonstration is not a nearest action")
            prefix = chat_ids(self.tokenizer, messages, add_generation_prompt=True)
            ids = chat_ids(
                self.tokenizer,
                [*messages, dict(role="assistant", content=str(choice))],
                add_generation_prompt=False,
            )
            if ids[: len(prefix)] != prefix or not len(prefix) < len(ids) <= self.maximum_tokens:
                raise ValueError(f"{row['trajectory_id']}: malformed or overlength tool transcript")
            examples.append(
                (torch.tensor(ids), torch.tensor([-100] * len(prefix) + ids[len(prefix) :]))
            )
            episode.respond(str(choice), len(prefix))
        if episode.current != episode.goal:
            raise ValueError(f"{row['trajectory_id']}: incomplete demonstration")
        return examples


def pad_turns(turns, pad_token_id):
    ids, labels = zip(*turns)
    return None, {
        "input_ids": pad_sequence(ids, batch_first=True, padding_value=pad_token_id),
        "attention_mask": pad_sequence([torch.ones_like(row) for row in ids], batch_first=True),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }


def collate_turns(routes, pad_token_id):
    parts, current, width = [], [], 0
    for route in routes:
        for turn in route:
            length = len(turn[0])
            if current and max(width, length) * (len(current) + 1) > 8192:
                parts.append(pad_turns(current, pad_token_id))
                current, width = [], 0
            current.append(turn)
            width = max(width, length)
    if current:
        parts.append(pad_turns(current, pad_token_id))
    if not parts:
        # Already at goal: the tool emits no action. Keep a zero-weight forward
        # so this rank still joins the synchronized update on the other rank.
        q = torch.tensor([pad_token_id, pad_token_id])
        part = pad_turns([(q, torch.tensor([-100, pad_token_id]))], pad_token_id)
        part[1]["_loss_weight"] = torch.tensor(0)
        parts.append(part)
    return parts


def read(path):
    return json.loads(path.read_text())


def toolkit(reference, model_path):
    protocol = read(reference)
    if (probe.SYSTEM, probe.SEED, probe.BUDGET, probe.NEW_TOKENS) != (
        protocol["system"],
        protocol["seed"],
        protocol["action_budget"],
        protocol["new_tokens"],
    ):
        raise ValueError("Saved text-tool protocol differs from the rollout implementation")
    probe.INSTRUCTIONS["rank"] = protocol["instructions"]["rank"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, padding_side="left"
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    return protocol, tokenizer


def training(args):
    config = read_config(args.config)
    _, tokenizer = toolkit(args.reference, args.model)
    data = ToolRoutes(args.data, tokenizer, config["maximum_sequence_tokens"])
    if len(data) != config["data"]["samples_per_epoch"]:
        raise ValueError("Unexpected Exercise 2 training trajectory count")
    if args.resume and read(args.resume / "state.json")["config"] != config:
        raise ValueError("Resume configuration differs from the saved checkpoint")
    train(
        config,
        "execution",
        args.model,
        data,
        args.out,
        pad_token_id=tokenizer.pad_token_id,
        resume=args.resume,
        collate_fn=partial(collate_turns, pad_token_id=tokenizer.pad_token_id),
    )


def rollout(args):
    torch.set_num_threads(2)
    protocol, tokenizer = toolkit(args.reference, args.model)
    rows = read(args.data / "evaluation.json")
    registry = read(args.data / "registry.json")
    factory = probe.Episode
    if args.suite == "probe104":
        rows = probe.suite(rows)
        if [row["trajectory_id"] for row in rows] != protocol["cases"] or registry != protocol[
            "registry"
        ]:
            raise ValueError(
                "The 104-question fixture or its maps differ from the zero-shot reference"
            )
    elif args.suite == "exercise_dev":
        factory = partial(exercise_episode, directory=args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.out / "protocol.json",
        dict(
            protocol,
            cases=[row["trajectory_id"] for row in rows],
            suite=args.suite,
            data=str(args.data),
            registry=registry,
            checkpoint=str(args.checkpoint),
        ),
    )
    config = read(args.checkpoint / "state.json")["config"]
    model = build(
        config, "execution", args.model, training=False, checkpoint_path=args.checkpoint
    ).base.cuda()
    with torch.inference_mode():
        probe.run_condition(
            "rank", rows, registry, model, tokenizer, args.out, episode_factory=factory
        )
    results = [
        json.loads(line) for line in (args.out / "rank/cases.jsonl").read_text().splitlines()
    ]
    if {row["case"] for row in results} != {row["trajectory_id"] for row in rows} or len(
        results
    ) != len(rows):
        raise ValueError("Incomplete text-tool evaluation")

    def metrics(group):
        turns = [turn for row in group for turn in row["turns"] if turn.get("answer") is not None]
        first = [row["turns"][0] for row in group if row["turns"]]
        return dict(
            n=len(group),
            arrived=sum(row["arrived"] for row in group),
            valid_first_actions=sum(turn.get("valid", False) for turn in first),
            first_action_hits=sum(turn.get("hit", False) for turn in first),
            all_action_hits=sum(turn.get("hit", False) for turn in turns),
            action_turns=len(turns),
        )

    tasks = sorted({row["task"] for row in results})
    atomic_json(
        args.out / "result.json",
        dict(
            all=metrics(results),
            **{task: metrics([row for row in results if row["task"] == task]) for task in tasks},
        ),
    )


def main():
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "rollout"):
        command = commands.add_parser(name)
        for path in ("model", "data", "reference", "out"):
            command.add_argument("--" + path, type=Path, required=True)
    commands.choices["train"].add_argument("--config", required=True)
    commands.choices["train"].add_argument("--resume", type=Path)
    commands.choices["rollout"].add_argument("--checkpoint", type=Path, required=True)
    commands.choices["rollout"].add_argument(
        "--suite", choices=("exercise_dev", "probe104", "exercise_final"), required=True
    )
    args = parser.parse_args()
    (training if args.command == "train" else rollout)(args)


if __name__ == "__main__":
    main()
