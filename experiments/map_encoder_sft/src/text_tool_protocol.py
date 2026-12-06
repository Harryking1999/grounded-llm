"""Paired zero-shot action-only rollouts on the existing independent test suite."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from grounded_llm.tasks.unified_relations import matched_step
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.tasks.execution_format import legal_action
from grounded_llm.tasks.sequence_ranking import distance_groups
from grounded_llm.tasks.state_graph_sft import StateTask, prompt


SYSTEM = (
    "Select one legal action for the current turn. Return only its integer ID. "
    "The environment stops automatically when the goal is reached."
)
INSTRUCTIONS = {
    "rank": "The map ranks the legal moves by distance of their successors to the goal. "
    "Choose the first ID in the ranking. Tied nearest IDs are equally good.",
    "raw": "Use the map coordinates to select the legal successor nearest to the goal. "
    "Distance is the largest absolute difference between corresponding coordinates (L-infinity).",
}
SEED = 20261201
BUDGET = 32
NEW_TOKENS = 24


def save(path, obj):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def suite(records):
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for record in records:
        if record["start"] != record["goal"] and record.get("reference_cost", 1) > 0:
            groups[record["task"]].append(record)
    chosen = []
    for task in sorted(groups):
        pool = sorted(groups[task], key=lambda r: r["trajectory_id"])
        chosen.extend(pool[i] for i in rng.choice(len(pool), 13, replace=False))
    assert len(chosen) == 104 and len({r["trajectory_id"] for r in chosen}) == 104
    return chosen


class Episode:
    def __init__(self, record, env=None):
        self.record = record
        self.env = StateTask(record, Path(record["environment_root"])) if env is None else env
        self.current = self.env.state(record["start"])
        self.goal = self.env.state(record["goal"])
        self.actions = []
        self.turns = []
        self.reason = None
        self.step = None
        self.best = None

    def observe(self, condition, registry):
        task = self.record["task"]
        if self.current == self.goal:
            self.reason = "goal"
        elif len(self.actions) >= BUDGET:
            self.reason = "budget"
        elif task == "blocks" and not np.isfinite(self.env.distance(self.current, self.goal)):
            self.reason = "unreachable"
        if self.reason:
            return
        step = self.env.make_step(self.current, self.goal)
        if "exercise_graph" not in self.record:
            step = matched_step(step, self.record, registry)
        n = len(step.candidate_actions)
        if n == 0:
            self.reason = "dead_end"
            return
        # Common numbering even if two policies reunite after taking different actions.
        key = [SEED, self.record["trajectory_id"], len(self.actions), str(self.current)]
        seed = int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:8], "little")
        self.step = step = numbered_step(step, np.random.default_rng(seed).permutation(n).tolist())
        groups = distance_groups(step.candidate_map_distances)
        self.best = [int(i + 1) for i in np.flatnonzero(groups == groups.min())]
        if condition == "rank":
            ordered = sorted(range(n), key=lambda k: (groups[k], k))
            ranking = "".join(
                ("" if j == 0 else " = " if groups[k] == groups[ordered[j - 1]] else " < ")
                + str(k + 1)
                for j, k in enumerate(ordered)
            )
            payload = "Map ranking of legal action IDs, nearest first:\n" + ranking
        else:
            slots = step.map_batch
            assert slots.candidate_ids[0, 2:].tolist() == list(range(1, n + 1))
            coords = slots.vectors[0].float().numpy()
            names = ["current", "goal", *map(str, range(1, n + 1))]
            payload = (
                "Map coordinates (each numbered row is that action's successor):\n"
                + "\n".join(
                    name + ": [" + ",".join(map(str, row)) + "]" for name, row in zip(names, coords)
                )
            )
        update = prompt(task, self.record, step, self.actions, self.record["start"], False, False)
        ending = "[/Environment update]"
        assert update.endswith(ending)
        content = (
            self.record["initial_text"]
            + "\n\n"
            + update[: -len(ending)]
            + payload
            + "\n"
            + ending
            + "\n"
            + INSTRUCTIONS[condition]
            + " Return only the action ID."
        )
        return [dict(role="system", content=SYSTEM), dict(role="user", content=content)]

    def respond(self, answer, length):
        n = len(self.step.candidate_actions)
        text = answer.strip()
        numeric = re.fullmatch(r"[0-9]+", text)
        choice = int(text) if numeric else None
        if choice is None:
            choice, _ = legal_action(text, 10**12)
        valid = choice is not None and 1 <= choice <= n
        self.turns.append(
            dict(
                state=str(self.current),
                candidates=n,
                nearest=self.best,
                answer=answer,
                choice=choice,
                valid=valid,
                hit=valid and choice in self.best,
                literal_first=valid and choice == self.best[0],
                input_tokens=length,
            )
        )
        if not valid:
            self.reason = "format" if choice is None else "invalid_id"
            return
        action, self.current = self.step.execute(choice)
        self.actions.append(action)

    def result(self):
        return dict(
            case=self.record["trajectory_id"],
            task=self.record["task"],
            reason=self.reason,
            arrived=self.current == self.goal,
            actions=self.actions,
            turns=self.turns,
        )


def predict(model, tokenizer, prompts):
    batch = tokenizer.pad(dict(input_ids=prompts), padding=True, return_tensors="pt").to("cuda")
    result = model.generate(
        **batch,
        do_sample=False,
        max_new_tokens=NEW_TOKENS,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    return tokenizer.batch_decode(result[:, batch.input_ids.shape[1] :], skip_special_tokens=True)


def run_condition(condition, records, registry, model, tok, out, *, episode_factory=Episode):
    dest = out / condition
    dest.mkdir(exist_ok=True)
    path = dest / "cases.jsonl"
    finished = (
        {json.loads(line)["case"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    pending = [r for r in records if r["trajectory_id"] not in finished]
    with path.open("a", buffering=1) as stream:
        for chunk in range(0, len(pending), 8):
            active = [episode_factory(r) for r in pending[chunk : chunk + 8]]
            while active:
                queries = []
                for episode in active:
                    messages = episode.observe(condition, registry)
                    if messages is None:
                        continue
                    ids = tok.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True
                    )
                    example = dest / (episode.record["task"] + "_example.json")
                    if not example.exists():
                        save(
                            example,
                            dict(
                                case=episode.record["trajectory_id"],
                                messages=messages,
                                tokens=len(ids),
                            ),
                        )
                    if len(ids) + NEW_TOKENS > model.config.max_position_embeddings:
                        episode.reason = "context_limit"
                        episode.turns.append(
                            dict(
                                state=str(episode.current),
                                candidates=len(episode.step.candidate_actions),
                                input_tokens=len(ids),
                                nearest=episode.best,
                                answer=None,
                            )
                        )
                    else:
                        queries.append((len(ids), ids, episode))
                queries.sort(key=lambda q: q[0])
                while queries:
                    count = len(queries)
                    while count > 1 and queries[count - 1][0] * count > 22000:
                        count -= 1
                    batch = queries[:count]
                    del queries[:count]
                    answers = predict(model, tok, [ids for _, ids, _ in batch])
                    for (length, _, episode), answer in zip(batch, answers):
                        episode.respond(answer, length)
                for episode in active:
                    if episode.reason:
                        stream.write(json.dumps(episode.result()) + "\n")
                        finished.add(episode.record["trajectory_id"])
                active = [episode for episode in active if not episode.reason]
                save(
                    dest / "progress.json",
                    dict(completed=len(finished), total=len(records), at=time.time()),
                )


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "model", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--condition", choices=["raw", "rank", "both"], default="both")
    a = parser.parse_args()
    torch.set_num_threads(2)
    rows = suite(json.loads((a.data / "evaluation.json").read_bytes()))
    registry = json.loads((a.data / "registry.json").read_bytes())
    assert {registry["maps"][r["evaluation_map"]]["metric"] for r in rows} == {"linf"}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        seed=SEED,
        cases=[r["trajectory_id"] for r in rows],
        model=str(a.model),
        data=str(a.data),
        registry=registry,
        instructions=INSTRUCTIONS,
        system=SYSTEM,
        action_budget=BUDGET,
        new_tokens=NEW_TOKENS,
        context="original task + current update + executed action history",
    )
    save(a.out / ("protocol_" + a.condition + ".json"), manifest)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    with torch.inference_mode():
        for name in ["rank", "raw"] if a.condition == "both" else [a.condition]:
            run_condition(name, rows, registry, model, tok, a.out)
    print("finished", a.condition, flush=True)


if __name__ == "__main__":
    main()
