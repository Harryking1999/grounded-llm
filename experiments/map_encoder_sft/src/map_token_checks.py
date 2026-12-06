"""Read the two heads directly, or ask the frozen reader about arrival on fixed dev states."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.state_graph_sft import StateTask
from grounded_llm.tasks.text import section_text
from grounded_llm.tasks.unified_relations import matched_step
from .three_stage import tokenizer_for


def run(args):
    state = json.loads((args.checkpoint / "state.json").read_text())
    config, stage = state["config"], state["baseline"]
    tokenizer = tokenizer_for(args.model_path, config)
    device = torch.device(args.device)
    model = (
        build(config, stage, args.model_path, training=False, checkpoint_path=args.checkpoint)
        .to(device)
        .eval()
    )
    source = Path(json.loads((args.data / "evaluation_ready.json").read_text())["source"])
    registry = json.loads((args.data / "registry.json").read_text())
    counts, totals = Counter(), defaultdict(Counter)
    records = json.loads((args.data / "evaluation.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    with (args.out / "predictions.jsonl").open("w") as stream, torch.inference_mode(), autocast:
        for record in records:
            task = record["task"]
            if counts[task] >= args.per_task or record["start"] == record["goal"]:
                continue
            env = StateTask(record, Path(record.get("environment_root", source / task)))
            start, goal = env.state(record["start"]), env.state(record["goal"])
            if start == goal:
                continue
            counts[task] += 1
            seed = int.from_bytes(sha256(record["trajectory_id"].encode()).digest()[:8], "little")
            for current in (start, goal):
                raw = matched_step(env.make_step(current, goal), record, registry)
                n = len(raw.candidate_actions)
                for renumber in range(2):
                    rng = np.random.default_rng([seed, renumber])
                    step = numbered_step(raw, rng.permutation(n).tolist())
                    batch = to_device(step.map_batch, device)
                    row = dict(
                        task=task,
                        case=record["trajectory_id"],
                        reached=bool(step.done),
                        candidates=n,
                        renumber=renumber,
                    )
                    if stage == "abstraction":
                        latent = "two_vector_encoder" in config["baselines"][stage]
                        predictions = model.readout(batch) if latent else model.vectors(batch)
                        a, b = (v[0].float().cpu() for v in predictions)
                        capacity = model.capacity
                        row["arrival_correct"] = bool(a[0] > 0) == step.done
                        predicted_ids = (b[:capacity] > 0).nonzero().flatten().add(1).tolist()
                        expected_ids = set(range(1, n + 1))
                        row["missing_ids"] = sorted(expected_ids.difference(predicted_ids))
                        row["extra_ids"] = sorted(set(predicted_ids).difference(expected_ids))
                        row["legal_ids_correct"] = not (row["missing_ids"] or row["extra_ids"])
                        if n and not step.done:
                            # numbered_step binds the legal actions to consecutive IDs 1..n.
                            # A chooses an action; B also ranks current at address 0.
                            j = int(a[1 : n + 1].argmax())
                            distances = np.array(step.candidate_map_distances)
                            nearest = np.isclose(distances, distances.min(), rtol=1e-10, atol=1e-12)
                            row["nearest_correct"] = bool(nearest[j])
                            row["nearest_action"] = str(step.candidate_actions[j])
                            if latent:
                                raw_index = int(a[1:].argmax())
                                row["unmasked_nearest_id"] = raw_index + 1
                                row["unmasked_nearest_correct"] = raw_index < n and bool(
                                    nearest[raw_index]
                                )
                            values = np.r_[step.current_map_distance, distances]
                            predicted = b[capacity : capacity + n + 1].numpy()
                            ix = np.argsort(-predicted, kind="stable")
                            row["order_given_legal_ids"] = ix.tolist()
                            ordered = values[ix]
                            row["order_given_legal_ids_correct"] = bool(
                                np.all(
                                    (ordered[:-1] <= ordered[1:])
                                    | np.isclose(ordered[:-1], ordered[1:], rtol=1e-10, atol=1e-12)
                                )
                            )
                            row["numbered_ranking_correct"] = (
                                row["legal_ids_correct"] and row["order_given_legal_ids_correct"]
                            )
                            row["predicted_order"] = sorted(
                                [0, *predicted_ids], key=lambda i: -float(b[capacity + i])
                            )
                    else:
                        prompt = section_text(task, "地图关系问答：到达").splitlines()[3]
                        instruction = section_text(task, "地图关系问答：回答格式")
                        messages = [
                            dict(role="system", content=instruction),
                            dict(role="user", content=prompt),
                        ]
                        ids = torch.tensor(
                            [chat_ids(tokenizer, messages, add_generation_prompt=True)],
                            device=device,
                        )
                        out = model.generate(
                            batch,
                            input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            do_sample=False,
                            max_new_tokens=6,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                        answer = tokenizer.decode(
                            out[0, ids.shape[1] :], skip_special_tokens=True
                        ).strip()
                        row.update(
                            answer=answer, arrival_correct=answer == ("Yes" if step.done else "No")
                        )
                    for key, value in list(row.items()):
                        if key.endswith("_correct"):
                            for group in ("all", task, "terminal" if step.done else "live"):
                                totals[group][key] += int(value)
                                totals[group][key + "_n"] += 1
                    stream.write(json.dumps(row) + "\n")
    if len(counts) != 5 or min(counts.values()) != args.per_task:
        raise ValueError(f"Incomplete fixed development sample: {counts}")
    summary = dict(counts=dict(counts), metrics=dict(totals))
    if stage == "abstraction":
        summary["nearest_action_scope"] = "environment_legal_ids"
    atomic_json(args.out / "metrics.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for key in ("data", "checkpoint", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--per-task", type=int, default=25)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(parser.parse_args())
