"""Prepare task-restricted views of the existing three training sets."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import RECORD, TASKS


def repeat_to_budget(pool, count, rng):
    """Use every eligible row before repeating, including a random final fraction."""
    if not len(pool):
        raise ValueError("Empty training pool")
    repeats, tail = divmod(count, len(pool))
    return np.concatenate([np.tile(pool, repeats), rng.permutation(pool)[:tail]])


def prepare(scope, source, out):
    tasks = set(scope["tasks"])
    rng = np.random.default_rng(scope["seed"])
    counts = scope["exposures"]
    routes = source / "stage1/data"
    first = out / "stage1"
    first.mkdir(parents=True, exist_ok=True)
    for filename in ("dataset.json", "trajectories", "vector_overrides.json"):
        link = first / filename
        if not link.exists():
            link.symlink_to(routes / filename)
    split = json.loads((routes / "split.json").read_text())
    rows = json.loads((routes / "dataset.json").read_bytes())["rows"]
    pool = [i for i in split["train"] if rows[i]["task"] in tasks]
    if {rows[i]["task"] for i in pool} != tasks:
        raise ValueError("Missing requested task in stage one")
    sizes = [len(set(pool))]
    split["train"] = repeat_to_budget(pool, counts[0], rng).tolist()
    split["dev"] = [i for i in split["dev"] if rows[i]["task"] in tasks]
    atomic_json(first / "split.json", split)
    del rows, split

    ranking = source / "stage2/train"
    record = np.memmap(ranking / "records.bin", dtype=RECORD, mode="r")
    ready = json.loads((ranking / "ready.json").read_text())
    task_names = ready.get("tasks", TASKS)
    indices = np.load(ranking / "train.npy", mmap_mode="r")
    real = indices[indices >= 0]
    pool = real[np.isin(record["task"][real], [task_names.index(t) for t in tasks])]
    sizes.append(len(np.unique(pool)))
    np.save(out / "ranking.npy", repeat_to_budget(pool, counts[1], rng))

    execution = source / "stage3/certified_data"
    rows = json.loads((execution / "dataset.json").read_bytes())["rows"]
    pool = [i for i, row in enumerate(rows) if row["task"] in tasks]
    sizes.append(len(set(pool)))
    selected = [rows[i] for i in repeat_to_budget(pool, counts[2], rng)]
    last = out / "stage3"
    last.mkdir(exist_ok=True)
    if not (last / "trajectories").exists():
        (last / "trajectories").symlink_to(execution / "trajectories")
    atomic_json(last / "dataset.json", {"rows": selected})
    atomic_json(
        out / "scope.json",
        dict(
            tasks=sorted(tasks),
            unique_rows=sizes,
            exposures=counts,
            execution_tasks=Counter(r["task"] for r in selected),
        ),
    )


def stage_config(matrix, scope, stage, world, out):
    config = read_config(f"{matrix}#{scope['stages'][stage - 1]}")
    train = config["training"]
    batch = train["global_batch"]
    if batch % world:
        raise ValueError("GPU count must divide the original global batch")
    micro = min(train["micro_batch"], batch // world)
    if batch % (micro * world):
        raise ValueError("Microbatch must divide the original global batch")
    train.update(
        world_size=world, micro_batch=micro, gradient_accumulation_steps=batch // (micro * world)
    )
    config["data"]["tasks"] = scope.get("tasks", ["exercise"])
    config["data"]["arrival_source"] = str(out / "stage1")
    if stage == 2:
        config["data"]["training_indices"] = str(out / "ranking.npy")
        if "tasks" not in scope:
            config["relations"]["output_limit_by_task"] = {"exercise": 1}
    if stage == 3:
        config["baselines"]["execution"]["initialize_from"] = str(
            out / "train2" / f"checkpoint-{scope['exposures'][1] * 4 // 3 // 64 * 20}"
        )
    return config


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", type=int, required=True)
    args = parser.parse_args()
    scope = read_config(f"{args.matrix}#{args.condition}")
    args.out.mkdir(parents=True, exist_ok=True)
    if "tasks" in scope:
        prepare(scope, args.source.resolve(), args.out)
    for stage in range(1, 4):
        atomic_json(
            args.out / f"stage{stage}.json",
            stage_config(args.matrix, scope, stage, args.world, args.out),
        )


if __name__ == "__main__":
    main()
