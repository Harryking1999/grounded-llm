"""Prepare physically solved arithmetic demonstrations using the evaluation Qmap."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path
import argparse
import io
import json

import numpy as np
import torch
import zstandard

from experiments.map_sft_baselines.src.generalization_prepare import initial_text
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import distance_groups
from grounded_llm.tasks.state_graph_sft import StateTask
from grounded_llm.tasks.unified_relations import matched_step


def read(path):
    return json.loads(path.read_bytes())


def make_shard(job):
    out, number, candidates, blocked, proto, registry, count = job
    directory = out / "arithmetic" / f"{number:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "rows.json"
    if result.exists():
        return len(read(result))
    env = StateTask(proto, proto["environment_root"])
    rows = []
    torch.set_num_threads(1)
    with torch.inference_mode():
        for numbers, target in candidates:
            start = env.state(numbers)
            goal = env.state([target])
            current = start
            steps, actions = [], []
            while (tuple(map(str, current)), str(target)) not in blocked:
                try:
                    step = matched_step(env.make_step(current, goal), proto, registry)
                except ValueError as error:
                    if str(error) != "Exact rational exceeds the declared16-bit input view":
                        raise
                    break
                steps.append(step)
                if step.done or not step.candidate_actions:
                    break
                groups = distance_groups(step.candidate_map_distances)
                chosen = int(np.flatnonzero(groups == groups.min())[0])
                actions.append(step.candidate_actions[chosen])
                current = step.candidate_destinations[chosen]
            if not steps or not steps[-1].done or len(actions) != len(start) - 1:
                continue
            identity = sha256(str((numbers, target)).encode()).hexdigest()[:20]
            file = directory / (identity + ".pt.zst")
            buf = io.BytesIO()
            torch.save(dict(steps=steps), buf)
            file.write_bytes(zstandard.ZstdCompressor(level=1).compress(buf.getvalue()))
            row = dict(
                task="game24",
                start=list(map(str, start)),
                goal=[str(target)],
                trajectory_id="arith_" + identity,
                prepared_file=str(file),
                certified_step_cache=True,
                reference_actions=actions,
                shortest_moves=len(actions),
                reference_cost=len(actions),
                certified_map_action=True,
            )
            row["initial_text"] = initial_text(row, env)
            rows.append(row)
            if len(rows) == count:
                break
    if len(rows) != count:
        raise ValueError(("Insufficient certified routes", number, len(rows), count))
    atomic_json(result, rows)
    return len(rows)


def prepare(out, workers):
    ref = out.parent / "reference"
    fixed = read(ref / "test_022/evaluation.json")
    proto = next(r for r in fixed if r["task"] == "game24")
    registry = read(ref / "test_022/registry.json")

    def pair(start, goal):
        from fractions import Fraction

        return tuple(map(str, sorted(map(Fraction, start)))), str(Fraction(goal[0]))

    blocked = {
        pair(r["start"], r["goal"])
        for r in fixed + read(out / "dev_questions.json")
        if r["task"] == "game24" and len(r["goal"]) == 1
    }
    for q in read(ref / "dev4090/stage2_manifest.json"):
        if q["task"] == "game24":
            start, goal = json.loads(q["query"])[-2:]
            blocked.add(pair(start, goal))
    # Disjoint deterministic candidate pools let CPU workers certify their own shards.
    candidates = [
        (numbers, goal)
        for size in (3, 4)
        for numbers in combinations_with_replacement(range(-9, 21), size)
        for goal in (21, 24)
    ]
    np.random.default_rng(20261128).shuffle(candidates)
    shards = 72
    jobs = [(out, i, candidates[i::shards], blocked, proto, registry, 100) for i in range(shards)]
    with ProcessPoolExecutor(workers) as pool:
        for i, n in enumerate(pool.map(make_shard, jobs)):
            print(f"Arithmetic shard {i + 1}/{shards}: {n} certified routes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.out, args.workers)
