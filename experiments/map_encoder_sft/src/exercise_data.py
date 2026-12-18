"""Pack generated graphs for the existing three two-vector training loaders."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.exercise_graph import open_graph
from grounded_llm.tasks.sequence_ranking import RECORD
from grounded_llm.tasks.text import section_text
from .training_scope import repeat_to_budget


def execution_row(graph, name, file, partition, goal, states, prompts, rng):
    start = states[0]
    identifier = f"exercise_{file.stem}_{start}_{goal}"
    actions = [graph.actions[child] for child in states[1:]]
    prompt = prompts[rng.integers(len(prompts))].format(
        start=graph.names[start], goal=graph.names[goal]
    )
    row = dict(
        task="exercise",
        exercise_graph=name,
        states=states,
        start=start,
        goal=goal,
        reference_actions=actions,
        reference_cost=len(actions),
        initial_text=prompt,
        certified_map_action=True,
        trajectory_id=identifier,
        cohort=partition,
    )
    token_bound = sum(180 + 12 * len(graph.successors(state)) for state in states)
    return row, token_bound


def prepare(root, counts, seed, rollout_cases, *, execution_quotas=None):
    rng = np.random.default_rng(seed)
    stage1, stage2, stage3 = (root / f"stage{i}" for i in range(1, 4))
    for path in (stage1, stage2, stage3):
        path.mkdir(exist_ok=True)
    prompts = section_text("exercise", "初始说明").splitlines()
    sources, source_ids = [], {k: [] for k in ("train", "dev", "test")}
    trajectories = {k: [] for k in source_ids}
    ranking = {k: [] for k in source_ids}
    oversized = {k: 0 for k in source_ids}
    vector_count = slot_count = record_count = 0
    with (
        (stage2 / "bank.f32").open("wb") as bank,
        (stage2 / "slots.u32").open("wb") as slots,
        (stage2 / "records.bin").open("wb") as records,
    ):
        for file in sorted((root / "graphs").glob("*.json")):
            manifest = json.loads(file.read_text())
            name, partition = manifest["graph"], manifest["partition"]
            graph = open_graph(root / name)
            bank.write(graph.points.astype("<f4", copy=False).tobytes())
            seen = set()
            for _, (goal, states) in manifest["pairs"]:
                start = states[0]
                index = len(sources)
                row, upper_bound = execution_row(
                    graph, name, file, partition, goal, states, prompts, rng
                )
                if upper_bound > 32768:
                    oversized[partition] += 1
                else:
                    trajectories[partition].append(row)
                if start == goal:
                    continue
                # Stages one and two share independent frames from these graphs.
                # Preserve an arrival frame for the existing paired arrival sampler.
                live = [int(s) for s in states[:-1] if (s, goal) not in seen]
                if not live:
                    continue
                source_ids[partition].append(index)
                sources.append(
                    dict(task="exercise", exercise_graph=name, states=live + [goal], goal=goal)
                )
                for local, state in enumerate(live):
                    seen.add((state, goal))
                    legal = graph.successors(state)
                    ids = np.r_[state, goal, legal] + vector_count
                    slots.write(ids.astype("<u4").tobytes())
                    query = hashlib.blake2b(
                        f"{name}:{state}:{goal}".encode(), digest_size=16
                    ).digest()
                    binding = int.from_bytes(
                        hashlib.blake2b(f"{name}:{state}".encode(), digest_size=8).digest(),
                        "little",
                    )
                    item = np.array(
                        [(index, local, len(legal), slot_count, 0, 0, binding, query)], dtype=RECORD
                    )
                    records.write(item.tobytes())
                    ranking[partition].append(record_count)
                    record_count += 1
                    slot_count += len(ids)
            vector_count += len(graph.points)
    if any(not ranking[p] for p in ranking):
        raise ValueError("Each split needs its own graphs and labeled frames")
    atomic_json(stage1 / "dataset.json", {"rows": sources})
    digest = hashlib.sha256((stage1 / "dataset.json").read_bytes()).hexdigest()
    split = {k: v for k, v in source_ids.items()}
    split["train"] = repeat_to_budget(source_ids["train"], counts[0], rng).tolist()
    atomic_json(stage1 / "split.json", dict(dataset_sha256=digest, **split))
    for part, indices in ranking.items():
        np.save(stage2 / f"{part}.npy", np.asarray(indices, dtype=np.int64))
    np.save(root / "ranking.npy", repeat_to_budget(ranking["train"], counts[1], rng))
    atomic_json(
        stage2 / "ready.json",
        dict(
            tasks=["exercise"],
            dataset_sha256=digest,
            base_bank=dict(path="bank.f32", rows=vector_count, width=128),
            delta_rows=0,
            metrics={"0": dict(metric="linf", group_size=8)},
            weights={"0": dict(all=1.0)},
        ),
    )
    if not trajectories["train"]:
        raise ValueError("No training trajectories")
    if execution_quotas is None:
        selected = repeat_to_budget(np.arange(len(trajectories["train"])), counts[2], rng)
    else:
        if sum(execution_quotas) != counts[2]:
            raise ValueError("Execution quotas must sum to the original stage-three budget")
        bins = [[] for _ in execution_quotas]
        for i, row in enumerate(trajectories["train"]):
            bucket = int(np.searchsorted((0, 3, 7, 23, 32), len(row["states"]) - 1))
            bins[bucket].append(i)
        if any(len(pool) < count for pool, count in zip(bins, execution_quotas, strict=True)):
            raise ValueError(f"Insufficient synthetic routes by horizon: {list(map(len, bins))}")
        selected = rng.permutation(np.concatenate([
            rng.choice(pool, count, replace=False)
            for pool, count in zip(bins, execution_quotas, strict=True)
        ]))
    atomic_json(stage3 / "dataset.json", {"rows": [trajectories["train"][i] for i in selected]})
    for part in ("dev", "test"):
        directory = root / f"rollout_{part}"
        directory.mkdir(exist_ok=True)
        graphs = directory / "graphs"
        if not graphs.exists():
            graphs.symlink_to((root / "graphs").resolve(), target_is_directory=True)
        pool = trajectories[part]
        ids = rng.choice(len(pool), min(rollout_cases, len(pool)), replace=False)
        atomic_json(directory / "evaluation.json", [pool[i] for i in ids])
        atomic_json(directory / "evaluation_ready.json", dict(source=str(root), total=len(ids)))
        atomic_json(directory / "registry.json", {})
    atomic_json(
        root / "dataset_ready.json",
        dict(
            source_rows={k: len(v) for k, v in source_ids.items()},
            ranking_frames={k: len(v) for k, v in ranking.items()},
            routes={k: len(v) for k, v in trajectories.items()},
            oversized_routes=oversized,
            exposures=counts,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(450320, 1284672, 50000))
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--rollout-cases", type=int, default=1250)
    args = parser.parse_args()
    prepare(args.data.resolve(), args.counts, args.seed, args.rollout_cases)
