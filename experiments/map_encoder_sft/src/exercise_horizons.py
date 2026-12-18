"""Match exercise execution data to the real training task and horizon distribution."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.exercise_graph import open_graph
from grounded_llm.tasks.text import section_text
from .exercise_data import execution_row
from .exercise_generate import evaluate_goals
from scipy.spatial.distance import cdist


def band(length):
    return int(np.searchsorted((0, 3, 7, 23, 32), length))


def read(path):
    return json.loads(path.read_bytes())


def task_family(profile):
    return "bridge" if profile.startswith("bridge") else profile.split("_")[0]


def allocate(target, capacity, minimum):
    """Reserve available original terminal/long coverage, then minimize band drift."""
    quota = np.array(target, dtype=int)
    for k, floor in minimum.items():
        extra = max(0, min(capacity[k], floor) - quota[k])
        quota[k] += extra
        for source in sorted((i for i in range(len(quota)) if i != k), key=lambda i: abs(i - k)):
            take = min(extra, max(0, quota[source] - minimum.get(source, 0)))
            quota[source] -= take
            extra -= take
        if extra:
            raise ValueError("No budget for the original boundary cases")
    selected = np.minimum(quota, capacity)
    for k, missing in enumerate(quota - selected):
        for dest in sorted(range(len(quota)), key=lambda i: abs(i - k)):
            take = min(missing, capacity[dest] - selected[dest])
            selected[dest] += take
            missing -= take
            if not missing:
                break
        if missing:
            raise ValueError("Insufficient distinct routes for this task")
    return selected


def additional_long_routes(root, meta, family, target, existing, rng, prompts, profile=None):
    """Enumerate new queries on fixed training graphs and certify all nearest ties."""
    missing = target - len(existing)
    if missing <= 0:
        return []
    graphs = [
        name
        for name, row in meta.items()
        if row["partition"] == "train" and task_family(row["profile"]) == family
    ]
    known = {r["trajectory_id"] for r in existing}
    per_graph = {}
    for name in graphs:
        graph = open_graph(root / name)
        file = (root / name).with_suffix(".json")
        children = [graph.successors(i) for i in range(len(graph.points))]
        dist = cdist(graph.points, graph.points, "chebyshev").astype(np.float32)
        with np.load((profile or root.parent / "profile") / (meta[name]["profile"] + ".npz")) as f:
            reference = f["frames"]
        options = []
        goals = rng.permutation(len(children))
        # Use bounded batches so the exhaustive certificate has a small working set.
        for begin in range(0, len(goals), 16):
            pool, _, _ = evaluate_goals(
                rng, children, dist, reference, goals=goals[begin : begin + 16]
            )
            for (length, _, _), pairs in pool.items():
                if length < 24:
                    continue
                for goal, states in pairs:
                    identifier = f"exercise_{file.stem}_{states[0]}_{goal}"
                    if identifier in known:
                        continue
                    row, bound = execution_row(
                        graph, name, file, "train", goal, states, prompts, rng
                    )
                    if bound <= 32768:
                        options.append(row)
            if len(options) >= missing:
                break
        rng.shuffle(options)
        per_graph[name] = options
    out = []
    while len(out) < missing:
        active = [rows for rows in per_graph.values() if rows]
        if not active:
            break
        for i in rng.permutation(len(active)):
            out.append(active[i].pop())
            if len(out) == missing:
                break
    return out


def prepare(root, real_data, original_data, seed, *, reference_lengths=None, profile=None):
    rng = np.random.default_rng(seed)
    meta = {r["graph"]: r for r in read(root / "graph_audit.json")}

    def family(name):
        return task_family(meta[name]["profile"])

    population = defaultdict(lambda: [[] for _ in range(5)])
    prompts = section_text("exercise", "初始说明").splitlines()
    for name, info in meta.items():
        if info["partition"] != "train":
            continue
        file = (root / name).with_suffix(".json")
        graph = open_graph(root / name)
        for _, (goal, states) in read(file)["pairs"]:
            row, tokens = execution_row(graph, name, file, "train", goal, states, prompts, rng)
            if tokens <= 32768:
                population[family(name)][band(len(states) - 1)].append(row)
    targets = defaultdict(lambda: np.zeros(5, dtype=int))
    floors = defaultdict(Counter)
    if reference_lengths is None:
        for row in read(real_data / "dataset.json")["rows"]:
            targets[row["task"]][band(len(row["reference_actions"]))] += 1
    else:
        exposure, remainder = divmod(50000, len(reference_lengths))
        if remainder:
            raise ValueError("Stage 3 trajectory budget does not divide across the reference tasks")
        for task, lengths in reference_lengths.items():
            weights = targets[task]
            for length, count in lengths.items():
                weights[band(int(length))] += count
            expected = weights * exposure / weights.sum()
            quota = expected.astype(int)
            left = exposure - quota.sum()
            quota[np.argsort(quota - expected, kind="stable")[:left]] += 1
            targets[task] = quota
    for row in read(original_data / "dataset.json")["rows"]:
        k = band(len(row["states"]) - 1)
        if k in (0, 4):
            floors[family(row["exercise_graph"])][k] += 1
    long_added = 0
    for task in (("puzzle8",) if reference_lengths is None else sorted(targets)):
        quota = max(targets[task][4] - floors[task][0], floors[task][4])
        if quota <= len(population[task][4]):
            continue
        extra = additional_long_routes(root, meta, task, quota, population[task][4], rng, prompts, profile)
        population[task][4].extend(extra)
        long_added += len(extra)
    selected = []
    report = {}
    for task, target in sorted(targets.items()):
        bins = population[task]
        capacity = np.array(list(map(len, bins)))
        if sum(capacity) < sum(target):
            raise ValueError((task, capacity.tolist(), target.tolist()))
        quota = allocate(target, capacity, floors[task])
        for options, count in zip(bins, quota):
            selected.extend(options[i] for i in rng.choice(len(options), count, replace=False))
        report[task] = dict(
            real=target.tolist(), available=capacity.tolist(), selected=quota.tolist()
        )
    rng.shuffle(selected)
    if len(selected) != 50000 or len({r["trajectory_id"] for r in selected}) != len(selected):
        raise ValueError("Expected 50,000 distinct training queries")
    if sum(1 for r in selected if len(r["states"]) >= 25) < sum(f[4] for f in floors.values()):
        raise ValueError("Lost long-route coverage")
    atomic_json(root / "stage3/dataset.json", {"rows": selected})
    atomic_json(
        root / "stage3/horizon_coverage.json",
        dict(
            bands=["0", "1-3", "4-7", "8-23", "24-32"],
            by_task=report,
            new_certified_long_queries=long_added,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for name in ("root", "real-data", "original-data"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.real_data, args.original_data, 20261126)
