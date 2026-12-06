"""Prepare paired abstract maps whose nearest two successors exchange rank."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.modeling import build
from grounded_llm.tasks.exercise_graph import open_graph
from grounded_llm.tasks.map_relations import storage_shuffle
from .exercise_density import FramePool, fixed_graph, read
from .training_scope import repeat_to_budget, stage_config


def twin_points(data, starts, goals, rng):
    points = data["points"].copy()
    bank = np.arange(starts[-1] + 1, goals[0])
    pivot = points[goals].mean(axis=0)
    span = np.abs(points[starts] - pivot).max(axis=1).mean()
    residual = points[bank] - pivot
    radii = np.abs(residual).max(axis=1)
    order = np.argsort(radii)
    first, second = order[:2]
    lower, upper = ((0.00018, 0.0018), (0.0021, 0.0048), (0.0052, 0.0096), (0.0105, 0.017))[
        rng.choice(4, p=[0.36, 0.30, 0.23, 0.11])
    ]
    margin = span * rng.uniform(lower, upper)
    # Create a unique optimum and distinct runners-up at a known scale. Each
    # candidate keeps its direction in the synthetic 128-dimensional cloud.
    crowd = min(len(bank), int(rng.choice([2, 3, 5, 8, 12], p=[0.12, 0.14, 0.30, 0.26, 0.18])))
    desired = radii.copy()
    desired[second] = radii[first] + margin
    ceiling = radii[first] + 0.0195 * span
    if crowd > 2:
        desired[order[2:crowd]] = np.linspace(desired[second], ceiling, crowd)[1:-1]
    rest = order[crowd:]
    if len(rest):
        # Preserve spacing beyond the neighborhood without creating a flat distance shelf.
        desired[rest] += max(0.0, radii[first] + 0.022 * span - desired[rest[0]])
    direction = residual / np.maximum(radii[:, None], 1e-12)
    points[bank] = pivot + direction * desired[:, None]
    points[goals] = pivot + rng.uniform(-0.045, 0.045, (len(goals), len(pivot))) * margin
    twin = points.copy()
    twin[bank[[first, second]]] = (
        pivot + direction[[first, second]] * desired[[second, first], None]
    )
    winners = bank[[first, second]]
    if set(np.flatnonzero(np.any(points != twin, axis=1))) != set(winners):
        raise ValueError("Pair should differ at exactly the two closest candidate points")
    return (points, twin), winners


def save_twins(root, number, data, starts, goals, rng):
    twins, winners = twin_points(data, starts, goals, rng)
    names = []
    for j, points in enumerate(twins):
        name = f"precision_graphs/{number:04d}_{j}.npz"
        if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Nonfinite or coincident graph nodes")
        np.savez_compressed(root / name, **dict(data, points=points))
        names.append(name)
    graphs = [open_graph(root / name) for name in names]
    # Keep only intact pairs when random edge selection omitted one competitor.
    hubs = [int(s) for s in starts if set(winners).issubset(graphs[0].successors(s))]
    if not hubs:
        raise ValueError("No hub offers both candidates")
    sample = []
    for goal in goals:
        ds = [np.abs(g.points - g.points[goal]).max(axis=1) for g in graphs]
        for s in hubs:
            adj = graphs[0].successors(s)
            labels = []
            for j, (g, d) in enumerate(zip(graphs, ds)):
                dist = d[adj]
                two = np.partition(dist, 1)[:2]
                c = adj[dist.argmin()]
                if c != winners[j] or np.isclose(*two, rtol=1e-7, atol=1e-8):
                    raise ValueError("Pair does not exchange unique L-infinity winners")
                if goal not in g.successors(c) or np.count_nonzero(d <= 1e-8) != 1:
                    raise ValueError("Nearest demonstration cannot reach unique target")
                labels.append(
                    dict(
                        task="exercise",
                        exercise_graph=names[j],
                        states=[s, int(c), int(goal)],
                        goal=int(goal),
                    )
                )
            sample.append(labels)
    return sample


@torch.inference_mode()
def pair_hits(rng, root, model, queries):
    # Use identical numbering and storage on the two interventions.
    hits = []
    for pair in queries:
        seed = int(rng.integers(2**32))
        both = []
        for row in pair:
            local = np.random.default_rng(seed)
            g = open_graph(root / row["exercise_graph"])
            s, c, goal = row["states"]
            step = g.make_step(s, goal)
            n = len(step.candidate_actions)
            step = numbered_step(step, local.permutation(n).tolist())
            step, _ = storage_shuffle(step, local)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.readout(to_device(step.map_batch, "cuda"))[0][0, 1 : n + 1]
            both.append(int(step.candidate_destinations[int(logits.argmax())] == c))
        hits.append(sum(both))
    return hits


def balanced_pairs(pools, count, rng):
    # Use half the extra draws on graph families where the frozen previous D
    # missed at least one side. Keep both winners equally represented.
    hard = np.asarray(pools[True], dtype=np.int64)
    other = np.asarray(pools[False], dtype=np.int64)
    if not len(hard) or not len(other):
        raise ValueError("Missing difficulty stratum")
    total = count // 2
    uniform_share = len(hard) / (len(hard) + len(other))
    hard_count = round(total * (0.5 + 0.5 * uniform_share))
    return np.r_[
        repeat_to_budget(hard, hard_count, rng), repeat_to_budget(other, total - hard_count, rng)
    ]


def prepare(source, previous, out, matrix, base_model):
    scope = read_config(f"{matrix}#exercise_precision")
    settings = scope["generation"]
    seed = settings["seed"]
    rng = np.random.default_rng(seed)
    pool = FramePool(source / "stage2/train", rng, settings["profile_rows_per_band"])
    ck = previous / "train1/checkpoint-562900"
    model = (
        build(
            read(ck / "state.json")["config"],
            "abstraction",
            str(base_model),
            training=False,
            checkpoint_path=ck,
        )
        .cuda()
        .eval()
    )
    (out / "precision_graphs").mkdir(parents=True, exist_ok=True)
    first = out / "stage1"
    first.mkdir(exist_ok=True)
    for name in (
        "graphs",
        "density_graphs",
        "stage2",
        "stage3",
        "ranking.npy",
        "rollout_dev",
        "rollout_test",
    ):
        if not (out / name).exists():
            (out / name).symlink_to((previous / name).resolve())
    oldsplit = read(previous / "stage1/split.json")
    rows = read(previous / "stage1/dataset.json")["rows"]
    split = {k: list(oldsplit[k]) for k in ("dev", "test")}
    strata = defaultdict(list)
    metrics = {part: Counter() for part in ("train", "dev", "test")}
    for i in range(settings["map_pairs"]):
        random = np.random.default_rng([seed, i])
        part = ("dev", "test")[i % 2] if i % 20 < 2 else "train"
        band = (0, 3, 4, 1, 2, 3, 4, 1, 2)[i % 9]
        kind = int(random.choice([0, 1, 2, 3], p=[0.13, 0.14, 0.26, 0.47]))
        data, starts, goals = fixed_graph(
            random, pool.draw(random, part, band, kind), pool.draw(random, part, band, 0), True
        )
        pairs = save_twins(out, i, data, starts, goals, random)
        # Dev/test partitions are frozen without difficulty-based selection.
        hits = (
            pair_hits(
                random, out, model, [pairs[j] for j in random.choice(len(pairs), 3, replace=False)]
            )
            if part != "test"
            else []
        )
        hard = any(h != 2 for h in hits)
        summary = metrics[part]
        summary["graph_pairs"] += 1
        summary["certified_pairs"] += len(pairs)
        summary["probe_pairs"] += len(hits)
        summary["both_correct"] += hits.count(2)
        summary["one_correct"] += hits.count(1)
        summary["both_wrong"] += hits.count(0)
        for pair in pairs:
            pos = len(rows)
            rows.extend(pair)
            if part == "train":
                strata[hard].append(pos)
            else:
                split[part].extend((pos, pos + 1))
    total = scope["exposures"][0]
    take = 2 * round(total * settings["stage1_fraction"] / 2)
    keep = rng.choice(oldsplit["train"], total - take, replace=False)
    a = balanced_pairs(strata, take, rng)
    split["train"] = rng.permutation(np.r_[keep, a, a + 1]).tolist()
    compact = json.dumps({"rows": rows}, separators=(",", ":")).encode()
    (first / "dataset.json").write_bytes(compact)
    atomic_json(
        first / "split.json", dict(dataset_sha256=hashlib.sha256(compact).hexdigest(), **split)
    )
    for i in (1, 2, 3):
        config = stage_config(matrix, scope, i, 2, out)
        if i == 2:
            config["data"]["arrival_source"] = read(previous / "stage2.json")["data"][
                "arrival_source"
            ]
        atomic_json(out / f"stage{i}.json", config)
    atomic_json(
        out / "precision_ready.json",
        dict(
            previous=str(previous),
            original_draws=len(keep),
            paired_draws=take,
            hard_draw_pairs=int(np.isin(a, strata[True]).sum()),
            hard_pool_pairs=len(strata[True]),
            other_pool_pairs=len(strata[False]),
            partitions=metrics,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for arg in ("source", "previous", "out", "matrix", "model"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.previous, args.out, args.matrix, args.model)
