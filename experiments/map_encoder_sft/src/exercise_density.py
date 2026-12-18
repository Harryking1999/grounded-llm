"""Build fixed abstract neighborhoods with empirically correlated L-infinity competitors."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.exercise_graph import open_graph
from grounded_llm.tasks.sequence_ranking import RECORD, TASKS
from .training_scope import repeat_to_budget, stage_config


def read(path):
    return json.loads(path.read_bytes())


def geometry(points):
    current, goal = points[:2]
    span = np.abs(current - goal).max()
    delta = np.abs(points[2:] - goal)
    distance = delta.max(axis=1)
    best, second = np.partition(distance, 1)[:2]
    axis = delta[distance.argmin()].argmax()
    if span <= 1e-6 or best <= 1e-6:
        return None
    return (
        float((second - best) / span),
        float(np.mean(delta.argmax(axis=1) == axis)),
        int(np.sum(distance <= best + 0.02 * span)),
        float(span),
        float(np.median(np.abs(points[2:] - current).max(axis=1)) / span),
    )


class FramePool:
    def __init__(self, directory, rng, per_band, frames=None):
        self.frames = frames
        if frames is None:
            indices = self.open_bank(directory)
        else:
            self.records = frames.records
            indices = frames.unique_ids
        degree = self.records["candidates"][indices]
        self.groups = {}
        for band, (low, high) in enumerate(((8, 32), (33, 96), (97, 192), (193, 384), (385, 664))):
            eligible = indices[(degree >= low) & (degree <= high)]
            sample = rng.choice(eligible, min(per_band, len(eligible)), replace=False)
            measurements = (frames.measure(sample) if frames is not None else
                            (geometry(self.vectors(i)) for i in sample))
            parts = {"train": [], "dev": [], "test": []}
            for i, f in zip(sample, measurements, strict=True):
                if f is None:
                    continue
                source = int(self.records[i]["source"])
                subset = ("dev", "test")[source % 2] if source % 10 < 2 else "train"
                parts[subset].append((int(i), *f))
            for part, rows in parts.items():
                if not rows:
                    raise ValueError(f"No live reference frames for {part}, degree {low}–{high}")
                x = np.asarray(rows)
                ids = x[:, 0].astype(np.int64)
                cutoff = np.quantile(x[:, 2], 0.75)
                close = x[:, 1] <= 0.02
                coherent = x[:, 2] >= cutoff
                crowd = (x[:, 3] >= 3) & close & (x[:, 1] > 1e-5)
                self.groups[part, band] = (ids, ids[close], ids[coherent & close], ids[crowd])

    def open_bank(self, directory):
        meta = read(directory / "ready.json")
        bank = meta["base_bank"]
        self.points = np.memmap(directory / bank["path"], "<f4", "r").reshape(-1, bank["width"])
        if meta["delta_rows"]:
            raise ValueError("Expected the contiguous frozen real training vector bank")
        self.records = np.memmap(directory / "records.bin", RECORD, "r")
        self.slots = np.memmap(directory / "slots.u32", "<u4", "r")
        indices = np.load(directory / "train.npy")
        indices = np.unique(indices[indices >= 0])
        return indices[self.records["task"][indices] == meta.get("tasks", TASKS).index("blocks")]

    def vectors(self, index):
        if self.frames is not None:
            return self.frames.vectors(index)
        record = self.records[index]
        n, off = int(record["candidates"]), int(record["offset"])
        return self.points[self.slots[off : off + n + 2]]

    def draw(self, rng, part, band, kind):
        sets = self.groups[part, band]
        return self.vectors(int(rng.choice(sets[kind] if len(sets[kind]) else sets[0])))


def fixed_graph(rng, primary, secondary, dense):
    # Assemble new points before deciding successor lists. Preserve the dependence
    # between coordinates across competitors in each real training neighborhood.
    def relative(frame):
        centered = frame - frame[0]
        scale = np.abs(centered[1]).max()
        rel = (centered[2:] - centered[1]) / scale
        order = np.argsort(np.abs(rel).max(axis=1), kind="stable")
        return centered[1] / scale, rel[order], scale

    g, p, scale = relative(primary)
    h, q, _ = relative(secondary)
    n = len(p)
    ranks = np.rint(np.linspace(0, len(q) - 1, n)).astype(int)
    alpha = rng.uniform(0.025, 0.16)
    goal = (1 - alpha) * g + alpha * h
    rel = (1 - alpha) * p + alpha * q[ranks]
    radii = np.abs(p).max(axis=1)
    if dense:
        # Vary the gap independently of how many competitors are close. Both a
        # two-way race and several genuinely distinct runners-up occur in training.
        k = int(rng.choice([2, 3, 5, 8]))
        k = min(k, n)
        low, high = ((0.0004, 0.002), (0.002, 0.005), (0.005, 0.010), (0.010, 0.019))[
            rng.integers(4)
        ]
        first_gap = rng.uniform(low, high)
        radii[1] = radii[0] + first_gap
        if k > 2:
            radii[2:k] = radii[1] + np.sort(
                rng.uniform(0.0001, max(0.0002, 0.020 - first_gap), k - 2)
            )
        if k < n:
            radii[k:] = np.maximum(radii[k:], radii[k - 1] + 0.0001)
    rel *= (radii / np.maximum(np.abs(rel).max(axis=1), 1e-7))[:, None]
    rel += rng.uniform(-0.0001, 0.0001, rel.shape)
    # Independent starts/goals give distinct questions on one frozen map.
    hubs = rng.uniform(-0.025, 0.025, (12, 128))
    ends = goal + rng.uniform(-1.0, 1.0, (12, 128)) * rng.choice(
        [0.00015, 0.001, 0.003, 0.009] if dense else [0.001, 0.004, 0.012, 0.035], (12, 1)
    )
    pts = np.vstack((hubs, (goal + rel)[rng.permutation(n)], ends)).astype(np.float32)
    pts *= np.float32(scale * rng.uniform(0.82, 1.18))
    pts += rng.uniform(-0.08, 0.08, 128).astype(np.float32) * scale
    starts = np.arange(len(hubs))
    candidates = len(hubs) + np.arange(n)
    goals = candidates[-1] + 1 + np.arange(len(ends))
    edges = []
    for _ in starts:
        k = int(rng.integers(max(2, int(0.90 * n)), n + 1))
        edges.append(rng.choice(candidates, k, replace=False))
    # All candidates lie on a legal two-step route to every landmark goal.
    edges.extend(rng.permutation(goals) for _ in candidates)
    edges.extend(rng.permutation(starts) for _ in goals)
    unseen = np.setdiff1d(candidates, np.concatenate(edges[: len(starts)]))
    for j, node in enumerate(unseen):
        index = goals[j % len(goals)]
        edges[index] = np.append(edges[index], node)
    if len(np.unique(pts, axis=0)) != len(pts) or not np.isfinite(pts).all():
        raise ValueError("Nonfinite or coincident graph nodes")
    offsets = np.r_[0, np.cumsum(list(map(len, edges)))]
    names = [f"s{x}" for x in rng.permutation(len(pts))]
    return (
        dict(
            points=pts,
            children=np.concatenate(edges),
            offsets=offsets,
            names=names,
            actions=["move " + x for x in names],
        ),
        starts,
        goals,
    )


def prepare(source, previous, root, matrix, scope, frames=None, *, frame_pool=None):
    settings = scope["generation"]
    seed = settings["seed"]
    root.mkdir(parents=True, exist_ok=True)
    graphdir = root / "density_graphs"
    graphdir.mkdir(exist_ok=True)
    first = root / "stage1"
    first.mkdir(exist_ok=True)
    pool = frame_pool if frame_pool is not None else FramePool(
        source / "stage2/train", np.random.default_rng(seed), settings["profile_rows_per_band"], frames
    )
    # The other stages keep the preceding D's frozen ranking and execution sets.
    for name in ("graphs", "stage2", "stage3", "ranking.npy", "rollout_dev", "rollout_test"):
        target = root / name
        if not target.exists():
            target.symlink_to((previous / name).resolve())
    original = read(previous / "stage1/split.json")
    rows = read(previous / "stage1/dataset.json")["rows"]
    split = {part: list(original[part]) for part in ("dev", "test")}
    new = {part: [] for part in ("train", "dev", "test")}
    counts = Counter()
    metrics = {part: {"medium": [], "large": []} for part in new}
    for i in range(settings["graphs"]):
        rng = np.random.default_rng([seed, i])
        # Block split and degree schedule have relatively prime periods.
        part = ("dev", "test")[i % 2] if i % 20 < 2 else "train"
        band = (1, 2, 3, 4, 0, 2, 3, 4, 1)[i % 9]
        kind = int(rng.choice([0, 1, 2, 3], p=[0.16, 0.12, 0.30, 0.42]))
        data, starts, goals = fixed_graph(
            rng,
            pool.draw(rng, part, band, kind),
            pool.draw(rng, part, band, 0),
            dense=rng.random() < 0.74,
        )
        name = f"density_graphs/{i:04d}.npz"
        np.savez_compressed(root / name, **data)
        graph = open_graph(root / name)
        for goal in goals:
            dist = np.abs(graph.points - graph.points[goal]).max(axis=1)
            # The only zero-distance endpoint is this goal. This verifies every
            # possible first-step tie once for all of the queries below.
            candidates = np.arange(starts[-1] + 1, goals[0])
            if not np.all(dist[np.delete(goals, np.where(goals == goal)[0])] > 1e-8):
                raise ValueError("Ambiguous terminal landmark")
            for c in candidates if goal == goals[0] else ():
                if set(graph.successors(c)) != set(goals):
                    raise ValueError("Missing candidate-to-goal edge")
            for s in starts:
                adj = graph.successors(s)
                nxt = int(adj[dist[adj].argmin()])
                new[part].append(len(rows))
                rows.append(
                    dict(
                        task="exercise",
                        exercise_graph=name,
                        states=[int(s), nxt, int(goal)],
                        goal=int(goal),
                    )
                )
                if s == starts[0] and goal in goals[:3] and len(adj) > 32:
                    f = geometry(graph.points[np.r_[s, goal, adj]])
                    if f:
                        metrics[part]["large" if len(adj) > 192 else "medium"].append(f)
        counts[part] += 1
    rng = np.random.default_rng(seed)
    budget = scope["exposures"][0]
    fill = round(settings["stage1_fraction"] * budget)
    retained = repeat_to_budget(np.unique(original["train"]), budget - fill, rng)
    split["train"] = rng.permutation(
        np.r_[retained, repeat_to_budget(new["train"], fill, rng)]
    ).tolist()
    for part in ("dev", "test"):
        split[part].extend(new[part])
    compact = json.dumps({"rows": rows}, separators=(",", ":")).encode()
    (first / "dataset.json").write_bytes(compact)
    atomic_json(
        first / "split.json", dict(dataset_sha256=hashlib.sha256(compact).hexdigest(), **split)
    )
    for i in (1, 2, 3):
        config = stage_config(matrix, scope, i, 2, root)
        if i == 2:
            config["data"]["arrival_source"] = str(previous / "stage1")
        atomic_json(root / f"stage{i}.json", config)
    summary = {}
    for part, groups in metrics.items():
        summary[part] = {}
        for band, items in groups.items():
            x = np.asarray(items)
            summary[part][band] = dict(
                samples=len(x),
                median_shared=float(np.median(x[:, 1])),
                near=float(np.mean(x[:, 0] <= 0.02)),
                quintet=float(np.mean(x[:, 2] >= 5)),
                gap=float(np.median(x[:, 0])),
                median_span=float(np.median(x[:, 3])),
                median_edge=float(np.median(x[:, 4])),
            )
    atomic_json(
        root / "density_ready.json",
        dict(
            graphs=counts,
            new_queries={k: len(v) for k, v in new.items()},
            original_draws=budget - fill,
            new_draws=fill,
            geometry=summary,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "previous", "out", "matrix"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(
        args.source,
        args.previous,
        args.out,
        args.matrix,
        read_config(f"{args.matrix}#exercise_density"),
    )
