"""Augment fixed exercise graphs with large, closely ranked candidate sets."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import RECORD, TASKS
from .exercise_generate import evaluate_goals, save_graph


class TrainingFrames:
    """Read only the training partition. Blend several frames to synthesize each cloud."""

    def __init__(self, path, frames=None):
        self.frames = frames
        if frames is not None:
            self.ids = frames.ids
            self.degree = frames.records["candidates"]
            return
        meta = json.loads((path / "ready.json").read_text())
        bank = meta["base_bank"]
        self.points = np.memmap(path / bank["path"], "<f4", "r").reshape(-1, 128)
        self.delta = (
            np.memmap(path / "delta.f32", "<f4", "r").reshape(-1, 128)
            if meta.get("delta_rows")
            else None
        )
        self.records = np.memmap(path / "records.bin", RECORD, "r")
        self.slots = np.memmap(path / "slots.u32", "<u4", "r")
        train = np.load(path / "train.npy", mmap_mode="r")
        train = train[train >= 0]
        self.ids = train[self.records["task"][train] == meta.get("tasks", TASKS).index("blocks")]
        self.degree = self.records["candidates"][self.ids]

    def draw(self, rng, lo, hi):
        eligible = self.ids[(self.degree >= lo) & (self.degree <= hi)]
        for index in rng.choice(eligible, size=min(256, len(eligible)), replace=False):
            v = self.vectors(index)
            v -= v[0].copy()
            distance = np.abs(v[1]).max()
            d = np.abs(v[2:] - v[1]).max(axis=1)
            if distance < 1e-5 or d.min() < 1e-6 or not np.isfinite(v).all():
                continue
            # Order by remaining distance solely to estimate the joint coordinate
            # distribution across ranks. Node IDs and edges are generated afresh.
            return v[1] / distance, v[2:][np.argsort(d)] / distance, float(distance)
        raise ValueError(f"No live non-adjacent training frame in degree range {lo}..{hi}")

    def vectors(self, index):
        if self.frames is not None:
            return self.frames.vectors(index).copy()
        row = self.records[index]
        offset, n = int(row["offset"]), int(row["candidates"])
        slot = self.slots[offset : offset + n + 2]
        orig = slot < len(self.points)
        v = np.empty((len(slot), 128), dtype=np.float32)
        v[orig] = self.points[slot[orig]]
        if not orig.all():
            v[~orig] = self.delta[slot[~orig] - len(self.points)]
        return v


def cloud(rng, samples, hard):
    goal0, bank, scale = samples[0]
    n = len(bank)
    rank = np.linspace(0, 1, n)
    # Interleave independent coordinate blocks from three different clouds.
    axes = np.array_split(rng.permutation(128), len(samples))
    goal, points = np.empty(128), np.empty((n, 128))
    for dst, (g, c, _) in zip(axes, samples):
        src = rng.choice(128, len(dst), replace=False)
        sign = rng.choice([-1.0, 1.0], len(dst))
        goal[dst] = g[src] * sign
        j = np.rint(rank * (len(c) - 1)).astype(int)
        points[:, dst] = c[j][:, src] * sign
    goal /= max(abs(goal).max(), 1e-6)
    # Two independent axes can realize each face of the intersecting boxes.
    strongest = np.argsort(abs(goal))[-4:]
    goal[strongest] = np.where(goal[strongest] < 0, -1.0, 1.0)
    e = np.abs(bank).max(axis=1).astype(float)
    d = np.abs(bank - goal0).max(axis=1).astype(float)
    if hard:
        # Smooth continuous near-ties at distinct ranks. The target falls in
        # the lower tail measured on real multi-candidate training frames.
        d[1] = min(d[1], d[0] + rng.uniform(0.001, 0.025))
    # Intersect the edge-length and remaining-distance shells in L-infinity.
    # Triangle feasibility is preserved even after adjusting the runner-up.
    e = np.clip(e, abs(1 - d), 1 + d)
    low = np.maximum(-e[:, None], goal - d[:, None])
    high = np.minimum(e[:, None], goal + d[:, None])
    points = np.clip(points, low, high)
    order = np.arange(n)
    edge_face = np.where(abs(low + e[:, None]) < 1e-6, low, high)
    edge_cost = abs(points - edge_face) + rng.uniform(0, 0.015, points.shape)
    edge_cost[abs(abs(edge_face) - e[:, None]) > 1e-5] = np.inf
    i = edge_cost.argmin(axis=1)
    goal_face = np.where(abs(abs(high - goal) - d[:, None]) < 1e-6, high, low)
    goal_cost = abs(points - goal_face) + rng.uniform(0, 0.015, points.shape)
    goal_cost[abs(abs(goal_face - goal) - d[:, None]) > 1e-5] = np.inf
    goal_cost[order, i] = np.inf
    j = goal_cost.argmin(axis=1)
    points[order, i], points[order, j] = edge_face[order, i], goal_face[order, j]
    return points, goal, scale


def decision_graph(rng, samples, hard):
    candidates, landmark, scale = cloud(rng, samples, hard)
    n = len(candidates)
    # Nearby destinations shift the best successor even on the same graph.
    starts = rng.uniform(-0.07, 0.07, (28, 128))
    ends = landmark + rng.uniform(-1, 1, (24, 128)) * rng.uniform(0.005, 0.16, (24, 1))
    depths = int(rng.integers(2, 7))
    relay = (
        landmark
        + rng.normal(size=(depths, 8, 128)).clip(-2, 2)
        * np.geomspace(0.30, 0.025, depths)[:, None, None]
    )
    coords = np.vstack((starts, candidates, relay.reshape(-1, 128), ends))
    coords *= scale * rng.uniform(0.82, 1.18)
    coords += rng.uniform(-scale * 0.08, scale * 0.08, 128)
    points = coords.astype(np.float32)
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Coincident decision states")
    distances = cdist(points, points, "chebyshev").astype(np.float32)
    hub = np.arange(len(starts))
    bank = np.arange(n) + len(hub)
    layers = np.arange(depths * 8).reshape(depths, 8) + bank[-1] + 1
    goals = np.arange(len(ends)) + layers.max() + 1
    probes = rng.choice(goals, 8, replace=False)
    desired_edge = np.median(np.abs(samples[0][1]).max(axis=1))
    remaining = np.abs(samples[0][1] - samples[0][0]).max(axis=1)
    ref_gap = min(0.02, remaining[1] - remaining[0]) if hard else remaining[1] - remaining[0]
    children = []
    for s in hub:
        # Compare complete high-degree neighborhoods against several landmarks
        # before any exercise pair is chosen.
        size = int(rng.integers(max(2, int(0.72 * n)), n + 1))
        proposals = [rng.choice(bank, size, replace=False) for _ in range(10)]
        scored = []
        for ids in proposals:
            span = distances[s, probes]
            near = np.partition(distances[np.ix_(ids, probes)], 1, axis=0)[:2] / span
            gap = np.median(near[1] - near[0])
            edge = np.median(distances[s, ids]) / np.median(span)
            scored.append(
                abs(np.log((gap + 0.004) / (ref_gap + 0.004)))
                + abs(edge - desired_edge) / (desired_edge + 0.1)
                + abs(np.median(near[0]) - remaining[0])
            )
        children.append(proposals[np.argmin(scored)])
    for _ in bank:
        layer = layers[int(rng.integers(depths))]
        children.append(rng.choice(layer, int(rng.integers(3, 9)), replace=False))
    for level, layer in enumerate(layers):
        next_layer = goals if level + 1 == depths else layers[level + 1]
        for _ in layer:
            children.append(rng.permutation(next_layer))
    children.extend(rng.permutation(hub) for _ in goals)
    # Give any unselected distractor an incoming edge from a terminal-region
    # node. Such an edge is never a label for an already reached goal.
    missing = np.setdiff1d(bank, np.concatenate(children[: len(hub)]))
    for k, idx in enumerate(missing):
        g = goals[k % len(goals)]
        children[g] = np.append(children[g], idx)
    # Randomize addresses independently from point roles and rank.
    perm = rng.permutation(len(points))
    names = [
        f"{chr(97 + i // 360)}{i // 36 % 10}-{('abcdefghijklmnopqrstuvwxyz0123456789')[i % 36]}"
        for i in perm
    ]
    data = dict(
        points=points,
        children=np.concatenate(children),
        offsets=np.r_[0, np.cumsum(list(map(len, children)))],
        names=names,
        actions=["move " + x for x in names],
    )
    return data, children, distances, hub, goals


def augment(source, previous, root, profile, settings, reference_frames=None):
    frames = TrainingFrames(source / "stage2/train", reference_frames)
    old = json.loads((previous / "graph_audit.json").read_text())
    (root / "graphs").mkdir(parents=True, exist_ok=True)
    for row in old:
        for ext in (".json", ".npz"):
            relative = Path(row["graph"]).with_suffix(ext)
            dest = root / relative
            if not dest.exists():
                dest.symlink_to((previous / relative).resolve())
    with np.load(profile / "blocks_primary.npz") as z:
        reference = z["frames"]
    results = list(old)
    for i in range(settings["additional_graphs"]):
        rng = np.random.default_rng([settings["seed"], i])
        lo, hi = [(8, 32), (33, 192), (193, 664), (193, 664)][i % 4]
        samples = [frames.draw(rng, lo, hi) for _ in range(3)]
        data, children, distances, starts, goals = decision_graph(rng, samples, hard=i % 3 != 0)
        pool, counts, obs = evaluate_goals(
            rng, children, distances, reference, starts=starts, goals=goals
        )
        choices = [(key, pair) for key, values in pool.items() for pair in values]
        if len(choices) != len(starts) * len(goals):
            raise ValueError("Layered graph contains an uncertified exercise pair")
        chosen = [
            choices[j] for j in rng.choice(len(choices), settings["pairs_per_graph"], replace=False)
        ]
        part = ("train",) * 6 + ("dev", "test")
        split = part[(i // 4) % 8]
        info = save_graph(
            root,
            len(old) + i,
            "blocks_primary",
            split,
            data,
            children,
            distances,
            chosen,
            counts,
            obs,
            reference[:, 1],
            1.0,
        )
        info["family"] = "conditional_candidates"
        results.append(info)
    atomic_json(root / "graph_audit.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for arg in ("source", "previous", "out", "profile"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    augment(
        args.source, args.previous, args.out, args.profile, read_config(args.config)["generation"]
    )
