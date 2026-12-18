"""Build fixed abstract graphs from statistics of the real training maps."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from string import ascii_lowercase, digits

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json


def point_cloud(rng, profile, size, shape, quantized):
    axes = profile["axes"]
    sigma = profile["sigma"]
    frames = profile["frames"]
    steps = rng.standard_normal((128, 3))
    steps /= np.abs(steps).max(axis=0)
    grid = np.stack(np.unravel_index(np.arange(size), (32, 8, (size + 255) // 256)), axis=1)
    grid = grid[:, [2, 1, 0]]
    if shape == 0:
        # Long, narrow patches with empty spaces and unequal density.
        centers = rng.standard_normal((8, 128)).clip(-2, 2) * sigma
        cluster = rng.integers(8, size=size)
        points = (
            centers[cluster]
            + rng.standard_normal((size, 128)).clip(-2, 2)
            * sigma
            * rng.uniform(0.08, 0.5, size=(8, 1))[cluster]
        ) @ axes.T
    elif shape == 1:
        # Anisotropic sheets and corridors allow many short moves in large maps.
        widths = rng.uniform(0.7, 1.4, 3)
        widths[0] *= 0.3
        points = ((grid - grid.mean(axis=0)) * widths) @ steps.T
        points += rng.uniform(-0.08, 0.08, size=points.shape)
    else:
        points = (rng.standard_normal((size, 128)).clip(-2.5, 2.5) * sigma) @ axes.T
    target = np.quantile(frames[:, 1], [0.38, 0.68])
    typical = np.median(np.abs(points - points[rng.permutation(size)]).max(axis=1))
    points *= rng.uniform(*target) / max(float(typical), 1e-5)
    points += profile["center"]
    if quantized:
        quantum = max(np.median(frames[:, 1]) * 0.02, 1e-4)
        # A binary step keeps tied distances equal after float32 subtraction.
        quantum = 2.0 ** np.floor(np.log2(quantum))
        points = np.round(points / quantum) * quantum
    points = points.astype(np.float32)
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Point cloud collapsed distinct states")
    return points


def connect(rng, pair_distances, frames, degrees):
    size = len(degrees)
    result = []
    for state, degree in enumerate(degrees):
        available = np.flatnonzero(np.arange(size) != state)
        delta = pair_distances[state, available]
        similar = np.abs(np.log(frames[:, 0] / degree))
        nearest = similar.min()
        profiles = frames[(similar <= nearest + 0.2)]
        edge_quantiles = profiles[rng.integers(len(profiles)), 4:]
        # Candidate count and edge lengths are drawn jointly from one real
        # degree band. Matching stays stochastic within comparable distances.
        targets = np.quantile(edge_quantiles, rng.random(degree))
        if degree > 48:
            positions = np.argsort(delta, kind="stable")
            ordered_distances = delta[positions]
            chosen = []
            previous = -1
            for i, target in enumerate(np.sort(targets)):
                start = np.searchsorted(ordered_distances, target)
                low, high = previous + 1, len(positions) - degree + i
                choices = np.clip([start - 1, start], low, high)
                previous = choices[np.abs(ordered_distances[choices] - target).argmin()]
                chosen.append(positions[previous])
        else:
            chosen = []
            for target in targets:
                scale = max(float(target), float(np.median(edge_quantiles)) * 0.1, 1e-6)
                cost = np.abs(delta - target) / scale
                cost += rng.uniform(0.0, 0.14, size=len(cost))
                cost[chosen] = np.inf
                chosen.append(int(np.argmin(cost)))
            if degree > 1:
                # Probe geometry across the whole cloud before choosing any
                # actual task pairs. Match change in goal distance and the
                # first/second gap as well as the physical edge lengths.
                sampled = profiles[rng.integers(len(profiles), size=12)]
                probes = available[np.abs(delta[:, None] - sampled[:, 1]).argmin(axis=0)]
                reference = np.column_stack((sampled[:, 2], sampled[:, 3]))
                scale = np.maximum(sampled[:, 1], max(0.01, float(edge_quantiles[1]) * 0.25))
                probe_dist = pair_distances[np.ix_(available, probes)]
                for location, target in enumerate(targets):
                    edge_error = abs(delta - target) / max(float(target), 1e-6)
                    edge_error[chosen] = np.inf
                    options = np.r_[chosen[location], np.argpartition(edge_error, 7)[:8]]
                    proposals = np.tile(chosen, (len(options), 1))
                    proposals[:, location] = options
                    nearest_two = np.sort(
                        np.partition(probe_dist[proposals], 1, axis=1)[:, :2], axis=1
                    )
                    outcomes = np.stack(
                        (nearest_two[:, 0], nearest_two[:, 1] - nearest_two[:, 0]), axis=-1
                    )
                    mismatch = np.mean(np.abs(outcomes - reference) / scale[:, None], axis=(1, 2))
                    lengths = abs(delta[options] - target) / max(float(target), 1e-6)
                    chosen[location] = int(options[np.argmin(mismatch + 0.4 * lengths)])
        result.append(available[chosen])
    return result


def periodic_cloud(rng, profile, ordinal, quantized, degree):
    """Generate point clouds that admit local, reversible movement in two directions."""
    width, height = [(8, 8), (10, 8), (12, 8), (16, 8), (20, 10), (24, 10)][ordinal % 6]
    x, y = np.indices((width, height)).reshape(2, -1)
    edge = np.median(profile["frames"][:, 5])
    if degree == 3:
        # The alternating vertical edges sometimes require one horizontal
        # move before a vertical improvement. Use distances to antipodal
        # landmarks to represent the torus's axial distances in L-infinity.
        xdelta = abs(x[:, None] - np.arange(width // 2))
        ydelta = abs(y[:, None] - np.arange(height // 2))
        xaxis = np.minimum(xdelta, width - xdelta) * edge
        yaxis = np.minimum(ydelta, height - ydelta) * edge * rng.uniform(1.18, 1.35)
        first = xaxis[:, :, None] + yaxis[:, None, :]
        second = xaxis[:, :, None] - yaxis[:, None, :]
        points = np.concatenate((first.reshape(len(x), -1), second.reshape(len(x), -1)), axis=1)
        points = np.pad(points, ((0, 0), (0, 128 - points.shape[1])))
    else:
        phase = rng.uniform(0, 2 * np.pi, size=(2, 1))
        projection = np.arange(8) * np.pi / 4
        xarc = np.cos((2 * np.pi / width) * x[:, None] + projection - phase[0])
        yarc = np.cos((2 * np.pi / height) * y[:, None] + projection - phase[1])
        amplitude = edge / (2 * np.sin(np.pi / np.array([width, height])))
        amplitude *= rng.uniform(0.8, 1.2, size=2)
        first = amplitude[0] * xarc[:, :, None] + amplitude[1] * yarc[:, None, :]
        second = (
            amplitude[0] * np.roll(xarc, 1, axis=1)[:, :, None] - amplitude[1] * yarc[:, None, :]
        )
        points = np.concatenate((first.reshape(len(x), 64), second.reshape(len(x), 64)), axis=1)
    typical = np.median(np.abs(points - points[rng.permutation(len(x))]).max(axis=1))
    desired = np.median(profile["frames"][:, 1])
    points *= np.sqrt(desired / typical)
    if quantized:
        spacing = 2.0 ** np.floor(np.log2(edge * 0.03))
        points = np.round(points / spacing) * spacing
    else:
        noise = 0.02 if degree == 3 else 0.035
        points += rng.normal(0.0, edge * noise, points.shape).clip(
            -edge * noise * 2, edge * noise * 2
        )
    return points[:, rng.permutation(points.shape[1])].astype(np.float32), (width, height, x, y)


def connect_periodic(layout, degree):
    width, height, x, y = layout
    links = [
        ((x + 1) % width) * height + y,
        ((x - 1) % width) * height + y,
    ]
    if degree == 4:
        links.extend((x * height + (y + 1) % height, x * height + (y - 1) % height))
    elif degree == 3:
        vertical = 1 - 2 * ((x + y) % 2)
        links.append(x * height + (y + vertical) % height)
    else:
        raise ValueError("Expected three or four actions in the reversible path profile")
    return list(np.stack(links, axis=1))


def create_graph(rng, profile, degree_counts, ordinal, map_id, path_profile):
    values = sorted(map(int, degree_counts))
    weights = np.array([degree_counts[str(v)] for v in values], dtype=float)
    quantized = (ordinal + map_id) % 5 <= 1
    if path_profile:
        (degree,) = values
        points, layout = periodic_cloud(rng, profile, ordinal, quantized, degree)
        size = len(points)
        degrees = np.full(size, degree)
        children = connect_periodic(layout, degree)
    else:
        size = max((256, 384, 512, 768)[ordinal % 4], max(values) + 32)
        points = point_cloud(rng, profile, size, ordinal % 3, quantized)
        degrees = rng.choice(values, size, p=weights / weights.sum())
        if max(values) > 100:
            # Ensure the empirical tail is represented, even for rare large counts.
            tail = np.unique(
                np.quantile(
                    profile["frames"][:, 0], [0.8, 0.9, 0.95, 0.99, 1.0], method="nearest"
                ).astype(int)
            )
            degrees[: len(tail)] = tail
            rng.shuffle(degrees)
    pair_distances = cdist(points, points, "chebyshev")
    if not path_profile:
        children = connect(rng, pair_distances, profile["frames"], degrees)
    permutation = rng.permutation(size)
    names = [
        f"{ascii_lowercase[i // 360]}{digits[i // 36 % 10]}-{(ascii_lowercase + digits)[i % 36]}"
        for i in permutation
    ]
    actions = [f"move {name}" for name in names]
    offsets = np.r_[0, np.cumsum(degrees)]
    return (
        dict(
            points=points,
            offsets=offsets,
            children=np.concatenate(children),
            names=names,
            actions=actions,
        ),
        children,
        pair_distances,
    )


def evaluate_goals(rng, children, distances, frames=None, *, goals=None, starts=None, hard_gap=None):
    size = len(children)
    flat = np.concatenate(children)
    degrees = np.array([len(row) for row in children])
    offsets = np.r_[0, np.cumsum(degrees)]
    groups = np.repeat(np.arange(size), degrees)
    slots = np.arange(len(flat))
    bands = np.digitize(degrees, [2, 5, 17, 33, 97, 193, 385])
    pairs = defaultdict(list)
    if goals is None:
        goals = rng.permutation(size)[: min(96, size)]
    if hard_gap is None:
        multi = frames[frames[:, 0] > 1, 3]
        hard_gap = np.quantile(multi, 0.15) if len(multi) else 0
    # Use the float32 values that the existing tensor loaders actually compare.
    distances = distances.astype(np.float32)
    original = Counter()
    targets = defaultdict(list)
    for goal in goals:
        d = distances[:, goal]
        candidate = d[flat]
        best = np.minimum.reduceat(candidate, offsets[:-1])
        best_slot = np.minimum.reduceat(
            np.where(candidate == best[groups], slots, len(slots)), offsets[:-1]
        )
        chosen = flat[best_slot]
        tied = (candidate - best[groups]) <= 1e-8 + 1e-7 * np.abs(best[groups])
        candidate[best_slot] = np.inf
        runner_up = np.minimum.reduceat(candidate, offsets[:-1])
        gaps = np.where(degrees > 1, runner_up - best, 0.0)
        depth = np.full(size, -1, dtype=int)
        depth[goal] = 0
        for step in range(1, 33):
            advance = (depth == -1) & (depth[chosen] == step - 1)
            if not advance.any():
                break
            depth[advance] = step
        # A and the ranking reader can select any tied nearest successor.
        # Keep a query only when all such choices reach the exact goal.
        safe = np.full(size, 33, dtype=int)
        safe[goal] = 0
        for step in range(1, 33):
            worst_next = np.maximum.reduceat(np.where(tied, safe[flat], -1), offsets[:-1])
            advance = (safe == 33) & (worst_next < step)
            if not advance.any():
                break
            safe[advance] = step
        for state in rng.permutation(size if starts is None else starts):
            n = degrees[state]
            gap = gaps[state]
            band = (
                "one" if n == 1 else "tie" if gap == 0 else "close" if gap <= hard_gap else "clear"
            )
            count_range = int(bands[state])
            targets["goal_distance"].append(float(d[state]))
            targets["gap"].append(float(gap))
            original["all"] += 1
            original["unreached"] += int(depth[state] < 0)
            original["unsafe_ties"] += int(depth[state] > 0 and safe[state] > 32)
            if state == goal:
                pairs[0, count_range, band].append((int(goal), (int(goal),)))
                continue
            if depth[state] < 1 or safe[state] > 32:
                continue
            route = [int(state)]
            for _ in range(depth[state]):
                route.append(int(chosen[route[-1]]))
            pairs[int(depth[state]), count_range, band].append((int(goal), tuple(route)))
    return pairs, original, targets


def select_routes(rng, pool, lengths, frames, degree, count):
    offered = sorted(pool)
    bands = [2, 5, 17, 33, 97, 193, 385]
    frame_bands = np.digitize(frames[:, 0], bands)
    hard_gap = np.quantile(frames[frames[:, 0] > 1, 3], 0.15)
    degree_mass = Counter()
    for n, observations in degree.items():
        degree_mass[int(np.digitize(int(n), bands))] += observations
    difficulty_mass = {}
    for band in np.unique(frame_bands):
        subset = frames[frame_bands == band]
        labels = np.where(
            subset[:, 0] == 1,
            "one",
            np.where(
                subset[:, 3] == 0, "tie", np.where(subset[:, 3] <= hard_gap, "close", "clear")
            ),
        )
        difficulty_mass[band] = Counter(labels), len(labels)
    length_mass = sum(lengths.values())
    degree_total = sum(degree_mass.values())
    quotas = []
    for length, band, kind in offered:
        gap_counts, gap_total = difficulty_mass.get(band, (Counter(), 1))
        mass = lengths.get(str(length), 0) / length_mass + 0.002
        mass *= max(degree_mass[band] / degree_total, 0.005)
        mass *= max(gap_counts[kind] / gap_total, 0.02)
        quotas.append(mass)
    quotas = np.asarray(quotas)
    for i in range(count):
        if not quotas.any():
            return
        active = np.flatnonzero(quotas)
        j = int(rng.choice(active, p=quotas[active] / quotas[active].sum()))
        key = offered[j]
        if i < len(offered) and pool[offered[i]]:
            j, key = i, offered[i]
        options = pool[key]
        pos = int(rng.integers(len(options)))
        options[pos], options[-1] = options[-1], options[pos]
        yield key, options.pop()
        if not options:
            quotas[j] = 0.0


def save_graph(
    root,
    index,
    name,
    partition,
    data,
    children,
    distances,
    selected,
    counts,
    observations,
    reference_distances,
    scale,
):
    graph = f"graphs/{index:04d}.npz"
    np.savez_compressed(root / graph, **data)
    atomic_json(
        root / f"graphs/{index:04d}.json", dict(graph=graph, partition=partition, pairs=selected)
    )
    nodes = np.arange(len(children))
    incoming = np.bincount(data["children"], minlength=len(children))
    dists = distances[nodes.repeat(np.diff(data["offsets"])), data["children"]]
    selected_distances = [distances[states[0], goal] for _, (goal, states) in selected]
    summary = dict(
        graph=graph,
        profile=name,
        partition=partition,
        nodes=len(children),
        distance_scale=scale,
        degree=Counter(map(len, children)),
        zero_indegree=int((incoming == 0).sum()),
        no_edges_to_or_from=int(((incoming == 0) & (np.diff(data["offsets"]) == 0)).sum()),
        max_coordinate_deviation=float(
            np.max(abs(data["points"] - np.median(data["points"], axis=0)))
        ),
        edge_quantiles=np.quantile(dists, [0.01, 0.5, 0.99, 1.0]).tolist(),
        reachable=dict(counts),
        lengths=Counter(key[0] for key, _ in selected),
        gaps=Counter(key[2] for key, _ in selected),
        selected_candidate_bands=Counter(key[1] for key, _ in selected),
        sampled_goal_distance=np.quantile(
            observations["goal_distance"], [0.05, 0.5, 0.95]
        ).tolist(),
        selected_goal_distance=np.quantile(selected_distances, [0.05, 0.5, 0.95]).tolist(),
    )
    if reference_distances is not None:
        summary["real_goal_distance"] = np.quantile(reference_distances, [0.05, 0.5, 0.95]).tolist()
    adjacency = csr_matrix(
        (np.ones(len(data["children"])), data["children"], data["offsets"]),
        (len(children), len(children)),
    )
    summary["weak_components"] = int(
        connected_components(adjacency, connection="weak", return_labels=False)
    )
    summary["strong_components"] = int(
        connected_components(adjacency, connection="strong", return_labels=False)
    )
    return summary


def generate_one(index, args, meta, scales):
    source_tasks = {
        "blocks": "blocks",
        "bridge5": "bridge",
        "bridge6": "bridge",
        "cube2": "cube2",
        "path": "path",
        "puzzle8": "puzzle8",
    }
    names = sorted(meta["maps"])
    root = args.out
    ordinal, map_id = divmod(index, len(names))
    name = names[map_id]
    rng = np.random.default_rng([args.seed, index])
    with np.load(args.profile / f"{name}.npz") as profile:
        frames = profile["frames"]
        data, children, distances = create_graph(
            rng,
            profile,
            meta["maps"][name]["degree"],
            ordinal,
            map_id,
            name.startswith("path_"),
        )
    choices = scales.get(name.split("_")[0], [1.0])
    scale = choices[(ordinal + map_id) % len(choices)]
    if scale != 1.0:
        data["points"] *= scale
        distances = cdist(data["points"], data["points"], "chebyshev")
    pool, counts, observations = evaluate_goals(rng, children, distances, frames)
    lengths = meta["trajectory_lengths"][source_tasks[name.split("_")[0]]]
    selected = list(
        select_routes(
            rng, pool, lengths, frames, meta["maps"][name]["degree"], args.routes_per_graph
        )
    )
    if not selected or not any(key[0] for key, _ in selected):
        raise RuntimeError(f"No nonterminal start/goal pairs in {name} graph {index}")
    partition = "dev" if ordinal % 8 == 6 else "test" if ordinal % 8 == 7 else "train"
    summary = save_graph(
        root,
        index,
        name,
        partition,
        data,
        children,
        distances,
        selected,
        counts,
        observations,
        frames[:, 1],
        scale,
    )

    print(index, name, partition, len(selected), max(summary["lengths"]), summary["gaps"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config")
    parser.add_argument("--graphs", type=int)
    parser.add_argument("--routes-per-graph", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.out
    (root / "graphs").mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.profile / "profiles.json").read_text())
    generation = read_config(args.config).get("generation", {}) if args.config else {}
    graphs = args.graphs or generation.get("graphs", 72)
    scales = generation.get("distance_scales", {})
    if any(not np.isfinite(scale) or scale <= 0 for choices in scales.values() for scale in choices):
        raise ValueError("Map scale must be finite and positive")
    generate = partial(generate_one, args=args, meta=meta, scales=scales)
    if args.workers == 1:
        summaries = list(map(generate, range(graphs)))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            summaries = list(pool.map(generate, range(graphs)))
    atomic_json(root / "graph_audit.json", summaries)


if __name__ == "__main__":
    main()
