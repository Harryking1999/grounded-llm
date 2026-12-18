"""Generate Exercise-Random using only mathematical priors and seeded random draws."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist

from grounded_llm.artifacts import read_json
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.exercise_graph import open_graph
from grounded_llm.tasks.sequence_ranking import RECORD
from .exercise_data import prepare as pack_data
from .exercise_density import prepare as pack_dense
from .exercise_generate import evaluate_goals, save_graph
from .exercise_hard import decision_graph


PARTS = ("train", "dev", "test")
WIDTH = 128


def product_cloud(rng, count, rank):
    """Sample a low-dimensional correlated component plus local residuals."""
    axes = rng.normal(size=(rank, WIDTH))
    latent = rng.normal(size=(count, rank)) * np.geomspace(1, 0.15, rank)
    residual = rng.uniform(0.025, 0.15) * rng.normal(size=(count, WIDTH))
    return np.tanh(latent @ axes + residual)


def corridor(rng, scale, quantized):
    layers = int(rng.integers(55, 83))
    width = int(rng.integers(4, 8))
    size = layers * width
    local = product_cloud(rng, size, int(rng.integers(2, 9))) * 0.44
    centers = np.cumsum(rng.uniform(-0.14, 0.14, (layers, WIDTH)), axis=0)
    centers = np.repeat(centers, width, axis=0).clip(-2, 2)
    points = (centers + local) * scale / 8
    step = np.ones(layers) if quantized else rng.uniform(0.85, 1.15, layers)
    points[:, 0] = np.repeat(np.cumsum(step), width) * scale / 8
    if quantized:
        # Products of binary powers in this branch retain exact L-infinity ties.
        points = np.round(points / (scale / 4096)) * (scale / 4096)
    points = points[:, rng.permutation(WIDTH)].astype(np.float32)
    groups = np.arange(size).reshape(layers, width)
    children = []
    for layer, group in enumerate(groups):
        for state in group:
            candidates = [rng.choice(group[group != state], int(rng.integers(0, width)), replace=False)]
            for adjacent in (layer - 1, layer + 1):
                if 0 <= adjacent < layers:
                    count = int(rng.integers(1, width + 1))
                    candidates.append(rng.choice(groups[adjacent], count, replace=False))
            if not quantized and rng.random() < 0.18 and layer + 2 < layers:
                candidates.append(rng.choice(groups[layer + 2], 1))
            children.append(rng.permutation(np.concatenate(candidates)))
    return points, children


def manifold(rng, scale, index):
    groups = int(rng.integers(3, 9))
    per_group = int(rng.integers(30, 61))
    sites = product_cloud(rng, groups, int(rng.integers(2, 9)))
    points = np.concatenate([
        site + rng.uniform(0.02, 0.9) * product_cloud(rng, per_group, int(rng.integers(2, 17)))
        for site in sites
    ]) * scale
    points = points.astype(np.float32)
    distances = cdist(points, points, "chebyshev")
    # Allow separated components and one-way shortcuts. Legal edges can be local
    # or connect distant pockets, independent of any later start/goal selection.
    children = []
    for state in range(len(points)):
        ids = np.arange(len(points))
        pool = ids[(ids != state) & ((ids // per_group == state // per_group) | (index % 3 != 0))]
        order = pool[np.argsort(distances[state, pool])]
        n = min(len(order), int(rng.integers(1, (5, 17, 49)[index % 3])))
        selected = rng.choice(order[: min(2 * n + 3, len(order))], n, replace=False)
        if index % 3 == 1 and rng.random() < 0.45:
            selected[-1] = rng.choice(np.setdiff1d(order, selected))
        children.append(rng.permutation(selected))
    return points, children


def random_frame(rng, n, scale, kind):
    """Draw a shared goal, competitors on correlated shells and wider distractors."""
    goal = product_cloud(rng, 1, 3)[0]
    axis = int(rng.integers(WIDTH))
    goal[axis] = rng.choice([-1, 1])
    relative = product_cloud(rng, n, int(rng.integers(2, 17)))
    relative /= np.abs(relative).max(axis=1)[:, None]
    radii = rng.uniform(0.09, 1.55) + rng.uniform(0.1, 2.1) * np.sort(rng.beta(1.3, 2.2, n))
    if kind:
        shared = rng.choice(n, int(rng.uniform(0.2, 0.95) * n), replace=False)
        relative[shared, axis] = rng.choice([-1, 1])
        k = min(n, int(rng.choice([2, 3, 5, 8, 13])))
        gap = 2 ** rng.uniform(-14, -5) if kind >= 2 else rng.uniform(0.03, 0.16)
        radii[1:k] = radii[0] + gap * np.arange(1, k)
        radii[k:] = np.maximum(radii[k:], radii[k - 1] + gap)
    rel = relative * radii[:, None]
    return np.vstack((np.zeros(WIDTH), goal, goal + rel)).astype(np.float32) * np.float32(scale)


class RandomFramePool:
    def __init__(self, settings):
        self.bands = settings["candidate_bands"][1:]
        self.scale = settings["log2_scale_range"]

    def draw(self, rng, part, band, kind):
        lo, hi = self.bands[band]
        return random_frame(rng, int(rng.integers(lo, hi + 1)), 2 ** rng.uniform(*self.scale), kind)


def pack_graph(rng, points, children):
    names = [f"s{code:04x}" for code in rng.permutation(len(points))]
    return dict(points=points, children=np.concatenate(children),
                offsets=np.r_[0, np.cumsum(list(map(len, children)))],
                names=names, actions=["move " + name for name in names])


def choose_pairs(rng, pool, budget):
    by_band = defaultdict(list)
    for key, pairs in sorted(pool.items()):
        length, degree, gap = key
        length_band = int(np.searchsorted((0, 3, 7, 23, 32), length))
        by_band[length_band, degree, gap].extend((key, item) for item in pairs)
    for rows in by_band.values():
        rng.shuffle(rows)
    # Draw across available strata so common short pairs do not consume all slots.
    selected = []
    while by_band and len(selected) < budget:
        active = list(by_band)
        for i in rng.permutation(len(active)):
            key = active[i]
            selected.append(by_band[key].pop())
            if not by_band[key]:
                del by_band[key]
            if len(selected) == budget:
                break
    return selected


def generate(index, *, root, seed, settings):
    rng = np.random.default_rng([seed, index])
    scale_range = settings["log2_scale_range"]
    scale = 2.0 ** int(rng.integers(scale_range[0], scale_range[1] + 1))
    base = settings["base_graphs"]
    if index < base:
        if index % 4 == 0:
            family = "clustered_manifold"
            points, children = manifold(rng, scale, index // 4)
        else:
            family = "braided_corridor"
            points, children = corridor(rng, scale, quantized=(index % 3 != 0))
        data = pack_graph(rng, points, children)
        distances = cdist(points, points, "chebyshev").astype(np.float32)
        starts = None
        goals = rng.permutation(len(points))[:96]
        budget = settings["base_queries_per_graph"]
        partition = ("train",) * 6 + ("dev", "test")
        part = partition[index // 4 % 8]
        # The three trailing groups bring the 144-graph split to 108/18/18.
        if index >= 128:
            part = partition[(index - 128) // 2]
    else:
        family = "multibranch_shell"
        ordinal = index - base
        band = (1, 2, 4, 5)[ordinal % 4]
        lo, hi = settings["candidate_bands"][band]
        frames = [random_frame(rng, int(rng.integers(lo, hi + 1)), scale, ordinal % 4) for _ in range(3)]
        samples = [(frame[1] / scale, frame[2:] / scale, scale) for frame in frames]
        data, children, distances, starts, goals = decision_graph(rng, samples, hard=ordinal % 3 != 0)
        budget = settings["high_degree_queries_per_graph"]
        part = (("train",) * 6 + ("dev", "test"))[ordinal // 4 % 8]
    if len(np.unique(data["points"], axis=0)) != len(children) or not np.isfinite(data["points"]).all():
        raise ValueError(f"Invalid synthetic point cloud {index}")
    pool, counts, observations = evaluate_goals(
        rng, children, distances, goals=goals, starts=starts, hard_gap=0.02 * scale,
    )
    chosen = choose_pairs(rng, pool, budget)
    flat = data["children"]
    graph = csr_matrix((np.ones(len(flat)), flat, data["offsets"]), shape=distances.shape)
    topological = np.isfinite(dijkstra(graph.T.tocsr(), indices=goals, unweighted=True))
    if starts is not None:
        topological = topological[:, starts]
    counts["topologically_unreachable"] = int((~topological).sum())
    info = save_graph(root, index, family, part, data, children, distances, chosen, counts,
                      observations, None, scale)
    print(f"{index} {part} {family} {len(chosen)} {max(info['lengths'])}", flush=True)
    return info


def coverage(root, graphs):
    dense = root / "dense"
    base = root / "base"
    rows = read_json(dense / "stage1/dataset.json")["rows"]
    split = read_json(dense / "stage1/split.json")
    train = Counter(split["train"])
    by_graph = defaultdict(list)
    for i, draws in train.items():
        by_graph[rows[i]["exercise_graph"]].append((rows[i], draws))
    abstraction = dict(degrees=Counter(), depths=Counter(), dense_degrees=Counter())
    spans = []
    gaps = []
    for name, entries in by_graph.items():
        graph = open_graph(dense / name)
        degrees = np.diff(graph.offsets)
        for i, (row, draws) in enumerate(entries):
            states = row["states"][:-1]
            abstraction["depths"][len(states)] += draws
            for state in states:
                count = int(degrees[state])
                abstraction["degrees"][count] += draws
                if name.startswith("density_graphs/"):
                    abstraction["dense_degrees"][count] += draws
            if i % 12 == 0 and states:
                state, goal = states[0], row["goal"]
                span = np.abs(graph.points[state] - graph.points[goal]).max()
                spans.append(float(span))
                children = graph.successors(state)
                if len(children) >= 2:
                    nearest = np.partition(np.abs(graph.points[children] - graph.points[goal]).max(axis=1), 1)[:2]
                    gaps.append(float((nearest[1] - nearest[0]) / span))
    ranking = np.load(base / "ranking.npy")
    records = np.memmap(base / "stage2/records.bin", RECORD, "r")
    traj = read_json(base / "stage3/dataset.json")["rows"]
    assert len(traj) == len({r["trajectory_id"] for r in traj})
    assert not (set(split["train"]) & set(split["dev"] + split["test"]))
    assignments = [set(rows[i]["exercise_graph"] for i in split[p]) for p in PARTS]
    assert all(not left & right for i, left in enumerate(assignments) for right in assignments[i + 1:])
    reach = Counter()
    for info in graphs:
        reach.update(info["reachable"])
    return dict(
        graph_families=Counter(g["profile"] for g in graphs),
        graph_partitions=Counter(g["partition"] for g in graphs),
        stage1=dict(draws=len(split["train"]), unique=len(train), **abstraction,
                    goal_distance_quantiles=np.quantile(spans, [0, .05, .5, .95, 1]).tolist(),
                    normalized_gap_quantiles=np.quantile(gaps, [0, .05, .5, .95, 1]).tolist(),
                    exact_tie_fraction=float(np.mean(np.asarray(gaps) == 0))),
        stage2=dict(draws=len(ranking), unique=len(np.unique(ranking)),
                    degrees=Counter(map(int, records["candidates"][ranking]))),
        stage3=dict(unique=len(traj), lengths=Counter(len(r["states"]) - 1 for r in traj)),
        dense=read_json(dense / "density_ready.json"), reachability=dict(reach),
        synthetic_dev=len(read_json(base / "rollout_dev/evaluation.json")),
        synthetic_test=len(read_json(base / "rollout_test/evaluation.json")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    config = read_json(args.config)
    matrix, _ = config["training_scope"].split("#")
    scope = read_config(config["training_scope"])
    settings = config["generation"]
    root = args.out.resolve()
    base = root / "base"
    (base / "graphs").mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as executor:
        worker = partial(generate, root=base, seed=config["seed"], settings=settings)
        graphs = list(executor.map(worker, range(settings["base_graphs"] + settings["high_degree_graphs"])))
    atomic_json(base / "graph_audit.json", graphs)
    pack_data(base, scope["exposures"], config["seed"], settings["rollout_cases"],
              execution_quotas=settings["execution_quotas"])
    scope = dict(scope, generation=dict(seed=config["seed"] + 1, graphs=settings["dense_graphs"],
                                      stage1_fraction=settings["dense_stage1_fraction"]))
    pack_dense(None, base, root / "dense", matrix, scope, frame_pool=RandomFramePool(settings))
    atomic_json(root / "coverage.json", coverage(root, graphs))
    atomic_json(root / "ready.json", dict(
        name=config["name"], random_seed=config["seed"], physical_training_inputs=[],
        exposures=scope["exposures"], config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        stage1_split_sha256=hashlib.sha256((root / "dense/stage1/split.json").read_bytes()).hexdigest(),
    ))


if __name__ == "__main__":
    main()
