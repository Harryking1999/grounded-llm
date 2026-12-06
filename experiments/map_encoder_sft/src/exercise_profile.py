"""Measure the training maps for point-cloud and connectivity generation."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import RECORD


def profile(source, out, seed):
    rng = np.random.default_rng(seed)
    data = source / "stage2/train"
    metadata = json.loads((data / "ready.json").read_text())
    rows = json.loads((source / "stage1/data/dataset.json").read_bytes())["rows"]
    map_names, map_ids = np.unique([row["physical_map_id"] for row in rows], return_inverse=True)
    records = np.memmap(data / "records.bin", mode="r", dtype=RECORD)
    slots = np.memmap(data / "slots.u32", mode="r", dtype="<u4")
    bank = np.memmap(data / metadata["base_bank"]["path"], mode="r", dtype="<f4").reshape(-1, 128)
    ids = np.load(data / "train.npy")
    ids = ids[ids >= 0]
    maps = map_ids[records["source"][ids]]
    out.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for map_id in np.unique(maps):
        name = str(map_names[map_id])
        eligible = ids[maps == map_id]
        counts = records["candidates"][eligible]
        distribution = Counter(map(int, counts))
        # Oversample the rare degree ranges for conditional statistics; retain
        # their true counts separately for sampling the natural population.
        samples = []
        coords = []
        for group in np.unique(np.digitize(counts, [2, 5, 17, 33, 97, 193, 385])):
            pool = eligible[np.digitize(counts, [2, 5, 17, 33, 97, 193, 385]) == group]
            for index in rng.choice(pool, min(512, len(pool)), replace=False):
                row = records[index]
                n, offset = int(row["candidates"]), int(row["offset"])
                v = bank[slots[offset : offset + n + 2]]
                edges = abs(v[2:] - v[0]).max(axis=1)
                dist = np.sort(abs(v[2:] - v[1]).max(axis=1))
                samples.append(
                    [
                        n,
                        float(abs(v[0] - v[1]).max()),
                        float(dist[0]),
                        float(dist[1] - dist[0]) if n > 1 else 0.0,
                        *np.quantile(edges, [0.1, 0.5, 0.9]).tolist(),
                    ]
                )
                coords.extend((v[0], v[1], v[rng.integers(2, n + 2)]))
        cloud = np.asarray(coords)
        center = np.median(cloud, axis=0)
        clipped = np.clip(cloud, *np.quantile(cloud, [0.005, 0.995], axis=0))
        eigenvalues, axes = np.linalg.eigh(np.cov(clipped.T))
        np.savez(
            out / f"{name}.npz",
            center=center,
            axes=axes,
            sigma=np.sqrt(eigenvalues.clip(0)),
            frames=np.asarray(samples),
        )
        profiles[name] = dict(
            rows=len(eligible),
            degree=distribution,
            measured_frames=len(samples),
            largest_degree=int(counts.max()),
        )
    execution = json.loads((source / "stage3/certified_data/dataset.json").read_bytes())["rows"]
    lengths = {}
    for row in execution:
        lengths.setdefault(row["task"], Counter())[len(row["reference_actions"])] += 1
    atomic_json(
        out / "profiles.json",
        dict(source=str(data), split="train", seed=seed, maps=profiles, trajectory_lengths=lengths),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    profile(args.source, args.out, args.seed)
