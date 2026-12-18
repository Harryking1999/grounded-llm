"""Use the original Exercise statistics with the V3 vectors in four-task preparation."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import torch

from grounded_llm.artifacts import read_json
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import RECORD

TASKS = ("blocks", "cube2", "path", "bridge")
BANDS = [2, 5, 17, 33, 97, 193, 385]


def index(data, selected, out, selection, seed):
    filenames = selected / "dataset.json"
    rows = read_json(filenames)["rows"]
    ready = read_json(data / "ready.json")
    digest = hashlib.sha256(filenames.read_bytes()).hexdigest()
    if digest not in (ready.get("source_dataset_sha256"), ready.get("dataset_sha256")):
        raise ValueError("Index and physical-route dataset differ")
    reference = {name: spec["task"] for name, spec in read_json(selection)["maps"].items()
                 if spec["task"] in TASKS}
    names = np.array([row["physical_map_id"] if row["task"] in TASKS
                      and row["physical_map_id"] in reference else "" for row in rows])
    records = np.memmap(data / "records.bin", mode="r", dtype=RECORD)
    ids = np.load(data / "train.npy")
    ids = ids[ids >= 0]
    maps = names[records["source"][ids]]
    rng = np.random.default_rng(seed)
    samples = {}
    for name in sorted(reference.keys() & set(np.unique(maps))):
        eligible = ids[maps == name]
        counts = records["candidates"][eligible]
        bands = np.digitize(counts, BANDS)
        chosen = []
        for band in np.unique(bands):
            pool = eligible[bands == band]
            for record in records[rng.choice(pool, min(512, len(pool)), replace=False)]:
                chosen.append([int(record["source"]), int(record["step"]),
                               int(record["candidates"]), int(rng.integers(2, int(record["candidates"])+2))])
        samples[name] = dict(rows=len(eligible), degree=Counter(map(int, counts)), selected=chosen)
    if {reference[name] for name in samples} != set(TASKS):
        raise ValueError("Missing a reference task in the ranking train split")
    sources = {source for sample in samples.values() for source, *_ in sample["selected"]}
    fields = ("task", "physical_map_id", "prepared_file", "context", "variant")
    physical_rows = {str(i): {key: rows[i][key] for key in fields if key in rows[i]}
                     for i in sorted(sources)}
    atomic_json(out, dict(source=str(data), dataset_sha256=digest, seed=seed, maps=samples,
                          physical_rows=physical_rows))


def profile(samples, selected, lengths, environment, release, out):
    from experiments.map_encoder_sft.src.release_data import bind_row, release_registry
    from grounded_llm.tasks.map_relations import load_steps
    from grounded_llm.tasks.unified_relations import matched_step

    torch.set_num_threads(1)
    data = read_json(samples)
    rows = data["physical_rows"]
    registry = release_registry(release)
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, sample in data["maps"].items():
        frames, coords = [], []
        for source, step, n, slot in sample["selected"]:
            row = rows[str(source)]
            if row["task"] not in TASKS or row["physical_map_id"] != name:
                raise ValueError("Profile contains a nonreference map")
            row = bind_row(dict(row, evaluation_map=name, trajectory_id=str(source)), registry, environment)
            original = load_steps(selected, row)[step]
            v = matched_step(original, row, registry).map_batch.vectors[0].numpy()
            if len(v) != n + 2:
                raise ValueError("Physical successor count differs from the original index")
            edges = abs(v[2:] - v[0]).max(axis=1)
            distances = np.sort(abs(v[2:] - v[1]).max(axis=1))
            frames.append([n, float(abs(v[0] - v[1]).max()), float(distances[0]),
                           float(distances[1] - distances[0]) if n > 1 else 0.0,
                           *np.quantile(edges, [0.1, 0.5, 0.9]).tolist()])
            coords.extend((v[0], v[1], v[slot]))
        cloud = np.asarray(coords)
        clipped = np.clip(cloud, *np.quantile(cloud, [0.005, 0.995], axis=0))
        values, axes = np.linalg.eigh(np.cov(clipped.T))
        np.savez(out / f"{name}.npz", center=np.median(cloud, axis=0), axes=axes,
                 sigma=np.sqrt(values.clip(0)), frames=np.asarray(frames))
        summary[name] = dict(rows=sample["rows"], degree=sample["degree"],
                             measured_frames=len(frames), sha256=registry["maps"][name]["sha256"])
        print(name, len(frames), flush=True)
    trajectory_lengths = {}
    for task in TASKS:
        original = read_json(lengths / f"{task}_rows.json")
        if any(row["task"] != task for row in original):
            raise ValueError("Trajectory-length source contains a held-out task")
        trajectory_lengths[task] = Counter(len(row["reference_actions"]) for row in original)
    atomic_json(out / "profiles.json", dict(source=data["source"], split="train", seed=data["seed"],
                maps=summary, trajectory_lengths=trajectory_lengths, release=registry["version"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sample = sub.add_parser("index")
    compute = sub.add_parser("profile")
    for command, parameters in ((sample, ("data", "selected", "out", "selection")),
                                (compute, ("samples", "selected", "lengths", "environment", "release", "out"))):
        for parameter in parameters:
            command.add_argument("--" + parameter, type=Path, required=True)
    sample.add_argument("--seed", type=int, default=20261125)
    args = vars(p.parse_args())
    (index if args.pop("mode") == "index" else profile)(**args)
