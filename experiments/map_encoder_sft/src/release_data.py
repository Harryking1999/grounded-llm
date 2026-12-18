"""Bind the adopted Stage 0 weights to frozen physical evaluation queries."""
import argparse
import hashlib
from pathlib import Path

from grounded_llm.artifacts import read_json
from grounded_llm.core.config import ROOT
from grounded_llm.core.files import atomic_json
from .six_task_data import new_dataset

SELECTION = ROOT / "experiments/map_encoder_sft/configs/stage0_release_v3.json"


def release_registry(release):
    selected = read_json(SELECTION)
    published = read_json(release / "registry.json")
    if published["version"] != selected["release"] or published["maps"].keys() != selected["maps"].keys():
        raise ValueError("Unexpected Stage 0 release")
    maps = {}
    for name, record in selected["maps"].items():
        original = published["maps"][name]
        path = (release / record["relative_checkpoint"]).resolve(strict=True)
        if (any(original.get(k) != record.get(k) for k in ("sha256", "metric", "context", "relative_checkpoint"))
                or original["reuse_vectors"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]):
            raise ValueError(f"Map identity mismatch for {name}")
        maps[name] = dict(record, checkpoint=str(path), reuse_vectors=False)
    return dict(version=selected["release"], maps=maps)


def bind_row(row, registry, environment):
    spec = registry["maps"][row["evaluation_map"]]
    if spec["task"] != row["task"]:
        raise ValueError(f"Map/task mismatch for {row['trajectory_id']}")
    root = environment / row["task"]
    context = dict(row.get("context", {}))
    context.update(spec.get("context", {}))
    if "oracle" in context:
        oracle = (root / context["oracle"]).resolve()
        asset = oracle.with_name("graph.npz") if row["task"] == "path" else oracle
        if row["task"] != "puzzle8" and not asset.is_file():
            raise FileNotFoundError(asset)
        context["oracle"] = str(oracle)
    return dict(row, map_checkpoint=spec["checkpoint"], context=context, environment_root=str(root))


def bind_suite(source, environment, release, target):
    rows = read_json(source)
    registry = release_registry(release)
    bound = [bind_row(row, registry, environment.resolve()) for row in rows]
    if len({r["trajectory_id"] for r in bound}) != len(rows):
        raise ValueError("Duplicate evaluation ID")
    with new_dataset(target) as out:
        atomic_json(out / "evaluation.json", bound)
        atomic_json(out / "registry.json", registry)
        atomic_json(out / "evaluation_ready.json", dict(source=str(environment.resolve()), total=len(rows),
                    original=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    release=registry["version"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "environment", "release", "out"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    bind_suite(args.source, args.environment, args.release, args.out)
