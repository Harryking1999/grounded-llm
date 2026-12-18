"""Prepare the frozen six-task train/dev/test manifests from the original source pools."""

import argparse
from contextlib import contextmanager
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from grounded_llm.artifacts import read_json
from grounded_llm.core.config import ROOT, read_config
from grounded_llm.core.files import atomic_json
from experiments.map_sft_baselines.src.generalization_prepare import evaluation_subset


@contextmanager
def new_dataset(target):
    """Publish a complete manifest directory together with its ready markers."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / "data"
        pending.mkdir()
        yield pending
        pending.rename(target)


def prepare_training(config, source, target):
    data = config["data"]
    retained = set(data["tasks"])
    held_out = set(data["held_out_tasks"])
    rows = read_json(source / "dataset.json")["rows"]
    if set(row["task"] for row in rows) != retained | held_out or retained & held_out:
        raise ValueError("Training source does not match the six-plus-two task inventory")
    rows = [row for row in rows if row["task"] in retained]
    counts = Counter(row["task"] for row in rows)
    if len(rows) != data["samples_per_epoch"] or counts != dict.fromkeys(retained, 6250):
        raise ValueError(f"Unexpected trajectory counts: {counts}")
    trajectories = (source / "trajectories").resolve(strict=True)
    with new_dataset(target) as pending:
        (pending / "trajectories").symlink_to(trajectories, target_is_directory=True)
        atomic_json(pending / "dataset.json", {"rows": rows})
        atomic_json(
            pending / "ready.json",
            dict(
                source=str(source),
                trajectories=len(rows),
                by_task=counts,
                held_out=data["held_out_tasks"],
            ),
        )


def query(row):
    ctx = row.get("context", {})
    scope = {key: ctx.get(key) for key in ("times", "edges", "board")}
    if row["task"] == "path":
        scope["layout"] = row.get("evaluation_map")
    return row["task"], str(row["start"]), str(row["goal"]), json.dumps(scope, sort_keys=True)


def bind(row, cohort, shared, registry, map_id=None):
    task = row["task"]
    map_id = map_id or row["evaluation_map"]
    env = shared / "environment" / task
    context = dict(row.get("context", {}))
    oracle = context.get("oracle")
    if oracle and Path(oracle).is_absolute():
        context["oracle"] = Path(oracle).name
    if oracle and task != "puzzle8":
        asset = env / context["oracle"]
        if task == "path":
            asset = asset.with_name("graph.npz")
        if not asset.is_file():
            raise FileNotFoundError(asset)
    map_path = registry["maps"][map_id]["checkpoint"]
    if not Path(map_path).is_file():
        raise FileNotFoundError(map_path)
    return dict(
        row,
        cohort=cohort,
        context=context,
        environment_root=str(env),
        evaluation_map=map_id,
        map_checkpoint=map_path,
    )


def prepare_evaluation(config, training_data, shared, legacy, alternate_pool, split_config, target, release=None):
    train_tasks = set(config["data"]["tasks"])
    held_out = set(config["data"]["held_out_tasks"])
    if release is None:
        registry = read_json(shared / "test/registry.json")
        alternate = shared / "maps/token_alternate_goal_relative_6000.pt"
        registry["maps"]["token_swapping_alternate"] = dict(
            checkpoint=str(alternate), metric="linf", reuse_vectors=True
        )
    else:
        from .release_data import release_registry

        registry = release_registry(release)
    old_id = [
        row for row in read_json(legacy) if row["cohort"] == "id" and row["task"] in train_tasks
    ]
    old_test = read_json(shared / "test/evaluation.json")
    alt_pool = [
        row
        for row in read_json(alternate_pool)
        if row["task"] == "token_swapping" and row.get("variant") == "alternate_tree_ood"
    ]
    split = read_config(split_config)
    alt_test = evaluation_subset(
        alt_pool, split["evaluation_final_per_task"] // 2, split["evaluation_subset"]["seed"]
    )

    dev = [
        bind(row, "id", shared, registry)
        for row in read_json(shared / "dev_balanced/evaluation.json")
        if row["task"] in train_tasks
    ]
    test = [bind(row, "id", shared, registry) for row in old_id]
    test.extend(
        bind(
            row,
            "big_ood"
            if row["task"] in held_out
            else "id"
            if row["task"] == "token_swapping"
            else "small_ood",
            shared,
            registry,
        )
        for row in old_test
    )
    test.extend(
        bind(row, "small_ood", shared, registry, "token_swapping_alternate") for row in alt_test
    )
    if Counter(row["task"] for row in dev) != dict.fromkeys(train_tasks, 125):
        raise ValueError("Unexpected development task counts")
    counts = Counter(row["cohort"] for row in test)
    if counts != {"id": 1250, "small_ood": 750, "big_ood": 500}:
        raise ValueError(f"Unexpected test cohort counts: {counts}")
    training = set(map(query, read_json(training_data / "dataset.json")["rows"]))
    dev_keys, test_keys = set(map(query, dev)), set(map(query, test))
    if training & (dev_keys | test_keys) or dev_keys & test_keys:
        raise ValueError("The frozen evaluation queries overlap another split")

    for name, rows in [("dev", dev), ("test", test)]:
        if len({row["trajectory_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {name} ID")
    with new_dataset(target) as pending:
        for name, rows in [("dev", dev), ("test", test)]:
            path = pending / name
            path.mkdir(parents=True, exist_ok=True)
            atomic_json(path / "evaluation.json", rows)
            atomic_json(path / "registry.json", registry)
            atomic_json(
                path / "evaluation_ready.json",
                dict(
                    source=str(shared / "environment"),
                    total=len(rows),
                    tasks=Counter(row["task"] for row in rows),
                    cohorts=Counter(row["cohort"] for row in rows),
                    provenance=[
                        str(legacy),
                        str(shared / "test/evaluation.json"),
                        str(alternate_pool),
                    ],
                ),
            )
            print(name, len(rows), Counter(row["cohort"] for row in rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    training = stages.add_parser("train", help="Filter the existing eight-task trajectory manifest")
    training.add_argument("--source", type=Path, required=True)
    evaluation = stages.add_parser("eval", help="Bind the frozen development and test cohorts")
    evaluation.add_argument("--training-data", type=Path, required=True)
    evaluation.add_argument(
        "--shared",
        type=Path,
        required=True,
        help="Directory with maps, environment, dev_balanced and test",
    )
    evaluation.add_argument(
        "--legacy-id", type=Path, required=True, help="Original stage3 ID evaluation.json"
    )
    evaluation.add_argument(
        "--alternate-pool", type=Path, required=True, help="Six-category FLAN final.json"
    )
    evaluation.add_argument("--release", type=Path, help="Bind the adopted Stage 0 release")
    evaluation.add_argument(
        "--split-config",
        type=Path,
        default=ROOT / "experiments/map_sft_baselines/configs/flan_generalization_50k.json",
    )
    for command in (training, evaluation):
        command.add_argument(
            "--config", required=True, help="Six-task matrix condition or resolved run config"
        )
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    if args.stage == "train":
        prepare_training(config, args.source, args.out)
    else:
        prepare_evaluation(
            config,
            args.training_data,
            args.shared,
            args.legacy_id,
            args.alternate_pool,
            args.split_config,
            args.out,
            release=args.release,
        )


if __name__ == "__main__":
    main()
