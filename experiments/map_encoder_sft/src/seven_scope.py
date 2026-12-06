"""Compose the seven-task scope from the five original tasks and certified additions."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.execution_format import ExecutionRoutes, read_certified_steps
from grounded_llm.tasks.map_relations import TrainingRelationRoutes, collate_abstraction
from grounded_llm.tasks.sequence_ranking import RECORD, SequenceRanks
from experiments.map_encoder_sft.src.familiar_rush import compact, read
from experiments.map_encoder_sft.src.three_stage import tokenizer_for
from experiments.map_encoder_sft.src.training_scope import repeat_to_budget, stage_config


def link(path, target):
    if not path.exists():
        path.symlink_to(target.resolve())


def balanced(pools, total, rng):
    per, extra = divmod(total, len(pools))
    selected = [
        repeat_to_budget(np.asarray(pool), per + (i < extra), rng) for i, pool in enumerate(pools)
    ]
    return rng.permutation(np.concatenate(selected))


def stage_one(out, source, prior, games, scope, rng):
    dest = out / "stage1"
    for name in ("vector_overrides.json", "trajectories"):
        link(dest / name, prior / "stage1" / name)
    link(out / "rush_scenes", prior / "rush_scenes")
    rows = read(prior / "stage1/dataset.json")["rows"]
    split = read(source / "stage1/data/split.json")
    pools = {task: [] for task in scope["tasks"]}
    for i in split["train"]:
        pools[rows[i]["task"]].append(i)
    # The prior attached only certified, pair-disjoint rush routes after the original rows.
    for i, row in enumerate(rows):
        if row["task"] == "rush_hour":
            pools["rush_hour"].append(i)
    pools["game24"] = np.arange(len(rows), len(rows) + len(games))
    rows.extend(games)
    compact(dest / "dataset.json", dict(rows=rows))
    selected = balanced(pools.values(), scope["exposures"][0], rng)
    split.update(
        train=selected.tolist(),
        dataset_sha256=sha256((dest / "dataset.json").read_bytes()).hexdigest(),
    )
    compact(dest / "split.json", split)
    return Counter(rows[i]["task"] for i in selected)


def stage_three(out, source, prior, games, scope, rng):
    dest = out / "stage3"
    link(dest / "trajectories", source / "stage3/certified_data/trajectories")
    rows = read(source / "stage3/certified_data/dataset.json")["rows"]
    rows.extend(r for r in read(prior / "stage3/dataset.json")["rows"] if r["task"] == "rush_hour")
    rows.extend(games)
    pools = {task: [] for task in scope["tasks"]}
    for i, r in enumerate(rows):
        pools[r["task"]].append(i)
    selected = [rows[i] for i in balanced(pools.values(), scope["exposures"][2], rng)]
    compact(dest / "dataset.json", dict(rows=selected))
    return Counter(r["task"] for r in selected)


def ranking(out, source, prior, games, scope, rng):
    origin = prior / "stage2"
    dest = out / "stage2"
    for name in ("delta.f32", "slots.u32", "records.bin"):
        shutil.copyfile(origin / name, dest / name)
    meta = read(origin / "ready.json")
    task = len(meta["tasks"])
    meta["tasks"].append("game24")
    meta["metrics"][str(task)] = dict(metric="linf", group_size=8)
    meta["weights"][str(task)] = dict(all=meta["weights"][str(meta["tasks"].index("path"))]["all"])
    seen = set()
    reserved = set()
    for q in read(out.parent / "reference/dev4090/stage2_manifest.json"):
        if q["task"] == "game24":
            start, goal = json.loads(q["query"])[-2:]
            reserved.add((tuple(start), tuple(goal)))
    for row in read(out / "dev_questions.json") + read(
        out.parent / "reference/test_022/evaluation.json"
    ):
        if row["task"] == "game24":
            reserved.add((tuple(row["start"]), tuple(row["goal"])))
    with (
        (dest / "slots.u32").open("ab") as slots,
        (dest / "records.bin").open("ab") as records,
        (dest / "delta.f32").open("ab") as vectors,
    ):
        for i, row in enumerate(games):
            for pos, step in enumerate(read_certified_steps(Path(row["prepared_file"]))):
                key = (tuple(map(str, step.current)), tuple(map(str, step.goal)))
                if key in reserved:
                    raise ValueError(("Held-out arithmetic relation", key))
                if step.done or key in seen:
                    continue
                seen.add(key)
                ident = sha256(repr(key).encode()).digest()
                points = step.map_batch.vectors[0].numpy().astype("<f4", copy=False)
                if not np.isfinite(points).all():
                    raise ValueError("Non-finite arithmetic Q vectors")
                address = slots.tell() // 4
                start = meta["base_bank"]["rows"] + vectors.tell() // (128 * 4)
                np.arange(start, start + len(points), dtype="<u4").tofile(slots)
                points.tofile(vectors)
                np.array(
                    [
                        (
                            i,
                            pos,
                            len(points) - 2,
                            address,
                            task,
                            0,
                            int.from_bytes(ident[:8], "little"),
                            ident[:16],
                        )
                    ],
                    dtype=RECORD,
                ).tofile(records)
    meta["delta_rows"] = (dest / "delta.f32").stat().st_size // (128 * 4)
    rec = np.memmap(dest / "records.bin", dtype=RECORD, mode="r")
    prior_ids = np.load(origin / "train.npy")
    orig_ids = np.load(source / "stage2/train/train.npy")
    orig_ids = orig_ids[orig_ids >= 0]
    rush_id = meta["tasks"].index("rush_hour")
    rush_ids = prior_ids[rec["task"][prior_ids] == rush_id]
    extra_ids = np.arange(len(rec) - len(seen), len(rec))
    indices = np.concatenate([orig_ids, rush_ids, extra_ids])
    np.save(dest / "train.npy", indices)
    # Keep relative sampling among the original six task pools, including rush.
    old = np.concatenate([orig_ids, rush_ids])
    game_count = scope["exposures"][1] // len(scope["tasks"])
    selected = rng.permutation(
        np.concatenate(
            [
                repeat_to_budget(old, scope["exposures"][1] - game_count, rng),
                repeat_to_budget(extra_ids, game_count, rng),
            ]
        )
    )
    np.save(out / "ranking.npy", selected)
    meta.pop("file_sha256", None)
    meta["dataset_sha256"] = sha256(
        (
            meta["dataset_sha256"]
            + sha256(selected.tobytes()).hexdigest()
            + sha256((dest / "delta.f32").read_bytes()).hexdigest()
        ).encode()
    ).hexdigest()
    atomic_json(dest / "ready.json", meta)
    return {t: int((rec["task"][selected] == i).sum()) for i, t in enumerate(meta["tasks"])}


def prepare(out, source, matrix, model):
    prior = out.parent / "real_five_rush"
    scope = read_config(f"{matrix}#real_seven")
    rng = np.random.default_rng(scope["seed"])
    games = [r for f in sorted((out / "arithmetic").glob("*/rows.json")) for r in read(f)]
    assert len(games) == len({r["trajectory_id"] for r in games}) == 7200
    for stage in (1, 2, 3):
        (out / f"stage{stage}").mkdir(exist_ok=True)
        atomic_json(out / f"stage{stage}.json", stage_config(matrix, scope, stage, 2, out))
    first = stage_one(out, source, prior, games, scope, rng)
    print("stage1", first, flush=True)
    last = stage_three(out, source, prior, games, scope, rng)
    print("stage3", last, flush=True)
    middle = ranking(out, source, prior, games, scope, rng)
    print("stage2", middle, flush=True)
    for counts, n in zip((first, middle, last), scope["exposures"]):
        assert (
            set(counts) == set(scope["tasks"])
            and min(counts.values()) > 0
            and sum(counts.values()) == n
        )
    cfg = [read(out / f"stage{i}.json") for i in (1, 2, 3)]
    tokenizer = tokenizer_for(model, cfg[1])
    train = TrainingRelationRoutes(
        out / "stage1", read(out / "stage1/split.json"), "train", "abstraction", cfg[0], tokenizer
    )
    checked = set()
    for pos, idx in enumerate(train.indices):
        task = train.rows[idx]["task"]
        if task not in checked:
            collate_abstraction(train[pos])
            train.templates(task, "arrival")
            checked.add(task)
        if len(checked) == 7:
            break
    assert len(train) == scope["exposures"][0] and len(checked) == 7
    del train
    rank = SequenceRanks(out / "stage2", cfg[1], tokenizer, subset=np.load(out / "ranking.npy"))
    known = set()
    for idx in rank.indices:
        task = rank.tasks[int(rank.records[idx]["task"])]
        if task not in known:
            assert len(rank.sample(idx)["target"]) == 1
            known.add(task)
        if len(known) == 7:
            break
    cfg[2]["map_tokens"] = cfg[1]["map_tokens"]
    execution = ExecutionRoutes(out / "stage3", cfg[2], tokenizer)
    checked = set()
    for i, row in enumerate(execution.rows):
        if row["task"] not in checked:
            _, frames = execution[i]
            assert frames[-1].done
            checked.add(row["task"])
        if len(checked) == 7:
            break
    assert len(known) == len(checked) == 7
    dest = out / "fixed_test"
    dest.mkdir(exist_ok=True)
    for name in ("registry.json", "evaluation_ready.json"):
        link(dest / name, prior / "fixed_test" / name)
    rows = read(prior / "fixed_test/evaluation.json")
    for row in rows:
        if row["task"] == "game24":
            row["cohort"] = "seen_task_unseen_pair"
    atomic_json(dest / "evaluation.json", rows)
    atomic_json(
        out / "scope.json",
        dict(
            tasks=scope["tasks"],
            exposures=scope["exposures"],
            stage1_tasks=first,
            ranking_tasks=middle,
            execution_tasks=last,
            unique_arithmetic_routes=len(games),
            excluded_arithmetic_overlap=0,
        ),
    )


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
