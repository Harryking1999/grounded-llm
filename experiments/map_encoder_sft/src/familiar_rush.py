"""Prepare a familiar-layout Rush Hour substitution for the five-task condition."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from experiments.map_sft_baselines.src.generalization_prepare import initial_text
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.qmap.exact_graph import UnitGraphOracle
from grounded_llm.tasks.sequence_ranking import RECORD, TASKS
from grounded_llm.tasks.state_graph_sft import StateTask
from .training_scope import repeat_to_budget, stage_config


def read(path):
    return json.loads(path.read_bytes())


def compact(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        json.dump(obj, stream, separators=(",", ":"))
    tmp.replace(path)


def held_pairs(reference):
    groups = defaultdict(set)
    examples = defaultdict(list)
    for row in read(reference / "test_022/evaluation.json"):
        if row["task"] == "rush_hour":
            board = row["context"]["board"]
            groups[board].add((tuple(row["start"]), tuple(row["goal"])))
            examples[board].append(row)
    for item in read(reference / "dev4090/stage2_manifest.json"):
        task, _, _, board, start, goal = json.loads(item["query"])
        if task == "rush_hour":
            if board not in examples:
                raise ValueError("Missing layout for stage-two evaluation")
            groups[board].add((tuple(start), tuple(goal)))
    return groups, examples


def make_scene(proto):
    env = StateTask(proto, proto["environment_root"])
    with np.load(env.context["oracle"]) as oracle:
        states = oracle["states"]
        shape = oracle["children"].shape
    lookup = {tuple(map(int, state)): i for i, state in enumerate(states)}
    children = np.full(shape, -1, dtype=np.int32)
    actions = np.full(shape, -1, dtype=np.int16)
    labels = {}
    boards = []
    for i, state in enumerate(lookup):
        boards.append(env.render(state))
        for j, (action, target, cost) in enumerate(env.transitions(state)):
            if cost != 1:
                raise ValueError("Rush Hour moves must have unit cost")
            children[i, j] = lookup[tuple(target)]
            actions[i, j] = labels.setdefault(action, len(labels))
    with torch.inference_mode():
        points = np.concatenate(
            [
                env.reader.encode(states[i : i + 128].tolist()).cpu().float().numpy()
                for i in range(0, len(states), 128)
            ]
        )
    if points.shape != (len(states), 128) or not np.isfinite(points).all():
        raise ValueError("Invalid rush-hour Q vectors")
    return (
        env,
        lookup,
        dict(
            states=states,
            children=children,
            actions=actions,
            points=points,
            labels=np.asarray(list(labels)),
            boards=np.asarray(boards),
        ),
    )


def certified_routes(scene, oracle, reserved, rng, target):
    children, points = scene["children"], scene["points"]
    by_goal = defaultdict(set)
    for start, goal in reserved:
        by_goal[goal].add(start)
    goals = rng.permutation(len(points))
    rows = []
    for goal in goals:
        # A terminal arrival also supervises (goal, goal). Every other occurrence
        # of that state is available under a different goal, including as a candidate.
        blocked = by_goal[goal]
        if goal in blocked:
            continue
        safe = np.ones(len(points), dtype=bool)
        safe[list(blocked)] = False
        exact = oracle.to_goal(goal)
        distance = np.abs(points - points[goal]).max(axis=1)
        scores = np.where(children >= 0, distance[children], np.inf)
        best = scores.argmin(axis=1)
        chosen = children[np.arange(len(points)), best]
        minimal = np.isclose(scores, scores.min(axis=1, keepdims=True), rtol=1e-7, atol=1e-8)
        valid = np.zeros(len(points), dtype=bool)
        valid[goal] = True
        for depth in range(1, 33):
            ids = np.flatnonzero(safe & (exact == depth))
            valid[ids] = (~minimal[ids] | valid[children[ids]]).all(axis=1) & (
                exact[chosen[ids]] == depth - 1
            )
        starts = rng.permutation(np.flatnonzero(valid & (exact > 0)))
        for start in starts[: min(64, target - len(rows))]:
            route = [int(start)]
            while route[-1] != goal:
                route.append(int(chosen[route[-1]]))
            if len(route) - 1 != exact[start]:
                raise ValueError("Trajectory differs from exact shortest path")
            rows.append(route)
        if len(rows) >= target:
            break
    queries = {(s, route[-1]) for route in rows for s in route}
    if len(rows) < target or queries & reserved:
        raise ValueError(("Insufficient disjoint certified queries", len(rows), target))
    return rows, len(queries)


def make_rows(out, ref, rng):
    exclusions, layouts = held_pairs(ref)
    development = read(ref / "dev4090/rush_familiar_dev.json")
    if len(development) != 50:
        raise ValueError("Expected 50 fixed familiar-layout development queries")
    for row in development:
        board = row["context"]["board"]
        pair = (tuple(row["start"]), tuple(row["goal"]))
        if board not in layouts or pair in exclusions[board]:
            raise ValueError("Repeated or unfamiliar development query")
        exclusions[board].add(pair)
    training, counts = [], []
    (out / "rush_scenes").mkdir(exist_ok=True)
    for ix, (board, examples) in enumerate(sorted(layouts.items())):
        env, lookup, scene = make_scene(examples[0])
        reserved = {(lookup[a], lookup[b]) for a, b in exclusions[board]}
        oracle = UnitGraphOracle(scene["children"])
        routes, exposed = certified_routes(scene, oracle, reserved, rng, 3200)
        name = f"rush_scenes/layout_{ix:02d}.npz"
        np.savez_compressed(out / name, **scene)
        for route in routes:
            training.append(
                dict(
                    task="rush_hour",
                    rush_scene=name,
                    states=route,
                    start=scene["states"][route[0]].tolist(),
                    goal=scene["states"][route[-1]].tolist(),
                    trajectory_id=f"rush_{ix}_{route[0]}_{route[-1]}",
                )
            )
        counts.append(
            dict(
                board=board,
                heldout_pairs=len(reserved),
                training_current_goal_pairs=exposed,
                pair_overlap=0,
                unique_routes=len(routes),
            )
        )
        print(f"Layout {ix + 1}/{len(layouts)}: {len(routes)} certified queries", flush=True)
    atomic_json(out / "rush_dev.json", development)
    return training, counts, layouts


def prepare_first(source, out, training, scope, rng):
    origin = source / "stage1/data"
    directory = out / "stage1"
    for name in ("vector_overrides.json", "trajectories"):
        if not (directory / name).exists():
            (directory / name).symlink_to(origin / name)
    rows = read(origin / "dataset.json")["rows"]
    split = read(origin / "split.json")
    old_count = len(rows)
    pool = np.array(split["train"])
    replace = np.array([rows[i]["task"] == "path" for i in pool])
    pool[replace] = old_count + repeat_to_budget(np.arange(len(training)), int(replace.sum()), rng)
    split["train"] = repeat_to_budget(pool, scope["exposures"][0], rng).tolist()
    split["dev"] = [i for i in split["dev"] if rows[i]["task"] != "path"]
    compact(directory / "dataset.json", {"rows": rows + training})
    split["dataset_sha256"] = sha256((directory / "dataset.json").read_bytes()).hexdigest()
    compact(directory / "split.json", split)
    return Counter((rows[i]["task"] if i < old_count else "rush_hour") for i in split["train"])


def prepare_last(source, out, training, examples, rng):
    from grounded_llm.tasks.rush_hour.scoped_routes import scene_data

    origin = source / "stage3/certified_data"
    rows = read(origin / "dataset.json")["rows"]
    positions = [i for i, r in enumerate(rows) if r["task"] == "path"]
    if not (out / "stage3/trajectories").exists():
        (out / "stage3/trajectories").symlink_to(origin / "trajectories")
    boards = sorted(examples)
    environments = {}
    for position, index in zip(positions, rng.choice(len(training), len(positions), replace=False)):
        row = training[index].copy()
        ix = int(Path(row["rush_scene"]).stem.split("_")[-1])
        if ix not in environments:
            proto = examples[boards[ix]][0]
            environments[ix] = StateTask(proto, proto["environment_root"])
        scene = scene_data(out / row["rush_scene"])
        moves = []
        for state, child in zip(row["states"], row["states"][1:]):
            col = int(np.flatnonzero(scene["children"][state] == child)[0])
            moves.append(str(scene["labels"][scene["actions"][state, col]]))
        row.update(
            reference_actions=moves,
            reference_cost=len(moves),
            shortest_moves=len(moves),
            initial_text=initial_text(row, environments[ix]),
            certified_map_action=True,
        )
        rows[position] = row
    compact(out / "stage3/dataset.json", {"rows": rows})
    return Counter(r["task"] for r in rows)


def prepare_ranking(source, out, training, scope, rng):
    origin = source / "stage2/train"
    dest = out / "stage2"
    meta = read(origin / "ready.json")
    if meta["delta_rows"] or (origin / "original_ids.npy").exists():
        raise ValueError("Unexpected input ranking representation")
    for name in ("records.bin", "slots.u32"):
        shutil.copyfile(origin / name, dest / name)
    meta["base_bank"]["path"] = str(origin / meta["base_bank"]["path"])
    meta["tasks"] = [*TASKS, "rush_hour"]
    new_task = len(TASKS)
    meta["metrics"][str(new_task)] = {"metric": "linf", "group_size": 8}
    meta["weights"][str(new_task)] = {"all": meta["weights"][str(TASKS.index("path"))]["all"]}
    old = np.memmap(origin / "records.bin", RECORD, "r")
    start_index = len(old)
    address = (dest / "slots.u32").stat().st_size // 4
    base = meta["base_bank"]["rows"]
    groups = defaultdict(list)
    for i, row in enumerate(training):
        groups[row["rush_scene"]].append((i, row))
    with (
        (dest / "delta.f32").open("wb") as delta,
        (dest / "records.bin").open("ab") as records,
        (dest / "slots.u32").open("ab") as slots,
    ):
        for name, group in groups.items():
            with np.load(out / name) as scene:
                children = scene["children"]
                points = scene["points"]
            shift = base + delta.tell() // (4 * 128)
            points.astype("<f4", copy=False).tofile(delta)
            unique = {}
            for i, row in group:
                goal = row["states"][-1]
                for pos, state in enumerate(row["states"][:-1]):
                    unique.setdefault((state, goal), (i, pos))
            batch = np.zeros(len(unique), dtype=RECORD)
            parts = []
            for j, ((state, goal), (i, pos)) in enumerate(unique.items()):
                adj = children[state]
                adj = adj[adj >= 0]
                ids = np.asarray([state, goal, *adj], dtype="<u4") + shift
                parts.append(ids)
                identity = sha256(f"{name}/{state}/{goal}".encode()).digest()
                batch[j] = (
                    i,
                    pos,
                    len(adj),
                    address,
                    new_task,
                    0,
                    int.from_bytes(identity[:8], "little"),
                    identity[:16],
                )
                address += len(ids)
            np.concatenate(parts).astype("<u4").tofile(slots)
            batch.tofile(records)
    ids = np.load(origin / "train.npy")
    ids = ids[ids >= 0].copy()
    replace = old["task"][ids] == TASKS.index("path")
    stop = (dest / "records.bin").stat().st_size // RECORD.itemsize
    ids[replace] = repeat_to_budget(np.arange(start_index, stop), int(replace.sum()), rng)
    np.save(dest / "train.npy", ids)
    subset = repeat_to_budget(ids, scope["exposures"][1], rng)
    np.save(out / "ranking.npy", subset)
    meta["delta_rows"] = (dest / "delta.f32").stat().st_size // (128 * 4)
    meta["dataset_sha256"] = sha256(
        (
            meta["dataset_sha256"]
            + sha256(subset.tobytes()).hexdigest()
            + sha256((dest / "delta.f32").read_bytes()).hexdigest()
        ).encode()
    ).hexdigest()
    atomic_json(dest / "ready.json", meta)
    return int(np.sum(subset >= start_index))


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "out", "reference", "matrix"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    for i in (1, 2, 3):
        (out / f"stage{i}").mkdir(parents=True, exist_ok=True)
    scope = read_config(f"{args.matrix}#real_five_rush")
    rng = np.random.default_rng(scope["seed"])
    torch.set_num_threads(1)
    train, counts, examples = make_rows(out, args.reference, rng)
    first = prepare_first(args.source, out, train, scope, rng)
    last = prepare_last(args.source, out, train, examples, rng)
    ranking = prepare_ranking(args.source, out, train, scope, rng)
    for stage in (1, 2, 3):
        atomic_json(out / f"stage{stage}.json", stage_config(args.matrix, scope, stage, 2, out))
    if (
        set(first) != set(scope["tasks"])
        or set(last) != set(first)
        or sum(first.values()) != scope["exposures"][0]
        or sum(last.values()) != scope["exposures"][2]
        or ranking <= 0
    ):
        raise ValueError("Scope or exposure mismatch")
    atomic_json(
        out / "scope.json",
        dict(
            tasks=scope["tasks"],
            exposures=scope["exposures"],
            stage1_tasks=first,
            execution_tasks=last,
            rush_rank_exposures=ranking,
            rush_layouts=counts,
            rush_development=50,
        ),
    )


if __name__ == "__main__":
    main()
