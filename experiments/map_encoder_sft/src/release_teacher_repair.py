"""Find V3-certified, environment-optimal replacements for changed teacher routes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path

import numpy as np
import torch
import zstandard

from grounded_llm.artifacts import read_json
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.execution_format import read_certified_steps
from grounded_llm.tasks.sequence_ranking import distance_groups
from grounded_llm.tasks.state_graph_sft import StateTask
from grounded_llm.tasks.unified_relations import map_key, matched_step
from .release_data import bind_row, release_registry
from .six_task_data import query


def case_key(row, current=None):
    if current is not None:
        row = dict(row, start=list(current) if isinstance(current, tuple) else current)
    if row["task"] == "path" and "evaluation_map" not in row:
        row = dict(row, evaluation_map=map_key(row))
    return query(row)


def initialize(registry, environment, protected, output, snapshots=None):
    global REGISTRY, ENVIRONMENT, PROTECTED, OUTPUT, SNAPSHOTS
    REGISTRY, ENVIRONMENT, PROTECTED, OUTPUT = registry, environment, protected, output
    SNAPSHOTS = snapshots
    torch.set_num_threads(1)


@torch.inference_mode()
def find_route(row, require_optimal=True, teacher=None):
    if teacher is None:
        row = bind_row(dict(row, evaluation_map=map_key(row)), REGISTRY, ENVIRONMENT)
        teacher = StateTask(row, row["environment_root"])
    task = row["task"]
    start = teacher.state(row["start"])
    goal = teacher.state(row["goal"])
    budget = 32
    reference = row["reference_actions"]
    seen = {}

    def search(state, depth, ancestors):
        if state == goal:
            return [teacher.make_step(state, goal)], []
        if (depth == budget or state in ancestors or
                (task != "token_swapping" and seen.get(state, budget) <= depth) or
                case_key(row, state) in PROTECTED):
            return None
        seen[state] = depth
        cost_here = teacher.distance(state, goal)
        if not np.isfinite(cost_here):
            return None
        step = teacher.make_step(state, goal)
        # StateTask's bound bridge reader shares the frozen encoder across layouts.
        # Its features and distance are the same as matched_step with a V3 bridge binding.
        if task != "bridge" or teacher.reader.metric != REGISTRY["maps"][map_key(row)]["metric"]:
            step = matched_step(step, row, REGISTRY)
        if not step.candidate_actions:
            return None
        if task == "token_swapping":
            groups = distance_groups(step.candidate_map_distances)
            candidates = [i for i, q in enumerate(groups)
                          if q == groups.min() and step.candidate_destinations[i] not in ancestors | {state}]
        else:
            groups = distance_groups([step.current_map_distance, *step.candidate_map_distances])
            candidates = [i for i in range(len(step.candidate_actions))
                          if groups[i+1] == groups.min() and
                          (task == "bridge" or i+1 in step.map_minimal_candidates)]
        if depth < len(reference):
            candidates.sort(key=lambda i: step.candidate_actions[i] != reference[depth])
        transitions = list(teacher.transitions(state))
        if tuple((a, s) for a, s, _ in transitions) != tuple(zip(step.candidate_actions,
                                                                 step.candidate_destinations)):
            raise ValueError(f"Physical action slots changed for {row['trajectory_id']}")
        for index in candidates:
            action, child, cost = transitions[index]
            if require_optimal and not np.isclose(cost + teacher.distance(child, goal), cost_here):
                continue
            suffix = search(child, depth+1, ancestors | {state})
            if suffix is not None:
                return [step, *suffix[0]], [action, *suffix[1]]
        return None

    return row, search(start, 0, set()), teacher.distance(start, goal)


@torch.inference_mode()
def replacement(row):
    row, found, reference_cost = find_route(row)
    task = row["task"]
    if found is None:
        return row["trajectory_id"], task, None
    return row["trajectory_id"], task, save_route(row, *found, reference_cost)


def save_route(row, steps, actions, reference_cost):
    task = row["task"]
    if not steps[-1].done:
        raise ValueError(row["trajectory_id"])
    relative = Path(task) / (row["trajectory_id"] + ".pt.zst")
    buffer = io.BytesIO()
    torch.save(dict(steps=steps), buffer)
    final = OUTPUT/"trajectories"/relative
    pending = final.with_suffix(".part")
    pending.write_bytes(zstandard.ZstdCompressor(level=1).compress(buffer.getvalue()))
    pending.replace(final)
    row.update(reference_actions=actions, reference_cost=float(reference_cost),
               prepared_file=relative.as_posix(), certified_map_action=True,
               route_moves=len(actions), environment_optimal=True)
    if task == "bridge":
        row.update(route_cost=row["reference_cost"])
    else:
        row.update(shortest_moves=len(actions))
    return row


def assess(row):
    env = StateTask(row, row["environment_root"])
    previous = read_certified_steps(SNAPSHOTS/"trajectories"/row["prepared_file"])
    if len(previous) != len(row["reference_actions"]) + 1:
        raise ValueError("Physical snapshot and teacher lengths differ")
    counts = Counter()
    seen = set()
    task = row["task"]
    for step, action in zip(previous, row["reference_actions"], strict=False):
        pos = step.candidate_actions.index(action)
        seen.add(step.current)
        transitions = list(env.transitions(step.current))
        best_cost = env.distance(step.current, step.goal)
        if task == "token_swapping":
            distances = distance_groups(step.candidate_map_distances)
            allowed = {i for i, group in enumerate(distances)
                       if group == distances.min() and step.candidate_destinations[i] not in seen}
        else:
            distances = distance_groups([step.current_map_distance, *step.candidate_map_distances])
            allowed = {i for i in range(len(transitions)) if distances[i+1] == distances.min()
                       and (task == "bridge" or i+1 in step.map_minimal_candidates)}
        exact = {i for i in allowed | {pos}
                 if np.isclose(transitions[i][2] + env.distance(transitions[i][1], step.goal), best_cost)}
        both = exact & allowed
        if pos in both:
            counts["equivalent_optimal" if len(both) > 1 else "unique_agreement"] += 1
        elif pos in exact:
            counts["environment_optimal_v3_disagrees"] += 1
        else:
            counts["environment_suboptimal"] += 1
    if counts["environment_optimal_v3_disagrees"] or counts["environment_suboptimal"]:
        _, _, repaired = replacement(row)
        return row["trajectory_id"], task, counts, (
            "same_query_replaced" if repaired is not None else "no_optimal_route"
        ), repaired
    return row["trajectory_id"], task, counts, "unchanged", row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "audit", "environment", "release", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--protect", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    registry = release_registry(args.release)
    blocked = {case_key(row) for path in args.protect for row in read_json(path)}
    original = read_json((args.snapshots or args.source)/"dataset.json")["rows"]
    if args.snapshots:
        rows = original
    else:
        mismatch = read_json(args.audit/"incompatible.json")
        rows = [row for row in original if row["trajectory_id"] in mismatch]
        if len(rows) != len(mismatch):
            raise ValueError("The overlap audit belongs to a different training dataset")
    args.out.mkdir(parents=True, exist_ok=False)
    for task in {row["task"] for row in rows}:
        (args.out/"trajectories"/task).mkdir(parents=True)
    repaired, unavailable = {}, {}
    fixed_counts, missing_counts = Counter(), Counter()
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(registry, args.environment, blocked, args.out, args.snapshots)) as pool:
        if args.snapshots:
            publish_equal(args, pool, rows)
            return
        for name, task, fixed in pool.map(replacement, rows, chunksize=8):
            if fixed is None:
                unavailable[name] = task
                missing_counts[task] += 1
            else:
                repaired[name] = fixed
                fixed_counts[task] += 1
            count = len(repaired) + len(unavailable)
            if count % 100 == 0 or count == len(rows):
                atomic_json(args.out/"progress.json", dict(checked=count, total=len(rows),
                            repaired=fixed_counts, no_optimal_route=missing_counts))
    atomic_json(args.out/"repaired.json", repaired)
    atomic_json(args.out/"unavailable.json", unavailable)


def publish_equal(args, pool, rows):
    turns, routes = {}, {}
    results = []
    unfillable = []
    for count, (name, task, stats, status, row) in enumerate(
        pool.map(assess, rows, chunksize=8), start=1
    ):
        turns.setdefault(task, Counter()).update(stats)
        routes.setdefault(task, Counter())[status] += 1
        if row is None:
            unfillable.append(name)
        else:
            base = args.snapshots if status == "unchanged" else args.out
            path = (base/"trajectories"/row["prepared_file"]).resolve(strict=True)
            results.append(dict(row, prepared_file=str(path)))
        if count % 100 == 0 or count == len(rows):
            atomic_json(args.out/"progress.json", dict(checked=count, total=len(rows),
                        by_task=routes, old_actions=turns))
    atomic_json(args.out/"unavailable.json", unfillable)
    if not unfillable:
        atomic_json(args.out/"dataset.json", dict(rows=results))
        atomic_json(args.out/"ready.json", dict(total=len(rows), by_task=routes, old_actions=turns))


if __name__ == "__main__":
    main()
