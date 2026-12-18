"""Finish the six-task V3 corpus using the registered physical teacher sources."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, combinations, islice
from pathlib import Path
import hashlib
import os

import numpy as np

from experiments.map_sft_baselines.src.generalization_prepare import (
    block_queries,
    bridge_queries,
    existing_queries,
    initial_text,
)
from grounded_llm.artifacts import read_json
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.bridge.environment import Bridge
from grounded_llm.tasks.execution_format import read_certified_steps
from grounded_llm.tasks.state_graph_sft import StateTask
from grounded_llm.tasks.unified_relations import map_key
from .release_data import bind_row, release_registry
from .release_teacher_repair import case_key, find_route, initialize, save_route
from .six_task_data import new_dataset


TASKS = ("blocks", "bridge", "cube2", "path", "puzzle8", "token_swapping")
SEED = 20261117


def bin_key(row):
    fixed_goal = None
    if row["task"] == "token_swapping":
        fixed_goal = tuple(row["goal"]) == tuple(range(10))
    return row["variant"], int(row["reference_cost"]), fixed_goal


def protected_data(paths):
    rows = [r for path in paths for r in read_json(path) if r.get("task") in TASKS]
    return ({case_key(row) for row in rows},
            {tuple(row["context"]["times"]) for row in rows if row["task"] == "bridge"})


def worker_init(registry, environment, blocked, output, formal):
    global REGISTRY, ENVIRONMENT, PROTECTED, OUTPUT, FORMAL
    REGISTRY, ENVIRONMENT, PROTECTED, OUTPUT = registry, environment, blocked, output
    FORMAL = formal
    initialize(registry, environment, blocked, output)


def bound(row):
    return bind_row(dict(row, evaluation_map=map_key(row)), REGISTRY, ENVIRONMENT)


def restore_actions(row, snapshots, old_actions, protected):
    steps = read_certified_steps(snapshots)
    if not steps or not steps[-1].done:
        raise ValueError(f"Incomplete cached V3 trajectory: {row['trajectory_id']}")
    env = StateTask(row, row["environment_root"])
    start, goal = env.state(row["start"]), env.state(row["goal"])
    if steps[0].current != start or any(s.goal != goal for s in steps) or len(steps) > 33:
        raise ValueError(f"Cache does not match physical query: {row['trajectory_id']}")
    if any(case_key(row, step.current) in protected for step in steps[:-1]):
        return None
    actions = []
    cost = 0
    for i, (step, following) in enumerate(zip(steps, steps[1:])):
        candidates = [a for a, child in zip(step.candidate_actions, step.candidate_destinations)
                      if child == following.current]
        if not candidates:
            raise ValueError(f"Broken V3 trajectory at step {i}: {snapshots}")
        action = old_actions[i] if i < len(old_actions) and old_actions[i] in candidates else candidates[0]
        move_cost = next(c for act, child, c in env.transitions(step.current)
                         if act == action and child == following.current)
        cost += move_cost
        actions.append(action)
    if not np.isclose(cost, env.distance(start, goal)):
        raise ValueError(f"Cached route is not environment optimal: {snapshots}")
    restored = dict(row, reference_actions=actions, prepared_file=str(snapshots.resolve()),
                    certified_map_action=True, environment_optimal=True, route_moves=len(actions))
    if row["task"] == "bridge":
        restored.update(action_policy="map_remaining_distance", route_cost=cost)
    else:
        restored["shortest_moves"] = len(actions)
    if not restored.get("initial_text"):
        restored["initial_text"] = initial_text(restored, env)
    return restored


def retain(job):
    row, repaired, snapshots = job
    path = repaired / "trajectories" / row["task"] / f"{row['trajectory_id']}.pt.zst"
    if path.is_file():
        accepted = restore_actions(bound(row), path, row["reference_actions"], FORMAL)
        if accepted is None:
            raise ValueError(f"Certified replacement intersects evaluation: {row['trajectory_id']}")
        return accepted
    path = snapshots / "trajectories" / row["prepared_file"]
    accepted = restore_actions(bound(row), path, row["reference_actions"], FORMAL)
    if accepted is None or accepted["reference_actions"] != row["reference_actions"]:
        raise ValueError(f"Retained supervision differs: {row['trajectory_id']}")
    return accepted


def certify(job):
    row, bins, previous = job
    row = bound(row)
    teacher = StateTask(row, row["environment_root"])
    start, goal = teacher.state(row["start"]), teacher.state(row["goal"])
    cost = teacher.distance(start, goal)
    if not np.isfinite(cost) or cost <= 0:
        return None
    row["reference_cost"] = cost
    if bin_key(row) not in bins:
        return None
    path = OUTPUT / "trajectories" / row["task"] / f"{row['trajectory_id']}.pt.zst"
    cached = path if path.is_file() else previous
    if cached is not None and cached.is_file():
        restored = restore_actions(row, cached, row["reference_actions"], PROTECTED)
        if restored is not None:
            return restored
    row, route, reference_cost = find_route(row, teacher=teacher)
    if route is None:
        return None
    if not row.get("initial_text"):
        row["initial_text"] = initial_text(row, teacher)
    accepted = save_route(row, *route, reference_cost)
    return dict(accepted, prepared_file=str(path.resolve()))


def original_sources(args, task, template, rng):
    # The first pool is the previously certified five-task bank. The raw bank and
    # task-specific enumerators below are the same inputs used by certify_execution.
    bank = args.certified / f"{task}_rows.json"
    if bank.is_file():
        rows = read_json(bank)
        for index in rng.permutation(len(rows)):
            yield rows[index], f"v3_{task}_{index:05d}", True

    raw = args.pool / task / "dataset.json"
    if raw.is_file():
        rows = read_json(raw)["rows"]
        for index in rng.permutation(len(rows)):
            yield rows[index], f"v3_pool_{task}_{index:05d}", False

    spec = read_json(args.sources)
    existing = spec["existing"].get(task)
    if task == "bridge":
        all_right = (dict(task=task, variant="five_all_right", start=0, goal=63,
                          context=dict(times=list(times)))
                     for times in combinations(range(1, 21), 5))
        extra = chain(all_right, islice(bridge_queries(rng, 20), args.bridge_attempts))
    elif task == "blocks":
        extra = block_queries(Path(existing), rng)
    elif task == "token_swapping":
        def draw():
            for i in range(30 * 6250):
                start = rng.permutation(10).tolist()
                goal = list(range(10)) if i % 2 == 0 else rng.permutation(10).tolist()
                # The original six-task token manifest used one variant label
                # for both goal modes. Keep the modes separate in the quota.
                yield dict(task=task, variant=template["variant"], start=start, goal=goal)
        extra = draw()
    else:
        extra = existing_queries(task, Path(existing), rng)
        if task == "path":
            def all_pairs():
                for pair in rng.permutation(256**2):
                    start, goal = divmod(int(pair), 256)
                    yield dict(task=task, variant=template["variant"], start=start, goal=goal)
            extra = chain(extra, all_pairs())
    for index, row in enumerate(extra):
        yield row, f"v3_orig_{task}_{index:06d}", False


def remaining_bridge_queries(remaining, template, held_times, seen):
    """Enumerate rare partial-goal bins inside the original sampler's support."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    rules = Bridge(tuple(range(16, 21)))
    transitions = [(state, action, child)
                   for state in range(64) for action, child, _ in rules.transitions(state)]
    sources, actions, children = np.asarray(transitions).T

    def distances(times, starts):
        cost = np.array([max(times[p] for p in people) for people in rules.actions])
        edges = csr_matrix((cost[actions], (sources, children)), shape=(64, 64))
        return dijkstra(edges, indices=starts)

    upper = distances(rules.times, np.arange(63))
    targets = []
    for key, count in remaining.items():
        variant, cost, _ = key
        if not count or variant == "five_all_right":
            continue
        starts = range(1, 63) if variant == "five_intermediate_start" else (0,)
        pairs = [(start, goal) for start in starts for goal in range(1, 63)
                 if start != goal and np.isfinite(upper[start,goal]) and upper[start,goal] >= cost]
        if pairs:
            targets.append((key, pairs))
    starts = sorted({start for _, pairs in targets for start, _ in pairs})
    if not starts:
        return
    positions = {start: i for i, start in enumerate(starts)}
    for layout, times in enumerate(combinations(range(1, 21), 5)):
        if times in held_times:
            continue
        if not any(remaining[key] for key, _ in targets):
            return
        scores = distances(times, starts)
        for key, pairs in targets:
            variant, cost, _ = key
            if not remaining[key]:
                continue
            for start, goal in pairs:
                if scores[positions[start],goal] != cost:
                    continue
                row = dict(task="bridge", variant=variant, start=start, goal=goal,
                           trajectory_id=f"v3_bridge_tail_{layout}_{start}_{goal}",
                           evaluation_map=map_key(template), reference_actions=[],
                           context=dict(template["context"], times=list(times)))
                identity = case_key(row)
                if identity not in seen:
                    seen.add(identity)
                    yield row, {key}, None


def refill(args, task, original, unavailable, registry, protected, held_bridge_times, formal):
    active = [r for r in original if r["task"] == task]
    if len(active) != 6250:
        raise ValueError(f"Unexpected source count for {task}: {len(active)}")
    target = Counter(bin_key(r) for r in active if r["trajectory_id"] in unavailable)
    remaining = target.copy()
    work = args.work
    (work / "trajectories" / task).mkdir(parents=True, exist_ok=True)
    part = work / f"{task}.json"
    if part.is_file():
        return

    seen = {case_key(r) for r in active} | protected
    rng = np.random.default_rng(SEED)
    selected = defaultdict(deque)
    attempted = 0
    template = active[0]
    candidates = original_sources(args, task, template, rng)
    with ProcessPoolExecutor(args.workers, initializer=worker_init,
                             initargs=(registry, args.environment, protected, work, formal)) as executor:
        while any(remaining.values()):
            available_bins = {key for key, count in remaining.items() if count}
            variants = {key[0] for key in available_bins}
            queue = []
            for candidate, name, cached in candidates:
                prior = None if not cached or args.previous is None else (
                    args.previous / "trajectories" / task / f"{name}.pt.zst"
                )
                if args.cached_only:
                    current = work / "trajectories" / task / f"{name}.pt.zst"
                    if not current.is_file() and (prior is None or not prior.is_file()):
                        continue
                if task == "token_swapping":
                    supplied = candidate.get("context", {}).get("edges")
                    if supplied is not None and supplied != template["context"]["edges"]:
                        continue
                    candidate = dict(candidate, variant=template["variant"])
                if candidate["task"] != task or candidate["variant"] not in variants:
                    continue
                context = dict(template["context"])
                if task == "bridge":
                    times = candidate["context"]["times"]
                    if len(times) != 5 or tuple(times) in held_bridge_times:
                        continue
                    context["times"] = times
                if (task == "path" and candidate.get("evaluation_map", map_key(template))
                        != map_key(template)):
                    continue
                row = dict(candidate, context=context, evaluation_map=map_key(template),
                           trajectory_id=name, reference_actions=candidate.get("reference_actions", []))
                key = case_key(row)
                if key in seen or row["start"] == row["goal"]:
                    continue
                if "reference_cost" in row and bin_key(row) not in available_bins:
                    continue
                if task == "token_swapping":
                    fixed = tuple(row["goal"]) == tuple(range(10))
                    if not any(key[2] == fixed for key in available_bins):
                        continue
                seen.add(key)
                queue.append((row, available_bins, prior))
                if len(queue) == 128:
                    break
            if not queue:
                break
            for result in executor.map(certify, queue, chunksize=4):
                if result is not None and remaining[bin_key(result)]:
                    key = bin_key(result)
                    selected[key].append(result)
                    remaining[key] -= 1
            attempted += len(queue)
            report = dict(task=task, attempted=attempted, target=target.total(),
                          accepted=target.total()-remaining.total(),
                          unfilled={str(k):v for k,v in remaining.items() if v})
            atomic_json(work / f"{task}-progress.json", report)
            print(report, flush=True)
        if task == "bridge" and args.cached_only:
            candidates = remaining_bridge_queries(remaining, template, held_bridge_times, seen)
            while batch := list(islice(candidates, 32)):
                for result in executor.map(certify, batch, chunksize=4):
                    if result is not None and remaining[bin_key(result)]:
                        key = bin_key(result)
                        selected[key].append(result)
                        remaining[key] -= 1
                attempted += len(batch)
            atomic_json(work / f"{task}-progress.json", dict(
                task=task, attempted=attempted, target=target.total(),
                accepted=target.total()-remaining.total(),
                unfilled={str(k):v for k,v in remaining.items() if v},
            ))
        keep = [r for r in active if r["trajectory_id"] not in unavailable]
        evidence = executor.map(retain, ((r, args.audit, args.source) for r in keep), chunksize=8)
        if remaining.total():
            atomic_json(work / f"{task}-certified-partial.json", dict(
                retained=list(evidence), replacements=[r for group in selected.values() for r in group],
                unfilled=[dict(variant=k[0], reference_cost=k[1], fixed_goal=k[2], count=v)
                          for k, v in remaining.items() if v],
            ))
            if not args.cached_only:
                raise ValueError(f"Original source exhausted before filling every bin for {task}: {remaining}")
            return
        rows = [
            selected[bin_key(row)].popleft() if row["trajectory_id"] in unavailable else next(evidence)
            for row in active
        ]
    if Counter(map(bin_key, rows)) != Counter(map(bin_key, active)):
        raise ValueError(f"The source difficulty histogram changed for {task}")
    accepted = Counter(
        "replacement_query" if r["trajectory_id"].startswith("v3_") else
        "retained_query" for r in rows
    )
    assert accepted["replacement_query"] == target.total()
    atomic_json(part, dict(rows=rows, provenance=dict(accepted), attempted=attempted))


def bridge_variant_queries(missing, template, held_times, seen, people):
    """Search the registered time range without changing an original cost bin."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    size = 2 ** (people + 1)
    rules = Bridge(tuple(range(21 - people, 21)))
    edges = [(source, action, child) for source in range(size)
             for action, child, _ in rules.transitions(source)]
    sources, actions, children = np.asarray(edges).T
    rng = np.random.default_rng([SEED, people])
    layouts = list(combinations(range(1, 21), people))
    prefix = "five" if people == 5 else "six"
    for index in rng.permutation(len(layouts)):
        times = layouts[int(index)]
        if times in held_times:
            continue
        costs = np.array([max(times[p] for p in pair) for pair in rules.actions])
        graph = csr_matrix((costs[actions], (sources, children)), shape=(size, size))
        distances = dijkstra(graph)
        active = [cost for cost, count in missing.items() if count]
        if not active:
            return
        distances[:, [0, size - 1]] = np.inf
        if people == 6:
            distances[0, size - 1] = dijkstra(graph, indices=0)[size - 1]
        pairs = np.argwhere(np.isin(distances, active))
        rng.shuffle(pairs)
        for start, goal in pairs.tolist():
            cost = int(distances[start, goal])
            if start == size - 1 or not missing[cost]:
                continue
            variant = f"{prefix}_intermediate_start"
            if start == 0:
                variant = f"{prefix}_all_right" if goal == size - 1 else f"{prefix}_partial_goal"
            row = dict(task="bridge", variant=variant, start=start, goal=goal,
                       trajectory_id=f"v3_bridge_variant_{people}_{index}_{start}_{goal}",
                       evaluation_map=f"bridge{people}_primary", reference_actions=[],
                       context=dict(template["context"], times=list(times)), reference_cost=cost)
            identity = case_key(row)
            if identity not in seen:
                seen.add(identity)
                yield row, {bin_key(row)}, None


def refill_bridge_variants(args, original, registry, protected, held_times, formal):
    active = [r for r in original if r["task"] == "bridge"]
    partial = read_json(args.work / "bridge-certified-partial.json")
    if any(row["variant"] != "five_all_right" for row in partial["unfilled"]):
        raise ValueError("Variant changes are only authorized for the five-person all-right deficit")
    missing = Counter({r["reference_cost"]: r["count"] for r in partial["unfilled"]})
    initial = missing.copy()
    rows = partial["retained"] + partial["replacements"]
    added = []
    progress = args.work / "bridge-variant-progress.json"
    if progress.is_file():
        added = read_json(progress)["rows"]
        for row in added:
            missing[int(row["reference_cost"])] -= 1
    seen = protected | {case_key(row) for row in active + rows + added}
    attempted = 0
    with ProcessPoolExecutor(args.workers, initializer=worker_init,
                             initargs=(registry, args.environment, protected, args.work, formal)) as executor:
        searches = [bridge_variant_queries(missing, active[0], held_times, seen, n) for n in (5, 6)]
        # Prefer five-person replacements within each batch while seeking rare costs
        # on both published maps. No bridge layout from the held-out sets can enter.
        while missing.total() and searches:
            jobs = []
            for search in searches[:]:
                batch = list(islice(search, 32))
                if not batch:
                    searches.remove(search)
                jobs.extend(batch)
            for row in executor.map(certify, jobs, chunksize=4):
                if row is not None and missing[int(row["reference_cost"])]:
                    missing[int(row["reference_cost"])] -= 1
                    added.append(row)
            attempted += len(jobs)
            atomic_json(progress, dict(rows=added, unfilled=dict(+missing), attempted=attempted))
            print(f"Bridge addendum {len(added)}/{initial.total()} after {attempted} candidates", flush=True)
    if missing.total():
        raise ValueError(f"Registered bridge layouts exhausted: {+missing}")
    final = rows + added
    if Counter(int(r["reference_cost"]) for r in active) != Counter(int(r["reference_cost"]) for r in final):
        raise ValueError("Bridge exact costs changed")
    atomic_json(args.work / "bridge.json", dict(rows=final, variant_reallocation=dict(
        source="five_all_right", count=len(added), to=Counter(r["variant"] for r in added),
        costs=dict(initial), original_certified=len(rows),
    )))


def publish(args, original, registry, protected):
    by_original = defaultdict(deque)
    bridge_reallocation = None
    for task in TASKS:
        part = read_json(args.work / f"{task}.json")
        by_original[task].extend(part["rows"])
        if task == "bridge" and args.bridge_variant_refill:
            bridge_reallocation = part["variant_reallocation"]
    rows = [by_original[r["task"]].popleft() for r in original]
    actual = Counter((r["task"], bin_key(r)) for r in rows)
    expected = Counter((r["task"], bin_key(r)) for r in original)
    checked = actual.copy()
    if bridge_reallocation:
        replacements = [r for r in rows if r["trajectory_id"].startswith("v3_bridge_variant_")]
        if (len(replacements) != bridge_reallocation["count"] or
                Counter(r["variant"] for r in replacements) != bridge_reallocation["to"]):
            raise ValueError("Bridge addendum and provenance disagree")
        for row in replacements:
            key = bin_key(row)
            checked[("bridge", key)] -= 1
            checked[("bridge", ("five_all_right", key[1], None))] += 1
    if checked != expected:
        raise ValueError("Final corpus changed the six-task difficulty distribution")
    identities = {case_key(row) for row in rows}
    if len(identities) != len(rows) or identities & protected:
        raise ValueError("Duplicate or evaluation queries entered the final corpus")
    if len({r["trajectory_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training IDs")
    with new_dataset(args.out) as pending:
        for row in rows:
            file = Path(row["task"]) / (row["trajectory_id"] + ".pt.zst")
            dest = pending / "trajectories" / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(row["prepared_file"], dest)
            row["prepared_file"] = file.as_posix()
        atomic_json(pending / "dataset.json", dict(rows=rows))
        atomic_json(pending / "registry.json", registry)
        atomic_json(pending / "ready.json", dict(
            release=registry["version"], total=len(rows),
            by_task=Counter(row["task"] for row in rows),
            original_corpus=str(args.source), certified_retained=30421, replacement_queries=7079,
            bridge_variant_reallocation=bridge_reallocation,
            difficulty_histogram={str(k): v for k,v in sorted(actual.items(), key=lambda item: str(item[0]))},
            validated_evaluation_disjoint=True,
            dataset_sha256=hashlib.sha256((pending / "dataset.json").read_bytes()).hexdigest(),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","audit","certified","pool","sources","environment","release","work","out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--protect", nargs="+", type=Path, required=True)
    parser.add_argument("--legacy-protect", nargs="*", type=Path, default=[])
    parser.add_argument("--task", choices=(*TASKS,"publish"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bridge-attempts", type=int, default=500000)
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--bridge-variant-refill", action="store_true")
    args = parser.parse_args()
    registry = release_registry(args.release)
    original = read_json(args.source / "dataset.json")["rows"]
    unavailable = set(read_json(args.audit / "unavailable.json"))
    if len(original) != 37500 or len(unavailable) != 7079:
        raise ValueError("The original corpus and completed same-query certification must match")
    formal, _ = protected_data(args.protect)
    protected, held_bridge_times = protected_data(args.protect + args.legacy_protect)
    if args.task == "publish":
        publish(args, original, registry, formal)
    elif args.task == "bridge" and args.bridge_variant_refill:
        if not (args.work / "bridge.json").is_file():
            refill_bridge_variants(args, original, registry, protected, held_bridge_times, formal)
    else:
        refill(args, args.task, original, unavailable, registry, protected, held_bridge_times, formal)


if __name__ == "__main__":
    main()
