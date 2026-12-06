"""Build matched stage-three trajectories with agreement at every nonterminal turn."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import io
import json
from pathlib import Path

import numpy as np
import torch
import zstandard

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import distance_groups
from grounded_llm.tasks.state_graph_sft import StateTask
from experiments.map_sft_baselines.src.generalization_prepare import (
    block_queries,
    bridge_queries,
    existing_queries,
    initial_text,
)
from grounded_llm.tasks.unified_relations import matched_step


def read(path):
    return json.loads(path.read_text())


def key(row):
    return (
        row["task"],
        tuple(row.get("context", {}).get("times", ())),
        str(row["start"]),
        str(row["goal"]),
    )


def bin_key(row):
    return row["variant"], int(row["reference_cost"])


def initialize(source, registry, blocked, held_times):
    global SOURCE, REGISTRY, BLOCKED, HELD_TIMES
    torch.set_num_threads(1)
    SOURCE, REGISTRY, BLOCKED, HELD_TIMES = source, registry, blocked, held_times


def bridge_route(env, start, goal, scene, registry):
    """Trace map-first successors. The environment supplies edges, never a teacher action."""
    from collections import deque
    from grounded_llm.core.qmap.model import distance

    spec = registry["maps"]["bridge5_primary"]
    if not spec.get("reuse_vectors"):
        raise ValueError("Bridge trace requires the same reader as the prepared snapshots")
    states = list(range(2 ** (len(scene) + 1)))
    vectors = env.reader.encode(states).cpu().float()
    scores = distance(vectors, vectors[goal], spec["metric"]).numpy()
    queue = deque([start])
    parents = {start: None}
    depth = {start: 0}
    while queue:
        state = queue.popleft()
        if state == goal:
            route = []
            while parents[state] is not None:
                state, action = parents[state]
                route.append(action)
            return route[::-1]
        if depth[state] == 32 or ("bridge", scene, str(state), str(goal)) in BLOCKED:
            continue
        moves = list(env.transitions(state))
        groups = distance_groups([scores[state], *[scores[child] for _, child, _ in moves]])
        for rank, (action, child, _) in zip(groups[1:], moves):
            if rank == groups.min() and child not in parents:
                parents[child] = state, action
                depth[child] = depth[state] + 1
                queue.append(child)
    return None


def certify(job):
    row, cache = job
    task = row["task"]
    env = StateTask(row, SOURCE / task)
    start, goal = env.state(row["start"]), env.state(row["goal"])
    initial_cost = env.distance(start, goal)
    if not np.isfinite(initial_cost) or initial_cost <= 0:
        return "unreachable", None
    bridge_actions = None
    if task == "bridge":
        bridge_actions = bridge_route(env, start, goal, tuple(row["context"]["times"]), REGISTRY)
        if not bridge_actions:
            return "no_complete_map_first_route", None
    route_cost = 0
    cached = {}
    if cache:
        raw = zstandard.ZstdDecompressor().decompress(cache.read_bytes())
        cached = {
            s.current: s
            for s in torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)["steps"]
        }
    state, steps, actions = start, [], []
    while len(actions) <= 32:
        step = cached.get(state)
        if step is None:
            step = matched_step(env.make_step(state, goal), row, REGISTRY)
        assert step.current == state and step.goal == goal
        steps.append(step)
        if step.done:
            accepted = dict(
                row,
                reference_actions=actions,
                shortest_moves=len(actions),
                reference_cost=float(initial_cost),
                certified_map_action=True,
            )
            if bridge_actions is not None:
                accepted.pop("shortest_moves", None)
                accepted.update(
                    action_policy="map_remaining_distance",
                    route_moves=len(actions),
                    route_cost=float(route_cost),
                    environment_optimal=bool(np.isclose(route_cost, initial_cost)),
                )
            accepted["initial_text"] = row.get("initial_text") or initial_text(row, env)
            same = cache and actions == row.get("reference_actions")
            payload = None
            if not same:
                buf = io.BytesIO()
                torch.save(dict(steps=steps), buf)
                payload = zstandard.ZstdCompressor(level=1).compress(buf.getvalue())
            return "accepted", (accepted, payload)
        scene = tuple(row.get("context", {}).get("times", ()))
        if scene in HELD_TIMES or (task, scene, str(state), str(goal)) in BLOCKED:
            return "held_out_relation", None
        transitions = list(env.transitions(state))
        assert tuple((a, s) for a, s, _ in transitions) == tuple(
            zip(step.candidate_actions, step.candidate_destinations)
        )
        if not transitions:
            return "dead_end", None
        groups = distance_groups([step.current_map_distance, *step.candidate_map_distances])
        if bridge_actions is not None:
            i = step.candidate_actions.index(bridge_actions[len(actions)])
            if groups[i + 1] != groups.min():
                return "serialized_map_order_differs", None
            action, state, cost = transitions[i]
            actions.append(action)
            route_cost += cost
            continue
        # Both stage-two questions must permit the same first answer.
        # Weighted tasks must additionally minimize immediate cost plus map distance.
        candidates = [i - 1 for i in step.map_minimal_candidates if groups[i] == groups.min()]
        if not candidates:
            return "no_common_map_first", None
        prior = row.get("reference_actions", ())
        if len(actions) < len(prior) and cache and state in cached:
            candidates.sort(key=lambda i: transitions[i][0] != prior[len(actions)])
        before = env.distance(state, goal)
        for i in candidates:
            action, child, cost = transitions[i]
            if np.isclose(cost + env.distance(child, goal), before):
                actions.append(action)
                state = child
                break
        else:
            return "no_environment_optimum_among_map_ties", None
    return "over_budget", None


def prepare(a):
    a.out.mkdir(parents=True, exist_ok=True)
    cached = read(a.cache / "ready.json")
    source = Path(cached["source"])
    registry = read(a.cache / "registry.json")
    assert registry == read(Path(cached["registry"]))
    rows = read(a.cache / "dataset.json")["rows"]
    rows = [r for r in rows if r["task"] == a.task]
    assert len(rows) == 10000
    targets = Counter(bin_key(r) for r in rows)
    task = a.task
    protected = read(source / "evaluation.json") + read(source / "final_evaluation/evaluation.json")
    for f in ["evaluation.json", "small_ood.json"]:
        p = a.pool / task / f
        if p.exists():
            protected += read(p)
    blocked = {key(r) for r in protected if r.get("task", task) == task and "task" in r}
    held_times = {x[1] for x in blocked if task == "bridge" and x[1]}
    seen = set()
    selected = []
    reasons = Counter()
    remaining = targets.copy()
    rng = np.random.default_rng(41123)
    bank_path = a.pool / task / "dataset.json"
    bank = read(bank_path)["rows"] if bank_path.is_file() else []
    bank = [bank[i] for i in rng.permutation(len(bank))]
    existing = read(a.sources).get("existing", {}).get(task)
    if task == "bridge":
        # Cover all all-right cost bins deterministically before sampling the partial goals.
        from itertools import combinations

        all_right = (
            dict(
                task="bridge",
                variant="five_all_right",
                start=0,
                goal=63,
                map_checkpoint="qmap.pt",
                context=dict(times=list(times)),
            )
            for times in combinations(range(1, 21), 5)
        )
        extra = chain(all_right, bridge_queries(rng, 20))
    elif existing and task == "blocks":
        extra = block_queries(Path(existing), rng)
    elif existing:
        extra = existing_queries(task, Path(existing), rng)
    else:
        extra = iter(())
    if task == "path":
        # The existing source file is a subset of the same fixed 256-node graph.
        # Enumerate the remaining physical queries, keeping the original cost bins.
        template = rows[0]
        env = StateTask(template, source / task)

        def all_pairs():
            for pair in rng.permutation(env.env.size**2):
                start, goal = divmod(int(pair), env.env.size)
                yield dict(
                    task=task,
                    variant=template["variant"],
                    start=start,
                    goal=goal,
                    reference_cost=float(env.distance(start, goal)),
                )

        extra = chain(extra, all_pairs())
    original = ((r, a.cache / "trajectories" / r["prepared_file"]) for r in rows)
    others = ((r, None) for r in chain(bank, extra))
    jobs = chain(original, others)
    folder = a.out / "trajectories" / ("bridge_map_first" if task == "bridge" else task)
    folder.mkdir(parents=True, exist_ok=True)
    attempts = 0
    with ProcessPoolExecutor(
        a.workers, initializer=initialize, initargs=(source, registry, blocked, held_times)
    ) as pool:
        while sum(remaining.values()):
            batch = []
            for row, cache in jobs:
                if cache is None:
                    row = dict(row, task=task, map_checkpoint=rows[0]["map_checkpoint"])
                    ctx = dict(rows[0]["context"])
                    if task == "bridge":
                        ctx["times"] = row["context"]["times"]
                    row["context"] = ctx
                identity = key(row)
                if identity in seen or identity in blocked or identity[1] in held_times:
                    continue
                if not any(k[0] == row["variant"] and v for k, v in remaining.items()):
                    continue
                if "reference_cost" in row and not remaining[bin_key(row)]:
                    continue
                seen.add(identity)
                batch.append((row, cache))
                if len(batch) >= max(32, 4 * a.workers):
                    break
            if not batch:
                break
            for (original_row, cache), (reason, result) in zip(
                batch, pool.map(certify, batch, chunksize=2)
            ):
                reasons[reason] += 1
                if result is None:
                    continue
                row, payload = result
                bucket = bin_key(row)
                if not remaining[bucket]:
                    continue
                name = f"{task}_{len(selected):05d}"
                row["trajectory_id"] = name
                if payload is None:
                    row["prepared_file"] = str(cache.resolve())
                else:
                    path = folder / (name + ".pt.zst")
                    path.write_bytes(payload)
                    row["prepared_file"] = str(path.relative_to(a.out / "trajectories"))
                remaining[bucket] -= 1
                selected.append(row)
            attempts += len(batch)
            atomic_json(
                a.out / (task + "_progress.json"),
                dict(accepted=len(selected), attempts=attempts, reasons=reasons),
            )
    if len(selected) != 10000 or Counter(bin_key(r) for r in selected) != targets:
        raise ValueError(f"{task}: insufficient certified replacements: {remaining}")
    assert len({key(r) for r in selected}) == 10000
    atomic_json(a.out / (task + "_rows.json"), selected)


def finish(a):
    tasks = ("blocks", "cube2", "puzzle8", "path", "bridge")
    rows = [r for t in tasks for r in read(a.out / (t + "_rows.json"))]
    assert len(rows) == len(set(map(key, rows))) == 50000
    assert all(r.get("certified_map_action") for r in rows)
    bridge = [r for r in rows if r["task"] == "bridge"]
    assert all(
        r["action_policy"] == "map_remaining_distance"
        and r["route_moves"] == len(r["reference_actions"])
        and r["route_cost"] >= r["reference_cost"]
        for r in bridge
    )
    original = read(a.cache / "dataset.json")["rows"]
    assert Counter((r["task"], bin_key(r)) for r in rows) == Counter(
        (r["task"], bin_key(r)) for r in original
    )
    atomic_json(a.out / "dataset.json", dict(rows=rows))
    atomic_json(
        a.out / "ready.json",
        dict(
            unique_queries=len(rows),
            by_task=Counter(r["task"] for r in rows),
            conflicts_checked_at_every_step=True,
            conflicting_training_steps=0,
            bridge=dict(
                by_variant=dict(Counter(r["variant"] for r in bridge)),
                environment_optimal=sum(r["environment_optimal"] for r in bridge),
                actual_total_cost=sum(r["route_cost"] for r in bridge),
                optimal_total_cost=sum(r["reference_cost"] for r in bridge),
            ),
            steps=sum(len(r["reference_actions"]) for r in rows),
            registry=str(a.cache / "registry.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    for arg in ("cache", "out", "pool", "sources"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    finish(a) if a.task == "finish" else prepare(a)
