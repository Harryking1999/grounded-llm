"""Frozen main-experiment questions and physical replay for the one-shot text comparison."""

from collections import Counter, defaultdict
from functools import cache
import hashlib
import json
from pathlib import Path
import re

from grounded_llm.tasks.blocks import rules as blocks
from grounded_llm.tasks.bridge.text import environment as bridge_environment
from grounded_llm.tasks.cube2 import text as cube
from grounded_llm.tasks.game24 import text as arithmetic
from grounded_llm.tasks.path.environment import environment_from_suite
from grounded_llm.tasks.puzzle8.environment import Puzzle8
from grounded_llm.tasks.puzzle8.rules import render as puzzle_board
from grounded_llm.tasks.rush_hour.text import environment as rush_environment
from grounded_llm.tasks.text import parse, section_text
from grounded_llm.tasks.token_swapping.text import env as token_environment


TASKS = {
    "blocks": 125, "cube2": 125, "path": 125, "bridge": 125,
    "rush_hour": 250, "game24": 250, "puzzle8": 125, "token_swapping": 250,
}
ACTION_LIMIT = 32
BUDGETS = (5_000, 10_000, 20_000, 40_000, 80_000)


@cache
def output_contract(task):
    return section_text(task, "SOTA 组／32B 组")


def arithmetic_steps(row):
    return len(row["start"]) - len(row["goal"])


def prompt(row):
    task = row["task"]
    body = row["initial_text"].strip()
    contract = output_contract(task)
    cap_line = f"Use at most {ACTION_LIMIT} actions."
    if task == "bridge":
        body = body.replace(" A local candidate is the listed group of person IDs.", "")
    limit = "" if cap_line in body else cap_line
    if task == "game24":
        steps = arithmetic_steps(row)
        unit = "operation" if steps == 1 else "operations"
        limit = f'{limit}\nA plan marked "solved" must contain exactly {steps} arithmetic {unit}.'
        contract = contract.replace("an array of exactly three arrays [i, op, j]",
                                    "an array of [i, op, j] arrays")
    return "\n\n".join(part for part in (body, limit, contract) if part)


@cache
def puzzle_environment():
    return Puzzle8()


@cache
def path_environment(topology):
    neighbors = {}
    for line in topology.splitlines():
        node, rest = line.split(": ")
        neighbors[node] = list(map(int, rest.split(", ")))
    graph = environment_from_suite({"cases": [{"node_count": len(neighbors), "neighbors": neighbors}]})
    return graph, {tuple(edge): i for i, edge in enumerate(graph.actions.tolist())}


def path_topology(text):
    return text.split("Neighbors:\n", 1)[1].split("\n\nInitial node:", 1)[0]


def path_step(graph, action_ids, state, action):
    if (not isinstance(action, dict) or set(action) != {"from", "to"}
            or any(type(x) is not int for x in action.values()) or action["from"] != state):
        raise ValueError("Expected the current node and a destination integer")
    action_id = action_ids.get((state, action["to"]), -1)
    return graph.execute(state, action_id), 1


def physical_case(row):
    task, start, goal = row["task"], row["start"], row["goal"]
    context = row["context"]
    if task == "blocks":
        return int(start), int(goal), lambda s, a: (blocks.apply(s, a), 1)
    if task == "cube2":
        return int(start), int(goal), lambda s, a: (cube.step(s, a), 1)
    if task == "path":
        graph, action_ids = path_environment(path_topology(row["initial_text"]))
        return int(start), int(goal), lambda s, a: path_step(graph, action_ids, s, a)
    if task == "bridge":
        env = bridge_environment(tuple(context["times"]))
        return int(start), int(goal), env.apply
    if task == "puzzle8":
        env = puzzle_environment()
        return int(start), int(goal), lambda s, a: (env.step(s, a), 1)
    if task == "rush_hour":
        return tuple(start), tuple(goal), rush_environment(context["board"]).apply
    if task == "token_swapping":
        env = token_environment({"initial": start, "edges": context["edges"]})
        return tuple(start), tuple(goal), env.apply
    if task == "game24":
        env = arithmetic.ENV
        return env.canonical(start), env.canonical(goal), lambda s, a: arithmetic.step(row, s, a)
    raise ValueError(f"Unsupported task {task}")


def judge(case, raw):
    output, strict = parse(raw)
    verdict = {"solved": False, "contract_pass": False, "strict_json": strict}
    if not isinstance(output, dict) or not isinstance(output.get("actions"), list):
        return dict(verdict, failure="parse_error")
    actions = output["actions"]
    if len(actions) > ACTION_LIMIT:
        return dict(verdict, failure="action_limit", plan_length=len(actions))
    state, goal, step = physical_case(case)
    cost = 0
    for i, action in enumerate(actions):
        try:
            state, tariff = step(state, action)
            cost += tariff
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return dict(verdict, failure="illegal_action", first_illegal_index=i, illegal_detail=str(exc))
    arrived = state == goal
    status_correct = output.get("final_status") == ("solved" if arrived else "unsolved")
    passed = arrived and strict and status_correct
    failure = None if passed else "unsolved" if not arrived else "format_or_status"
    return dict(verdict, solved=arrived, contract_pass=passed, status_correct=status_correct,
                failure=failure, plan_length=len(actions), cost=cost)


def reference_plan(row):
    result = []
    for action in row["reference_actions"]:
        if row["task"] == "blocks":
            fields = map(int, re.fullmatch(r"remove\((\d+),(\d+),(\d+)\)", action).groups())
            action = dict(zip(("shape_id", "row", "col"), fields))
        elif row["task"] == "path":
            fields = map(int, re.fullmatch(r"move\((\d+),(\d+)\)", action).groups())
            action = dict(zip(("from", "to"), fields))
        elif row["task"] in ("bridge", "rush_hour", "token_swapping", "game24"):
            action = json.loads(action)
        result.append(action)
    return result


def check_visible_states(row):
    text = row["initial_text"]
    task, start, goal = row["task"], row["start"], row["goal"]
    if task == "rush_hour":
        env = rush_environment(row["context"]["board"])
        for label, state in (("Initial board, top row first:", start), ("Goal board:", goal)):
            assert label + "\n" + "\n".join(env.render(state)) in text
    elif task == "puzzle8":
        env = puzzle_environment()
        for label, state in (("Initial board:", start), ("Goal board:", goal)):
            assert label + "\n" + puzzle_board(tuple(map(int, env.positions[int(state)]))) in text
    elif task == "path":
        assert text.endswith(f"Initial node: {start}\nGoal node: {goal}")
    elif task == "cube2":
        assert f"Initial cube state:\n{cube.render(int(start))}\n\nGoal cube state:\n{cube.render(int(goal))}" in text


def prepare(source, preview):
    rows = json.loads(Path(source).read_bytes())
    if Counter(row["task"] for row in rows) != TASKS or len({row["trajectory_id"] for row in rows}) != 1375:
        raise ValueError("Frozen question IDs or denominators changed")
    cases = []
    for row in rows:
        check_visible_states(row)
        plan = reference_plan(row)
        answer = json.dumps({"actions": plan, "final_status": "solved"})
        verdict = judge(row, answer)
        if not verdict["contract_pass"] or verdict["cost"] != row["reference_cost"]:
            raise ValueError(f"Reference did not replay at the frozen cost for {row['trajectory_id']}: {verdict}")
        case = {key: row[key] for key in ("task", "start", "goal", "context", "initial_text")}
        case.update(id=row["trajectory_id"], stratum=row["variant"], prompt=prompt(row))
        if case["prompt"].count(f"Use at most {ACTION_LIMIT} actions.") != 1:
            raise ValueError(f"Inconsistent action cap for {case['id']}")
        cases.append(case)
    prompt_by_id = {case["id"]: case["prompt"] for case in cases}
    for sample in json.loads(Path(preview).read_bytes()):
        if prompt_by_id[sample["trajectory_id"]] != sample["prompt"]:
            raise ValueError(f"Approved prompt differs for {sample['trajectory_id']}")
    return cases


def select_proportional_subset(cases, source, per_task, seed):
    """Apportion by original variant, then spread picks across solution lengths."""
    shortest = {r["trajectory_id"]: r["shortest_moves"] for r in json.loads(Path(source).read_bytes())}
    groups = defaultdict(lambda: defaultdict(list))
    for case in cases:
        groups[case["task"]][case["stratum"]].append(case["id"])
    selected = set()
    for task, strata in groups.items():
        count = sum(map(len, strata.values()))
        if not 0 < per_task <= count:
            raise ValueError(f"Cannot select {per_task} cases from {task}: {count} available")
        allocation, remainder = {}, {}
        for stratum, ids in strata.items():
            allocation[stratum], remainder[stratum] = divmod(per_task * len(ids), count)
        priority = sorted(strata, key=lambda name: (-remainder[name], -len(strata[name]), name))
        for stratum in priority[:per_task - sum(allocation.values())]:
            allocation[stratum] += 1
        for stratum, ids in strata.items():
            quota = allocation[stratum]
            if quota == len(ids):
                selected.update(ids)
                continue
            ordered = sorted(ids, key=lambda cid: (shortest[cid], hashlib.sha256(f"{seed}:{cid}".encode()).digest()))
            for i in range(quota):
                midpoint = ((2 * i + 1) * len(ordered)) // (2 * quota)
                selected.add(ordered[midpoint])
    subset = [case for case in cases if case["id"] in selected]
    if len(subset) != per_task * len(groups):
        raise ValueError("Subset did not match the authorized task counts")
    return subset
