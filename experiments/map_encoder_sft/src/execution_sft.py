"""Prepare matched-map trajectories, run full-parameter or LoRA SFT, and evaluate execution."""

import argparse
import hashlib
import io
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path
import numpy as np
import torch
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.sft.training import train
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.reader.batching import pseudo_timeline, timeline_maps, to_device
from grounded_llm.core.reader.memory import MapBatch, SUCCESSOR
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.execution_format import (
    ExecutionRoutes,
    LegalFirstConstraint,
    collate_map_readout,
    user_text,
    strict_control,
    reason_control,
    action_control,
    legal_action,
)
from grounded_llm.tasks.state_graph_sft import DISTANCE_RANK_HEADER, StateTask, prompt as graph_prompt
from grounded_llm.tasks.unified_relations import map_key, matched_step
from .three_stage import tokenizer_for, map_disabled

SOURCE = OUT = REG = None


def worker_init(source, out, registry):
    global SOURCE, OUT, REG
    SOURCE = Path(source)
    OUT = Path(out)
    REG = registry
    torch.set_num_threads(1)


def prepare_row(pair):
    import zstandard

    idx, row = pair
    target = OUT / "trajectories" / (row["prepared_file"] + ".zst")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        saved = torch.load(
            SOURCE / "trajectories" / row["prepared_file"], map_location="cpu", weights_only=False
        )
        steps = [matched_step(s, row, REG) for s in saved["map"]["steps"]]
        assert len(steps) == len(row["reference_actions"]) + 1 and steps[-1].done
        for step, action in zip(steps, row["reference_actions"]):
            assert action in step.candidate_actions
        buffer = io.BytesIO()
        torch.save({"steps": steps}, buffer)
        temp = target.with_suffix(".part")
        temp.write_bytes(zstandard.ZstdCompressor(level=1).compress(buffer.getvalue()))
        temp.replace(target)
    return idx, dict(row, prepared_file=row["prepared_file"] + ".zst")


def prepare(a):
    import multiprocessing as mp

    registry = json.loads(a.registry.read_text())
    rows = json.loads((a.source / "dataset.json").read_text())["rows"]
    assert len(rows) == 50000 and all(n == 10000 for n in Counter(r["task"] for r in rows).values())
    a.out.mkdir(parents=True, exist_ok=True)
    result = []
    start = time.time()
    evaluation = json.loads((a.source / "evaluation.json").read_text())
    train_queries = {
        (r["task"], str(r["start"]), str(r["goal"]), json.dumps(r["context"], sort_keys=True))
        for r in rows
    }
    assert not [
        r
        for r in evaluation
        if (r["task"], str(r["start"]), str(r["goal"]), json.dumps(r["context"], sort_keys=True))
        in train_queries
    ]
    atomic_json(a.out / "evaluation.json", evaluation)
    atomic_json(a.out / "registry.json", registry)
    atomic_json(
        a.out / "evaluation_ready.json",
        dict(source=str(a.source), evaluation=len(evaluation), exact_train_eval_query_overlap=0),
    )
    with mp.get_context("spawn").Pool(
        a.workers, initializer=worker_init, initargs=(str(a.source), str(a.out), registry)
    ) as pool:
        for i, row in pool.imap(prepare_row, enumerate(rows), chunksize=8):
            result.append(row)
            if len(result) % 100 == 0:
                atomic_json(
                    a.out / "progress.json",
                    dict(completed=len(result), total=len(rows), seconds=time.time() - start),
                )
    atomic_json(
        a.out / "dataset.json",
        dict(rows=result, source=str(a.source), tasks=dict(Counter(r["task"] for r in rows))),
    )
    atomic_json(a.out / "registry.json", registry)
    atomic_json(
        a.out / "ready.json",
        dict(
            source=str(a.source),
            registry=str(a.registry),
            trajectories=len(result),
            evaluation=len(evaluation),
            exact_train_eval_query_overlap=0,
            seconds=time.time() - start,
        ),
    )


def training(a):
    c = (
        json.loads((a.resume / "state.json").read_text())["config"]
        if a.resume
        else read_config(a.config)
    )
    teacher_digest = c.get("data", {}).get("shared_teacher_sha256")
    if teacher_digest is not None:
        manifest = a.data / "dataset.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != teacher_digest:
            raise ValueError("Selected teacher dataset differs from the shared comparison corpus")
    minimum_long = c.get("data", {}).get("minimum_long_exercises")
    if minimum_long is not None:
        rows = json.loads((a.data / "dataset.json").read_bytes())["rows"]
        actual = sum(24 <= len(row["states"]) - 1 <= 32 for row in rows)
        if actual < minimum_long:
            raise ValueError(f"Stage 3 long-route coverage is {actual}, requires {minimum_long}")
    if not a.resume:
        spec = c["baselines"]["execution"]
        if spec["interface"] and spec.get("stage") == "execution":
            parent = Path(spec["initialize_from"])
            saved = json.loads((parent / "state.json").read_text())["config"]
            c["map"] = saved["map"]
            if saved.get("map_tokens"):
                c["map_tokens"] = saved["map_tokens"]
        if int(os.environ.get("RANK", 0)) == 0:
            a.out.mkdir(parents=True, exist_ok=True)
            if (a.out / "config.json").exists():
                raise ValueError("Use a fresh output or --resume")
            atomic_json(a.out / "config.json", c)
    tok = tokenizer_for(a.model_path, c)
    data = ExecutionRoutes(a.data, c, tok)
    if c.get("execution_format", {}).get("task_only"):
        tasks = set(c["data"].get("tasks", ()))
        if len(tasks) != c["data"].get("task_count", 6) or {row["task"] for row in data.rows} != tasks:
            raise ValueError(
                "The task-only comparison requires its registered training split"
            )
    if len(data) != c.get("data", {}).get("samples_per_epoch", 50000):
        raise ValueError("Trajectory count differs from configured samples per epoch")
    collate_fn = (
        partial(collate_map_readout, pad_token_id=tok.pad_token_id)
        if c["baselines"]["execution"].get("map_readout")
        else None
    )
    train(
        c,
        "execution",
        a.model_path,
        data,
        a.out,
        pad_token_id=tok.pad_token_id,
        resume=a.resume,
        smoke_steps=a.smoke_steps,
        collate_fn=collate_fn,
    )


def rollout(a):
    from grounded_llm.tasks.sequence_ranking import ranking_prompt
    from .sequence_ranking import ItemBoundaryStop
    from transformers import StoppingCriteriaList

    torch.set_num_threads(2)
    if a.checkpoint:
        state = json.loads((a.checkpoint / "state.json").read_text())
        c, stage = state["config"], state["baseline"]
    else:
        c, stage = read_config(a.base_config), "execution"
    if getattr(a, "strip_empty_thinking", False):
        c = dict(c, chat_template=dict(c.get("chat_template", {}), strip_empty_thinking=True))
    tok = tokenizer_for(a.model_path, c)
    spec = c["baselines"][stage]
    interface = spec["interface"]
    format_spec = c.get("execution_format", {})
    task_only = format_spec.get("task_only", False)
    distance_ranking = format_spec.get("distance_ranking", False)
    report_map = interface and not task_only
    if a.base_config and (interface or not task_only or a.baseline):
        raise ValueError("Base-model execution uses the matching task-only text condition")
    if task_only and a.baseline:
        raise ValueError("Task-only SFT and base-model evaluations share model-controlled stopping")
    legal_first = c.get("execution_format", {}).get("legal_action_first", False)
    if report_map and a.output_limit is None:
        a.output_limit = c.get("execution_format", {}).get("output_limit")
        if a.output_limit is None:
            raise ValueError("Map rollout requires an output limit")
    model = (
        build(c, stage, a.model_path, training=False, checkpoint_path=a.checkpoint).cuda().eval()
    )
    data = json.loads((a.data / "evaluation_ready.json").read_text())
    original = Path(data["source"])
    registry = json.loads((a.data / "registry.json").read_text())
    records = json.loads((a.data / "evaluation.json").read_text())
    records = [r for i, r in enumerate(records) if i % a.shards == a.shard]

    def parser(text, limit, candidates):
        if report_map:
            control = action_control if a.control_rule == "action" else strict_control
            return control(text, limit, candidates, legal_first)
        control_text = text
        if distance_ranking and text.startswith(DISTANCE_RANK_HEADER):
            control_text = text.partition("\n")[2]
        choice, error = reason_control(control_text, candidates)
        if error and a.control_rule == "action":
            action, action_error = legal_action(text, candidates)
            if action_error is None:
                return action, None
        return choice, error

    if a.constrain_legal_ids and (
        not interface or not legal_first or a.output_limit != 1 or a.baseline or a.replay_strict
    ):
        raise ValueError("The legal ID constraint requires nearest-legal-action execution")
    constraints = {}
    prior = {}
    if a.replay_strict:
        if a.control_rule != "action" or a.baseline or a.condition != "normal":
            raise ValueError("Strict replay requires the matching execution condition")
        previous = [json.loads(line) for line in a.replay_strict.read_text().splitlines()]
        prior = {row["case"]: row for row in previous}
        if len(prior) != len(previous) or any(r["trajectory_id"] not in prior for r in records):
            raise ValueError("Strict replay has missing or duplicate case IDs")
    a.out.mkdir(parents=True, exist_ok=False)
    results = []
    scope = "Text only; all legal successors listed in the prompt"
    if interface:
        scope = (
            "All legal successors; matched L-infinity maps"
            if spec["real_map"]
            else "Deterministic slot vectors"
        )
    atomic_json(
        a.out / "protocol.json",
        dict(
            checkpoint=str(a.checkpoint) if a.checkpoint else None,
            base_config=a.base_config,
            baseline=a.baseline,
            condition=a.condition,
            tasks=len(records),
            action_budget=a.action_budget,
            shard=a.shard,
            shards=a.shards,
            limit=a.output_limit if report_map else None,
            map_scope=scope,
            terminal_policy="Environment termination for baseline; explicit goal-match+done for SFT; infeasible states fail in environment.",
        ),
    )
    protocol = json.loads((a.out / "protocol.json").read_text())
    protocol.update(
        control_rule=a.control_rule,
        replay_strict=str(a.replay_strict) if a.replay_strict else None,
        constrain_legal_ids=a.constrain_legal_ids,
    )
    if c.get("chat_template", {}).get("strip_empty_thinking"):
        protocol["chat_template"] = c["chat_template"]
    atomic_json(a.out / "protocol.json", protocol)

    def record_result(row, stream):
        results.append(row)
        stream.write(json.dumps(row) + "\n")
        stream.flush()
        atomic_json(
            a.out / "progress.json",
            dict(completed=len(results), total=len(records), observed=time.time()),
        )

    with (
        (a.out / "cases.jsonl").open("w") as stream,
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for record in records:
            old = prior.get(record["trajectory_id"])
            if old:
                last = old["turns"][-1] if old["turns"] else None
                if (
                    old["reason"] != "invalid_control"
                    or parser(last["answer"], a.output_limit, last["candidates"])[1]
                ):
                    record_result(old, stream)
                    continue
            if "exercise_graph" in record:
                from grounded_llm.tasks.exercise_graph import open_graph

                env = open_graph(a.data / record["exercise_graph"])
            else:
                env = StateTask(
                    record, Path(record.get("environment_root", original / record["task"]))
                )
            current = env.state(record["start"])
            goal = env.state(record["goal"])
            rng = np.random.default_rng(
                [
                    c["seed"],
                    int.from_bytes(
                        hashlib.sha256(record["trajectory_id"].encode()).digest()[:4], "little"
                    ),
                ]
            )
            history = []
            executed = []
            turns = []
            cost = 0.0
            reason = "budget"
            arrived = current == goal
            stopped = False
            seen = {current}
            revisits = 0
            map_history, map_ids = [], []
            for turn in range(a.action_budget + 1):
                # Blocks can become infeasible; oracle decides failure, never supplies an action.
                if record["task"] == "blocks" and not np.isfinite(env.distance(current, goal)):
                    reason = "unreachable"
                    break
                if a.baseline and current == goal:
                    reason = "arrived"
                    break
                step = env.make_step(current, goal)
                if "exercise_graph" not in record:
                    step = matched_step(step, record, registry)
                n = len(step.candidate_actions)
                if not n and not step.done:
                    reason = "dead_end"
                    break
                step = numbered_step(step, rng.permutation(n).tolist())
                order = rng.permutation(n + 2).tolist()
                batch = step.map_batch
                step = replace(
                    step,
                    map_batch=MapBatch(
                        *(
                            getattr(batch, k)[:, order]
                            for k in ["vectors", "roles", "candidate_ids", "valid"]
                        )
                    ),
                )
                if a.baseline:
                    output_limit = 1 if a.output_limit == 1 else None
                    if output_limit is None and record["task"] == "blocks":
                        output_limit = a.baseline_ranking_limit
                    messages = ranking_prompt(
                        record["task"],
                        n,
                        rng,
                        "test",
                        output_limit=output_limit,
                        legal_action=c.get("relations", {}).get("legal_action_first", False),
                    )
                else:
                    if report_map:
                        content = user_text(
                            record, env, step, executed, a.output_limit, not history, legal_first
                        )
                    else:
                        content = graph_prompt(
                            record["task"],
                            record,
                            step,
                            executed,
                            record["start"],
                            not history,
                            with_map=False,
                            distance_ranking=distance_ranking,
                        )
                    history.append(dict(role="user", content=content))
                    messages = history
                prefix = torch.tensor(
                    [chat_ids(tok, messages, add_generation_prompt=True)], device="cuda"
                )
                stopping = (
                    StoppingCriteriaList(
                        [ItemBoundaryStop(tok, prefix.shape[1], 1 if a.output_limit == 1 else 2)]
                    )
                    if a.baseline
                    else None
                )
                kwargs = dict(
                    max_new_tokens=(24 if a.baseline else (256 if distance_ranking or a.output_limit == 32 else 64)),
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                if a.constrain_legal_ids:
                    slots = step.map_batch
                    ids = tuple(
                        sorted(
                            slots.candidate_ids[slots.valid & (slots.roles == SUCCESSOR)].tolist()
                        )
                    )
                    if ids != tuple(range(1, n + 1)):
                        raise ValueError("Map candidate IDs do not match the numbered action list")
                    if ids not in constraints:
                        constraints[ids] = LegalFirstConstraint(tok, ids)
                    kwargs["prefix_allowed_tokens_fn"] = constraints[ids].for_prompt(
                        prefix.shape[1]
                    )
                if stopping is not None:
                    kwargs["stopping_criteria"] = stopping
                if interface and task_only:
                    map_history.append(step)
                    map_ids.extend([turn] * (prefix.shape[1] - len(map_ids)))
                    timeline = timeline_maps(map_history, map_ids)
                    if not spec["real_map"]:
                        timeline = pseudo_timeline(timeline)
                    kwargs["map_batch"] = to_device(timeline, "cuda")
                elif interface:
                    kwargs["map_batch"] = to_device(step.map_batch, "cuda")
                if c.get("map_tokens") and not a.baseline:
                    from grounded_llm.core.reader.batching import batch_maps
                    from grounded_llm.core.reader.memory import MapTimeline

                    map_history.append(step)
                    positions = (
                        (prefix == c["map_tokens"]["token_ids"][0])
                        .long()
                        .cumsum(1)
                        .sub(1)
                        .clamp_min(0)
                    )
                    timeline = MapTimeline(
                        batch_maps(map_history), positions.cpu(), (len(map_history),)
                    )
                    kwargs["map_batch"] = to_device(timeline, "cuda")
                if old and turn < len(old["turns"]):
                    saved = old["turns"][turn]
                    if (saved["current"], saved["candidates"], saved["at_goal"]) != (
                        str(current),
                        n,
                        step.done,
                    ):
                        raise ValueError(f"Strict replay diverged on {old['case']} turn {turn}")
                    text = saved["answer"]
                else:
                    with (
                        map_disabled(model)
                        if interface and a.condition == "map_off"
                        else __import__("contextlib").nullcontext()
                    ):
                        output = model.generate(
                            input_ids=prefix, attention_mask=torch.ones_like(prefix), **kwargs
                        )
                    text = tok.decode(
                        output[0, prefix.shape[1] :], skip_special_tokens=True
                    ).strip()
                if a.baseline:
                    tokens = text.split()
                    tokens = [x for x in tokens if x != "current"]
                    choice = (
                        int(tokens[0])
                        if tokens and tokens[0] in set(map(str, range(1, n + 1)))
                        else None
                    )
                    error = None if choice else "format"
                else:
                    choice, error = parser(text, a.output_limit, n)
                    history.append(dict(role="assistant", content=text))
                    if interface and task_only:
                        complete = chat_ids(tok, history, add_generation_prompt=False)
                        map_ids.extend([turn] * (len(complete) - len(map_ids)))
                turns.append(
                    dict(
                        current=str(current),
                        answer=text,
                        choice=choice,
                        error=error,
                        at_goal=step.done,
                        candidates=n,
                    )
                )
                if interface and not a.baseline and a.output_limit == 1 and not step.done:
                    from grounded_llm.tasks.execution_format import LEGAL_HEADER, FIRST_HEADER
                    from grounded_llm.tasks.sequence_ranking import distance_groups

                    header = LEGAL_HEADER if legal_first else FIRST_HEADER
                    line = text.splitlines()[0] if text else ""
                    item = (
                        line[len(header) : -1]
                        if line.startswith(header) and line.endswith(".")
                        else ""
                    )
                    groups = distance_groups(
                        [step.current_map_distance, *step.candidate_map_distances]
                    )
                    labels = ["current", *map(str, range(1, n + 1))]
                    best = min(groups[int(legal_first) :])
                    turns[-1]["first_hit"] = any(
                        item == labels[i] and groups[i] == best
                        for i in range(int(legal_first), n + 1)
                    )
                    if a.constrain_legal_ids:
                        turns[-1]["action_map_hit"] = choice is not None and bool(
                            groups[choice] == best
                        )
                        if choice is not None and record["task"] == "token_swapping":
                            child = step.candidate_destinations[choice - 1]
                            turns[-1]["action_shortest"] = bool(
                                env.distance(child, goal) + 1 == env.distance(current, goal)
                            )
                if error:
                    reason = "invalid_control"
                    break
                if choice is None:
                    stopped = True
                    reason = "model_done" if step.done else "premature_done"
                    break
                if turn == a.action_budget:
                    break
                physical, child = step.execute(choice)
                cost += next(
                    v for act, s, v in env.transitions(current) if act == physical and s == child
                )
                current = child
                executed.append(physical)
                arrived |= current == goal
                revisits += int(current in seen and current != goal)
                seen.add(current)
            row = dict(
                case=record["trajectory_id"],
                task=record["task"],
                cohort=record.get("cohort", "id"),
                arrived=arrived,
                final_at_goal=current == goal,
                correct_done=stopped and current == goal,
                reason=reason,
                steps=len(executed),
                cost=cost,
                reference_cost=record.get("reference_cost"),
                revisits=revisits,
                turns=turns,
            )
            record_result(row, stream)
    grouped = defaultdict(list)
    for row in results:
        for key in ["all", row["task"], row["cohort"] + "/" + row["task"]]:
            grouped[key].append(row)
    metrics = {
        key: dict(
            tasks=len(v),
            arrival=sum(x["arrived"] for x in v),
            completion=sum(x["correct_done"] for x in v),
            final_at_goal=sum(x["final_at_goal"] for x in v),
            optimal_arrival=sum(
                x["final_at_goal"]
                and x["reference_cost"] is not None
                and abs(x["cost"] - x["reference_cost"]) < 1e-6
                for x in v
            ),
            reasons=dict(Counter(x["reason"] for x in v)),
        )
        for key, v in grouped.items()
    }
    if interface and not a.baseline and a.output_limit == 1:
        for key, cases in grouped.items():
            hits = [t["first_hit"] for case in cases for t in case["turns"] if "first_hit" in t]
            metrics[key].update(first_hits=sum(hits), first_scored_turns=len(hits))
            if a.constrain_legal_ids:
                action_hits = [
                    t["action_map_hit"]
                    for case in cases
                    for t in case["turns"]
                    if "action_map_hit" in t
                ]
                shortest = [
                    t["action_shortest"]
                    for case in cases
                    for t in case["turns"]
                    if "action_shortest" in t
                ]
                metrics[key].update(
                    action_map_hits=sum(action_hits),
                    action_map_turns=len(action_hits),
                    shortest_actions=sum(shortest),
                    shortest_action_turns=len(shortest),
                )
    atomic_json(a.out / "metrics.json", metrics)


def main():
    p = argparse.ArgumentParser(__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--source", type=Path, required=True)
    q.add_argument("--registry", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--workers", type=int, default=12)
    q = sub.add_parser("train")
    q.add_argument("--data", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--config")
    q.add_argument("--model-path", required=True)
    q.add_argument("--resume", type=Path)
    q.add_argument("--smoke-steps", type=int)
    q = sub.add_parser("rollout")
    q.add_argument("--control-rule", choices=["strict", "action"], default="action")
    q.add_argument("--constrain-legal-ids", action="store_true")
    q.add_argument(
        "--strip-empty-thinking",
        action="store_true",
        help="Use the stable assistant prefix with Qwen3 no-thinking checkpoints",
    )
    q.add_argument(
        "--replay-strict",
        type=Path,
        help="Matching checkpoint and dev-set strict execution records",
    )
    for name in ("data", "out"):
        q.add_argument("--" + name, type=Path, required=True)
    source = q.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--base-config")
    q.add_argument("--model-path", required=True)
    q.add_argument("--output-limit", type=int, choices=[1, 32])
    q.add_argument("--baseline", action="store_true")
    q.add_argument("--baseline-ranking-limit", type=int, choices=[32])
    q.add_argument("--condition", choices=["normal", "map_off"], default="normal")
    q.add_argument("--action-budget", type=int, default=32)
    q.add_argument("--shard", type=int, default=0)
    q.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    {"prepare": prepare, "train": training, "rollout": rollout}[a.command](a)


if __name__ == "__main__":
    main()
