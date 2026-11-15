"""Puzzle8-only complete-state relation training with the established Qmap objective."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from grounded_llm.core.config import read_config
from grounded_llm.core.qmap.sampling import CoverageSampler, task_indices
from grounded_llm.core.qmap.metrics import pair_metrics, decisions, ranking_loss
from grounded_llm.tasks.puzzle8.environment import Puzzle8
from grounded_llm.tasks.puzzle8.data import build
from grounded_llm.tasks.puzzle8.model import QMap, MODEL_TYPE, soft_rank_loss
from grounded_llm.tasks.puzzle8.evaluate import evaluate, goal_normalized_rollouts
from grounded_llm.tasks.puzzle8.policy_audit import audit
from grounded_llm.tasks.puzzle8.data_sampling import DataMix
from grounded_llm.tasks.puzzle8.branch_data import BranchData
from grounded_llm.tasks.puzzle8.graph_data import GraphData
from .failure_sampling import FailureGraphData
from .checkpoint_audit import same_tasks, cycle_ranking
from grounded_llm.core.qmap.metrics import rollout
from .batch_parallel import BatchParallel


def normalized_cohorts(env, data, config):
    cohorts = {split: data[f'tasks_{split}'][task_indices(env, data, split,
                config['evaluation']['rollout_count'], config)] for split in ('validation', 'test')}
    rng = np.random.default_rng(20261028)
    cohorts['actual_goal_family'] = np.column_stack((rng.integers(1, env.size, 1024),
                                                     rng.integers(1, 1000, 1024)))
    return cohorts


def intermediate_stage(model, env, data, config, device, reference=None):
    """Fixed cohorts; only validation may guard selection, never test."""
    result = {}
    for split in ("validation", "test"):
        index = task_indices(env, data, split, config["evaluation"]["rollout_count"], config)
        values = rollout(model, env, data[f"tasks_{split}"][index], device,
                         config["evaluation"]["budget_multiplier"], return_tasks=True)["q"]
        if reference is not None:
            values["same_tasks"] = same_tasks(reference[split]["per_task"]["solved"],
                                              values["per_task"]["solved"])
        result[split] = values
    if config['evaluation'].get('goal_anchors'):
        result['goal_anchors'] = {str(goal):audit(model,env,device,goal=int(goal))[0]
                                  for goal in config['evaluation']['goal_anchors']}
    if config['evaluation'].get('goal_normalized'):
        result['goal_normalized'] = goal_normalized_rollouts(model, env, normalized_cohorts(env, data, config), device)
    return result


def canonical_rates(policy, intermediate, splits):
    rates = {'restoration': policy['within_budget_rate']}
    rates.update({f'anchor_{g}': a['within_budget_rate'] for g, a in intermediate['goal_anchors'].items()})
    for split in splits:
        rates.update({f'{split}_{kind}': a['solved'] / a['count']
                      for kind, a in intermediate['goal_normalized'][split]['by_blank_orbit'].items()
                      if a['count']})
    return rates


def train(env, config, data, out, device, source_commit, checkpoint=None, resume=False, parallel_devices=None):
    torch.manual_seed(config["seed"])
    options = config["training"]
    torch.set_num_threads(options["cpu_threads"])
    rng = np.random.default_rng(config["seed"] + 1)
    model = QMap(**config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
    refit = config.get('metric_refit')
    anchor_training = config.get('failure_sampling', {}).get('canonical_anchors')
    if anchor_training and (checkpoint is None or not config['evaluation'].get('goal_normalized')
                            or set(config['evaluation'].get('goal_anchors', [])) != set(anchor_training) - {0}):
        raise ValueError('Canonical refit requires original weights and normalized evaluation of every anchor')
    protected_queries = None
    holdout_policy = config.get('failure_sampling', {}).get('canonical_holdout_policy', 'canonical_equivalence')
    if holdout_policy not in ('canonical_equivalence', 'physical_relations'):
        raise ValueError('Unknown canonical holdout policy: '+str(holdout_policy))
    # GraphData always preserves the original physical train/held-out split.
    # Equivalence closure is a separate, stricter protocol and can remove most
    # short-distance canonical decisions; do not apply it implicitly when
    # reproducing the original physical-relation training protocol.
    if anchor_training and holdout_policy == 'canonical_equivalence':
        held = np.concatenate([*normalized_cohorts(env, data, config).values(),
                               data['pairs_validation'][:, :2], data['pairs_test'][:, :2]])
        protected_queries = np.unique(np.column_stack(env.goal_frame(held[:, 0], held[:, 1])), axis=0)
    parent = None
    start_step = 0
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        expected_model = dict(saved['config']['model'])
        refit = config.get('metric_refit')
        if refit and not resume:
            if refit != {'source_metric': expected_model['metric'], 'target_metric': config['model']['metric']}:
                raise ValueError('Metric refit is an explicit fresh optimization phase')
            expected_model['metric'] = config['model']['metric']
        if (saved.get("model_type") != MODEL_TYPE or saved["actions"] != list(env.actions)
                or expected_model != config["model"] or "repair_config" in saved):
            raise ValueError("Continuation must use a matching original-objective Q checkpoint")
        model.load_state_dict(saved["model"])
        if not refit or resume:
            optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = options["learning_rate"]
        parent = {"checkpoint": str(checkpoint), "source_commit": saved["source_commit"], "step": saved["step"]}
        if resume:
            if saved["config"] != config or "graph_sampler_state" not in saved:
                raise ValueError("Resume requires the original contract and complete sampler state")
            start_step = saved["continuation_step"]
            parent = saved["parent"]
    pairs, tasks = data["pairs_train"], data["tasks_train"]
    ps = CoverageSampler(pairs[:, 2], rng, len(pairs), .5)
    rs = CoverageSampler(data["parent_distances_train"], rng, len(tasks), .5)
    for sampler, batch in ((ps, options["batch_size"]), (rs, options["decision_batch_size"])):
        if checkpoint is None and options["steps"] * round(batch * .5) < sampler.broad_count:
            raise ValueError("Budget must cover every training relation and decision")
    mixture = (FailureGraphData(env, data, config["graph_data"], rng, out, config["failure_sampling"], protected_queries)
               if "failure_sampling" in config else
               GraphData(env, data, config["graph_data"], rng, out) if "graph_data" in config else
               BranchData(env, data, config["branch_data"], rng, out) if "branch_data" in config else
               DataMix(env, data, config["data_sampling"], rng) if "data_sampling" in config else None)
    if checkpoint is not None and isinstance(mixture, GraphData) and (resume or (not refit and not anchor_training)):
        if "graph_sampler_state" in saved:
            adjustable = {"fractions", "route_fraction", "hard_fraction", "edge_fraction"}
            if (config["seed"] != saved["config"]["seed"] or
                    {k: v for k, v in config["graph_data"].items() if k not in adjustable} !=
                    {k: v for k, v in saved["config"]["graph_data"].items() if k not in adjustable}):
                raise ValueError("Graph sampler recovery requires matching seed and data mixture")
            mixture.load_state_dict(saved["graph_sampler_state"])
        elif "graph_data" in saved["config"]:
            if any(config[k] != saved["config"][k] for k in ("seed", "graph_data")):
                raise ValueError("Legacy graph stream recovery requires matching seed and data mixture")
            mixture.resume_legacy_broad(saved["coverage"])
    target = config.get("continuation", {}).get("minimum_broad_passes")
    if target is not None:
        if not isinstance(mixture, GraphData):
            raise ValueError("Broad exposure budget requires joint graph data")
        _, _, count = mixture.counts(options["batch_size"])
        count -= round(count * mixture.options["edge_fraction"])
        pair_broad = count - round(count * mixture.options["route_fraction"])
        _, _, count = mixture.counts(options["decision_batch_size"])
        rank_broad = count - round(count * mixture.options["route_fraction"])
        if any(stream.draws + (options["steps"] - start_step) * per_step < target * stream.size
               for stream, per_step in ((mixture.gp, pair_broad), (mixture.gr, rank_broad))):
            raise ValueError("Continuation budget does not reach the requested actual broad exposure")
    features = torch.as_tensor(env.features(np.arange(env.size)), device=device)
    parallel = BatchParallel(model, features, parallel_devices) if parallel_devices else None
    encoded = None
    def q(ids):
        index = torch.as_tensor(ids, device=device, dtype=torch.long)
        return encoded[index] if encoded is not None else model.encode(features[index])
    idx = task_indices(env, data, "validation", config["evaluation"]["decision_count"], config)
    vt = data["tasks_validation"][idx]
    validation_pairs = data['pairs_validation']
    validation_children = data['child_distances_validation'][idx]
    if anchor_training:
        validation_pairs = np.column_stack((*env.goal_frame(validation_pairs[:, 0], validation_pairs[:, 1]),
                                            validation_pairs[:, 2]))
        vt = np.column_stack(env.goal_frame(vt[:, 0], vt[:, 1]))
        validation_children = env.distance(np.maximum(env.successors(vt[:, 0]), 0), vt[:, 1, None])

    def selection_value(policy, intermediate):
        if anchor_training:
            return -min(canonical_rates(policy, intermediate, ('validation',)).values())
        return -policy['within_budget']

    def validation_solved(intermediate):
        return (intermediate['goal_normalized']['validation']['solved'] if anchor_training
                else intermediate['validation']['solved'])

    best, best_step = float("inf"), 0
    elapsed_before = (json.loads((out / "progress.jsonl").read_text().splitlines()[-1])["seconds"]
                      if resume else 0.)
    started = time.monotonic()
    def save(step, path):
        pending = path.with_suffix(path.suffix + ".pending")
        torch.save({"model_type": MODEL_TYPE, "task": env.name, "actions": list(env.actions),
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": config, "source_commit": source_commit,
                    "step": (parent["step"] if parent else 0) + step, "continuation_step": step, "parent": parent,
                    **({"graph_sampler_state": mixture.state_dict()} if isinstance(mixture, GraphData) else {}),
                    "coverage": (mixture.report() if mixture is not None else
                                 {"pair_passes": ps.passes, "decision_passes": rs.passes})}, pending)
        pending.replace(path)
    initial_policy = initial_validation_mae = None
    monitor_reference = None
    reference = None
    if resume:
        resumed_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
        reference_saved = torch.load(parent["checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(reference_saved["model"])
    if parent is not None:
        initial_policy, state = audit(model, env, device, cohort=data["tasks_restoration"][:, 0])
        reference = state["within"].copy()
        if mixture is not None and not resume:
            mixture.refresh(state["hard_parents"])
            if isinstance(mixture, FailureGraphData):
                mixture.mine(model, features, state)
        initial_validation_mae = pair_metrics(model, env, validation_pairs, device)["mae"]
        if isinstance(mixture, GraphData):
            monitor_reference = intermediate_stage(model, env, data, config, device)
        best = selection_value(initial_policy, monitor_reference)
        minimum_middle = config["continuation"].get("minimum_validation_intermediate_solved")
        if minimum_middle is not None and validation_solved(monitor_reference) < minimum_middle:
            best = float("inf")
        if not resume:
            save(0, out / "best.pt")
        print(json.dumps({"initial_policy": initial_policy, "initial_validation_mae": initial_validation_mae}), flush=True)
    if resume:
        best_saved = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_saved["model"])
        best_policy, _ = audit(model, env, device)
        kept_middle = intermediate_stage(model, env, data, config, device) if anchor_training else None
        best, best_step = selection_value(best_policy, kept_middle), best_saved["continuation_step"]
        minimum_middle = config.get("continuation", {}).get("minimum_validation_intermediate_solved")
        if minimum_middle is not None:
            if kept_middle is None:
                kept_middle = intermediate_stage(model, env, data, config, device)
            if validation_solved(kept_middle) < minimum_middle:
                best = float("inf")
        model.load_state_dict(resumed_model)
        print(json.dumps({"resumed_step": start_step, "best_step": best_step,
                          "preserved_best_solved": -best}), flush=True)
    with (out / "progress.jsonl").open("a" if resume else "w") as log:
        for step in range(start_step + 1, options["steps"] + 1):
            update_started = time.monotonic()
            model.train()
            # Reuse the same deterministic MLP result for repeated state IDs.
            # Losses, reductions, labels and gradients are otherwise unchanged.
            encoded = model.encode(features) if options.get("reuse_state_encodings", False) and parallel is None else None
            rows = (pairs[ps.draw(options["batch_size"])] if mixture is None
                    else mixture.pairs(options["batch_size"]))
            if parallel is None:
                pair_loss = F.smooth_l1_loss(model.distance(q(rows[:, 0]), q(rows[:, 1])),
                                            torch.as_tensor(rows[:, 2], device=device, dtype=torch.float32))
            if mixture is None:
                sampled = rs.draw(options["decision_batch_size"])
                batch_tasks, children, labels = tasks[sampled], data["children_train"][sampled], data["child_distances_train"][sampled]
            else:
                batch_tasks, children, labels = mixture.tasks(options["decision_batch_size"])
            if parallel is None:
                valid = torch.as_tensor(children >= 0, device=device)
                scores = model.distance(q(np.maximum(children, 0)), q(batch_tasks[:, 1])[:, None])
                truth = torch.as_tensor(labels, device=device)
                rank_loss = soft_rank_loss(scores, truth, valid, options["rank_temperature"])
                loss = pair_loss + options["rank_weight"] * rank_loss
                prepared_at = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            else:
                prepared_at = time.monotonic()
                pair_loss, rank_loss = parallel.update(rows, batch_tasks, children, labels, optimizer,
                                                       options["rank_weight"], options["rank_temperature"])
            encoded = None
            if step <= start_step + 5:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                elapsed = max(time.monotonic() - update_started, 1e-9)
                print(json.dumps({"update_timing": {"step": step, "seconds": elapsed,
                    "sampling_and_forward_seconds": prepared_at - update_started if parallel is None else None,
                    "sampling_seconds": prepared_at - update_started if parallel is not None else None,
                    "replicas": len(parallel.models) if parallel is not None else 1,
                    "pairs_per_second": options["batch_size"] / elapsed,
                    "full_candidate_decisions_per_second": options["decision_batch_size"] / elapsed,
                    "scope": "real mixed sampling, encoding, labels, backward and Adam; excludes stage evaluation"}}), flush=True)
            refresh_every = config.get("failure_sampling", {}).get("refresh_every", 0)
            if (isinstance(mixture, FailureGraphData) and refresh_every and step % refresh_every == 0
                    and step % options["eval_every"] != 0 and step != options["steps"]):
                model.eval()
                _, refresh_state = audit(model, env, device)
                mixture.refresh(refresh_state["hard_parents"])
                mixture.mine(model, features, refresh_state)
            if step == start_step + 1 or step % options["eval_every"] == 0 or step == options["steps"]:
                model.eval()
                pm = pair_metrics(model, env, validation_pairs, device)
                rank = ranking_loss(model, env, vt, validation_children,
                                     device, options["rank_temperature"])
                score = pm["huber"] + options["rank_weight"] * rank
                eligible = min(ps.passes, rs.passes) >= 1
                selection_score = score
                policy = None
                intermediate = None
                if parent is not None:
                    policy, state = audit(model, env, device, reference=reference, cohort=data["tasks_restoration"][:, 0])
                    if mixture is not None:
                        mixture.refresh(state["hard_parents"])
                        if isinstance(mixture, FailureGraphData):
                            mixture.mine(model, features, state)
                    eligible = pm["mae"] <= initial_validation_mae + config["continuation"]["maximum_validation_mae_increase"]
                    minimum_restore = config["continuation"].get("minimum_full_state_restoration_solved")
                    if minimum_restore is not None:
                        eligible = eligible and policy["within_budget"] >= minimum_restore
                if isinstance(mixture, GraphData):
                    intermediate = intermediate_stage(model, env, data, config, device, monitor_reference)
                    minimum_middle = config.get("continuation", {}).get("minimum_validation_intermediate_solved")
                    if minimum_middle is not None:
                        eligible = eligible and validation_solved(intermediate) >= minimum_middle
                if parent is not None:
                    selection_score = selection_value(policy, intermediate)
                if eligible and selection_score < best:
                    best, best_step = selection_score, step
                    save(step, out / "best.pt")
                record = {"step": step, "seconds": round(elapsed_before + time.monotonic() - started, 2),
                          "distance_loss": float(pair_loss.detach()), "rank_loss": float(rank_loss.detach()),
                          "validation_mae": pm["mae"], "validation_objective": score,
                          "validation_shortest_action_rate": decisions(model, env, vt, device)["q"]["shortest_action_rate"],
                          "pair_passes": ps.passes, "decision_passes": rs.passes,
                          "selection_eligible": eligible, "best_step": best_step}
                if parent is not None:
                    record.update(policy=policy, sampling=mixture.report() if mixture is not None else None)
                    if mixture is not None:
                        record.update(pair_passes=mixture.ps.passes, decision_passes=mixture.rs.passes)
                if isinstance(mixture, GraphData):
                    record["intermediate"] = intermediate
                    if anchor_training:
                        record['canonical_rates'] = canonical_rates(policy, intermediate, ('validation',))
                    record["validation_pairs_by_distance"] = pm["by_distance"]
                    # Compact stage outcomes survive later last.pt overwrites.
                    # All candidates and basin sizes live in a separate result.
                    stage = out / "stages" / f"step_{step:06d}"
                    stage.mkdir(parents=True, exist_ok=True)
                    (stage / "cycle_rankings.json").write_text(json.dumps(cycle_ranking(env, state)) + "\n")
                    if isinstance(mixture, FailureGraphData):
                        save(step, stage / "checkpoint.pt")
                    save(step, out / "last.pt")
                log.write(json.dumps(record) + "\n"); log.flush()
                print(json.dumps(record), flush=True)
    if parallel is not None:
        parallel.close()
    save(step, out / "last.pt")
    saved = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    summary = {"task": env.name, "source_commit": source_commit, "best_step": best_step,
               "last_step": step, "training_seconds": round(elapsed_before + time.monotonic() - started, 2),
               "selection": ("worst canonical anchor and normalized validation orbit, subject to validation guards"
                             if anchor_training else "all-state restoration subject to validation MAE and configured validation intermediate success guards"
                             if parent else "heldout intermediate goal distance Huber + full soft rank cross entropy after one coverage pass"),
               "parent": parent, "initial_policy": initial_policy,
               "best_model_training_coverage": saved["coverage"],
               "last_model_training_coverage": (mixture.report() if mixture is not None else
                                                 {"pair_passes": ps.passes, "decision_passes": rs.passes}),
               "torch_version": torch.__version__, "numpy_version": np.__version__,
               "final": evaluate(model, env, data, config, device)}
    if parent is not None:
        summary["all_state_policy"], _ = audit(model, env, device, reference=reference, cohort=data["tasks_restoration"][:, 0])
    if anchor_training:
        intermediate = intermediate_stage(model, env, data, config, device)
        rates = canonical_rates(summary['all_state_policy'], intermediate, ('validation', 'test', 'actual_goal_family'))
        minimum = config['metric_refit_acceptance']['minimum_arrival_rate']
        summary['normalized_acceptance'] = dict(rates=rates, minimum=minimum,
            passed=all(rate >= minimum for rate in rates.values()), results=intermediate)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--devices", nargs="+", help="Optional replicas splitting the same global relation batches; first must match --device")
    parser.add_argument("--prepared-run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--full-distance-table", type=Path)
    parser.add_argument("--resume-run", action="store_true", help="Append to an interrupted run from its last published complete checkpoint")
    args = parser.parse_args()
    config = read_config(args.config)
    if config["task"] != "puzzle8":
        raise ValueError("Puzzle8 trainer requires its own task contract")
    if args.resume_run:
        if read_config(args.out / "config.json") != config:
            raise ValueError("Resume must preserve the original run contract")
        if args.checkpoint is not None:
            raise ValueError("--resume-run uses the existing run's last.pt")
        args.checkpoint = args.out / "last.pt"
        rows = [json.loads(line) for line in (args.out / "progress.jsonl").read_text().splitlines() if line]
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if rows[-1]["step"] != saved["continuation_step"]:
            raise ValueError("Progress and last checkpoint disagree; inspect interrupted publication before resuming")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    env = Puzzle8()
    if args.prepared_run is None:
        data, summary = build(env, config, args.out)
    else:
        parent_config = read_config(args.prepared_run / "config.json")
        expected_model=dict(parent_config['model'])
        if config.get('metric_refit'):
            expected_model['metric']=config['metric_refit']['target_metric']
        if any(config[k] != parent_config[k] for k in ("task", "rules", "data")) or config['model']!=expected_model:
            raise ValueError("Prepared labels must match the base contract")
        oracle = np.load(args.prepared_run / "oracle.npz")
        env.tables = oracle["distances"]
        env.goal_columns = {int(g): i for i, g in enumerate(oracle["goals"])}
        data = dict(np.load(args.prepared_run / "data.npz"))
        summary = {"prepared_run": str(args.prepared_run)}
    if args.full_distance_table is not None:
        oracle_summary = json.loads((args.full_distance_table.parent / "summary.json").read_text())
        if not oracle_summary["complete"] or oracle_summary["shape"] != [env.size, env.size]:
            raise ValueError("The full source-goal oracle is incomplete or mismatched")
        env.full_distances = np.load(args.full_distance_table, mmap_mode="r")
        (args.out / "full_oracle_source.json").write_text(json.dumps({"path": str(args.full_distance_table),
                  "summary": oracle_summary}, indent=2) + "\n")
    print(json.dumps({"data": summary}), flush=True)
    train(env, config, data, args.out, args.device, args.source_commit, args.checkpoint, args.resume_run, args.devices)


if __name__ == "__main__":
    main()
