"""Train the shared state MLP using distance and full candidate soft ranking."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from grounded_llm.core.config import read_config
from grounded_llm.core.qmap.model import StateEncoder
from grounded_llm.tasks.blocks.sampling import strata
from grounded_llm.core.qmap.model import soft_rank_loss
from grounded_llm.core.files import atomic_save
from grounded_llm.core.qmap.sampling import draw, StratifiedEpochSampler
from grounded_llm.tasks.path.environment import environment_from_suite

from grounded_llm.tasks.path.data import prepare
from grounded_llm.tasks.path.evaluate import (
    candidate_scores, distance_table, final_metrics, rank_objective, relation_metrics, route_metrics,
)


def wrong_training_decisions(predicted, data):
    tasks = data['train_tasks']
    scores, _ = candidate_scores(predicted, data['children'], tasks)
    truth, _ = candidate_scores(data['distances'], data['children'], tasks)
    picked = scores.argmin(axis=1)
    return np.flatnonzero(truth[np.arange(len(tasks)), picked] > truth.min(axis=1))


def misordered_training_decisions(predicted, data):
    tasks = data['train_tasks']
    scores, valid = candidate_scores(predicted, data['children'], tasks)
    truth, _ = candidate_scores(data['distances'], data['children'], tasks)
    comparable = valid[:, :, None] & valid[:, None, :] & (truth[:, :, None] < truth[:, None, :])
    wrong = comparable & (scores[:, :, None] >= scores[:, None, :])
    return np.flatnonzero(wrong.any(axis=(1, 2)))


def adjacent_training_decisions(data, depths):
    tasks = data['train_tasks']
    truth = data['distances']
    lookup = np.full(truth.shape, -1, dtype=np.int64)
    lookup[tuple(tasks.T)] = np.arange(len(tasks))
    selected = np.flatnonzero(np.isin(truth[tuple(tasks.T)], depths))
    current, goals = tasks[selected].T
    children = data['children'][current]
    safe = np.maximum(children, 0)
    next_rows = lookup[safe, goals[:, None]]
    teacher = ((children >= 0) & (next_rows >= 0) &
               (truth[safe, goals[:, None]] == truth[current, goals][:, None] - 1))
    parent_ids, slots = np.nonzero(teacher)
    return np.column_stack((selected[parent_ids], next_rows[parent_ids, slots]))


def hard_training_chains(data, predicted, focus_depths, rng, horizon):
    tasks, children, truth = (data[key] for key in ('train_tasks', 'children', 'distances'))
    depth = truth[tuple(tasks.T)]
    pools = [np.flatnonzero(depth == value) for value in focus_depths]
    picked = np.concatenate([rng.choice(pool, min(len(pool), 1024), replace=False) for pool in pools])
    starts, goals = tasks[picked].T
    current = starts.copy()
    for _ in range(horizon):
        active = np.flatnonzero(current != goals)
        if not len(active):
            break
        batch = np.column_stack((current[active], goals[active]))
        scores, _ = candidate_scores(predicted, children, batch)
        current[active] = children[current[active], scores.argmin(axis=1)]
    lookup = np.full(truth.shape, -1, dtype=np.int32)
    lookup[tuple(tasks.T)] = np.arange(len(tasks))
    chains = []
    for index in np.flatnonzero(current != goals):
        state, goal = starts[index], goals[index]
        chain = []
        while state != goal:
            task = lookup[state, goal]
            if task < 0:
                break
            chain.append(task)
            next_states = children[state]
            choices = next_states[(next_states >= 0) & (truth[np.maximum(next_states, 0), goal] == truth[state, goal] - 1)]
            safe = choices[(choices == goal) | (lookup[choices, goal] >= 0)]
            if not len(safe):
                break
            state = rng.choice(safe)
        if len(chain) >= 2:
            chains.append(np.asarray(chain))
    return chains


def train(config, out, source_commit, device="cpu", resume_run=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    env = environment_from_suite(read_config(Path(config["graph_suite"])))
    data = prepare(env.adjacency, config)
    np.savez_compressed(out / "data.npz", **data, actions=env.actions)
    options, spec = config["training"], config["model"]
    torch.set_num_threads(options["cpu_threads"])
    torch.manual_seed(options["seed"])
    size = len(env.adjacency)
    cap = int(data["distances"].max())
    model = StateEncoder(spec["state_dim"], spec["encoder_hidden_dim"], cap,
                         spec["metric"], input_dim=size).to(device)
    parent = None
    recovery = None
    if resume_run is not None:
        resume_run = Path(resume_run)
        recovery = torch.load(resume_run/'last.pt',map_location=device,weights_only=False)
        required = {'cuda_rng','pair_draws','rank_draws','focus_rng','best_key','best_step','chains'}
        if not required.issubset(recovery):
            raise ValueError('This checkpoint predates complete sampling-state recovery; use an explicit new phase')
        if recovery['config'] != config or not np.array_equal(recovery['adjacency'].cpu().numpy(),env.adjacency):
            raise ValueError('Interrupted-run recovery must preserve the complete graph and configuration')
        model.load_state_dict(recovery['model'])
    elif config.get('initialize_from'):
        parent = torch.load(config['initialize_from'], map_location=device, weights_only=False)
        if (parent['model_type'] != 'state_q_path' or
                not np.array_equal(parent['adjacency'].cpu().numpy(), env.adjacency)):
            raise ValueError('Warm start requires exactly the same graph and pure-Q encoder')
        if parent['config']['model']['metric'] != spec['metric'] and not config.get('metric_refit'):
            raise ValueError('Changing the fixed readout requires explicit metric_refit')
        projection = config.get('metric_refit', {}).get('initialize_projection', 'parent')
        if projection not in ('parent', 'fresh'):
            raise ValueError('Unknown coordinate projection initialization')
        weights = parent['model']
        if projection == 'fresh':
            weights = dict(weights, **{name: value for name, value in model.state_dict().items()
                                       if name.startswith('network.4.')})
        model.load_state_dict(weights)
    features = torch.eye(size, device=device)
    pairs = torch.as_tensor(data["train_pairs"], dtype=torch.long, device=device)
    groups = [(ids.to(device), weight) for ids, weight in strata(pairs)]
    point_depths = options.get('focus_point_depths', [])
    point_fraction = float(options.get('focus_point_fraction', 0))
    hard_point_fraction = float(options.get('focus_point_underestimate_fraction', 0))
    if not 0 <= point_fraction < 1 or bool(point_fraction) != bool(point_depths):
        raise ValueError('Point-distance focus needs a fraction in (0, 1) and explicit depths')
    if not 0 <= hard_point_fraction <= point_fraction:
        raise ValueError('Hard distance sampling must fit inside the focused point quota')
    point_pools = []
    if point_fraction:
        point_pools = [(pairs[:, 2] == depth).nonzero(as_tuple=True)[0] for depth in point_depths]
        if any(not len(pool) for pool in point_pools):
            raise ValueError('A targeted distance has no training pairs')
        groups = ([(ids, weight * (1 - point_fraction)) for ids, weight in groups]
                  + [(pool, (point_fraction - hard_point_fraction) / len(point_pools))
                     for pool in point_pools])
    tasks = torch.as_tensor(data["train_tasks"], dtype=torch.long, device=device)
    sampling_mode = options.get('sampling_mode','original_strata')
    if sampling_mode not in ('original_strata','uniform_relation_epochs'):
        raise ValueError('Unknown physical-relation sampling mode')
    order_fraction = float(options.get('full_order_replay_fraction', 0))
    if not 0 <= order_fraction < 1 or (order_fraction and sampling_mode != 'uniform_relation_epochs'):
        raise ValueError('Complete ordering replay must preserve broad uniform relation epochs')
    order_quota = round(options['listwise_batch_size'] * order_fraction)
    coupled_fraction = float(options.get('full_order_point_fraction', 0))
    if not 0 <= coupled_fraction < 1 or (coupled_fraction and not order_quota):
        raise ValueError('Coupled points require complete ordering replay')
    coupled_count = int(options['batch_size'] * coupled_fraction) // (data['children'].shape[1] + 1)
    if coupled_fraction and not coupled_count:
        raise ValueError('Coupled point quota cannot fit a complete branch')
    if coupled_count:
        pair_index = np.full(data['distances'].shape, -1, dtype=np.int64)
        pair_index[tuple(data['train_pairs'][:, :2].T)] = np.arange(len(pairs))
    teacher_depths = options.get('paired_teacher_depths', [])
    teacher_quota = min(order_quota // 4, coupled_count // 2) if teacher_depths else 0
    if teacher_depths and not teacher_quota:
        raise ValueError('Adjacent teacher replay needs a point and ranking quota')
    teacher_pairs = adjacent_training_decisions(data, teacher_depths) if teacher_quota else np.empty((0, 2), dtype=np.int64)
    if teacher_quota and len(teacher_pairs) < teacher_quota:
        raise ValueError('Insufficient complete adjacent training decisions')
    epoch_rng = np.random.default_rng(options['seed']+173)
    point_epoch = rank_epoch = None
    if sampling_mode == 'uniform_relation_epochs':
        if any(options.get(key,0) for key in ['focus_point_fraction','wrong_decision_fraction',
                                             'focus_decision_fraction','focus_path_fraction']):
            raise ValueError('Uniform epochs cannot silently mix targeted replacement draws')
        point_epoch = StratifiedEpochSampler(np.zeros(len(pairs),dtype=np.int64),epoch_rng)
        rank_epoch = StratifiedEpochSampler(np.zeros(len(tasks),dtype=np.int64),epoch_rng)
    children = torch.as_tensor(data["children"], dtype=torch.long, device=device)
    truth = torch.as_tensor(data["distances"], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
    pair_draws = torch.zeros(len(pairs),dtype=torch.int64,device=device)
    rank_draws = torch.zeros(len(tasks),dtype=torch.int64,device=device)
    starting_step = 0
    if recovery is not None:
        optimizer.load_state_dict(recovery['optimizer'])
        pair_draws.copy_(recovery['pair_draws'].to(device))
        rank_draws.copy_(recovery['rank_draws'].to(device))
        starting_step = recovery['step']
    initial_distances = distance_table(model, features)
    initial = final_metrics(initial_distances, data, config)
    order_errors = misordered_training_decisions(initial_distances, data) if order_quota else []
    teacher_errors = teacher_pairs[np.isin(teacher_pairs, order_errors).any(axis=1)]

    def point_groups(predicted):
        if not hard_point_fraction:
            return groups
        left, right, exact, _ = data['train_pairs'].T
        underestimate = torch.as_tensor(exact - predicted[left, right], device=device)
        hard = []
        for pool in point_pools:
            errors = underestimate[pool]
            positive = errors > 0
            if positive.any():
                pool, errors = pool[positive], errors[positive]
                pool = pool[errors.topk(max(1, len(pool) // 4)).indices]
            hard.append((pool, hard_point_fraction / len(point_pools)))
        return groups + hard

    point_sampling = point_groups(initial_distances)
    repair_fraction = float(options.get('wrong_decision_fraction', 0))
    if not 0 <= repair_fraction <= 1:
        raise ValueError('wrong_decision_fraction must be between zero and one')
    repair_count = round(options['listwise_batch_size'] * repair_fraction)
    focus_depths = options.get('focus_decision_depths', [])
    focus_count = round(options['listwise_batch_size'] * options.get('focus_decision_fraction', 0))
    chain_count = round(options['listwise_batch_size'] * options.get('focus_path_fraction', 0))
    if (min(focus_count, chain_count) < 0 or focus_count + chain_count > options['listwise_batch_size'] - repair_count
            or ((focus_count or chain_count) and not focus_depths)):
        raise ValueError('Invalid targeted decision quota')
    task_depths = data['distances'][tuple(data['train_tasks'].T)]
    focus_pools = [np.flatnonzero(task_depths == depth) for depth in focus_depths]
    if any(not len(pool) for pool in focus_pools):
        raise ValueError('A targeted distance has no training decisions')
    focus_rng = np.random.default_rng(options['seed'] + 91)
    fixed_checkpoints = set(options.get('acceptance_checkpoint_steps', ()))
    select_by_arrival = bool(repair_count or options.get('select_by_validation_arrival', False))
    horizon = cap * config['evaluation']['budget_multiplier']
    chains = hard_training_chains(data, initial_distances, focus_depths, focus_rng, horizon) if chain_count else []

    def selection_key(predicted):
        validation = relation_metrics(predicted, data['validation_pairs'])
        val_rank = rank_objective(predicted, data, data['validation_tasks'], options['temperature'])
        objective = validation['huber'] + options['listwise_weight'] * val_rank
        arrival = (route_metrics(predicted, data, data['validation_tasks'], horizon)['success_rate']
                   if select_by_arrival else None)
        key = (-arrival, objective) if arrival is not None else (objective,)
        return key, validation['mae'], objective, arrival

    best, best_step, stale_evaluations = (float('inf'),), 0, 0
    stopped_reason = None
    wrong_ids = wrong_training_decisions(initial_distances, data) if repair_count or focus_count else None
    repair_ids = torch.as_tensor(wrong_ids, device=device) if repair_count else None
    started = time.monotonic()

    def exposure():
        pd, rd = pair_draws.cpu().numpy(),rank_draws.cpu().numpy()
        return dict(point_unique=int((pd>0).sum()),point_population=len(pd),point_draws=int(pd.sum()),
                    point_minimum_repeats=int(pd.min()),point_maximum_repeats=int(pd.max()),
                    complete_decision_unique=int((rd>0).sum()),complete_decision_population=len(rd),
                    complete_decision_draws=int(rd.sum()),
                    complete_decision_minimum_repeats=int(rd.min()),complete_decision_maximum_repeats=int(rd.max()),
                    point_by_distance={str(depth):dict(population=int((data['train_pairs'][:,2]==depth).sum()),
                        distinct=int(((pd>0)&(data['train_pairs'][:,2]==depth)).sum()),
                        draws=int(pd[data['train_pairs'][:,2]==depth].sum()))
                        for depth in np.unique(data['train_pairs'][:,2])})

    def save(step, filename):
        def sampler_state(sampler):
            if sampler is None:return None
            return {key:([item.tolist() for item in value] if key=='orders' else
                         value.tolist() if isinstance(value,np.ndarray) else value)
                    for key,value in sampler.state_dict().items()}
        atomic_save({"model_type": "state_q_path", "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "step": step, "cap": cap,
                     "config": config, "adjacency": torch.from_numpy(env.adjacency.copy()),
                     "torch_rng": torch.get_rng_state(), "focus_rng": focus_rng.bit_generator.state,
                     "cuda_rng": torch.cuda.get_rng_state_all() if torch.device(device).type=='cuda' else None,
                     "pair_draws":pair_draws.cpu(),"rank_draws":rank_draws.cpu(),
                     "best_key":best,"best_step":best_step,"chains":chains,
                     "stale_evaluations":stale_evaluations,
                     "epoch_rng":epoch_rng.bit_generator.state,
                     "point_epoch":sampler_state(point_epoch),"rank_epoch":sampler_state(rank_epoch),
                     "source_commit": source_commit}, out / filename)

    if recovery is not None:
        import shutil
        best,best_step = tuple(recovery['best_key']),recovery['best_step']
        stale_evaluations = recovery['stale_evaluations']
        chains = recovery['chains']
        if point_epoch is not None:
            epoch_rng.bit_generator.state = recovery['epoch_rng']
            for sampler,key in [(point_epoch,'point_epoch'),(rank_epoch,'rank_epoch')]:
                state = recovery[key]
                sampler.load_state_dict({name:([np.asarray(item) for item in value] if name=='orders'
                    else np.asarray(value) if name in ('levels','positions','drawn') else value)
                    for name,value in state.items()})
        focus_rng.bit_generator.state = recovery['focus_rng']
        torch.set_rng_state(recovery['torch_rng'].cpu())
        if recovery['cuda_rng'] is not None:torch.cuda.set_rng_state_all([s.cpu() for s in recovery['cuda_rng']])
        shutil.copy2(resume_run/'best.pt',out/'best.pt')
        for path in resume_run.glob('acceptance_step_*.pt'):shutil.copy2(path,out/path.name)
        if starting_step in fixed_checkpoints and not (out/f'acceptance_step_{starting_step:06d}.pt').exists():
            shutil.copy2(resume_run/'last.pt',out/f'acceptance_step_{starting_step:06d}.pt')
    elif select_by_arrival:
        best = selection_key(initial_distances)[0]
        save(0, 'best.pt')
    if 0 in fixed_checkpoints and recovery is None:
        save(0, 'acceptance_step_000000.pt')
    step = starting_step
    with (out / "progress.jsonl").open("w") as log:
        for step in range(starting_step+1, options["steps"] + 1):
            model.train()
            q = model.encode(features)
            order_count = min(order_quota, len(order_errors))
            coupled = np.empty(0, dtype=np.int64)
            teacher_count = min(teacher_quota, len(teacher_errors), order_count // 2)
            if order_count:
                if teacher_count:
                    selected = teacher_errors[focus_rng.choice(len(teacher_errors), teacher_count, replace=False)].ravel()
                    ordinary = np.setdiff1d(order_errors, selected, assume_unique=False)
                    replay = np.r_[selected, focus_rng.choice(ordinary, order_count - len(selected), replace=False)]
                else:
                    replay = focus_rng.choice(order_errors, order_count, replace=False)
                if coupled_count:
                    parents, goals = data['train_tasks'][replay[:coupled_count]].T
                    sources = np.column_stack((parents, data['children'][parents]))
                    eligible = (sources >= 0) & (sources != goals[:, None])
                    point_ids = pair_index[np.maximum(sources, 0), goals[:, None]][eligible]
                    if np.any(point_ids < 0):
                        raise ValueError('A coupled candidate relation is outside the training split')
                    coupled = np.unique(point_ids)
            pair_ids = (draw(point_sampling, options["batch_size"], device) if point_epoch is None else
                        torch.as_tensor(point_epoch.draw(options['batch_size'] - len(coupled)), device=device))
            if len(coupled):
                pair_ids = torch.cat((pair_ids, torch.as_tensor(coupled, device=device)))
            rows = pairs[pair_ids]
            pair_draws.add_(torch.bincount(pair_ids,minlength=len(pairs)))
            pointwise = F.smooth_l1_loss(model.distance(q[rows[:, 0]], q[rows[:, 1]]), rows[:, 2].float())
            batch_ids = (torch.randint(len(tasks), (options['listwise_batch_size'],), device=device)
                         if rank_epoch is None else
                         torch.as_tensor(rank_epoch.draw(options['listwise_batch_size'] - order_count), device=device))
            if order_count:
                batch_ids = torch.cat((batch_ids, torch.as_tensor(replay, device=device)))
            if repair_ids is not None and len(repair_ids):
                batch_ids[:repair_count] = repair_ids[torch.randint(len(repair_ids), (repair_count,), device=device)]
            if focus_count:
                focused = []
                for depth, pool, quota in zip(focus_depths, focus_pools,
                        np.bincount(np.arange(focus_count) % len(focus_pools), minlength=len(focus_pools))):
                    errors = wrong_ids[task_depths[wrong_ids] == depth]
                    use = quota // 2 if len(errors) else 0
                    focused.extend(focus_rng.choice(errors, use, replace=True))
                    focused.extend(focus_rng.choice(pool, quota - use, replace=True))
                batch_ids[repair_count:repair_count + focus_count] = torch.as_tensor(focused, device=device)
            if chains:
                replay = []
                while len(replay) < chain_count:
                    replay.extend(chains[int(focus_rng.integers(len(chains)))])
                offset = repair_count + focus_count
                batch_ids[offset:offset + chain_count] = torch.as_tensor(replay[:chain_count], device=device)
            batch = tasks[batch_ids]
            rank_draws.add_(torch.bincount(batch_ids,minlength=len(tasks)))
            candidates = children[batch[:, 0]]
            valid = candidates >= 0
            safe = candidates.clamp_min(0)
            scores = model.distance(q[safe], q[batch[:, 1, None]])
            ranking = soft_rank_loss(scores, truth[safe, batch[:, 1, None]], valid, options["temperature"])
            loss = pointwise + options["listwise_weight"] * ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = sum(float(p.grad.square().sum()) for p in model.parameters() if p.grad is not None) ** .5
            optimizer.step()
            if step == 1 or step % options["eval_every"] == 0 or step == options["steps"]:
                predicted = distance_table(model, features)
                if order_quota:
                    order_errors = misordered_training_decisions(predicted, data)
                    teacher_errors = teacher_pairs[np.isin(teacher_pairs, order_errors).any(axis=1)]
                point_sampling = point_groups(predicted)
                if focus_count:
                    wrong_ids = wrong_training_decisions(predicted, data)
                if chain_count and (step % options.get('focus_path_refresh', 4000) == 0 or step == 1):
                    refreshed = hard_training_chains(data, predicted, focus_depths, focus_rng, horizon)
                    if refreshed:
                        chains = refreshed
                key, mae, objective, arrival = selection_key(predicted)
                if key < best:
                    best, best_step = key, step
                    stale_evaluations = 0
                    save(step, "best.pt")
                else:
                    stale_evaluations += 1
                record = {"step": step, "seconds": round(time.monotonic() - started, 2),
                          "distance_loss": float(pointwise.detach()), "rank_loss": float(ranking.detach()),
                          "validation_mae": mae, "validation_objective": objective,
                          "gradient_norm_before_step": gradient_norm,
                          "learning_rate": optimizer.param_groups[0]["lr"], "best_step": best_step}
                record['exposure'] = exposure()
                if select_by_arrival:
                    record['validation_arrival_rate'] = arrival
                if repair_count:
                    repair_ids = torch.as_tensor(wrong_training_decisions(predicted, data), device=device)
                    record['wrong_training_decisions'] = len(repair_ids)
                if order_quota:
                    record['complete_order_error_contexts'] = len(order_errors)
                    record['complete_order_replay_draws_in_batch'] = order_count
                    record['coupled_point_draws_in_batch'] = len(coupled)
                    if teacher_quota:
                        record['adjacent_teacher_pairs_in_batch'] = teacher_count
                        record['adjacent_teacher_pair_pool'] = len(teacher_errors)
                if chain_count:
                    record['training_only_failure_paths'] = len(chains)
                    record['longest_training_only_failure_path'] = max(map(len, chains), default=0)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
                save(step,'last.pt')
            if step in fixed_checkpoints:
                save(step, f'acceptance_step_{step:06d}.pt')
            if (options.get('validation_patience') and step >= options.get('minimum_updates',0)
                    and stale_evaluations >= options['validation_patience']):
                stopped_reason = 'No validation improvement for '+str(stale_evaluations)+' evaluations'
                break
    save(step, "last.pt")
    selected_file = 'best.pt'
    comparison = []
    for candidate in sorted(fixed_checkpoints):
        filename = f'acceptance_step_{candidate:06d}.pt'
        if not (out/filename).exists():continue
        model.load_state_dict(torch.load(out / filename, map_location=device, weights_only=True)['model'])
        scores = distance_table(model, features)
        test = route_metrics(scores, data, data['test_tasks'], horizon)
        rows = {depth: item['success_rate'] for depth, item in test['by_distance'].items()}
        comparison.append(dict(step=candidate, checkpoint=filename, rates=rows,
                               total=test['success_rate'], minimum=min(rows.values())))
    if comparison:
        baseline = comparison[0]
        best = max(comparison, key=lambda row: (
            all(row['rates'][d] >= rate for d, rate in baseline['rates'].items() if rate >= .9),
            sorted(row['rates'].values())))
        selected_file = best['checkpoint']
        (out / 'fixed_acceptance_selection.json').write_text(json.dumps(dict(best=best, checkpoints=comparison), indent=2))
    model.load_state_dict(torch.load(out / selected_file, map_location=device, weights_only=True)["model"])
    predicted = distance_table(model, features)
    result = {"source_commit": source_commit, "best_step": best_step, "last_step": step,
              "starting_step":starting_step,"resume_run":str(resume_run) if resume_run else None,
              "requested_steps":options['steps'],"stopped_reason":stopped_reason,
              "actual_exposure":exposure(),
              "training_seconds": round(time.monotonic() - started, 2),
              "state_count": size, "directed_edges": int(env.adjacency.sum()), "diameter": cap,
              "train_pairs": len(pairs), "train_decisions": len(tasks),
              "initial": initial, "final": final_metrics(predicted, data, config),
              "oracle_check": final_metrics(data["distances"].astype(np.float32), data, config)["all_routes"]}
    if comparison:
        result['evaluated_checkpoint'] = selected_file
        result['fixed_acceptance'] = dict(**best, passed=best['minimum'] >= .9)
    np.savez_compressed(out / "q_vectors.npz", q=model.encode(features).detach().cpu().numpy())
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"complete": str(out), "best_step": best_step,
                      "all_routes": result["final"]["all_routes"],
                      "heldout_routes": result["final"]["test"]["routes"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume-run",type=Path)
    args = parser.parse_args()
    train(read_config(args.config), args.out, args.source_commit, args.device,args.resume_run)


if __name__ == "__main__":
    main()
