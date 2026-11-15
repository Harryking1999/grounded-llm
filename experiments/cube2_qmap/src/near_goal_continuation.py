"""Bounded fine-tuning of the selected Q toward absolute near-solved goals."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.cube2.environment import Cube2
from grounded_llm.tasks.cube2.evaluate import decisions, rollout
from grounded_llm.tasks.cube2.model import MODEL_TYPE, QMap
from .cycle_trial import close_axis_mask
from .cycle_repair import ExitGuard, choose_guard, full_policy, guarded_adam_step
from .fixed_goal import prepare, exhaustive_policy, make_batch
from .full_state_joint import RelationGuard, task_pairs, fixed_batch, batch_losses


def axis_pairs(env, pairs):
    return np.concatenate([env.axis_symmetry(pairs, transform) for transform in range(6)])


def load_config(path):
    config=read_config(path)
    if 'parent_contract' not in config:
        return config
    parent=load_config(config['parent_contract'])
    return {**parent,**config,
            **{key:{**parent[key],**config.get(key,{})} for key in ('data','training','evaluation')}}


class ProtectedRelations(RelationGuard):
    def __init__(self, env, pairs, state_mask):
        super().__init__(env.size, pairs)
        self.state_mask = state_mask

    def contains(self, pairs):
        return super().contains(pairs) | self.state_mask[np.asarray(pairs)].any(-1)


def sample_tasks(env, pools, count, rng, forbidden, goal_weights=None):
    tasks = []
    depths = sorted(pools)
    for index in range(count):
        pool = pools[int(rng.choice(depths,p=goal_weights)) if goal_weights is not None else depths[index % len(depths)]]
        for _ in range(10000):
            source = int(rng.integers(env.size))
            goal = int(rng.choice(pool))
            row = np.array([[source, goal]], dtype=np.int64)
            if source != goal and not forbidden.task_blocked(env, row)[0]:
                tasks.append((source, goal))
                break
        else:
            raise ValueError('Cannot sample an unprotected task')
    return np.asarray(tasks, dtype=np.int64)


def training_tasks(env, pools, count, rng, guard, offset, relative_pools=None, local_fraction=0., goal_weights=None):
    levels = (rng.choice(sorted(pools),size=count,p=goal_weights) if goal_weights is not None else
              np.asarray(sorted(pools))[(np.arange(count)+offset) % len(pools)])
    goals = np.array([rng.choice(pools[int(level)]) for level in levels], dtype=np.int64)
    parents = rng.integers(env.size, size=count)
    local = rng.random(count)<local_fraction if relative_pools else np.zeros(count,dtype=bool)
    def local_sources(ids):
        levels=rng.choice(sorted(relative_pools),size=len(ids))
        relative=np.array([rng.choice(relative_pools[int(d)]) for d in levels])
        parents[ids]=env.compose(goals[ids],relative)
    if local.any():
        local_sources(np.flatnonzero(local))
    for _ in range(10000):
        tasks = np.column_stack((parents, goals))
        blocked = (parents == goals) | guard.task_blocked(env, tasks)
        if not blocked.any():
            return tasks
        parents[blocked] = rng.integers(env.size, size=int(blocked.sum()))
        if (blocked & local).any():
            local_sources(np.flatnonzero(blocked & local))
    raise ValueError('Training rejection sampling did not terminate')


@torch.no_grad()
def inspect(model, env, tasks, device, horizon):
    model.eval()
    result = {'rollout': rollout(model, env, tasks, device, 2, horizon=horizon,
                                return_tasks=True)['q'],
              'decisions': decisions(model, env, tasks, device)['q']}
    result['by_goal_depth'] = {}
    for depth in np.unique(env.depth[tasks[:, 1]]):
        keep = env.depth[tasks[:, 1]] == depth
        solved = np.asarray(result['rollout']['per_task']['solved'])[keep]
        result['by_goal_depth'][str(depth)] = {'count': int(keep.sum()), 'solved': int(solved.sum())}
    return result


def run(args):
    config=load_config(args.contract)
    options, opts = config['training'], config['data']
    torch.set_num_threads(options['cpu_threads']);torch.manual_seed(config['seed'])
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if saved['task'] != 'cube2_qtm' or 'optimizer' not in saved or saved.get('smoke_steps'):
        raise ValueError('Expected selected formal cube Q with Adam state')
    starting_step=config.get('starting_step',0)
    if starting_step and saved.get('step')!=starting_step:
        raise ValueError('Refinement must start at the configured checkpoint step')
    env = Cube2(args.oracle, metric='QTM_URF_6')
    if env.depth is None:
        raise ValueError('Reuse the existing exact QTM oracle')
    base = read_config(Path(config['base_contract']))
    mask, _, _ = prepare(env, base)
    state_mask = close_axis_mask(env, mask > 0)
    records = json.loads((args.evaluation_data/'evaluation.json').read_text())
    cohorts = {name:np.array([(int(r['start']), int(r['goal'])) for r in records
                             if r['cohort']==name], dtype=np.int64)
               for name in ('original', 'small_ood')}
    if any(len(rows) != 500 for rows in cohorts.values()):
        raise ValueError('Expected the paired 500+500 cube regression tasks')
    pools = {d:np.flatnonzero(env.depth==d) for d in opts['goal_depths']}
    if 'goal_id_range' in opts:
        first,last=opts['goal_id_range']
        pools={d:pool[(pool>=first)&(pool<=last)] for d,pool in pools.items()}
        pools={d:pool for d,pool in pools.items() if len(pool)}
    goal_weights=None
    if opts.get('goal_sampling')=='uniform':
        goal_weights=np.asarray([len(pools[d]) for d in sorted(pools)],dtype=float)
        goal_weights/=goal_weights.sum()
    relation_pairs = axis_pairs(env, task_pairs(env, np.concatenate(list(cohorts.values()))))
    if opts.get('protection')=='relations':
        fixed=np.column_stack((np.flatnonzero(state_mask),np.zeros(int(state_mask.sum()),dtype=np.int64)))
        relation_pairs=np.concatenate((relation_pairs,axis_pairs(env,fixed)))
        state_mask=np.zeros(env.size,dtype=bool)
    rng = np.random.default_rng(config['seed'])
    # Fresh monitor tasks have disjoint relation stars, including hard-coded
    # symmetry equivalents. Test and regression never guide checkpoint choice.
    for name in ('validation', 'test'):
        guard = ProtectedRelations(env, relation_pairs, state_mask)
        tasks = sample_tasks(env, pools, opts[name+'_tasks'], rng, guard,goal_weights)
        cohorts[name] = tasks
        relation_pairs = np.concatenate((relation_pairs, axis_pairs(env, task_pairs(env, tasks))))
    if opts.get('final_test_tasks'):
        guard=ProtectedRelations(env,relation_pairs,state_mask)
        cohorts['final_test']=sample_tasks(env,pools,opts['final_test_tasks'],rng,guard,goal_weights)
        relation_pairs=np.concatenate((relation_pairs,axis_pairs(env,task_pairs(env,cohorts['final_test']))))
    guard = ProtectedRelations(env, relation_pairs, state_mask)
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/'config.json', config)
    np.savez_compressed(args.out/'cohorts.npz', state_mask=state_mask,
                        excluded_relation_keys=guard.keys, **cohorts)
    model = QMap(env.feature_dim, **saved['model_config'], cap=saved['cap']).to(args.device)
    model.load_state_dict(saved['model'])
    optimizer = torch.optim.Adam(model.parameters(), lr=options['learning_rate'])
    optimizer.load_state_dict(saved['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = options['learning_rate']
    horizon = config['evaluation']['horizon']
    evaluation_base = {**base, 'evaluation':{**base['evaluation'], 'horizon':horizon}}
    result = dict(source_commit=args.source_commit, initial_checkpoint=str(args.checkpoint),
        initial_source_commit=saved['source_commit'],
        initial_optimizer_loaded=True, historical_sampling_state_resumed=False,
        protected_states=int(state_mask.sum()), protected_relation_count=len(guard.keys),
        goal_pool_sizes={d:len(pool) for d,pool in pools.items()}, evaluations=[])
    initial_names=[n for n in cohorts if n!='final_test' and
                   not (config['evaluation'].get('sealed_test') and n=='test')]
    result['initial'] = {name:inspect(model, env, cohorts[name], args.device, horizon) for name in initial_names}
    if config['evaluation']['final_exhaustive_restoration']:
        result['initial_exhaustive_restoration'] = exhaustive_policy(
            model, env, mask, evaluation_base, args.device)
    atomic_json(args.out/'summary.json', result)
    print(json.dumps({'stage':'initial_evaluation', 'cohorts':{
        name:row['rollout']['solved'] for name,row in result['initial'].items()}}), flush=True)
    training_rng = np.random.default_rng(options.get('seed',config['seed']+1))
    if options.get('resume_sampler'):
        training_rng.bit_generator.state=saved['rng']
    seen_goals, exposed = set(), {'near_stars':0, 'restoration_stars':0,'retention_path_pairs':0,'failure_stars':0}
    source_seen=np.zeros(env.size,dtype=bool);distance_draws=np.zeros(env.diameter+1,dtype=np.int64)
    retention_seen=np.zeros(env.size,dtype=bool)
    goal_draws=np.zeros(int(max(np.concatenate(list(pools.values()))))+1,dtype=np.int64)
    failure_bank=np.empty((0,2),dtype=np.int64)
    relative_pools={d:np.flatnonzero(env.depth==d) for d in opts.get('local_distance_levels',[])}
    route_bank=None
    if opts.get('route_pool'):
        from .landmarks import near_route_bank,near_segment_bank
        builder=near_segment_bank if 'minimum_segment_parents' in opts['route_pool'] else near_route_bank
        route_bank=builder(env,pools,guard,opts['route_pool'],
                                  np.random.default_rng(config['seed']+40))
        np.savez_compressed(args.out/'route_pool.npz',**route_bank)
        result['route_pool']={k:int(route_bank[k]) for k in ('candidates','admissible')}
        result['route_pool']['kind']='segments' if builder is near_segment_bank else 'complete_routes'
        result['route_pool']['routes']=len(route_bank['goals'])
        result['route_pool']['unique_goals']=len(np.unique(route_bank['goals']))
        result['route_pool']['lengths']={str(n):int((route_bank['lengths']==n).sum())
                                       for n in np.unique(route_bank['lengths'])}
        atomic_json(args.out/'summary.json',result)
    fixed_guard=None;accepted_scales=[]
    fitting_batches=[]
    if config.get('guard'):
        allowed=np.zeros(env.size,dtype=bool)
        for begin in range(0,env.size,32768):
            ids=np.arange(begin,min(begin+32768,env.size))
            allowed[ids]=~guard.task_blocked(env,np.column_stack((ids,np.zeros(len(ids),dtype=int))))
        allowed[0]=False
        guard_rng=np.random.default_rng(config['seed']+20)
        _,_,margins=full_policy(model,env,args.device)
        parents=choose_guard(env,margins,allowed,config['guard']['count'],
                             config['guard']['fragile_fraction'],guard_rng)
        floors=np.minimum(margins[parents]*config['guard']['retain_fraction'],config['guard']['floor_cap'])
        fixed_guard=ExitGuard(model,env,parents,floors,args.device)
        np.savez_compressed(args.out/'restoration_guard.npz',parents=parents,floors=floors)
    select=config.get('selection',{})
    selecting=isinstance(select,dict)
    best_step=starting_step
    initial_original=result['initial']['original']['rollout']['solved']
    best_score=(result['initial']['validation']['rollout']['solved'],initial_original)
    if selecting:
        shutil.copy2(args.checkpoint,args.out/'best.pt')
        shutil.copy2(args.checkpoint,args.out/f'step_{starting_step:06d}.pt')
    result['best_step']=best_step
    started = time.monotonic()
    for phase_step in range(1, options['steps']+1):
        step=starting_step+phase_step
        model.train()
        if route_bank is not None:
            from .landmarks import near_route_tasks
            near=near_route_tasks(route_bank,opts['route_pool']['paths_per_batch'],training_rng)
        else:
            near = training_tasks(env, pools, options['near_goal_batch_size'], training_rng,
                              guard, ((step if options.get('resume_sampler') else phase_step)-1)*options['near_goal_batch_size'],
                              relative_pools,opts.get('local_fraction',0.),goal_weights)
        if options.get('failure_fraction'):
            if phase_step==1 or (phase_step-1)%options['failure_refresh_every']==0:
                from .coverage_data import predicted_scores
                candidates=training_tasks(env,pools,options['failure_probe_size'],training_rng,guard,0,
                    relative_pools,opts.get('local_fraction',0.),goal_weights)
                scores=predicted_scores(model,env,candidates,args.device)
                truth=env.distance(env.successors(candidates[:,0]),candidates[:,1,None])
                failure_bank=candidates[truth[np.arange(len(candidates)),scores.argmin(-1)]!=truth.min(-1)]
            if len(failure_bank):
                count=round(len(near)*options['failure_fraction'])
                near[:count]=failure_bank[training_rng.integers(len(failure_bank),size=count)]
                exposed['failure_stars']+=count
        restoration = training_tasks(env, {0:np.array([0])}, options['restoration_batch_size'],
                                     training_rng, guard, 0)
        terms = []
        optimizer.zero_grad(set_to_none=True)
        for index,(tasks,weight) in enumerate(((near,options['near_goal_weight']),
                                              (restoration,1-options['near_goal_weight']))):
            if index==1 and options.get('retention_paths_per_batch'):
                batch=make_batch(env,tasks[:,0],state_mask,
                    tasks[:options['retention_paths_per_batch'],0],training_rng)
                keep=~guard.contains(batch['states'][batch['pairs']])
                batch['pairs']=batch['pairs'][keep];batch['labels']=batch['labels'][keep]
                path_count=int(batch['path_pair_count'])
                exposed['retention_path_pairs']+=int(keep[-path_count:].sum()) if path_count else 0
            else:
                batch = fixed_batch(env, tasks)
            if guard.contains(batch['states'][batch['pairs']]).any():
                raise ValueError('Protected relation entered supervision')
            if index==1:retention_seen[batch['states'][batch['pairs']].ravel()]=True
            huber,rank = batch_losses(model, torch.as_tensor(env.features(batch['states']),
                                                          device=args.device), batch, config)
            if options.get('training_probe') and phase_step<=4:
                fitting_batches.append((index,batch))
                if phase_step==4 and index==1:torch.save(fitting_batches,args.out/'training_probe.pt')
            huber_weight=options.get('near_huber_weight',1.) if index==0 else 1.
            (weight*(huber_weight*huber+options['rank_weight']*rank)).backward()
            terms.append({'huber':float(huber.detach()), 'rank':float(rank.detach())})
        torch.nn.utils.clip_grad_norm_(model.parameters(), options['clip_norm'])
        if fixed_guard is None:
            optimizer.step();scale=1.
        else:
            projector=None
            if 'projection' in config:
                projector=lambda before,delta:fixed_guard.project(before,delta,
                    config['projection']['max_corrections'],config['projection']['slack'])
            scale=guarded_adam_step(model,optimizer,fixed_guard.accepts,config['guard']['scales'],projector)
        accepted_scales.append(scale)
        seen_goals.update(map(int,near[:, 1]))
        exposed['near_stars'] += len(near);exposed['restoration_stars'] += len(restoration)
        source_seen[near[:,0]]=True;np.add.at(goal_draws,near[:,1],1)
        distance_draws+=np.bincount(env.distance(*near.T),minlength=len(distance_draws))
        if phase_step==1 or phase_step % options['log_every']==0:
            progress=dict(step=step, terms=terms, seconds=time.monotonic()-started,
                          goal_count=len(seen_goals), accepted_scale=scale, **exposed)
            progress.update(unique_noncanonical_parents=int(source_seen.sum()),
                unique_retention_states=int(retention_seen.sum()),
                distance_draws=distance_draws.tolist(),failure_pool=len(failure_bank),
                goal_depth_draws={str(d):int(goal_draws[pool].sum()) for d,pool in pools.items()},
                goal_exposure_minimum=int(goal_draws[np.concatenate(list(pools.values()))].min()))
            atomic_json(args.out/'progress.json', progress)
            print(json.dumps(progress), flush=True)
        if phase_step % options['evaluate_every']==0 or phase_step==options['steps']:
            metrics = {name:inspect(model, env, cohorts[name], args.device, horizon)
                       for name in ('validation', 'original')}
            fitting={}
            if fitting_batches:
                with torch.no_grad():
                    for role in (0,1):
                        rows=[]
                        for index,batch in fitting_batches:
                            if index!=role:continue
                            bits=torch.as_tensor(env.features(batch['states']),device=args.device)
                            h,r=batch_losses(model,bits,batch,config);q=model.encode(bits)
                            scores=model.distance(q[batch['children']],q[batch['goals']][:,None])
                            truth=torch.as_tensor(batch['truth'],device=args.device)
                            target=torch.softmax(-truth.float()/options['temperature'],-1)
                            entropy=-(target*target.clamp_min(1e-30).log()).sum(-1).mean()
                            choice=scores.argmin(-1)
                            correct=truth.gather(1,choice[:,None]).ravel()==truth.amin(-1)
                            rows.append([float(h),float(r),float(r-entropy),float(correct.float().mean())])
                        fitting['noncanonical' if role==0 else 'retention']=dict(zip(
                            ('huber','rank','rank_kl','shortest_action_rate'),np.mean(rows,axis=0).tolist()))
            result['evaluations'].append(dict(step=step, metrics=metrics, training_probe=fitting, **exposed))
            payload = dict(model_type=MODEL_TYPE, task=env.name, actions=list(env.actions),
                model_config=saved['model_config'], cap=saved['cap'], model=model.state_dict(),
                optimizer=optimizer.state_dict(), rng=training_rng.bit_generator.state,
                torch_rng=torch.get_rng_state(), config=config, step=step,
                source_commit=args.source_commit, initial_checkpoint=str(args.checkpoint),
                seen_goals=sorted(seen_goals), exposure=exposed.copy(),
                source_seen=source_seen,goal_draws=goal_draws,distance_draws=distance_draws,failure_bank=failure_bank,
                retention_seen=retention_seen,
                cohorts_file=str(args.out/'cohorts.npz'))
            temporary = args.out/'last.pt.tmp';torch.save(payload,temporary)
            temporary.replace(args.out/'last.pt')
            if selecting:
                torch.save(payload,args.out/f'step_{step:06d}.pt')
                score=(metrics['validation']['rollout']['solved'],metrics['original']['rollout']['solved'])
                if score[1]>=initial_original and score>best_score:
                    shutil.copy2(args.out/'last.pt',args.out/'best.pt')
                    best_score,best_step=score,step
                result['best_step']=best_step
                result['best_validation_and_original']=best_score
            result['accepted_scales']={str(s):accepted_scales.count(s) for s in sorted(set(accepted_scales))}
            if fixed_guard is not None:
                result['fixed_guard']=fixed_guard.report()
            atomic_json(args.out/'summary.json', result)
            print(json.dumps({'stage':'validation','step':step, 'solved':{
                name:row['rollout']['solved'] for name,row in metrics.items()}}), flush=True)
    if selecting:
        result['last']={name:inspect(model,env,cohorts[name],args.device,horizon)
                        for name in ('original','small_ood','test')}
        best=torch.load(args.out/'best.pt',map_location=args.device,weights_only=False)
        model.load_state_dict(best['model'])
    result['final']={name:inspect(model,env,tasks,args.device,horizon) for name,tasks in cohorts.items()}
    if config['evaluation']['final_exhaustive_restoration']:
        result['final_exhaustive_restoration']=exhaustive_policy(model,env,mask,evaluation_base,args.device)
    atomic_json(args.out/'summary.json',result)
    atomic_json(args.out/'complete.json', dict(step=step, source_commit=args.source_commit,
        selected_checkpoint='validation_with_original_retention_not_adopted' if selecting else 'final_only_not_adopted'))


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('contract','checkpoint','oracle','evaluation-data','out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())


if __name__=='__main__':main()
