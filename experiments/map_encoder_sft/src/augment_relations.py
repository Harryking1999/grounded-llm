"""Build split-safe, multi-goal relation trajectories from certified source paths.

Only task rules and adopted Qmaps create states, successors, and labels. Source
subpaths inherit optimality; legal goal-preserving backgrounds and reversible
graph symmetries preserve their physical path certificates. Map-greedy success
is not used to filter the augmented relation distribution.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.map_relations import fingerprint, load_steps, prepare_split
from grounded_llm.tasks.state_graph_sft import StateTask
from grounded_llm.tasks.blocks import rules

WORKER = None


def physical_key(row, current=None):
    context = {k:v for k,v in row.get('context', {}).items()
               if k not in ('oracle', 'coordinate_frame')}
    return fingerprint((row['task'], context,
                        str(row['start'] if current is None else current), str(row['goal'])))


def normalized_key(env, state, goal):
    task = env.task
    if task == 'blocks':
        value = (int(state) ^ int(goal), 0)
    elif task == 'cube2':
        relative = int(env.env.relative(goal, state))
        # The adopted Q encoder explicitly averages the two inverse directions.
        value = (min(relative, int(env.env.relative(relative, 0))), 0)
    elif task == 'puzzle8':
        normalized, anchor = env.env.goal_frame(state, goal)
        value = (int(normalized), int(anchor))
    elif task == 'bridge':
        value = (tuple(env.env.times), int(state), int(goal))
    else:
        value = (int(state), int(goal))
    return fingerprint((task, value))


def background_for(start, low, high, rng, attempts=96, reserved=0):
    """Preserve an exact removal witness while varying all physical branches."""
    occupied = start | reserved
    empty = [i for i in range(100) if not (occupied >> i) & 1]
    for trial in range(attempts):
        density = 0. if trial == 0 else float(rng.random())
        background = sum(1 << i for i in empty if rng.random() < density)
        count = len(rules.legal_indices(start | background))
        if low <= count <= high:
            return background
    return None


def even_labels(rng):
    while True:
        labels = np.r_[0, rng.permutation(np.arange(1, 9))]
        if sum(labels[i] > labels[j] for i in range(1,9) for j in range(i+1,9)) % 2 == 0:
            return labels


def segment(length, rng, bucket):
    lower, upper = [(1,3),(4,8),(9,length)][bucket % 3]
    lower, upper = min(lower,length), min(upper,length)
    size = int(rng.integers(lower, upper+1))
    left = int(rng.integers(length-size+1))
    return left, left+size


@lru_cache(maxsize=16)
def source_steps(index):
    source, rows, *_ = WORKER
    return load_steps(source, rows[index])


def initialize(source, rows, by_task, out, config, protected, protected_queries):
    global WORKER
    torch.set_num_threads(1)
    WORKER = (Path(source), rows, by_task, Path(out), config,
              set(protected), set(protected_queries))


def build_one(job):
    ordinal, task, bin_index = job
    source, rows, by_task, out, cfg, protected, protected_queries = WORKER
    rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], ordinal]))
    index = int(rng.choice(by_task[task])); original = rows[index]
    old = source_steps(index)
    old_states = [s.current for s in old]
    assert old[-1].done and len(old)>1
    original_env = StateTask(original, source/task)
    legacy = rng.random() < cfg['augmentation']['legacy_probability']
    left,right = (0,len(old)-1) if legacy else segment(len(old)-1,rng,ordinal)
    states = np.asarray(old_states[left:right+1],dtype=object if task=='blocks' else np.int64)
    transform = dict(kind='source_subpath', left=left, right=right)
    if task != 'blocks' and not legacy and rng.random()<.5:
        states = states[::-1].copy();transform['reversed'] = True
    if task == 'blocks':
        low,high = cfg['augmentation']['blocks_candidate_bins'][bin_index]
        background = background_for(int(states[0]),low,high,rng)
        if background is None:return dict(rejected='candidate_bin_unavailable')
        states = [int(s)|background for s in states]
        transform.update(kind='goal_preserving_background', background=str(background), candidate_bin=bin_index)
    elif task == 'cube2' and not legacy:
        pose = int(rng.integers(original_env.env.size))
        states = original_env.env.symmetry(states,pose).tolist()
        transform.update(kind='subpath_common_left_pose', pose=pose)
    elif task == 'puzzle8' and not legacy:
        labels = even_labels(rng)
        states = [original_env.env.index[tuple(labels[original_env.env.positions[int(s)]])] for s in states]
        transform.update(kind='subpath_even_tile_relabel', labels=labels.tolist())
    states = list(map(int,states))
    row = {k:original[k] for k in ('task','variant','operation','map_checkpoint','context') if k in original}
    row.update(start=str(states[0]) if task=='blocks' else states[0],
               goal=str(states[-1]) if task=='blocks' else states[-1],
               source_trajectory=original.get('source_trajectory',original['trajectory_id']),
               augmentation=transform, source_file=original['prepared_file'])
    env = StateTask(row,source/task)
    actions=[];cost=0.
    for current,child in zip(states,states[1:]):
        matches=[(a,k) for a,c,k in env.transitions(current) if c==child]
        if not matches:raise ValueError('Augmentation did not preserve a physical path edge')
        action,weight=matches[0];actions.append(action);cost+=weight
    if states[0]==states[-1] or len(states)!=len(set(states)):
        raise ValueError('Augmented witness is empty or cyclic')
    # Unit-cost subpaths and reversed weighted undirected subpaths inherit the
    # exact source optimum. Replay every edge, rather than invoking a new oracle.
    if task=='bridge':
        expected=sum(next(k for _,c,k in original_env.transitions(a) if c==b)
                     for a,b in zip(old_states[left:right],old_states[left+1:right+1]))
    else:expected=right-left
    if cost!=expected:raise ValueError('Path transformation changed exact certificate cost')
    keys={str(s):normalized_key(env,s,states[-1]) for s in states}
    if any(keys[str(s)] in protected for s in states[:-1]):
        return dict(rejected='frozen_original_dev_relation')
    if any(physical_key(row,s) in protected_queries for s in states[:-1]):
        return dict(rejected='frozen_task_evaluation_query')
    steps=[env.make_step(s,states[-1]) for s in states]
    counts=[len(s.candidate_actions) for s in steps]
    for step in steps:
        step.map_batch.validate(cfg['map']['maximum_candidates'])
        vectors=step.map_batch.vectors
        if not torch.isfinite(vectors).all():raise ValueError('Nonfinite Q vectors')
        distances=env.reader.distance(vectors[0],vectors[0,1]).cpu().numpy()
        np.testing.assert_allclose(distances[[0,*range(2,len(distances))]],
                                   [step.current_map_distance,*step.candidate_map_distances],rtol=1e-6,atol=1e-6)
        if not np.isfinite(distances).all():raise ValueError('Nonfinite Q distance labels')
    name=f'{task}_aug_{ordinal:08d}.pt';destination=out/'trajectories'/task/name
    destination.parent.mkdir(parents=True,exist_ok=True)
    row.update(trajectory_id=name[:-3],prepared_file=task+'/'+name,
               reference_actions=actions,shortest_moves=len(actions),reference_cost=cost,
               relation_keys=keys,graph_sft=True,
               certificate='exact_source_subpath_and_legal_graph_transformation')
    torch.save(dict(map=dict(steps=steps),augmentation_certificate=dict(source=original['prepared_file'],**transform)),destination)
    return dict(row=row,path=str(destination),bytes=destination.stat().st_size,
                query=physical_key(row),candidates=counts,goal=str(row['goal']))


def prepare(args):
    torch.set_num_threads(1)
    cfg=read_config(Path(args.config));source=Path(args.source);out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(out).free < cfg['augmentation']['minimum_free_bytes']:
        raise ValueError('Insufficient cache filesystem capacity')
    rows=json.loads((source/'dataset.json').read_text())['rows']
    frozen=json.loads(Path(args.frozen_split).read_text())
    by_task={t:[i for i in frozen['train'] if rows[i]['task']==t] for t in cfg['data']['tasks']}
    protected=set();protected_queries=set()
    for i in frozen['dev']:
        row=rows[i];env=StateTask(row,source/row['task']);steps=load_steps(source,row)
        for j in frozen['dev_steps'][str(i)]:
            if not steps[j].done:protected.add(normalized_key(env,steps[j].current,steps[j].goal))
    for p in [source/'evaluation.json',source/'final_evaluation/evaluation.json']:
        if p.exists():
            protected_queries.update(physical_key(r) for r in json.loads(p.read_text()) if r['task'] in by_task)
    for task in cfg['data']['tasks']:(out/task).symlink_to((source/task).resolve(),target_is_directory=True)
    targets={}
    for task,total in cfg['augmentation']['samples_per_task'].items():
        bins=range(len(cfg['augmentation']['blocks_candidate_bins'])) if task=='blocks' else [None]
        for k in bins:targets[(task,k)]=total//len(bins)
    accepted=Counter();rejected=Counter();families=Counter();seen=set();selected=[];written=0;ordinal=0;began=time.time()
    candidate_hist=defaultdict(Counter)
    initial=dict(source=str(source),frozen_split=str(args.frozen_split),config=cfg,
                 scope='relations_only; physical optimum inherited from source, Q ranking labels unchanged',
                 frozen_original_dev_relations=len(protected),protected_task_queries=len(protected_queries))
    atomic_json(out/'provenance.json',initial)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,
        initargs=(str(source),rows,by_task,str(out),cfg,protected,protected_queries)) as pool:
        while any(accepted[k]<n for k,n in targets.items()):
            jobs=[]
            while len(jobs)<args.workers*8:
                needed=[k for k,n in targets.items() if accepted[k]+sum(j[1:]==k for j in jobs)<n]
                if not needed:break
                key=needed[len(jobs)%len(needed)];jobs.append((ordinal,*key));ordinal+=1
            for job,result in zip(jobs,pool.map(build_one,jobs,chunksize=1)):
                key=tuple(job[1:])
                if 'rejected' in result:rejected[result['rejected']]+=1;continue
                row=result['row'];family=(row['task'],row['source_trajectory'])
                reason=('duplicate_physical_query' if result['query'] in seen else
                        'family_cap' if families[family]>=cfg['augmentation']['maximum_per_family'] else
                        'quota_filled' if accepted[key]>=targets[key] else None)
                if reason:
                    Path(result['path']).unlink();rejected[reason]+=1;continue
                seen.add(result['query']);families[family]+=1;accepted[key]+=1
                candidate_hist[row['task']].update(result['candidates'][:-1])
                written+=result['bytes'];selected.append(dict(row,initial_candidates=result['candidates'][0]))
                if written>cfg['augmentation']['maximum_cache_bytes']:raise ValueError('Data cache size cap reached')
            atomic_json(out/'progress.json',dict(accepted=len(selected),attempts=ordinal,
                strata={str(k):accepted[k] for k in targets},rejected=dict(rejected),bytes=written,elapsed_seconds=time.time()-began))
            if ordinal>cfg['augmentation']['maximum_attempts']:raise ValueError('Augmentation attempt cap reached; quotas remain unchanged')
    selected.sort(key=lambda r:r['trajectory_id'])
    atomic_json(out/'dataset.json',dict(rows=selected,relation_only=True))
    manifest=prepare_split(out,cfg['seed'],cfg['data']['dev_fraction'])
    atomic_json(Path(args.split),manifest)
    goals={t:len({r['goal'] for r in selected if r['task']==t}) for t in by_task}
    train_counts=Counter(selected[i]['task'] for i in manifest['train'])
    eligible=Counter(selected[i]['task'] for i in manifest['dev'] if len(manifest['dev_steps'][str(i)])>=2)
    if min(goals[t] for t in ('blocks','cube2','puzzle8'))<cfg['augmentation']['minimum_distinct_goals']:
        raise ValueError('Insufficient distinct physical goals')
    if min(eligible.values(),default=0)<cfg['augmentation']['minimum_eligible_dev_per_task'] or len(eligible)!=5:
        raise ValueError('Insufficient unseen normalized development relations')
    acceptance=dict(samples=len(selected),by_task=dict(Counter(r['task'] for r in selected)),
        goals=goals,train_by_task=dict(train_counts),eligible_dev_by_task=dict(eligible),
        normalized_relations={t:len({k for r in selected if r['task']==t for k in r['relation_keys'].values()}) for t in by_task},
        nonterminal_candidate_histograms={t:dict(sorted(h.items())) for t,h in candidate_hist.items()},
        initial_candidate_strata={str(k):accepted[k] for k in targets},
        unique_physical_queries=len(seen),family_count=len(families),
        frozen_original_dev_protected=True,physical_edges_and_costs_verified=True,
        label_source='adopted Qmap, finite distances recomputed; arrival from environment equality',
        normalized_relation_split=True,bytes=written,rejected=dict(rejected))
    atomic_json(out/'acceptance.json',acceptance)
    atomic_json(out/'ready.json',dict(samples=len(selected),smoke=False,relations_only=True))
    print(json.dumps(acceptance,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('config','source','frozen-split','out','split'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--workers',type=int,default=8)
    prepare(parser.parse_args())


if __name__=='__main__':main()
