"""Freeze larger independent physical queries, excluding all training relations."""
import argparse,json,copy
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.map_relations import strict_pairs
from grounded_llm.tasks.path.reader import FrozenPathMap
from grounded_llm.tasks.state_graph_sft import StateTask
from grounded_llm.tasks.unified_relations import reencode
from .augment_relations import normalized_key
from .prepare_map_coverage import path_assets
from .prepare_unified import digest

def expand(root,quota,include_evaluation_maps=False):
    torch.set_num_threads(2);setup=json.loads((root/'setup.json').read_text());rows=json.loads((root/'data/dataset.json').read_text())['rows'];split=json.loads((root/'data/split.json').read_text())
    pools=defaultdict(list);protected=defaultdict(set)
    for i in dict.fromkeys(split['train']):
        row=rows[i];mid=row['physical_map_id'];pools[mid].append(i);protected[mid].update(k for k,terminal in zip(row['snapshot_relation_keys'],row['snapshot_terminal']) if not terminal)
    spec_path = root / 'fixed_acceptance.json'
    spec = json.loads(spec_path.read_text())
    fixed=torch.load(spec['file'],weights_only=False);rng=np.random.default_rng(2026111209);counts={}
    registry = dict(setup['maps'])
    matched_topology = {}
    if include_evaluation_maps:
        registry.update(setup['evaluation_maps'])
        training_paths = {mid: FrozenPathMap.load(Path(item['checkpoint'])).adjacency
                          for mid, item in setup['maps'].items() if mid.startswith('path_')}
        for mid, item in setup['evaluation_maps'].items():
            adjacency = FrozenPathMap.load(Path(item['checkpoint'])).adjacency
            matches = [name for name, graph in training_paths.items() if np.array_equal(graph, adjacency)]
            if mid == 'path_same_topology_independent':
                if len(matches) != 1:
                    raise ValueError(f'Expected one matching training topology, found {matches}')
                reference = matches[0]
                rows_on_topology = fixed[reference][:quota]
                if len(rows_on_topology) != quota:
                    raise ValueError('Paired comparison requires the full same-topology held-out fixture')
                historical = root / 'historical_same_topology_100.pt'
                if not historical.exists():
                    torch.save(fixed[mid], historical)
                fixed[mid] = [dict(row, step=reencode(row['step'], 'path', item, {})) for row in rows_on_topology]
                if any(not len(strict_pairs([row['step'].current_map_distance, *row['step'].candidate_map_distances]))
                       for row in fixed[mid]):
                    raise ValueError('Independent map has a tied-only paired query')
                matched_topology[mid] = reference
            elif matches:
                raise ValueError(f'Unseen topology matches training graph {matches}')
    for mid,item in registry.items():
        group=fixed[mid];used={x['key'] for x in group}
        if len(group)>=quota:
            counts[mid]=len(group)
            continue
        pool=pools[mid] if mid in pools else next(pool for name, pool in pools.items() if name.startswith('path_'))
        task=rows[pool[0]]['task'];attempts=0
        oracle=None
        if task=='path':oracle,_=path_assets(item['checkpoint'],root/'expanded_assets'/mid)
        while len(group)<quota and attempts<quota*200:
            attempts+=1;row=copy.deepcopy(rows[int(rng.choice(pool))]);row['map_checkpoint']=item['checkpoint']
            row.setdefault('context',{}).update(item.get('context',{}))
            if oracle:row['context']['oracle']=oracle
            env=StateTask(row,root/'source_data'/task)
            if task=='blocks':
                current=int(row['start'])
                for _ in range(int(rng.integers(0,5))):
                    children=list(env.transitions(current))
                    if not children:break
                    current=children[int(rng.integers(len(children)))][1]
                goal=current
                for _ in range(int(rng.integers(1,9))):
                    children=list(env.transitions(goal))
                    if not children:break
                    goal=children[int(rng.integers(len(children)))][1]
            else:
                size=2**(env.env.n+1) if task=='bridge' else env.env.size
                current,goal=map(int,rng.choice(size,2,replace=False))
            if current==goal:continue
            key=normalized_key(env,current,goal)
            if key in protected[mid] or key in used:continue
            step=env.make_step(current,goal)
            if not step.candidate_actions or not len(strict_pairs([step.current_map_distance,*step.candidate_map_distances])):continue
            group.append(dict(step=step,key=key,task=task));used.add(key)
            if len(group)%100==0:atomic_json(root/'expanded_evaluation_progress.json',dict(completed=counts,current_map=mid,count=len(group),attempts=attempts))
        if len(group)<quota:raise ValueError('Insufficient independently held relations for '+mid+': '+str(len(group)))
        counts[mid]=len(group);atomic_json(root/'expanded_evaluation_progress.json',dict(completed=counts,training_queries_added=0))
    # Publish atomically, before any first-epoch checkpoint is evaluated.
    output = root / ('fixed_acceptance_all_maps.pt' if include_evaluation_maps else 'fixed_acceptance.pt')
    temporary=output.with_suffix('.part');torch.save(fixed,temporary);temporary.replace(output)
    spec.update(file=str(output),sha256=digest(output),counts={k:len(v) for k,v in fixed.items()},
                paired_independent_topology=matched_topology)
    atomic_json(spec_path,spec)
    atomic_json(root/'expanded_evaluation_ready.json',dict(status='passed',counts=counts,
        paired_independent_topology=matched_topology,
        source='Fresh physical queries, normalized per-map relation keys excluded from all registered training snapshots; seeds predeclared; no model predictions used.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--quota',type=int,default=1000)
    p.add_argument('--include-evaluation-maps',action='store_true');a=p.parse_args();expand(a.root,a.quota,a.include_evaluation_maps)
