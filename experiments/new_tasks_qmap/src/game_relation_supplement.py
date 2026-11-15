"""Generate exact two-number training goals on additional arithmetic roots."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.files import atomic_json
from grounded_llm.core.qmap.exact_graph import UnitGraphOracle
from grounded_llm.core.qmap.physical_data import save_scene
from grounded_llm.tasks.game24.environment import Game24
from grounded_llm.tasks.game24.relation_data import GameCorpus, load
from .relation_data import keys, materialize


def prepare(reference, out, roots, goals_per_root, seed):
    base = load(reference / 'graphs', feature_encoding='rational_bits')
    states = [v for scene in base.scenes for v in scene.values]
    protected = defaultdict(set)
    with np.load(reference / 'relations.npz') as data:
        for value in data['reserved_relations']:
            left, right = divmod(int(value), base.size)
            protected[states[left]].add(states[right])
            protected[states[right]].add(states[left])

    choices = [r for r in combinations(range(1, 16), 4) if r[-1] > 10 and r[1] <= 10]
    rng = np.random.default_rng(seed)
    env = Game24()
    feature_env = Game24(feature_encoding='rational_bits')
    out.mkdir(parents=True, exist_ok=False)
    graphs = out / 'graphs'
    manifest, pairs, ranks, blocked_pairs = [], [], [], []
    offset = 0
    for idx in rng.choice(len(choices), roots, replace=False):
        root = choices[idx]
        graph = env.graph(root)
        states = [env.canonical(row) for row in graph['metadata']['exact_rational_states']]
        state_id = {state: i for i, state in enumerate(states)}
        feature_env.features(states)
        children = graph['children']
        lengths = np.array(list(map(len, states)))
        blocked = {i: {state_id[v] for v in protected.get(s, ()) if v in state_id} for i, s in enumerate(states)}
        blocked_pairs.extend((offset+i, offset+j) for i, js in blocked.items() for j in js if i<=j)
        oracle = UnitGraphOracle(children)
        goals, distances, allowed = [], [], []
        for goal in rng.permutation(np.flatnonzero(lengths == 2)):
            truth = oracle.to_goal(goal)
            allowed_parent = np.ones(len(states)+1, dtype=bool)
            allowed_parent[list(blocked[goal])] = False
            safe = allowed_parent[:-1] & allowed_parent[children].all(axis=1)
            # Each goal must contribute an intact two-step decision.
            if not safe[0] or truth[0] != 2:
                continue
            sources = np.flatnonzero(safe & np.isfinite(truth) & (truth>0))
            ranks.extend((offset+s, offset+goal) for s in sources)
            goals.append(goal)
            distances.append(truth)
            allowed.append(allowed_parent[:-1])
            if len(goals) == goals_per_root:
                break
        if not goals:
            continue
        # One permitted fallback for broad distance sampling. Include all
        # nonterminal operands so the board sampler can draw the usual strata.
        for s in np.flatnonzero(lengths>=2):
            for j in rng.permutation(len(goals)):
                if allowed[j][s]:
                    pairs.append((offset+s,offset+goals[j]))
                    break
        path = f'scene_{len(manifest):03d}'
        distances=np.stack(distances)
        record = save_scene(graphs / path, np.arange(len(states))[:, None], children, goals,
            dict(task='game24',split='train',source={'numbers':list(root)},max_numbers=4,original_state=0,
                 training_goals=len(goals),symmetric=False), distances=distances,
            reverse=np.stack([oracle.from_goal(g) for g in goals]), state_dtype=np.int32)
        atomic_json(graphs / path / 'values.json', [list(map(str,state)) for state in states])
        manifest.append(dict(path=path,**record))
        offset += len(states)
    atomic_json(graphs / 'corpus.json',dict(task='game24',scenes=manifest,seed=seed))
    np.savez_compressed(out / 'training.npz',pairs=np.asarray(pairs,dtype=np.int64),ranks=np.asarray(ranks,dtype=np.int64),
                        blocked_pairs=np.asarray(blocked_pairs,dtype=np.int64).reshape(-1,2))
    if len(manifest)!=roots or any(x['training_goals']!=goals_per_root for x in manifest):
        raise ValueError('Supplemental root or goal budget was not filled')
    atomic_json(out / 'summary.json',dict(roots=len(manifest),states=offset,decisions=len(ranks),
        root_decisions=sum(x['training_goals'] for x in manifest),point_sources=len(pairs),
        protected_numerical_pairs=len(blocked_pairs),seed=seed))


def attach(base, data, path, encoding):
    extra=load(path/'graphs',feature_encoding=encoding)
    corpus=GameCorpus(base.scenes+extra.scenes)
    data=dict(data)
    with np.load(path/'training.npz') as extra_data:
        points=extra_data['pairs']+base.size
        tasks=extra_data['ranks']+base.size
        blocked=extra_data['blocked_pairs']+base.size
    extra_rows=materialize(corpus,tasks)
    data['pairs_train']=np.concatenate((data['pairs_train'],points))
    data['pair_distances_train']=np.r_[data['pair_distances_train'],corpus.distance(*points.T)]
    for key,value in extra_rows.items():
        data[key+'_train']=np.concatenate((data[key+'_train'],value))
    old=data['reserved_relations']
    data['reserved_relations']=np.unique(np.r_[keys(old//base.size,old%base.size,corpus.size),
                                               keys(*blocked.T,corpus.size)])
    protected=data['reserved_relations']
    valid=extra_rows['children']>=0
    child_keys=keys(extra_rows['children'][valid],np.broadcast_to(tasks[:,1,None],valid.shape)[valid],corpus.size)
    if (np.isin(keys(*points.T,corpus.size),protected).any() or
            np.isin(keys(*tasks.T,corpus.size),protected).any() or np.isin(child_keys,protected).any()):
        raise ValueError('Supplement contains protected point or candidate relations')
    return corpus,data


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--roots',type=int,required=True)
    parser.add_argument('--goals-per-root',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    prepare(args.reference,args.out,args.roots,args.goals_per_root,args.seed)
