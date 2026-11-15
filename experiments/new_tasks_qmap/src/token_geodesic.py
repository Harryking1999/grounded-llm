"""Build complete protected training paths outward from exact token goals."""
from grounded_llm.core.config import read_config
import json
from pathlib import Path
import sys

import numpy as np

from experiments.new_tasks_qmap.src.relation_data import load
from experiments.new_tasks_qmap.src.token_branches import permitted, point_pairs, save_bank

def main():
    reference, old_bank, output = map(Path,sys.argv[1:4])
    output.mkdir()
    config = read_config(reference/'config.json')
    corpus,data,_ = load(config,reference/'data')
    partition = np.load(reference/'data/endpoint_partition.npy')
    rng = np.random.default_rng(2026111127)
    goal_pool = data.get('training_goal_pool',np.flatnonzero(partition==0))
    goals = rng.choice(goal_pool,8192,replace=False)
    paths = np.full((len(goals),25),-1,dtype=np.int64)
    paths[:,0] = goals
    active = np.arange(len(goals))

    for depth in range(1,paths.shape[1]):
        pieces = []
        for start in range(0,len(active),512):
            ids = active[start:start+512]
            options = corpus.successors(paths[ids,depth-1])
            exact = corpus.distance(options,goals[ids,None])
            owner, slot = np.where(exact==depth)
            proposed = np.column_stack([options[owner,slot],goals[ids[owner]]])
            safe = permitted(corpus,data,partition,proposed)
            eligible = np.zeros(options.shape,dtype=bool)
            eligible[owner[safe],slot[safe]] = True
            priority = np.where(eligible,rng.random(options.shape),-1)
            take = priority.max(axis=1)>=0
            chosen = priority.argmax(axis=1)
            paths[ids[take],depth] = options[np.flatnonzero(take),chosen[take]]
            pieces.append(ids[take])
        active = np.concatenate(pieces) if pieces else np.empty(0,dtype=np.int64)
        if not len(active):
            break

    lengths = (paths>=0).sum(axis=1)-1
    if int((lengths>=11).sum())<128 or not (lengths>=20).any():
        raise ValueError('The exact admissible corpus did not supply enough long complete paths')

    owner, depth = np.where(paths[:,1:]>=0)
    depth += 1
    roots = paths[owner,depth]
    same_goal = np.column_stack([roots,goals[owner]])
    if not permitted(corpus,data,partition,same_goal).all() or not np.array_equal(corpus.distance(*same_goal.T),depth):
        raise ValueError('Exact outward path violates its length or protected decisions')
    subgoals = []
    for fraction in (.25,.5,.75):
        offset = np.floor(depth*fraction).astype(int)
        valid = offset>0
        rows = np.column_stack([roots[valid],paths[owner[valid],offset[valid]]])
        safe = permitted(corpus,data,partition,rows)
        if not np.array_equal(corpus.distance(*rows[safe].T),(depth-offset)[valid][safe]):
            raise ValueError('A subpath violated its exact teacher distance')
        subgoals.append(rows[safe])

    with np.load(old_bank) as old:
        previous = old['tasks_branches']; seeds = old['tasks_seed']
    training = np.unique(np.vstack([previous,same_goal,*subgoals]),axis=0)
    points = point_pairs(corpus,training)
    bank = dict(tasks_seed=seeds,pairs_seed=point_pairs(corpus,seeds),tasks_branches=training,pairs_branches=points)
    save_bank(corpus,bank,output)
    np.savez_compressed(output/'outward_paths.npz',paths=paths,lengths=lengths)
    all_sources, counts = np.unique(training[:,0],return_counts=True)
    summary = dict(goals=len(goals),paths_at_least_11=int((lengths>=11).sum()),paths_at_least_20=int((lengths>=20).sum()),
        path_lengths={str(int(d)):int((lengths==d).sum()) for d in np.unique(lengths)},
        same_goal_decisions=len(same_goal),admissible_subgoal_decisions=len(np.unique(np.vstack(subgoals),axis=0)),
        old_complete_decisions=len(previous),complete_decisions=len(training),point_relations=len(points),
        sources=len(all_sources),multi_goal_sources=int((counts>1).sum()),distinct_goals=len(np.unique(training[:,1])),
        scope='All path steps have exact descending teacher successors; all preserved decisions keep every legal action and every relation stays inside the original training split.')
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
