"""Prepare training-only path topologies and append certified Stage 1 observations."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from experiments.qwen_path_blocks.src.prepare_path_suite import regular_connected_graph
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.memory import MapBatch, q_map_batch
from grounded_llm.tasks.path.reader import FrozenPathMap
from grounded_llm.tasks.map_relations import strict_pairs
from grounded_llm.tasks.state_graph_sft import Step


def generate_maps(recipe, out, source):
    base = json.loads((source/recipe['map_recipe']).read_text())
    out.mkdir(parents=True, exist_ok=True)
    for seed in recipe['graph_seeds']:
        neighbors = regular_connected_graph(recipe['node_count'], recipe['degree'], random.Random(seed))
        graph = out/f'path_train_{seed}_suite.json'
        atomic_json(graph, {'cases': [dict(node_count=recipe['node_count'],
                                          neighbors={i:sorted(row) for i,row in neighbors.items()})]})
        training = dict(base['training'], seed=seed)
        config = dict(base, graph_suite=str(graph), training=training,
                      hypothesis='Fresh Linf map for a training-only Stage 1 path topology.')
        atomic_json(out/f'path_train_{seed}_config.json', config)


def choose_training_routes(eligible, distances, candidates, scores, rng, quota, sampling):
    if sampling == 'uniform':
        return eligible[rng.choice(len(eligible), size=quota, replace=False)]
    if sampling != 'mixed_depth_and_margin':
        raise ValueError(f'Unknown path coverage sampling: {sampling}')
    order = rng.permutation(len(eligible))
    uniform_count = min(quota // 2, len(order))
    uniform, pool = order[:uniform_count], order[uniform_count:]
    starts, goals = eligible[pool].T
    children = candidates[starts]
    values = np.where(children >= 0, scores[np.maximum(children, 0), goals[:, None]], np.inf)
    smallest = np.sort(values, axis=1)[:, :2]
    margins = smallest[:, 1] - smallest[:, 0]
    depths = distances[starts, goals]
    strata = []
    for depth in np.unique(depths):
        at_depth = depths == depth
        near = margins <= np.median(margins[at_depth])
        strata.extend(rows for rows in (pool[at_depth & near], pool[at_depth & ~near]) if len(rows))
    # Round robin across depths and small/large margins, exhausting small
    # strata without duplicates. The other half keeps the natural mixture.
    balanced = [row for i in range(max(map(len, strata), default=0))
                for group in strata if i < len(group) for row in group[i:i + 1]]
    return eligible[np.r_[uniform, np.asarray(balanced[:quota - uniform_count], dtype=np.int64)]]


@torch.inference_mode()
def failed_training_routes(reader, pairs, vectors, children, scores, rng):
    failed = []
    for batch in np.array_split(pairs, max(1, (len(pairs) + 63) // 64)):
        starts, goals = batch.T
        successors = children[starts]
        if (successors < 0).any():
            raise ValueError('Failure selection uses the complete regular training-graph forks')
        order = np.argsort(rng.random(successors.shape), axis=1)
        successors = np.take_along_axis(successors, order, axis=1)
        ids = np.column_stack((starts, goals, successors))
        values = vectors[ids]
        template = q_map_batch(values[0])
        fields = [getattr(template, name).expand(len(batch), -1) for name in ('roles', 'candidate_ids', 'valid')]
        _, _, predicted = reader.readout(MapBatch(values, *fields))
        choice_slots = np.r_[0, np.arange(2, ids.shape[1])]
        chosen = predicted[:, choice_slots].argmax(-1).numpy()
        targets = scores[ids[:, choice_slots], goals[:, None]]
        good = np.isclose(targets[np.arange(len(batch)), chosen], targets.min(-1), rtol=1e-7, atol=1e-8)
        failed.append(batch[~good])
    return np.concatenate(failed)


def append_paths(out, map_run, seed, quota, sampling='uniform', all_snapshots=False, challenge=None):
    acceptance = json.loads((map_run/'summary.json').read_text())['final']
    map_reader = FrozenPathMap.load(map_run/'best.pt')
    vectors = map_reader.encode(np.arange(len(map_reader.adjacency)))
    scores = map_reader.distance(vectors[:,None,:], vectors[None,:,:]).numpy()
    with np.load(map_run/'data.npz') as saved:
        distances, candidates, train_pairs = (saved[k] for k in ['distances','children','train_tasks'])
    rng = np.random.default_rng(seed)
    eligible = train_pairs[distances[train_pairs[:,0],train_pairs[:,1]]>=3]
    failures = 0
    if challenge is not None:
        pool = choose_training_routes(eligible, distances, candidates, scores, rng,
                                      min(len(eligible), max(quota, 16000)), 'mixed_depth_and_margin')
        hard = failed_training_routes(challenge, pool, vectors, candidates, scores, rng)
        failures = min(len(hard), quota // 2)
        chosen = hard[rng.choice(len(hard), size=failures, replace=False)]
        key = lambda rows: rows[:, 0] * len(vectors) + rows[:, 1]
        ordinary = eligible[~np.isin(key(eligible), key(chosen))]
        choice = np.vstack((chosen, choose_training_routes(ordinary, distances, candidates, scores, rng,
                                                          quota - failures, sampling)))
    else:
        choice = choose_training_routes(eligible, distances, candidates, scores, rng, quota, sampling)
    subdir = out/'trajectories'/f'coverage_{seed}'
    subdir.mkdir()
    rows = []
    for index,(start,goal) in enumerate(choice.tolist()):
        path = [start]
        while path[-1]!=goal:
            state = path[-1]
            children = candidates[state][candidates[state]>=0]
            next_nodes = children[distances[children,goal]==distances[state,goal]-1]
            path.append(int(rng.choice(next_nodes)))
        positions = (range(len(path)) if all_snapshots else
                     sorted({0,len(path)-2,len(path)-1,int(rng.integers(1,len(path)-2))}))
        steps = []
        for pos in positions:
            state = path[pos]
            children = candidates[state][candidates[state]>=0].tolist()
            values = scores[children,goal]
            nearest = tuple(np.flatnonzero(np.isclose(values,values.min())).astype(int)+1)
            steps.append(Step(state,goal,tuple(f'move({state},{child})' for child in children),tuple(children),
                              tuple(map(float,values)),float(scores[state,goal]),nearest,
                              q_map_batch(vectors[[state,goal,*children]]),str(state)))
        name = f'path_coverage_{seed}_{index:05d}'
        file = subdir/(name+'.pt')
        torch.save({'map': {'steps': steps}}, file)
        rows.append(dict(task='path',variant=f'training_topology_{seed}',start=start,goal=goal,trajectory_id=name,
                         prepared_file=str(file.relative_to(out/'trajectories')),shortest_moves=len(path)-1,
                         map_checkpoint=str(map_run/'best.pt')))
    return rows, dict(seed=seed,trajectories=len(rows),map=str(map_run/'best.pt'),
                      reader_failures_selected=failures,
                      sampling=sampling, all_snapshots=all_snapshots,
                      distances=dict(Counter(row['shortest_moves'] for row in rows)),
                      all_arrival=acceptance['all_routes']['success_rate'],test_arrival=acceptance['test']['routes']['success_rate'])


def pack(recipe, out, source, original_split, maps, forbidden):
    torch.set_num_threads(2)
    out.mkdir(parents=True)
    (out/'trajectories').mkdir()
    (out/'trajectories/base').symlink_to(source/'trajectories',target_is_directory=True)
    for file in ['q_vectors.f32','vector_bank.json']:
        (out/file).symlink_to(source/file)
    old_bytes = (source/'dataset.json').read_bytes()
    dataset = json.loads(old_bytes)
    original = json.loads(original_split.read_text())
    if hashlib.sha256(old_bytes).hexdigest()!=original['dataset_sha256']:
        raise ValueError('Original split and dataset differ')
    rows = dataset['rows']
    for row in rows:
        row['prepared_file'] = 'base/'+row['prepared_file']
    train = original['train'].copy()
    provenance = []
    adjacencies = [FrozenPathMap.load(path).adjacency for path in forbidden]
    challenge = None
    if recipe.get('reader_failure_checkpoint'):
        from grounded_llm.core.sft.modeling import build
        checkpoint = Path(recipe['reader_failure_checkpoint'])
        config = json.loads((checkpoint / 'state.json').read_text())['config']
        challenge = build(config, 'abstraction', recipe['reader_model_path'],
                          training=False, checkpoint_path=checkpoint).cpu().eval()
    for seed in recipe['graph_seeds']:
        map_run = maps/f'path_train_{seed}'
        summary = json.loads((map_run/'summary.json').read_text())['final']
        rates = [summary['all_routes']['success_rate'],summary['test']['routes']['success_rate']]
        if min(rates)<recipe['minimum_map_arrival_rate']:
            provenance.append(dict(seed=seed,passed=False,rates=rates))
            continue
        adjacency = FrozenPathMap.load(map_run/'best.pt').adjacency
        if any(np.array_equal(adjacency,old) for old in adjacencies):
            raise ValueError('Training graph duplicates an evaluation or another training graph')
        adjacencies.append(adjacency)
        extra, record = append_paths(out, map_run, seed, recipe['train_trajectories_per_graph'],
                                     recipe.get('route_sampling', 'uniform'), recipe.get('all_snapshots', False), challenge)
        train.extend(range(len(rows),len(rows)+len(extra)))
        rows.extend(extra)
        provenance.append(dict(record,passed=True))
    if len(train)==len(original['train']):
        raise ValueError(f'No added topology passed the map gate: {provenance}')
    atomic_json(out/'dataset.json',dataset)
    split = dict(original,train=train,tasks=dict(Counter(r['task'] for r in rows)),
                 dataset_sha256=hashlib.sha256((out/'dataset.json').read_bytes()).hexdigest())
    atomic_json(out/'split.json',split)
    atomic_json(out/'ready.json',dict(maps=provenance,added=len(train)-len(original['train']),
                                    original_development_set_unchanged=True,dataset_sha256=split['dataset_sha256']))


def pack_alternate_maps(recipe, out, source, original_split):
    """Add independently fitted vectors for existing, ranking-matched training observations."""
    torch.set_num_threads(2)
    raw = (source / 'dataset.json').read_bytes()
    dataset = json.loads(raw)
    split = json.loads(original_split.read_text())
    if hashlib.sha256(raw).hexdigest() != split['dataset_sha256']:
        raise ValueError('Source data and split do not match')
    original = list(split['train'])
    source_rows = dataset['rows']
    out.mkdir(parents=True)
    paths = out / 'trajectories'
    paths.mkdir()
    (paths / 'base').symlink_to(source / 'trajectories', target_is_directory=True)
    for name in ('q_vectors.f32', 'vector_bank.json'):
        (out / name).symlink_to(source / name)

    provenance = []
    added = []
    for spec in recipe['jobs']:
        seed = spec['seed']
        primary, alternate = (Path(spec[k]) for k in ('primary', 'alternate'))
        result = json.loads((alternate / 'summary.json').read_text())['final']
        rates = [result['all_routes']['success_rate'], result['test']['routes']['success_rate']]
        if min(rates) < recipe['minimum_map_arrival_rate']:
            provenance.append(dict(seed=seed, passed=False, rates=rates))
            continue
        with np.load(primary / 'data.npz') as left, np.load(alternate / 'data.npz') as right:
            for name in ('adjacency', 'membership', 'train_tasks', 'validation_tasks', 'test_tasks'):
                if not np.array_equal(left[name], right[name]):
                    raise ValueError(f'Alternate map changed the physical graph or split: {seed} {name}')
        checkpoint = alternate / 'best.pt'
        reader = FrozenPathMap.load(checkpoint)
        vectors = reader.encode(np.arange(len(reader.adjacency)))
        scores = reader.distance(vectors[:, None, :], vectors[None, :, :]).numpy()
        choices = [i for i in original if source_rows[i].get('variant') == f'training_topology_{seed}']
        rng = np.random.default_rng(seed)
        count = live_steps = 0
        directory = paths / f'alternate_{seed}'
        directory.mkdir()
        for i in rng.permutation(choices):
            row = source_rows[i]
            if Path(row['map_checkpoint']).resolve() != (primary / 'best.pt').resolve():
                raise ValueError(f'Unexpected source map for paired route {row["trajectory_id"]}')
            steps = torch.load(source / 'trajectories' / row['prepared_file'], weights_only=False)['map']['steps']
            matched = []
            for step in steps:
                current, goal, candidates = step.current, step.goal, step.candidate_destinations
                values = scores[list(candidates), goal]
                previous = strict_pairs([step.current_map_distance, *step.candidate_map_distances])
                current_pairs = strict_pairs([scores[current, goal], *values])
                if not np.array_equal(previous, current_pairs) or (not step.done and not len(previous)):
                    continue
                nearest = tuple(np.flatnonzero(np.isclose(values, values.min())).astype(int) + 1)
                matched.append(replace(step, candidate_map_distances=tuple(map(float, values)),
                    current_map_distance=float(scores[current, goal]), map_minimal_candidates=nearest,
                    map_batch=q_map_batch(vectors[[current, goal, *candidates]])))
            live = sum(not step.done for step in matched)
            if live < 2 or not any(step.done for step in matched):
                continue
            name = f'{row["trajectory_id"]}_alternate'
            file = directory / (name + '.pt')
            torch.save({'map': {'steps': matched}}, file)
            added.append(dict(row, trajectory_id=name, source_trajectory=row['trajectory_id'],
                prepared_file=str(file.relative_to(paths)), map_checkpoint=str(checkpoint)))
            count += 1
            live_steps += live
            if count == recipe['train_trajectories_per_graph']:
                break
        provenance.append(dict(seed=seed, passed=True, rates=rates, trajectories=count,
                               matched_nonterminal_steps=live_steps))
    if not added:
        raise ValueError(f'No certified alternate map provided matched routes: {provenance}')
    for row in source_rows:
        row['prepared_file'] = 'base/' + row['prepared_file']
    split['train'] = original + list(range(len(source_rows), len(source_rows) + len(added)))
    source_rows.extend(added)
    split['tasks'] = dict(Counter(row['task'] for row in source_rows))
    atomic_json(out / 'dataset.json', dataset)
    split['dataset_sha256'] = hashlib.sha256((out / 'dataset.json').read_bytes()).hexdigest()
    atomic_json(out / 'split.json', split)
    atomic_json(out / 'ready.json', dict(maps=provenance, added=len(added),
        original_development_set_unchanged=True, dataset_sha256=split['dataset_sha256']))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command',choices=['graphs','pack','pack-alternates'])
    for flag in ['config','source','out','original-split','maps']:
        parser.add_argument('--'+flag,type=Path)
    parser.add_argument('--forbidden',type=Path,nargs='*',default=[])
    args = parser.parse_args()
    recipe = read_config(args.config)
    if args.command=='graphs':
        generate_maps(recipe,args.out,args.source)
    elif args.command=='pack-alternates':
        pack_alternate_maps(recipe, args.out, args.source, args.original_split)
    else:
        pack(recipe,args.out,args.source,args.original_split,args.maps,args.forbidden)


if __name__=='__main__':
    main()
