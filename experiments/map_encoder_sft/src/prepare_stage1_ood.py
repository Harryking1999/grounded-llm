"""Prepare the existing OOD questions for direct Encoder evaluation."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.core.qmap.model import distance
from grounded_llm.tasks.map_relations import strict_pairs
from grounded_llm.tasks.path.reader import FrozenPathMap
from grounded_llm.tasks.state_graph_sft import StateTask

from .augment_relations import normalized_key
from .prepare_unified import digest


SMALL_MAPS = dict(blocks='blocks_primary', cube2='cube2_relative_goal',
                  puzzle8='puzzle8_goal_normalized', bridge='bridge6_primary')


def read(path):
    return json.loads(path.read_text())


def with_distances(step):
    vectors = step.map_batch.vectors[0]
    values = distance(vectors, vectors[1], 'linf').tolist()
    return replace(step, current_map_distance=values[0], candidate_map_distances=tuple(values[2:]))


def prepare(root, packed, compact, out, rush_map, game_map=None):
    torch.set_num_threads(2)
    setup = read(root / 'setup.json')
    train = read(root / 'data/split.json')['train']
    corpus = read(root / 'data/dataset.json')['rows']
    test = defaultdict(dict)
    for item in read(compact / 'members.json'):
        if item['cohort'] in ('small_ood', 'big_ood'):
            test[item['cohort']][item['pool_index']] = item['id']
    trained_graphs = {name: FrozenPathMap.load(Path(spec['checkpoint'])).adjacency
                      for name, spec in setup['maps'].items() if name.startswith('path_')}
    small = read(packed / 'small_ood/cases.json')
    old_path = Path(next(case['source_root'] for case in small if case['task'] == 'path')) / 'path'
    old_path_cases = {case['trajectory_id']: case for case in read(old_path / 'evaluation.json')}
    first_path = old_path_cases[next(case['source_trajectory'] for case in small if case['task'] == 'path')]
    old_topology = FrozenPathMap.load((old_path / first_path['map_checkpoint']).resolve()).adjacency
    path_maps = setup['maps'] | setup['evaluation_maps']
    matches = [name for name, spec in path_maps.items() if name.startswith('path_')
               and np.array_equal(FrozenPathMap.load(Path(spec['checkpoint'])).adjacency, old_topology)]
    if len(matches) != 1 or path_maps[matches[0]]['metric'] != 'linf':
        raise ValueError(f'Need one symmetric L-infinity map for the original small-OOD path questions: {matches}')
    path_map = matches[0]
    wanted_goals = defaultdict(set)
    for case in small:
        wanted_goals[case['task']].add(str(case['goal']))
    goal_seen, time_seen, wanted_keys = defaultdict(set), set(), defaultdict(set)
    rows, audit = [], []
    for cohort, count in (('small_ood', 625), ('big_ood', 750)):
        folder = packed / cohort
        spec = read(folder / 'ready.json')
        cases = small if cohort == 'small_ood' else read(folder / 'cases.json')
        if len(cases) != count or digest(folder / 'cases.json') != spec['file_sha256']['cases.json']:
            raise ValueError(f'Wrong question count in {cohort}')
        for i, case in enumerate(cases):
            task, uid = case['task'], case['id']
            partition = 'test' if i in test[cohort] else 'dev'
            if partition == 'test' and test[cohort][i] != uid:
                raise ValueError('Fixed test membership changed')
            key = hashlib.sha256(f'{cohort}/{uid}'.encode()).hexdigest()
            provenance = dict(id=uid, key=key, task=task, cohort=cohort, partition=partition,
                              variant=case['variant'], trajectory=case['source_trajectory'])
            origin = Path(case['source_root']) / task
            context = case['context']
            if cohort == 'small_ood':
                mid = path_map if task == 'path' else SMALL_MAPS[task]
                mapping = path_maps[mid]
                checkpoint = Path(mapping['checkpoint'])
                context = dict(context, **(mapping.get('context') or {}))
            elif task == 'rush_hour' and rush_map is not None:
                mid, checkpoint = 'rush_hour_linf', rush_map
            elif task == 'game24' and game_map is not None:
                mid, checkpoint = 'game24_linf', game_map
            else:
                reason = 'skipped_by_user' if task == 'token_swapping' else 'no_symmetric_linf_checkpoint'
                rows.append((dict(provenance, excluded=reason), None))
                continue
            env = StateTask(dict(task=task, map_checkpoint=str(checkpoint), context=context), origin)
            # Keep the complete candidate set and its original physical numbering.
            step = env.make_step(env.state(case['current']), env.state(case['goal']))
            if list(step.candidate_actions) != case['candidate_actions']:
                raise ValueError(f'Candidate bindings changed for {uid}')
            if env.reader.metric != 'linf':
                raise ValueError(f'Expected a checkpoint fitted with symmetric L-infinity: {checkpoint}')
            provenance.update(map=mid, map_checkpoint=str(checkpoint))
            if cohort == 'small_ood':
                relation = normalized_key(env, step.current, step.goal)
                wanted_keys[mid].add(relation)
                provenance.update(relation_key=relation, goal=str(case['goal']), times=tuple(context.get('times', ())))
            rows.append((provenance, with_distances(step)))

    overlap = defaultdict(set)
    for index in set(train):
        row = corpus[index]
        task, mid = row['task'], row['physical_map_id']
        goal = str(row['goal'])
        if goal in wanted_goals[task]:
            goal_seen[task].add(goal)
        if task == 'bridge':
            time_seen.add(tuple(row['context']['times']))
        if mid in wanted_keys:
            overlap[mid].update(wanted_keys[mid].intersection(row['snapshot_relation_keys']))

    groups = defaultdict(list)
    for item, step in rows:
        task, cohort, partition = (item[key] for key in ('task', 'cohort', 'partition'))
        audit.append(item)
        if step is None:
            continue
        label = f'{partition}/{cohort}/{task}'
        if cohort == 'small_ood':
            item['relation_seen'] = item['relation_key'] in overlap[item['map']]
            item['goal_seen'] = item['goal'] in goal_seen[task]
            item['times_seen'] = item['times'] in time_seen if task == 'bridge' else None
            item['topology_seen'] = item['map'] in trained_graphs if task == 'path' else None
            if item['relation_seen']:
                item['excluded'] = 'seen_normalized_relation'
                continue
            if task == 'bridge' and item['times_seen']:
                item['excluded'] = 'seen_crossing_times'
                continue
            if task == 'path' and item['topology_seen']:
                label = f'{partition}/same_topology/{task}'
        distances = [step.current_map_distance, *step.candidate_map_distances]
        if not len(strict_pairs(distances)):
            item['excluded'] = 'all_distances_tied'
            continue
        item['evaluation_group'] = label
        groups[label].append(dict(step=step, task=task, key=item['key']))
    if Counter((x['cohort'], x['partition']) for x in audit) != {
        ('small_ood', 'dev'): 125, ('small_ood', 'test'): 500,
        ('big_ood', 'dev'): 450, ('big_ood', 'test'): 300,
    }:
        raise ValueError('Unexpected OOD development/test composition')
    out.mkdir(parents=True, exist_ok=False)
    fixture = out / 'cases.pt'
    torch.save(dict(groups), fixture)
    atomic_json(out / 'members.json', audit)
    checkpoints = {item['map_checkpoint'] for item in audit if 'map_checkpoint' in item}
    atomic_json(out / 'maps.json', {path: digest(path) for path in sorted(checkpoints)})
    atomic_json(out / 'spec.json', dict(file=str(fixture), sha256=digest(fixture),
                model=setup['model'], long_diagnostic=True, counts={key: len(value) for key, value in groups.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    for name in ('root', 'packed', 'compact', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--rush-map', type=Path)
    parser.add_argument('--game-map', type=Path)
    args = parser.parse_args()
    prepare(args.root, args.packed, args.compact, args.out, args.rush_map, args.game_map)
