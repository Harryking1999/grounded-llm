"""Pack frozen subclass and task-type cohorts for the sequence evaluator."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import OOD_TASKS, RECORD, TASKS, bucket, distance_groups
from grounded_llm.tasks.state_graph_sft import StateTask
from .augment_relations import physical_key
from .prepare_sequence_ranking import file_sha


def heldout_goal_rows(rows, split, task, existing_roots, rng):
    trained_goals = {str(rows[i]['goal']) for i in split['train'] if rows[i]['task'] == task}
    choices = [i for i in split['dev'] if rows[i]['task'] == task and i not in existing_roots
               and str(rows[i]['goal']) not in trained_goals]
    rng.shuffle(choices)
    used_goals = set()
    selected = []
    for index in choices:
        goal = str(rows[index]['goal'])
        if goal in used_goals:
            continue
        used_goals.add(goal)
        selected.append(dict(rows[index], variant='unseen_goal_id', source_row=index))
        if len(selected) == 125:
            return selected
    raise ValueError(f'{task} needs 125 distinct held-out goals')


def pack(out, rows, cohort, training, first_id):
    out.mkdir()
    tasks = (*TASKS, *OOD_TASKS)
    width = training['base_bank']['width']
    records = np.empty(len(rows), dtype=RECORD)
    manifest, slots, vectors = [], [], {}
    metrics, queries = {}, set()
    task_counts = Counter()
    stats = defaultdict(list)
    weight = {str(i): {str(b): 1. for b in range(5)} if task == 'blocks' else {'all': 1.}
              for i, task in enumerate(tasks)}
    checkpoint_hash = lru_cache(maxsize=None)(file_sha)
    with (out/'bank.f32').open('wb') as bank:
        for i, (row, root) in enumerate(rows):
            task = row['task']
            env = StateTask(row, root/task)
            start, goal = env.state(row['start']), env.state(row['goal'])
            step = env.make_step(start, goal)
            count = len(step.candidate_actions)
            q = step.map_batch.vectors[0].detach().numpy()
            if step.done or not 1 <= count <= 664 or q.shape != (count+2, width):
                raise ValueError(f'Invalid sequence input for {row["trajectory_id"]}')
            if q.dtype != np.float32 or not np.isfinite(q).all():
                raise ValueError('Expected finite FP32 Q vectors')
            digest = checkpoint_hash(env.checkpoint)
            query = hashlib.blake2b((physical_key(row)+digest).encode(), digest_size=16).digest()
            if query in queries:
                raise ValueError(f'Duplicate query {row["trajectory_id"]}')
            queries.add(query)
            binding = int.from_bytes(hashlib.blake2b(repr((task, start, step.candidate_actions)).encode(),
                                     digest_size=8).digest(), 'little')
            task_id = tasks.index(task)
            metric = dict(metric=env.reader.metric, group_size=env.reader.encoder.group_size)
            if metrics.setdefault(str(task_id), metric) != metric:
                raise ValueError(f'Inconsistent map distance for {task}')
            records[i] = (i, 0, count, len(slots), task_id, 0, binding, query)
            for vector in q:
                raw = vector.astype('<f4', copy=False).tobytes()
                if raw not in vectors:
                    vectors[raw] = len(vectors)
                    bank.write(raw)
                slots.append(vectors[raw])
            comparable = bool(distance_groups([step.current_map_distance, *step.candidate_map_distances]).max())
            task_counts[task] += 1
            stats[task].append((count, comparable, row['variant']))
            manifest.append(dict(id=first_id+i, source_trajectory=row['trajectory_id'],
                                 source_root=str(root), source_row=row.get('source_row'),
                                 task=task, variant=row['variant'], cohort=cohort, step=0,
                                 current=row['start'], goal=row['goal'], context=row.get('context', {}),
                                 candidate_actions=step.candidate_actions, candidate_count=count,
                                 map_sha256=digest, has_strict_order=comparable))
    records.tofile(out/'records.bin')
    np.asarray(slots, dtype='<u4').tofile(out/'slots.u32')
    np.save(out/'original_ids.npy', np.arange(first_id, first_id+len(rows), dtype=np.int64))
    np.save(out/'test.npy', np.arange(len(rows), dtype=np.int64))
    atomic_json(out/'cases.json', manifest)
    files = {p.name: file_sha(p) for p in sorted(out.iterdir())}
    summary = {task: dict(questions=len(values), eligible=sum(x[1] for x in values),
                          candidate_min=min(x[0] for x in values), candidate_max=max(x[0] for x in values),
                          candidate_median=float(np.median([x[0] for x in values])),
                          variants=dict(Counter(x[2] for x in values))) for task, values in stats.items()}
    summary['blocks_candidate_bands'] = dict(Counter(bucket(x[0]) for x in stats.get('blocks', [])))
    ready = dict(version=1, cohort=cohort, tasks=tasks, seed=training['seed'],
                 training_dataset_sha256=training['dataset_sha256'],
                 dataset_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                 source_dataset_sha256=training['source_dataset_sha256'],
                 source_split_sha256=training['source_split_sha256'], file_sha256=files,
                 base_bank=dict(path='bank.f32', rows=len(vectors), width=width), delta_rows=0,
                 metrics=metrics, weights=weight, goal_pairs=[], evaluation_counts={'test': len(rows)},
                 task_counts=dict(task_counts), summary=summary)
    atomic_json(out/'ready.json', ready)
    return ready


def prepare(args):
    torch.set_num_threads(1)
    source, bank = args.source.resolve(), args.bank.resolve()
    training = json.loads((args.training_data/'ready.json').read_text())
    if file_sha(args.split) != training['source_split_sha256']:
        raise ValueError('Split does not belong to the trained sequence data')
    source_file = source/'dataset.json'
    if file_sha(source_file) != training['source_dataset_sha256']:
        raise ValueError('Source does not belong to the trained sequence data')
    rows = json.loads(source_file.read_bytes())['rows']
    split = json.loads(args.split.read_text())
    old = json.loads((bank/'evaluation.json').read_text())
    records = np.memmap(args.training_data/'records.bin', mode='r', dtype=RECORD)
    selected = records[np.r_[np.load(args.training_data/'dev.npy'), np.load(args.training_data/'test.npy')]]
    existing_roots = set(map(int, selected['source'][selected['step'] == 0]))
    rng = np.random.default_rng(training['seed'])
    small = [(row, bank) for row in old if row['cohort'] == 'small_ood'
             and row['task'] in ('blocks', 'path', 'bridge')]
    for task in ('cube2', 'puzzle8'):
        small.extend((row, source) for row in heldout_goal_rows(rows, split, task, existing_roots, rng))
    big = [(row, bank) for row in old if row['cohort'] == 'big_ood' and row['task'] in OOD_TASKS]
    if Counter(r['task'] for r, _ in small) != dict.fromkeys(TASKS, 125):
        raise ValueError('Unexpected small OOD cohort size')
    if Counter(r['task'] for r, _ in big) != dict.fromkeys(OOD_TASKS, 250):
        raise ValueError('Unexpected big OOD cohort size')
    args.out.mkdir(parents=True, exist_ok=False)
    first_id = training['all_steps']
    results = {'small_ood': pack(args.out/'small_ood', small, 'small_ood', training, first_id),
               'big_ood': pack(args.out/'big_ood', big, 'big_ood', training, first_id+len(small))}
    print(json.dumps({k: {name: v[name] for name in ('dataset_sha256', 'evaluation_counts', 'summary')}
                      for k, v in results.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    for name in ('source', 'bank', 'split', 'training-data', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    prepare(parser.parse_args())
