"""Select and pack a smaller, fixed endpoint evaluation from existing Q banks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.sequence_ranking import OOD_TASKS, RECORD, TASKS, bucket
from .prepare_sequence_ranking import file_sha


def pick(rng, pool, count):
    if len(pool) < count:
        raise ValueError(f'Only {len(pool)} cases available for a quota of {count}')
    return [pool[i] for i in rng.choice(len(pool), count, replace=False)]


def known_tasks(path, records, ready, rng):
    special = np.load(path/'special.npy').tolist()
    groups = defaultdict(list)
    for index in special:
        row = records[index]
        groups[int(row['task']), bucket(row['candidates']) if row['task'] == 0 else 0].append(index)
    pair_groups = defaultdict(list)
    for first, second in ready['goal_pairs']:
        a, b = records[first], records[second]
        if a['task'] == b['task'] == 0 and a['candidates'] == b['candidates']:
            pair_groups[bucket(a['candidates'])].append((first, second))
    selected, diagnostics, pairs = [], [], []
    for (task, band), pool in sorted(groups.items()):
        if task == 0:
            band_pairs = pick(rng, pair_groups[band], 5)
            paired = [index for pair in band_pairs for index in pair]
            regular = pick(rng, [index for index in pool if index not in paired], 10)
            selected.extend(paired)
            pairs.extend(band_pairs)
        else:
            regular = pick(rng, pool, 100)
        selected.extend(regular)
        diagnostics.extend(pick(rng, regular, 4 if task == 0 else 20))
    if len(selected) != 500 or len(set(selected)) != 500 or len(diagnostics) != 100 or len(pairs) != 25:
        raise ValueError('Unexpected known-task evaluation composition')
    return selected, diagnostics, pairs


def ood_tasks(path, rng):
    pools = defaultdict(lambda: defaultdict(list))
    for index, case in enumerate(json.loads((path/'cases.json').read_text())):
        pools[case['task']][case['variant']].append(index)
    selected = []
    for variants in pools.values():
        total = sum(map(len, variants.values()))
        quotas = {key: len(values)*100//total for key, values in variants.items()}
        remainders = sorted(variants, key=lambda key: (-(len(variants[key])*100 % total), key))
        for key in remainders[:100-sum(quotas.values())]:
            quotas[key] += 1
        for key, pool in sorted(variants.items()):
            selected.extend(pick(rng, pool, quotas[key]))
    return selected


def pack(args):
    paths = {'id': args.original, 'small_ood': args.ood/'small_ood', 'big_ood': args.ood/'big_ood'}
    metadata = {key: json.loads((path/'ready.json').read_text()) for key, path in paths.items()}
    records = {key: np.memmap(path/'records.bin', mode='r', dtype=RECORD) for key, path in paths.items()}
    tasks = (*TASKS, *OOD_TASKS)
    base = metadata['id']
    rng = np.random.default_rng(base['seed'])
    id_rows, special, pairs = known_tasks(paths['id'], records['id'], base, rng)
    selections = dict(id=id_rows, **{key: ood_tasks(paths[key], rng) for key in ('small_ood', 'big_ood')})
    counts = {key: len(values) for key, values in selections.items()}
    if counts != {'id': 500, 'small_ood': 500, 'big_ood': 300}:
        raise ValueError('Unexpected endpoint cohort size')
    args.out.mkdir(parents=True, exist_ok=False)
    metric, weights, slots, packed, ids, cohorts, members = {}, {}, [], [], [], [], []
    vector_count = slot_count = 0
    with (args.out/'bank.f32').open('wb') as stream:
        for key, selected in selections.items():
            path, ready = paths[key], metadata[key]
            if ready['training_dataset_sha256'] != base['training_dataset_sha256']:
                raise ValueError('Evaluation pools have different training sources')
            original_ids = np.load(path/'original_ids.npy', mmap_mode='r')
            selection = records[key][selected].copy()
            source_slots = np.memmap(path/'slots.u32', mode='r', dtype='<u4')
            source_bank = ready['base_bank']
            bank = np.memmap(path/source_bank['path'], mode='r', dtype='<f4', shape=(source_bank['rows'], source_bank['width']))
            if source_bank['width'] != base['base_bank']['width'] or ready['delta_rows']:
                raise ValueError('Evaluation requires a compatible packed Q bank')
            raw = []
            for source_index, row in zip(selected, selection):
                size = int(row['candidates'])+2
                offset = int(row['offset'])
                raw.append(source_slots[offset:offset+size])
                row['offset'] = slot_count
                slot_count += size
                task_id = str(int(row['task']))
                if metric.setdefault(task_id, ready['metrics'][task_id]) != ready['metrics'][task_id]:
                    raise ValueError(f'Distance metric differs for {tasks[int(task_id)]}')
                weights.setdefault(task_id, ready['weights'][task_id])
                members.append(dict(id=int(original_ids[source_index]), cohort=key,
                                    task=tasks[int(task_id)], candidates=size-2, pool_index=source_index))
            unique, remap = np.unique(np.concatenate(raw), return_inverse=True)
            bank[unique].tofile(stream)
            slots.append((remap+vector_count).astype('<u4'))
            vector_count += len(unique)
            packed.append(selection)
            ids.extend(map(int, original_ids[selected]))
            cohorts.extend([key]*len(selected))
    if len(set(ids)) != len(ids):
        raise ValueError('Overlapping endpoint case IDs')
    lookup = {old: new for new, old in enumerate(id_rows)}
    mapped_pairs = [[lookup[i] for i in pair] for pair in pairs]
    np.concatenate(packed).tofile(args.out/'records.bin')
    np.concatenate(slots).tofile(args.out/'slots.u32')
    np.save(args.out/'original_ids.npy', np.asarray(ids, dtype=np.int64))
    np.save(args.out/'cohorts.npy', np.asarray(cohorts))
    np.save(args.out/'test.npy', rng.permutation(len(ids)).astype(np.int64))
    np.save(args.out/'special.npy', rng.permutation([lookup[i] for i in special]).astype(np.int64))
    atomic_json(args.out/'members.json', members)
    hashes = {p.name: file_sha(p) for p in sorted(args.out.iterdir())}
    ready = dict(version=1, tasks=tasks, seed=base['seed'], training_dataset_sha256=base['training_dataset_sha256'],
                 dataset_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                 file_sha256=hashes, delta_rows=0, base_bank=dict(path='bank.f32', rows=vector_count, width=base['base_bank']['width']),
                 weights=weights, metrics=metric, goal_pairs=mapped_pairs, cohort_counts=counts,
                 task_counts={key: dict(Counter(m['task'] for m in members if m['cohort'] == key)) for key in counts},
                 evaluation_counts=dict(test=len(ids), special=len(special), goal=2*len(pairs)))
    atomic_json(args.out/'ready.json', ready)
    print(json.dumps(ready))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    for name in ('original', 'ood', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    pack(parser.parse_args())
