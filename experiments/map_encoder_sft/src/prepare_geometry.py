"""Freeze approved six-way data schedules and verify exact geometric labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from grounded_llm.tasks.geometric_relations import geometry_step
from .diagnostic_queue import read, write


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def draw(pool, n, rng):
    if not pool:
        raise ValueError('Empty required real-map pool')
    result = []
    while len(result) < n:
        result.extend(rng.permutation(pool).tolist()[:n-len(result)])
    return result


def prepare(root, previous, model):
    torch.set_num_threads(2)
    root.mkdir(exist_ok=True, parents=True)
    data = previous/'data'
    rows = read(data/'dataset.json')['rows']
    split = read(data/'split.json')
    ordinary = defaultdict(list)
    for index in dict.fromkeys(split['train']):
        ordinary[rows[index]['physical_map_id']].append(index)
    if len(ordinary) != 9:
        raise ValueError('Expected the frozen nine real maps')
    by_task = defaultdict(list)
    for mid, pool in ordinary.items():
        by_task[rows[pool[0]]['task']].append(mid)
    flags = defaultdict(lambda: defaultdict(list))
    for i in range(6):
        shard = read(previous/'hard_coverage_gpu'/f'shard_{i}.json')
        if not shard['complete']:
            raise ValueError('Broad screening incomplete')
        for mid, values in shard['maps'].items():
            for kind in ['wrong', 'inconsistent']:
                flags[mid][kind].extend(values[kind])
    rng = np.random.default_rng(20261112)
    schedules = {}
    for condition, fractions in [('geometry', (0, 1, 0)), ('mixed', (.5, .5, 0)), ('hard', (.5, .25, .25))]:
        real, geometric, hard = [round(450320*f) for f in fractions]
        entries = [(-1, False)]*geometric
        coverage = {}
        for task, maps in by_task.items():
            for mid in sorted(maps):
                nreal, nhard = [n//5//len(maps) for n in [real, hard]]
                if mid not in flags or not flags[mid]['wrong'] or not flags[mid]['inconsistent']:
                    raise ValueError('Required broad hard category missing: '+mid)
                nwrong = round(nhard*2/3)
                wrong = draw(flags[mid]['wrong'], nwrong, rng)
                inconsistent = draw(flags[mid]['inconsistent'], nhard-nwrong, rng)
                base = draw(ordinary[mid], nreal, rng)
                entries.extend((i, False) for i in base)
                entries.extend((i, True) for i in wrong+inconsistent)
                coverage[mid] = dict(task=task, uniform=nreal, hard=nhard,
                    distinct_uniform=len(set(base)), distinct_hard=len(set(wrong+inconsistent)),
                    wrong_pool=len(flags[mid]['wrong']), inconsistent_pool=len(flags[mid]['inconsistent']))
        if len(entries) != 450320:
            raise ValueError('Mixture quotas change update budget')
        rng.shuffle(entries)
        schedule = dict(dataset_sha256=split['dataset_sha256'], sources=[i for i, _ in entries],
                        hard_positions=[i for i, (_, h) in enumerate(entries) if h],
                        geometry=geometric, uniform_real=real, hard_real=hard, maps=coverage)
        path = root/(condition+'_schedule.json')
        write(path, schedule)
        schedules[condition] = dict(path=str(path), sha256=digest(path), maps=coverage,
                                    geometry=geometric, uniform_real=real, hard_real=hard)
    # These mathematical checks cover arbitrary density, candidate cardinality,
    # fresh/held combinations and the exact labels used by the normal loss.
    audit_rng = np.random.default_rng(551972)
    for index in range(1000):
        count = [2, 32, 64, 128, 192, 384, 664][index % 7]
        step = geometry_step(audit_rng, count, held=index % 5 == 0)
        vectors = step.map_batch.vectors[0].numpy()
        truth = np.max(np.abs(vectors-vectors[1]), axis=1)
        assert np.array_equal(truth[[0, *range(2, count+2)]], [step.current_map_distance, *step.candidate_map_distances])
        axes = audit_rng.permutation(128)
        scale = float(np.exp(audit_rng.uniform(np.log(.25), np.log(4))))
        transformed = vectors[:, axes].astype(np.float64)*scale
        changed = np.max(np.abs(transformed-transformed[1]), axis=1)
        assert np.allclose(changed, truth.astype(np.float64)*scale, rtol=1e-12, atol=1e-12)
        assert np.all((changed[:, None] < changed[None, :])[truth[:, None] < truth[None, :]])
        step.map_batch.validate(664)
    fixture = defaultdict(list)
    for index in range(240):
        held = index >= 120
        lo, hi = [(1, 64), (65, 192), (193, 664)][index % 3]
        step = geometry_step(audit_rng, int(audit_rng.integers(lo, hi+1)), held=held)
        name = ('held_combinations' if held else 'fresh_points')+'/'+str(index % 3)
        fixture[name].append(dict(task='geometry', key=hashlib.sha256(f'geometry-fixed-551972-{index}'.encode()).hexdigest(), step=step))
    file = root/'fixed_geometry.pt'
    torch.save(dict(fixture), file)
    geometric_spec = dict(file=str(file), sha256=digest(file), model=model,
                          counts={key: len(v) for key, v in fixture.items()}, long_diagnostic=True)
    for condition in schedules:
        write(root/(condition+'_acceptance.json'), dict(real=read(previous/'fixed_acceptance.json'),
              geometry=geometric_spec, diagnostic_only=condition == 'geometry'))
    original_audit = read(previous/'data_audit.json')
    required = dict(original_audit['required_sha256'])
    required.update({s['path']: s['sha256'] for s in schedules.values()})
    required[str(file)] = digest(file)
    for i in range(6):
        path = previous/'hard_coverage_gpu'/f'shard_{i}.json'
        required[str(path)] = digest(path)
    write(root/'data_audit.json', dict(status='passed', geometry_checked=1000, schedules=schedules,
          required_sha256=required, real_fixed_acceptance='unchanged',
          supervision='Linf of supplied vectors; no geometric metric or scores in model input',
          hard_selection='same actual failed snapshot as the full-pool frozen reader screen'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    for key in ['root', 'previous', 'model']:
        parser.add_argument('--'+key, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.previous, str(args.model))
