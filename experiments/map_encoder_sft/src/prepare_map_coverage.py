"""Expand the existing five-task corpus across registered frozen maps.

Reuse task rules, exact routes, complete successors and Qmap ranking labels.
Prioritize reader errors on newly generated training questions. No model or
inference feature changes are made by this data preparation entry point.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.contextual import augment_coordinates
from grounded_llm.core.reader.memory import CURRENT, GOAL, MapBatch
from grounded_llm.core.sft.modeling import build
from grounded_llm.tasks.map_relations import load_steps
from grounded_llm.tasks.state_graph_sft import StateTask
from .augment_relations import physical_key
from .augment_wide_relations import block_endpoints, exact_route, graph_endpoints
from .prepare_sequence_ood import pack as pack_evaluation


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def path_assets(checkpoint, out):
    from grounded_llm.tasks.path.environment import action_catalog
    from grounded_llm.tasks.path.reader import FrozenPathMap
    reader = FrozenPathMap.load(Path(checkpoint))
    actions, _ = action_catalog(reader.adjacency)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'graph.npz', adjacency=reader.adjacency, actions=actions)
    return str(out / 'oracle.npy'), len(reader.adjacency)


def publish_questions(part, rows, spec, cfg, split, source, ordinal, evaluation_only):
    packed = part / 'evaluation'
    if (packed / 'ready.json').exists():
        return
    if packed.exists():
        packed.rename(part / f'incomplete_evaluation_{time.time_ns()}')
    training = dict(seed=cfg['seed'], dataset_sha256=split['dataset_sha256'],
        source_dataset_sha256=split['dataset_sha256'],
        source_split_sha256=digest(source / 'split.json'),
        base_bank=json.loads((source / 'vector_bank.json').read_text()))
    pack_evaluation(packed, [(row, Path(cfg['task_assets'])) for row in rows],
        'unseen_map' if evaluation_only else 'seen_map_heldout_questions', training,
        200000000 + ordinal * cfg['evaluation_questions_per_map'])
    atomic_json(packed / 'map_condition.json', dict(
        map_id=spec['map_id'], task=spec['task'], checkpoint=spec['checkpoint'],
        map_sha256=spec['sha256'],
        role='unseen_map' if evaluation_only else 'seen_map_heldout_questions'))


@torch.inference_mode()
def reader_failure(model, steps, device, rng):
    live = [step for step in steps if not step.done]
    positions = sorted({0, int(rng.integers(len(live)))})
    for position in positions:
        step = live[position]
        truth = np.asarray([step.current_map_distance, *step.candidate_map_distances])
        best = np.isclose(truth, truth.min(), rtol=1e-7, atol=1e-8)
        batch = to_device(step.map_batch, device)
        for distribution in ('uniform', 'log_uniform'):
            vectors = augment_coordinates(batch.vectors, dict(
                axis_permutation=True, positive_scale=[.25, 4.],
                scale_distribution=distribution))
            changed = MapBatch(vectors, batch.roles, batch.candidate_ids, batch.valid)
            _, _, scores = model.readout(changed)
            valid = (batch.roles[0] != GOAL) & batch.valid[0]
            ids = torch.where(batch.roles[0] == CURRENT, 0, batch.candidate_ids[0])
            order = ids[valid].argsort()
            choice = int(scores[0, valid][order].argmax())
            if not best[choice]:
                return True
    return False


def prepare(args):
    cfg = read_config(args.config)
    torch.set_num_threads(cfg.get('cpu_threads', 2))
    torch.manual_seed(cfg['seed'] + args.shard)
    source = Path(cfg['source'])
    rows = json.loads((source / 'dataset.json').read_text())['rows']
    split = json.loads((source / 'split.json').read_text())
    if digest(source / 'dataset.json') != split['dataset_sha256']:
        raise ValueError('Source corpus and training split do not match')
    pools = {task: [i for i in split['train'] if rows[i]['task'] == task]
             for task in cfg['tasks']}
    protected = {physical_key(rows[i]) for i in split['dev']}
    for file in cfg.get('protected_question_files', []):
        for row in json.loads(Path(file).read_text()):
            if row['task'] in pools:
                protected.add(physical_key(row))
    checkpoint = Path(cfg['failure_readers'][args.shard % len(cfg['failure_readers'])])
    model_cfg = json.loads((checkpoint / 'state.json').read_text())['config']
    model = build(model_cfg, 'abstraction', cfg['model_path'], training=False,
                  checkpoint_path=checkpoint).to(args.device).eval()
    out = Path(cfg['out'])
    out.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(cfg['map_registry']).read_text())['maps']
    for ordinal, spec in enumerate(specs):
        if ordinal % args.shards != args.shard:
            continue
        map_id, task = spec['map_id'], spec['task']
        part = out / 'maps' / map_id
        part.mkdir(parents=True, exist_ok=True)
        if (part / 'ready.json').exists():
            continue
        if digest(spec['checkpoint']) != spec['sha256']:
            raise ValueError(f'Frozen map changed: {map_id}')
        rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], ordinal]))
        evaluation_only = args.command == 'evaluate-questions'
        quota = 0 if evaluation_only else cfg['new_trajectories_per_map'][task]
        wanted_hard = round(quota * cfg['failure_fraction'])
        chosen, seen, hard_count, attempts = [], set(), 0, 0
        evaluation_file = part / 'evaluation_rows.json'
        fixed_root = cfg.get('fixed_evaluation_root')
        if fixed_root and not evaluation_file.exists():
            import shutil
            fixed = Path(fixed_root) / map_id
            shutil.copyfile(fixed / 'evaluation_rows.json', evaluation_file)
            (part / 'evaluation').symlink_to(fixed / 'evaluation', target_is_directory=True)
        evaluation_rows = (json.loads(evaluation_file.read_text())
                           if evaluation_file.exists() else [])
        protected.update(physical_key(row) for row in evaluation_rows)
        if len(evaluation_rows) == cfg['evaluation_questions_per_map']:
            publish_questions(part, evaluation_rows, spec, cfg, split, source,
                              ordinal, evaluation_only)
        size = None
        if task == 'path':
            oracle, size = path_assets(spec['checkpoint'], part / 'assets')
        while (len(chosen) < quota or len(evaluation_rows) < cfg['evaluation_questions_per_map']) and attempts < cfg['maximum_attempts_per_map']:
            attempts += 1
            index = int(rng.choice(pools[task]))
            original = rows[index]
            template = deepcopy(original)
            template['map_checkpoint'] = spec['checkpoint']
            root = Path(cfg['task_assets']) / task
            context = template.setdefault('context', {})
            if task == 'path':
                context['oracle'] = oracle
                path = list(map(int, rng.choice(size, 2, replace=False)))
            else:
                path = [int(step.current) for step in load_steps(source, original)]
                if 'oracle' in context:
                    context['oracle'] = str(root / 'oracle.npy')
            if task == 'bridge' and len(context['times']) != spec.get('people', 5):
                context['times'] = sorted(map(int, rng.choice(
                    np.arange(1, spec['maximum_time'] + 1), spec['people'], replace=False)))
                path = list(map(int, rng.choice(2 ** (spec['people'] + 1), 2, replace=False)))
            env = StateTask(template, root, args.device)
            mode = ('general', 'goal_pair', 'off_route')[attempts % 3]
            if task == 'blocks':
                bounds = cfg['blocks_candidate_bins'][attempts % len(cfg['blocks_candidate_bins'])]
                endpoints = block_endpoints(path, mode, bounds, rng)
            else:
                endpoints = graph_endpoints(env, path, mode, rng)
            if endpoints is None:
                continue
            start, goals, _ = endpoints
            goal = int(goals[int(rng.integers(len(goals)))])
            template.update(start=str(start) if task == 'blocks' else start,
                            goal=str(goal) if task == 'blocks' else goal)
            key = physical_key(template)
            if key in protected or key in seen:
                continue
            route = exact_route(env, start, goal)
            if route is None:
                continue
            states, actions, cost = route
            steps = [env.make_step(state, goal) for state in states]
            if (len(steps) < 3 or not steps[-1].done or
                    any(not torch.isfinite(s.map_batch.vectors).all() for s in steps)):
                continue
            if len(evaluation_rows) < cfg['evaluation_questions_per_map']:
                question = deepcopy(template)
                question.update(trajectory_id=f'{map_id}_heldout_{len(evaluation_rows):04d}',
                                variant=template.get('variant', 'map_coverage'),
                                reference_actions=actions, reference_cost=cost)
                evaluation_rows.append(question)
                protected.add(key)
                atomic_json(evaluation_file, evaluation_rows)
                if len(evaluation_rows) == cfg['evaluation_questions_per_map']:
                    publish_questions(part, evaluation_rows, spec, cfg, split, source,
                                      ordinal, evaluation_only)
                continue
            hard = reader_failure(model, steps, args.device, rng)
            ordinary_count = len(chosen) - hard_count
            if not hard and ordinary_count >= quota - wanted_hard:
                continue
            name = f'{map_id}_{len(chosen):06d}'
            file = part / (name + '.pt')
            pending = file.with_suffix('.part')
            torch.save({'map': {'steps': steps}}, pending)
            pending.replace(file)
            row = {k: deepcopy(template[k]) for k in
                   ('task', 'variant', 'operation', 'context', 'start', 'goal') if k in template}
            row.update(trajectory_id=name, source_trajectory=original['trajectory_id'],
                       prepared_file=str(file.relative_to(out / 'maps')),
                       map_checkpoint=spec['checkpoint'], map_id=map_id,
                       map_sha256=spec['sha256'], reference_actions=actions,
                       reference_cost=cost, graph_sft=True, reader_failure=hard,
                       coverage_mode=mode)
            chosen.append(row)
            seen.add(key)
            hard_count += int(hard)
            if len(chosen) % cfg['log_every'] == 0:
                atomic_json(part / 'progress.json', dict(map_id=map_id, task=task,
                    trajectories=len(chosen), quota=quota, reader_failures=hard_count,
                    attempts=attempts, observed=time.time()))
        if len(chosen) != quota or len(evaluation_rows) != cfg['evaluation_questions_per_map']:
            atomic_json(part / 'failed.json', dict(map_id=map_id, task=task,
                trajectories=len(chosen), quota=quota, reader_failures=hard_count,
                attempts=attempts, reason='Coverage quota not reached; do not start next training'))
            raise RuntimeError(f'Incomplete coverage for {map_id}: {len(chosen)}/{quota}')
        atomic_json(part / 'rows.json', chosen)
        atomic_json(part / 'ready.json', dict(map_id=map_id, task=task,
            map_sha256=spec['sha256'], trajectories=len(chosen),
            reader_failures=hard_count, ordinary=len(chosen)-hard_count,
            source_checkpoint=str(checkpoint), observed=time.time(),
            evaluation_questions=len(evaluation_rows),
            evaluation_data=str(part / 'evaluation'),
            role='unseen_map' if evaluation_only else 'training'))


def merge(args):
    cfg = read_config(args.config)
    out, source = Path(cfg['out']), Path(cfg['source'])
    registry = json.loads(Path(cfg['map_registry']).read_text())['maps']
    rows = json.loads((source / 'dataset.json').read_text())['rows']
    split = json.loads((source / 'split.json').read_text())
    if digest(source / 'dataset.json') != split['dataset_sha256']:
        raise ValueError('Original split changed during preparation')
    def normalized(path):
        value = str(path)
        for before, after in cfg.get('path_relocations', {}).items():
            value = value.replace(before, after)
        return value
    aliases = {normalized(alias): spec['map_id'] for spec in registry
               for alias in [spec['checkpoint'], *spec.get('aliases', [])]}
    for row in rows:
        checkpoint = Path(row['map_checkpoint'])
        if not checkpoint.is_absolute():
            checkpoint = Path(cfg['task_assets']) / row['task'] / checkpoint
        row['map_id'] = aliases[normalized(checkpoint)]
    (out / 'trajectories').mkdir(exist_ok=True)
    for alias, target in [('base', source / 'trajectories'), ('maps', out / 'maps')]:
        (out / 'trajectories' / alias).symlink_to(target, target_is_directory=True)
    for name in ('q_vectors.f32', 'vector_bank.json'):
        (out / name).symlink_to(source / name)
    for row in rows:
        row['prepared_file'] = 'base/' + row['prepared_file']
    train = list(split['train'])
    coverage = []
    for spec in registry:
        part = out / 'maps' / spec['map_id']
        record = json.loads((part / 'ready.json').read_text())
        added = json.loads((part / 'rows.json').read_text())
        if record['map_sha256'] != spec['sha256'] or not added:
            raise ValueError(f'Map has no verified training coverage: {spec["map_id"]}')
        for row in added:
            row['prepared_file'] = 'maps/' + row['prepared_file']
        train.extend(range(len(rows), len(rows)+len(added)))
        rows.extend(added)
        coverage.append(record)
    atomic_json(out / 'dataset.json', dict(rows=rows))
    split.update(train=train, dataset_sha256=digest(out / 'dataset.json'),
                 tasks=dict(Counter(row['task'] for row in rows)))
    atomic_json(out / 'split.json', split)
    # Match the trainer's task-interleaving and complete-global-batch trimming.
    from itertools import zip_longest
    by_task = {}
    for index in train:
        by_task.setdefault(rows[index]['task'], []).append(index)
    used = [i for group in zip_longest(*by_task.values()) for i in group if i is not None]
    batch = cfg.get('reader_global_batch', 16)
    used = used[:len(used)//batch*batch]
    actual = Counter(rows[index]['map_id'] for index in used)
    if any(not actual[spec['map_id']] for spec in registry):
        raise ValueError('A registered map has zero actual training samples')
    atomic_json(out / 'training_map_counts.json', dict(
        unit='trajectories_per_epoch_after_actual_trainer_trimming',
        total=len(used), maps=[dict(map_id=spec['map_id'], task=spec['task'],
            checkpoint=spec['checkpoint'], training_trajectories=actual[spec['map_id']])
            for spec in registry]))
    atomic_json(out / 'ready.json', dict(maps=coverage, all_registered_maps_covered=True,
        original_development_set_unchanged=True, added=sum(x['trajectories'] for x in coverage),
        rotation=False, supervision='unchanged_frozen_Qmap_ordering',
        dataset_sha256=split['dataset_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command', choices=['prepare', 'merge', 'evaluate-questions'])
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else merge)(args)
