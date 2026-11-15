"""Run the matched long Stage 1 comparisons within the assigned GPU window."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import fcntl
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from grounded_llm.core.config import read_config
from grounded_llm.tasks.map_relations import load_steps, strict_pairs
from .diagnostic_queue import checkpoint_complete, read, write


COUNT = 450320
STEPS = COUNT // 16
TERMINAL = {'completed', 'paused_plateau', 'failed', 'deadline_saved'}
ORIGINAL_MAP = dict(blocks='blocks_primary', cube2='cube2_relative_goal',
                    puzzle8='puzzle8_goal_normalized', bridge='bridge5_primary',
                    path='path_ed4f0d634faafb56')
CONDITIONS = [('A', '1'), ('B', '3'), ('C', '4'), ('D', '4')]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def map_id(row):
    return row.get('physical_map_id') or ORIGINAL_MAP[row['task']]


def fixed_train_probe(path, data, rows, train):
    if path.is_file():
        return torch.load(path, map_location='cpu', weights_only=False)
    rng = np.random.default_rng(20261112)
    pools = defaultdict(list)
    for index in sorted(set(train)):
        pools[map_id(rows[index])].append(index)
    cases = {}
    for mid, pool in pools.items():
        selected, keys = [], set()
        for index in rng.permutation(pool).tolist():
            row = rows[index]
            steps = [step for step in load_steps(data, row) if not step.done]
            if not steps:
                continue
            step = min(steps, key=lambda x: x.current_map_distance)
            # The original sampler visits all live steps when there are at
            # most three, and always visits a uniquely nearest step.
            if len(steps) > 3 and sum(s.current_map_distance == step.current_map_distance
                                      for s in steps) != 1:
                continue
            if not strict_pairs([step.current_map_distance, *step.candidate_map_distances]).size:
                continue
            key = hashlib.sha256(repr((mid, step.current, step.goal, step.candidate_actions)).encode()).hexdigest()
            if key in keys:
                continue
            keys.add(key)
            selected.append(dict(step=step, key=key, task=row['task'], index=index))
            if len(selected) == 32:
                break
        if len(selected) != 32:
            raise ValueError(f'Could not construct a fixed training probe for {mid}')
        cases[mid] = selected
    tmp = path.with_suffix('.part')
    torch.save(cases, tmp)
    tmp.replace(path)
    return cases


def draw(pool, count, rng):
    if count == 0:
        return []
    if not pool:
        raise ValueError('Requested samples from an empty map or difficulty group')
    chosen = rng.permutation(pool).tolist()[:count]
    return chosen + rng.choice(pool, count-len(chosen), replace=True).tolist()


def hard_split(path, old, data, rows, split, probe):
    if path.is_file():
        return
    mining = read(old/'phase2/mining_resume.json')
    if mining['checked'] != len(set(split['train'])):
        raise ValueError('Hard sample screening did not cover the full source split')
    rng = np.random.default_rng(20261113)
    pools = defaultdict(list)
    for index in split['train']:
        pools[map_id(rows[index])].append(index)
    remaining = {mid: len(pool) for mid, pool in pools.items()}
    samples, breakdown = [], {}
    for label, numerator in [('wrong', 2), ('inconsistent', 1)]:
        hard = defaultdict(list)
        for _, index in mining[label]:
            hard[map_id(rows[index])].append(index)
        quota = COUNT * numerator // 10
        take = {mid: (len(pool) * numerator // 10 if hard[mid] else 0)
                for mid, pool in pools.items()}
        # Keep map totals fixed. Any hard slots left by rounding or an empty
        # hard pool go first to the weaker tasks, within their map budgets.
        left = quota - sum(take.values())
        for mid in sorted(pools, key=lambda m: (not m.startswith(('blocks', 'bridge')), m)):
            if not hard[mid]:
                continue
            free = remaining[mid] - take[mid] - len(probe[mid])
            added = min(max(0, free), left)
            take[mid] += added
            left -= added
        if left:
            raise ValueError(f'Insufficient map capacity for {label} samples')
        breakdown[label] = {}
        for mid, amount in take.items():
            selected = draw(hard[mid], amount, rng)
            samples.extend(selected)
            remaining[mid] -= amount
            breakdown[label][mid] = dict(draws=amount, distinct=len(set(selected)))
    breakdown['ordinary'] = {}
    for mid, amount in remaining.items():
        anchor = list(dict.fromkeys(x['index'] for x in probe[mid]))
        if amount < len(anchor):
            raise ValueError(f'Ordinary sample budget would exclude fixed probe on {mid}')
        selected = anchor + draw(pools[mid], amount-len(anchor), rng)
        samples.extend(selected)
        breakdown['ordinary'][mid] = dict(draws=amount, distinct=len(set(selected)))
    rng.shuffle(samples)
    assert len(samples) == COUNT
    assert Counter(map_id(rows[i]) for i in samples) == Counter({m: len(p) for m, p in pools.items()})
    manifest = path.parent/'hard_sample_counts.json'
    write(manifest, dict(parent=mining['parent'], checked=mining['checked'],
                         counts=breakdown, distinct=len(set(samples))))
    write(path, dict(split, train=samples))


def config_and_job(root, old, source, base_cfg, name, gpu, data, split, probe_path,
                   audit, smoke, seed, epochs=20, count=COUNT):
    out = root/'runs'/name
    out.mkdir(parents=True, exist_ok=True)
    cfg = deepcopy(base_cfg)
    cfg.update(study=name, seed=seed)
    steps_per_epoch = count // 16
    steps = [math.ceil(i * steps_per_epoch / 2) for i in range(1, 2*epochs+1)]
    cfg['training'].update(epochs=epochs, checkpoint_steps=steps, save_initial_weights=True)
    cfg['baselines']['abstraction']['training']['epochs'] = epochs
    cfg['baselines']['abstraction'].pop('initialize_from', None)
    spec = dict(read(old/'fixed_acceptance.json'), long_diagnostic=True,
                seen_file=str(probe_path), seen_sha256=digest(probe_path))
    evaluation_spec = out/'evaluation_spec.json'
    write(evaluation_spec, spec)
    cfg['diagnostic'].update(condition=name, data=str(data), manifest=str(split),
                             fixed_acceptance=str(evaluation_spec), output=str(out),
                             samples_per_epoch=count, updates_per_epoch=steps_per_epoch,
                             maximum_updates=steps_per_epoch*epochs)
    cfg['diagnostic']['minimum_training_steps'] = 10*steps_per_epoch
    cfg['diagnostic']['source_commit'] = source['commit']
    cfg_path = out/'requested_config.json'
    write(cfg_path, cfg)
    write(out/'data_manifest.json', dict(data=str(data), split=str(split), split_sha256=digest(split),
          fixed_acceptance_sha256=spec['sha256'], seen_sha256=spec['seen_sha256'], source=source['commit']))
    base = old.parents[1]
    python = source['runtime']
    return dict(name=name, output=str(out), gpus=[gpu], world_size=1, cwd=str(base),
                audit=str(audit), smoke=str(smoke), cpu_evaluation=True, evaluation_steps=steps,
                minimum_training_steps=10*steps_per_epoch, steps_per_epoch=steps_per_epoch,
                train_command=[python,'-u','-m','torch.distributed.run','--standalone','--nproc-per-node=1',
                    '-m','experiments.map_encoder_sft.src.three_stage','train','--config',str(cfg_path),
                    '--stage','abstraction','--data',str(data),'--split',str(split),
                    '--model-path',source['model'],'--out',str(out)],
                evaluation_command=[python,'-u','-m','experiments.map_encoder_sft.src.diagnostic_acceptance',
                    '--stage','1','--checkpoint','{checkpoint}','--out','{out}','--spec',str(evaluation_spec)])


def queue_state(job):
    return (read(Path(job['output'])/'queue_state.json') or {}).get(job['name'], {})


def start(job, root, source, env, deadline):
    out = Path(job['output'])
    state = queue_state(job)
    if state.get('status') == 'deadline_saved':
        state.pop('requested_stop', None)
        state['status'] = 'queued'
        write(out/'queue_state.json', {job['name']: state})
    plan = out/'queue_plan.json'
    write(plan, dict(root=str(out), deadline_unix=deadline, environment=env, jobs=[job]))
    with (out/'queue.log').open('a') as log:
        return subprocess.Popen([source['runtime'], '-u', '-m',
            'experiments.map_encoder_sft.src.diagnostic_queue', '--plan', str(plan)],
            cwd=job['cwd'], env=dict(os.environ, **env), stdout=log,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def snapshot(root, archive, jobs):
    status = {}
    for name, job in jobs.items():
        out = Path(job['output'])
        state = queue_state(job)
        current = read(out/'progress.json') or {}
        best = state.get('best_by_minimum', {})
        status[name] = dict(gpu=job['gpus'][0], status=state.get('status', 'queued'),
                            progress=current, evaluated=len(state.get('evaluated', {})),
                            best=best.get('checkpoint'),
                            minimum=min(best['result']['cells'].values()) if best else None,
                            error=state.get('error'))
        files = ['requested_config.json', 'data_manifest.json', 'queue_state.json', 'progress.json',
                 'comparison_report.json', 'train.jsonl', 'finished.json', 'initialization.json',
                 'initial_trainable_weights.pt', 'evaluation_spec.json', 'failure.json']
        paths = [out/f for f in files if (out/f).is_file()]
        checkpoints = [p for p in out.glob('checkpoint-*') if checkpoint_complete(p, 1)]
        if checkpoints:
            paths.append(max(checkpoints, key=lambda p: int(p.name.split('-')[-1])))
        for key in ('best', 'best_by_minimum'):
            if state.get(key):
                paths.append(Path(state[key]['checkpoint']))
        if paths:
            subprocess.run(['rsync','-aR','--',*(str(p.relative_to(root)) for p in set(paths)),
                            str(archive)+'/'], cwd=root, check=True)
    write(root/'status.json', dict(observed=time.time(), runs=status))
    write(archive/'status.json', read(root/'status.json'))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['current', 'successor'])
    args = parser.parse_args()
    root = args.root
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(root, args.mode)


def run(root, mode):
    torch.set_num_threads(2)
    setup = read(root/'setup.json')
    old, archive = Path(setup['previous']), Path(setup['archive'])
    source = read(root/'source.json')
    deadline = setup['deadlines'][mode]
    env = dict(PYTHONPATH=str(old.parents[1]/'overlay')+':'+source['code'],
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    configs = {}
    datasets = {}
    for label, dirname in [('old','old'), ('balanced','all_maps_balanced')]:
        data = old/'data'/dirname
        split_file = data/'split.json'
        split = read(split_file)
        rows = read(data/'dataset.json')['rows']
        assert len(split['train']) == COUNT
        probe = root/(label+'_train_probe.pt')
        cases = fixed_train_probe(probe, data, rows, split['train'])
        datasets[label] = (data, split_file, probe, old/'audits'/f'{dirname}.json')
        if label == 'balanced':
            balanced_rows, balanced_split, balanced_cases = rows, split, cases
    hard_manifest, hard_audit = root/'hard_split.json', root/'hard_audit.json'
    jobs, active = {}, {}
    for group, offset in [('P',0), ('J',4)]:
        for index, (condition, base) in enumerate(CONDITIONS):
            name = group+condition
            cfg = read_config(old/'configs'/f'{group}{base}.json')
            configs[name] = (cfg, offset+index, old/'smoke'/f'{group}4'/'verified.json')
    def launch(name, label, seed, count=COUNT, epochs=20, split_override=None):
        cfg, gpu, smoke = configs[name[:2]]
        data, split, probe, audit = datasets[label]
        job = config_and_job(root, old, source, cfg, name, gpu, data, split_override or split,
                             probe, audit, smoke, seed, epochs, count)
        jobs[name] = job
        if queue_state(job).get('status') not in (TERMINAL-{'deadline_saved'}):
            active[name] = start(job, root, source, env, deadline)
    for name, (cfg, _, _) in configs.items():
        if not name.endswith('D'):
            launch(name, 'old' if name.endswith('A') else 'balanced', cfg['seed'])
    last_snapshot = 0
    while True:
        mining_phase = (read(old/'phase2/status.json') or {}).get('phase')
        if 'PD' not in jobs and (hard_manifest.is_file() or mining_phase == 'mining_complete'):
            data, _, probe, _ = datasets['balanced']
            hard_split(hard_manifest, old, data, balanced_rows, balanced_split, balanced_cases)
            files = [hard_manifest, probe, data/'dataset.json', Path(read(old/'fixed_acceptance.json')['file'])]
            write(hard_audit, dict(status='passed', required_sha256={str(p):digest(p) for p in files}))
            datasets['hard'] = (data, hard_manifest, probe, hard_audit)
            for name in ('PD','JD'):
                launch(name, 'hard', configs[name][0]['seed'])
        elif 'PD' not in jobs and mining_phase == 'failed':
            write(root/'hard_failure.json', read(old/'phase2/status.json'))
        for name, proc in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            if rc:
                write(Path(jobs[name]['output'])/'controller_error.json', {'returncode':rc})
            active.pop(name)
        # Start the agreed follow-up as each lane finishes, including lanes
        # already finished at an allocation handoff.
        for name in list(configs):
            if name not in jobs or name in active or time.time() >= deadline-1200:
                continue
            state = queue_state(jobs[name])
            if state.get('status') not in ('completed','paused_plateau'):
                continue
            label = {'A':'old','B':'balanced','C':'balanced','D':'hard'}[name[-1]]
            seed = configs[name][0]['seed']+1
            if state.get('training_high_water', 0.) >= .9:
                follow = name+'_repeat'
                if follow not in jobs:
                    launch(follow, label, seed)
            else:
                follow = name+'_fit'
                if follow in jobs:
                    continue
                _, split, probe, _ = datasets[label]
                cases = torch.load(probe, map_location='cpu', weights_only=False)
                ids = [x['index'] for group in cases.values() for x in group]
                ids = (ids*math.ceil(512/len(ids)))[:512]
                small_split = root/(follow+'_split.json')
                write(small_split, dict(read(split), train=ids))
                launch(follow, label, seed, count=len(ids), split_override=small_split)
        now = time.time()
        if now-last_snapshot >= 120 or not active:
            snapshot(root, archive, jobs)
            last_snapshot = now
        if not active and (now >= deadline or 'PD' in jobs or mining_phase == 'failed'):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
