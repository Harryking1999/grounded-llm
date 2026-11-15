"""File-gated diagnostic jobs, fixed evaluations, full-state stops and reports.

An audit or subprocess error stops the affected condition. This runner never
changes a model, loss, batch, dataset or budget to recover a failed experiment.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


def read(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else None


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + '.part')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(p)


def checkpoint_complete(path, world):
    names = ['weights.pt', 'resume.pt', 'state.json', 'evaluation_ready.json']
    names += ['rng_'+str(i)+'.pt' for i in range(world)]
    return all((path/name).is_file() and (path/name).stat().st_size for name in names)


def request_stop(out, reason):
    write(out/'stop_reason.json', dict(reason=reason, observed=time.time()))
    (out/'stop_after_checkpoint').write_text(reason+'\n')


@lru_cache(maxsize=64)
def input_digest(path, mtime_ns, size):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit_gate(job):
    audit = read(job['audit'])
    if audit is None:
        return 'waiting_for_audit'
    if audit.get('status') != 'passed':
        return 'audit_failed' if audit.get('status') == 'failed' else 'waiting_for_audit'
    for name, expected in audit.get('required_sha256', {}).items():
        p = Path(name)
        if not p.is_file():
            return 'audit_failed'
        stat = p.stat()
        if input_digest(p, stat.st_mtime_ns, stat.st_size) != expected:
            return 'audit_failed'
    smoke = read(job['smoke'])
    if smoke is None:
        return 'waiting_for_smoke'
    return 'ready' if smoke.get('status') == 'passed' else 'smoke_failed'


def run_evaluation(job, checkpoint, env, destination):
    """Evaluation adapters write the same explicit score/cells contract."""
    command = [str(x).replace('{checkpoint}', str(checkpoint)).replace(
        '{out}', str(destination)) for x in job['evaluation_command']]
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/'evaluation.log').open('a') as log:
        result = subprocess.run(command, cwd=job['cwd'], env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Evaluation exited '+str(result.returncode))
    result = read(destination/'acceptance.json')
    if result is None or not result.get('complete'):
        raise RuntimeError('Evaluation did not publish complete fixed acceptance')
    return result


def observe(job, state, env):
    out = Path(job['output'])
    checkpoints = sorted(out.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
    for ck in checkpoints:
        if not checkpoint_complete(ck, job['world_size']) or ck.name in state['evaluated']:
            continue
        # Terminal save during a requested stop is retained, but does not create
        # an unregistered extra acceptance point.
        step = int(ck.name.split('-')[-1])
        if step not in job['evaluation_steps']:
            continue
        evaluation_env = dict(env, CUDA_VISIBLE_DEVICES='') if job.get('cpu_evaluation') else env
        result = run_evaluation(job, ck, evaluation_env, out/'acceptance'/ck.name)
        state['evaluated'][ck.name] = result
        key = tuple(result['selection_key'])
        previous = state.get('best')
        retained = previous is None or all(
            result['cells'].get(k, 0) >= value
            for k, value in previous['result']['cells'].items() if value >= .9)
        improved = retained and (previous is None or key > tuple(previous['result']['selection_key']))
        progress = improved
        minimum_step = job.get('minimum_training_steps', 0)
        if minimum_step:
            validation_minimum = min(result['cells'].values())
            previous_minimum = state.get('validation_high_water', -1.)
            progress = validation_minimum > previous_minimum
            if progress:
                state['best_by_minimum'] = dict(checkpoint=str(ck), result=result)
            state['validation_high_water'] = max(validation_minimum, previous_minimum)
            if result.get('train_cells') and step >= job['steps_per_epoch']:
                training_minimum = min(result['train_cells'].values())
                previous_training = state.get('training_high_water', -1.)
                progress = progress or training_minimum > previous_training
                state['training_high_water'] = max(training_minimum, previous_training)
        state['stale_evaluations'] = (
            0 if progress or step < minimum_step else state['stale_evaluations']+1)
        if improved:
            state['best'] = dict(checkpoint=str(ck), result=result)
            write(out/'best_checkpoint.json', state['best'])
        write(out/'comparison_report.json', dict(condition=job['name'], best=state.get('best'),
            history=state['evaluated'], stale_evaluations=state['stale_evaluations'],
            answers=result['diagnostic_answers']))
        if state['stale_evaluations'] >= 4:
            state['requested_stop'] = 'four_fixed_evaluations_without_improvement'
            request_stop(out, state['requested_stop'])
            break
        write(out/'evaluation_released.json', {'step': step})


def gpu_free(gpus):
    values = subprocess.check_output(['nvidia-smi', '-i', ','.join(map(str, gpus)),
        '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    return all(int(value) < 200 for value in values.splitlines())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    root = Path(plan['root'])
    state_path = root/'queue_state.json'
    saved = read(state_path) or {}
    states = {j['name']: saved.get(j['name'], dict(status='queued', evaluated={}, stale_evaluations=0))
              for j in plan['jobs']}
    active = {}
    deadline = plan['deadline_unix']
    while True:
        for job in plan['jobs']:
            name = job['name']
            state = states[name]
            if state['status'] in ['completed', 'paused_plateau', 'failed', 'deadline_saved']:
                continue
            env = dict(os.environ, **plan['environment'], CUDA_VISIBLE_DEVICES=','.join(map(str, job['gpus'])))
            out = Path(job['output'])
            try:
                gate = audit_gate(job)
                if gate.endswith('_failed'):
                    if name in active:
                        request_stop(out, gate)
                        active[name].wait(timeout=180)
                    raise RuntimeError(gate)
                if name not in active:
                    if job.get('after') and any(states[parent]['status'] not in
                            ['completed', 'paused_plateau', 'failed', 'deadline_saved'] for parent in job['after']):
                        state['status'] = 'waiting_for_predecessors'
                        continue
                    if time.time() >= deadline:
                        state['status'] = 'deadline_saved'
                        continue
                    if gate != 'ready':
                        state['status'] = gate
                        continue
                    if not gpu_free(job['gpus']):
                        state['status'] = 'waiting_for_assigned_gpu'
                        continue
                    out.mkdir(parents=True, exist_ok=True)
                    existing = sorted((p for p in out.glob('checkpoint-*') if checkpoint_complete(p, job['world_size'])),
                                      key=lambda p: int(p.name.split('-')[-1]))
                    command = list(job['train_command'])
                    if (out/'config.json').exists():
                        if not existing:
                            raise RuntimeError('Existing output has no complete recovery checkpoint')
                        command += ['--resume', str(existing[-1])]
                        (out/'stop_after_checkpoint').unlink(missing_ok=True)
                    with (out/'train.log').open('a') as log:
                        process = subprocess.Popen(command, cwd=job['cwd'], env=env,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    active[name] = process
                    state.update(status='running', pid=process.pid, command=command)
                process = active[name]
                observe(job, state, env)
                if time.time() >= deadline and not state.get('requested_stop'):
                    state['requested_stop'] = '48hour_deadline'
                    request_stop(out, state['requested_stop'])
                if process.poll() is not None:
                    if process.returncode:
                        raise RuntimeError('Trainer exited '+str(process.returncode))
                    finished = read(out/'finished.json')
                    if not finished:
                        raise RuntimeError('Trainer exited without a completion record')
                    latest = max((p for p in out.glob('checkpoint-*') if checkpoint_complete(p, job['world_size'])),
                                 key=lambda p: int(p.name.split('-')[-1]))
                    state['recovery_checkpoint'] = str(latest)
                    stop = state.get('requested_stop')
                    state['status'] = ('paused_plateau' if stop == 'four_fixed_evaluations_without_improvement'
                                       else 'deadline_saved' if stop else 'completed')
                    del active[name]
            except BaseException:
                state.update(status='failed', error=traceback.format_exc())
                write(out/'failure.json', state)
                if name in active and active[name].poll() is None:
                    request_stop(out, 'condition_failed')
                    try:
                        active[name].wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        os.killpg(active[name].pid, 15)
                active.pop(name, None)
        write(state_path, states)
        if all(s['status'] in ['completed', 'paused_plateau', 'failed', 'deadline_saved'] for s in states.values()):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
