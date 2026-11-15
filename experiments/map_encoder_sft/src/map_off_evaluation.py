"""028-only endpoint ID intervention, reusing the existing shard queue.

Temporarily reserve its two evaluation GPUs while finished address-K endpoints
need map-off rollouts. The original controller continues on4090, and028 returns
to its normal queues between available batches. Credentials stay in memory.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import sys
import time

from filelock import FileLock
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from .final_evaluation import drain_id, spawn, stop_dispatcher, QUEUE
from experiments.map_sft_baselines.src.queue import collect


def configuration(base, policy):
    config = copy.deepcopy(base)
    config['baselines'] = {b: base['baselines'][b] for b in policy['baselines']}
    config['evaluation'].update(tasks=policy['tasks'], modes=[policy['mode']],
                                probe_tasks=0, only_steps=[policy['step']])
    config['execution']['evaluation_gpus'] = policy['gpus']
    config['execution']['retired_baselines'] = []
    return config


def run(args, credentials):
    root = args.root.resolve()
    base = root.parents[1]
    code = Path(__file__).resolve().parents[3]
    policy = json.loads(args.policy.read_text())
    work = root / policy['output_subdirectory']
    work.mkdir(exist_ok=True)
    status = work / 'controller.json'
    config = configuration(read_config(root/'config.json'), policy)
    atomic_json(work/'config.json', config)
    runtime = json.loads((root/'final_evaluation_runtime.json').read_text())
    normal_policy = json.loads(Path(runtime['policy']).read_text())
    normal_policy['gpus'] = policy['gpus']
    queue = None

    def report(phase, **extra):
        atomic_json(status, dict(pid=os.getpid(), phase=phase, updated=time.time(), **extra))

    def stop_controller():
        state = json.loads((root/'final_evaluation/controller.json').read_text())
        p = Path('/proc')/str(state['pid'])/'cmdline'
        if p.exists() and p.read_bytes():
            argv = p.read_bytes().decode().split('\0')
            if 'experiments.map_encoder_sft.src.final_evaluation' not in argv or str(root) not in argv:
                raise RuntimeError('Controller PID identity differs')
            os.kill(state['pid'], signal.SIGTERM)
            for _ in range(100):
                if not p.exists() or not p.read_bytes():
                    return
                time.sleep(.1)
            raise RuntimeError('Normal controller did not stop')

    def reserve(enabled):
        report('reserving_028' if enabled else 'restoring_028')
        stop_controller()
        profile = json.loads((root/'bridge_profile.json').read_text())
        # Drain/publish local RO shards;4090 workers remain alive and are adopted.
        for where, profile_path in [(root, root/'bridge_profile.json'),
                                    (root/'final_evaluation', root/'final_evaluation/coordination_profile.json')]:
            if (where/'evaluation_queue.json').exists():
                c = read_config(where/'config.json')
                p = dict(json.loads(profile_path.read_text()), run_path=where)
                drain_id(where, c, p, credentials, normal_policy, lambda phase, **kw: report(phase, **kw))
        c = read_config(root/'config.json')
        c['execution']['evaluation_gpus'] = [] if enabled else policy['gpus']
        atomic_json(root/'config.json', c)
        hpath = root/'final_evaluation/id_handoff.json'
        h = json.loads(hpath.read_text())
        h['local']['code'] = str(code)
        h['remote']['code'] = str(Path(profile['target_run']).parents[1]/'code'/code.name)
        h['bridge']['code'] = str(code)
        argv = h['local']['argv']
        argv[argv.index('--gpus')+1] = '' if enabled else ','.join(map(str, policy['gpus']))
        atomic_json(hpath, h)
        if not enabled and not h['paused']:
            local = spawn(argv, code, root/'logs/id_after_map_off.log', credentials)
            old = json.loads((root/'evaluation_runtime.json').read_text())
            atomic_json(root/'evaluation_runtime.json', dict(old, local_pid=local.pid))
        p = dict(normal_policy, gpus=[] if enabled else policy['gpus'])
        path = work/'normal_final_policy.json'
        atomic_json(path, p)
        argv = [sys.executable, '-u', '-m', 'experiments.map_encoder_sft.src.final_evaluation',
                '--root', str(root), '--data', str(args.data), '--model-path', str(args.model_path),
                '--policy', str(path)]
        child = spawn(argv, code, root/'logs/final_during_map_off.log', credentials)
        old = json.loads((root/'final_evaluation_runtime.json').read_text())
        atomic_json(root/'final_evaluation_runtime.json', dict(old, pid=child.pid,
                    code=str(code), policy=str(path)))

    with FileLock(str(work/'controller.lock'), timeout=0):
        reserved = False
        try:
            while True:
                # The queue is the sole writer while active; atomic_json uses
                # a fixed temporary filename, so two collectors must not race.
                if queue is None:
                    collect(work, config)
                pending, waiting, done = [], [], []
                for baseline in policy['baselines']:
                    summary = work/'evaluation'/baseline/f"checkpoint-{policy['step']}"/'summary.json'
                    if summary.exists():
                        done.append(baseline)
                        continue
                    end = root/'training'/baseline/'finished.json'
                    if not end.exists():
                        waiting.append(baseline)
                        continue
                    finish = json.loads(end.read_text())
                    if finish != dict(status='completed', step=policy['step']):
                        raise RuntimeError(f'Unexpected endpoint for {baseline}: {finish}')
                    source = end.parent/f"checkpoint-{policy['step']}"
                    if not all((source/n).exists() for n in ['weights.pt', 'state.json', 'evaluation_ready.json']):
                        raise RuntimeError(f'Missing endpoint export: {source}')
                    dest = work/'models'/baseline/source.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        dest.symlink_to(source)
                    pending.append(baseline)
                if pending:
                    if not reserved:
                        reserve(True)
                        reserved = True
                    if queue is None:
                        argv = [sys.executable, '-u', '-m', QUEUE, 'evaluate', '--config',
                                str(work/'config.json'), '--root', str(work), '--data', str(args.data),
                                '--model-path', str(args.model_path), '--q-checkpoint',
                                str(args.data/'blocks/qmap.pt'), '--node-id', '028-id-map-off',
                                '--gpus', ','.join(map(str, policy['gpus'])), '--resume-workers']
                        queue = spawn(argv, code, work/'evaluation.log')
                    if queue.poll() is not None:
                        raise RuntimeError('Map-off queue exited; inspect retained shard claims')
                    state_path = work/'evaluation_queue.json'
                    if state_path.exists() and json.loads(state_path.read_text()).get('failed'):
                        raise RuntimeError('Map-off queue reports a failed shard')
                    report('evaluating_map_off', pending=pending, waiting=waiting, completed=done,
                           evaluator_pid=queue.pid)
                else:
                    if queue is not None:
                        stop_dispatcher(queue.pid, work)
                        queue = None
                    if reserved:
                        reserve(False)
                        reserved = False
                    report('waiting_for_endpoints' if waiting else 'completed', waiting=waiting, completed=done)
                    if not waiting:
                        return
                time.sleep(policy['poll_seconds'])
        except Exception as error:
            report('failed', error=str(error), reserved_028=reserved)
            raise


def main():
    parser = argparse.ArgumentParser()
    for name in ['root', 'data', 'model-path', 'policy']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args, json.load(sys.stdin))


if __name__ == '__main__':
    main()
