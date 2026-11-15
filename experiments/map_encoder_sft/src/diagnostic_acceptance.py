"""Fixed acceptance adapters for the diagnostic matrix queue."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from .diagnostic_queue import read, write


def evaluate_stage1_cases(args, spec):
    import math
    from collections import defaultdict

    import numpy as np
    import torch

    from grounded_llm.core.reader.memory import GOAL, MapBatch
    from grounded_llm.core.sft.modeling import build
    from grounded_llm.tasks.map_relations import strict_pairs

    torch.set_num_threads(2)
    fixture = Path(spec['file'])
    with fixture.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
            raise ValueError('Fixed stage1 acceptance data changed')
    config = read(args.checkpoint/'state.json')['config']
    model = build(config, 'abstraction', spec['model'], training=False,
                  checkpoint_path=args.checkpoint).cpu().eval()
    grouped = defaultdict(list)
    variants = ['base', 'axis_permutation', 'scale_quarter', 'scale_four',
                'scale_uniform', 'scale_log_uniform', 'permutation_and_scale']
    cases = torch.load(fixture, map_location='cpu', weights_only=False)
    seen = {}
    if spec.get('seen_file'):
        seen_path = Path(spec['seen_file'])
        with seen_path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != spec['seen_sha256']:
                raise ValueError('Fixed training probe changed')
        seen = torch.load(seen_path, map_location='cpu', weights_only=False)
    losses = defaultdict(list)
    exact_order = defaultdict(list)
    with torch.inference_mode(), (args.out/'predictions.jsonl').open('w') as stream:
        for mid, rows in [*cases.items(), *(('seen/'+m, r) for m, r in seen.items())]:
            on_train = mid.startswith('seen/')
            if not on_train and len(rows) != spec['counts'][mid]:
                raise ValueError('Incomplete fixed stage1 acceptance data')
            for row in rows:
                step = row['step']
                batch = step.map_batch
                values = np.array([step.current_map_distance, *step.candidate_map_distances])
                pairs = strict_pairs(values)
                if not len(pairs):
                    continue
                seed = int(row['key'][:16], 16)
                rng = np.random.default_rng(seed)
                axes = rng.permutation(batch.vectors.shape[-1])
                unit = rng.random()
                log_scale = math.exp(math.log(.25) + unit * math.log(16))
                transforms = [batch.vectors, batch.vectors[..., axes], batch.vectors*.25,
                              batch.vectors*4, batch.vectors*(.25+3.75*unit),
                              batch.vectors*log_scale, batch.vectors[..., axes]*log_scale]
                for variant, vectors in zip(variants, transforms):
                    changed = MapBatch(vectors, batch.roles, batch.candidate_ids, batch.valid)
                    _, _, scores = model.readout(changed)
                    scores = scores[(batch.roles != GOAL) & batch.valid].float().numpy()
                    best = int(scores.argmax())
                    first = bool(np.isclose(values[best], values.min(), rtol=1e-7, atol=1e-8))
                    pair = float(np.mean(scores[pairs[:, 0]] > scores[pairs[:, 1]]))
                    key = variant+'/'+row['task']+'/'+mid
                    grouped[key].append((first, pair))
                    if spec.get('long_diagnostic'):
                        exact_order[key].append(pair == 1.)
                        if variant == 'base':
                            target = torch.full(batch.valid.shape, torch.nan, dtype=torch.float64)
                            target[(batch.roles != GOAL) & batch.valid] = torch.as_tensor(values, dtype=target.dtype)
                            losses[key].append({name: float(value) for name, value in model(
                                batch, target, torch.tensor([step.done])).components.items()})
                    stream.write(json.dumps(dict(map=mid, task=row['task'], variant=variant,
                        key=row['key'], first_hit=first, pair_accuracy=pair, first=best))+'\n')
    metrics = {key: dict(eligible=len(items), first_hit=float(np.mean(items, axis=0)[0]),
                        pair_accuracy=float(np.mean(items, axis=0)[1]))
               for key, items in grouped.items()}
    for key, flags in exact_order.items():
        metrics[key]['full_order_accuracy'] = float(np.mean(flags))
    for key, observations in losses.items():
        metrics[key]['loss_components'] = {
            name: float(np.mean([row[name] for row in observations])) for name in observations[0]}
    cells = {key: value['first_hit'] for key, value in metrics.items() if '/seen/' not in key}
    if len(cells) != len(variants)*len(cases):
        raise ValueError('At least one acceptance cell is empty')
    train_cells = {k: v['first_hit'] for k, v in metrics.items()
                   if k.startswith('base/') and '/seen/' in k}
    write(args.out/'acceptance.json', dict(complete=True, cells=cells, train_cells=train_cells,
        selection_key=sorted(cells.values()), raw=metrics,
        diagnostic_answers=dict(original_coordinates='base',
            coordinate_generalization=variants[1:], distribution_effect='matched condition report',
            grouping_effect='matched condition report', large_blocks='stage2 only',
            duplicates='stage2 only', history_gap='stage2 only',
            continue_or_stop='four fixed evaluations without improvement')))


def stage1(args, spec):
    if 'file' in spec:
        return evaluate_stage1_cases(args, spec)
    cells, raw = {}, {}
    variants = ['base', 'axis_permutation', 'scale_quarter', 'scale_four',
                'scale_uniform', 'scale_log_uniform', 'permutation_and_scale']
    for item in spec['datasets']:
        dest = args.out/item['name']
        if not (dest/'metrics.json').exists():
            command = [spec['python'], '-m', 'experiments.map_encoder_sft.src.coordinate_evaluation',
                'evaluate', '--checkpoint', str(args.checkpoint), '--data', item['data'],
                '--model-path', spec['model'], '--out', str(dest), '--variants', *variants]
            subprocess.run(command, check=True)
        value = read(dest/'metrics.json')
        raw[item['name']] = value
        for name, score in value['metrics'].items():
            if item.get('five_tasks_only'):
                pieces = name.split('/')
                use = len(pieces) == 3 and pieces[1] in ['id', 'small_ood'] and pieces[2] in [
                    'blocks', 'cube2', 'puzzle8', 'path', 'bridge']
            else:
                use = '/' not in name
            if use and score['first_hit'] is not None:
                cells[item['name']+'/'+name] = score['first_hit']
    if not cells:
        raise ValueError('No fixed acceptance cells')
    write(args.out/'acceptance.json', dict(complete=True, cells=cells,
        selection_key=sorted(cells.values()), raw=raw,
        diagnostic_answers=dict(original_coordinates='See individual base cells and matched matrix contrasts.',
            coordinate_generalization='See permutation, scale and combined cells.',
            distribution_effect='Pending matched old/all-map condition.',
            grouping_effect='Pending matched paired/joint condition.',
            large_blocks='See fixed blocks cohorts; candidate-bin raw answers retained.',
            duplicates='Not applicable to direct stage1 scores.',
            history_gap='Not applicable to direct stage1 scores.',
            continue_or_stop='Four nonimproving fixed evaluations stop this condition.')))


def stage2(args, spec):
    from experiments.llm_task_sft.src.bridge import connect, execute
    queue = read(spec['queue_source'])
    credentials = read(spec['credentials'])
    root = queue['evaluation_root']
    tag = 'diagnostic48_'+args.checkpoint.parent.name+'__'+args.checkpoint.name.split('-')[-1]
    remote_weights = root+'/weights/'+tag
    deadline = time.time()+spec.get('evaluation_timeout_seconds', 14400)
    for kind in ['dev', 'history']:
        identity = tag+'__'+kind
        while True:
            if time.time() >= deadline:
                raise TimeoutError('Fixed evaluation did not finish before its declared timeout')
            jump, target = connect(queue['bridge_profile'], credentials)
            try:
                with target.open_sftp() as files:
                    def remote_json(path):
                        try:
                            with files.open(path) as stream:
                                return json.load(stream)
                        except FileNotFoundError:
                            return None
                    result = remote_json(root+'/done/'+identity+'.json')
                    if result:
                        if result['returncode']:
                            raise RuntimeError('4090 evaluation failed: '+json.dumps(result))
                        value = remote_json(root+'/results/'+identity+'/metrics.json')
                        if value is None:
                            raise RuntimeError('Evaluation result file missing')
                        write(args.out/(kind+'_metrics.json'), value)
                        break
                    if not remote_json(root+'/running/'+identity+'.json') and not remote_json(root+'/queue/'+identity+'.json'):
                        execute(target, 'mkdir -p '+shlex.quote(remote_weights))
                        for name in ['weights.pt', 'state.json', 'evaluation_ready.json']:
                            destination = remote_weights+'/'+name
                            files.put(str(args.checkpoint/name), destination+'.part')
                            files.posix_rename(destination+'.part', destination)
                        job = dict(id=identity, condition_name=args.checkpoint.parent.name,
                            step=int(args.checkpoint.name.split('-')[-1]), kind=kind, checkpoint=remote_weights,
                            partition='dev', condition='normal', limit=2000, code=spec['remote_code'],
                            weights_sha256=hashlib.sha256((args.checkpoint/'weights.pt').read_bytes()).hexdigest(),
                            predictions=root+'/results/'+tag+'__dev/predictions.jsonl')
                        path = root+'/queue/'+identity+'.json'
                        with files.open(path+'.part', 'w') as stream:
                            json.dump(job, stream)
                        files.posix_rename(path+'.part', path)
            finally:
                target.close()
                jump.close()
            time.sleep(15)
    metrics = read(args.out/'dev_metrics.json')['metrics']
    history = read(args.out/'history_metrics.json')
    blocks = metrics['blocks']
    cells = {}
    for name, values in metrics.items():
        if name == 'blocks' or name.startswith('candidates_'):
            for key in ['first_hit', 'whole_correct', 'valid_rate']:
                if values.get(key) is not None:
                    cells[name+'/'+key] = values[key]
    write(args.out/'acceptance.json', dict(complete=True, cells=cells,
        selection_key=[blocks['whole_correct'], blocks['first_hit'], blocks['valid_rate']],
        metrics=metrics, history=history,
        diagnostic_answers=dict(original_coordinates='Stage2 frozen original map input.',
            coordinate_generalization='No stage2 coordinate augmentation branch.',
            distribution_effect='Compare S1/S2 at matched checkpoints.',
            grouping_effect='Compare paired/joint at matched checkpoints.',
            large_blocks={k:v for k,v in metrics.items() if k.startswith('candidates_')},
            duplicates='Raw output and history repetition rates retained.',
            history_gap=history, continue_or_stop='Four nonimproving fixed evaluations stop this condition.')))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--stage', type=int, choices=[1, 2], required=True)
    for name in ['checkpoint', 'out', 'spec']:
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (stage1 if args.stage == 1 else stage2)(args, read(args.spec))


if __name__ == '__main__':
    main()
