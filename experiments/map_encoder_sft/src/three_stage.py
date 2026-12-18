"""Prepare source splits, train staged readers, and evaluate map relations."""
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer

from grounded_llm.core.config import read_config as read_experiment_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.memory import GOAL, SUCCESSOR
from grounded_llm.core.reader.relations import ordering_pairs
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.training import train
from grounded_llm.tasks.map_relations import (RelationRoutes, TrainingRelationRoutes, WideAlignmentRoutes, collate_abstraction,
    collate_alignment, collate_trajectories, prepare_split, storage_shuffle)
from experiments.map_sft_baselines.src.multitask_data import Routes


@contextmanager
def map_disabled(model):
    if hasattr(model, 'map_off'):
        original = model.map_off
        model.map_off = True
        try:
            yield
        finally:
            model.map_off = original
        return
    gates = [layer.map_attention.gate for layer in model.conditioned_layers]
    saved = [gate.detach().clone() for gate in gates]
    with torch.no_grad():
        for gate in gates:gate.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for gate, value in zip(gates, saved):gate.copy_(value)


def read_config(args):
    if getattr(args, 'resume', None):
        state = json.loads((Path(args.resume)/'state.json').read_text())
        config = state['config']
        if getattr(args,'reconfigure_training',None):
            from grounded_llm.core.sft.schedule import make_batch_change_plan
            if getattr(args,'extend_epochs',None) is not None:
                raise ValueError('Use either a batch-change profile or --extend-epochs')
            profile=read_experiment_config(Path(args.reconfigure_training))
            config['training'].update(profile['training'])
            config['baselines'][args.stage]['training']['epochs']=config['training']['epochs']
            saved=torch.load(Path(args.resume)/'resume.pt',map_location='cpu',weights_only=False)
            rates={g['lr'] for g in saved['optimizer']['param_groups']}
            if len(rates)!=1:raise ValueError('Batch change requires a common optimizer learning rate')
            original=json.loads((Path(args.resume)/'state.json').read_text())
            plan=make_batch_change_plan(original,config,args.stage,rates.pop())
            config.setdefault('recovery',{})['batch_change']=plan
            return config
        if getattr(args, 'extend_epochs', None) is not None:
            from grounded_llm.core.sft.schedule import training_steps, validate_resume_contract
            if state['baseline'] != args.stage:
                raise ValueError('Extension stage differs from the checkpoint')
            old_total = training_steps(config)
            training = config['training']
            horizon = training.get('scheduler_total_steps', old_total)
            training.update(epochs=args.extend_epochs, scheduler_total_steps=horizon)
            training.pop('maximum_updates', None)
            config['baselines'][args.stage].setdefault('training', {})['epochs'] = args.extend_epochs
            config['baselines'][args.stage]['training'].pop('maximum_updates', None)
            original = json.loads((Path(args.resume)/'state.json').read_text())
            validate_resume_contract(original, config, args.stage, allow_horizon_extension=True)
        return config
    if getattr(args, 'extend_epochs', None) is not None or getattr(args,'reconfigure_training',None):
        raise ValueError('Training reconfiguration requires a complete --resume checkpoint')
    return read_experiment_config(Path(args.config))


def tokenizer_for(path, config=None):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if config and config.get('chat_template'):
        tokenizer.grounded_chat_template = config['chat_template']
    if tokenizer.pad_token_id is None:tokenizer.pad_token = tokenizer.eos_token
    if config and config.get('map_tokens'):
        markers = ['<|object_ref_start|>', '<|object_ref_end|>']
        expected = config['map_tokens']['token_ids']
        if tokenizer.encode(''.join(markers), add_special_tokens=False) != expected:
            raise ValueError('Tokenizer does not have the expected two reserved map positions')
        tokenizer.map_token_suffix = '\n' + ''.join(markers)
        if config['map_tokens'].get('labeled_tokens'):
            from grounded_llm.tasks.text import section_text
            if config['map_tokens'].get('a_only'):
                raise ValueError('The two labeled map summaries require both A and B')
            template = section_text('blocks', '双向量地图提示（阶段二、三共用）')
            tokenizer.map_token_suffix = '\n' + template.format(tokA=markers[0], tokB=markers[1])
    return tokenizer


def train_stage(args):
    config = read_config(args)
    manifest = json.loads(Path(args.split).read_text())
    spec = config['baselines'][args.stage]
    if args.readout_head:
        if args.stage != 'abstraction' or args.resume:
            raise ValueError('--readout-head is only for a new abstraction run; resume uses its saved config')
        spec['readout'] = config['abstraction_readouts'][args.readout_head]
    if args.initialize_from:spec['initialize_from'] = str(Path(args.initialize_from).resolve())
    config['training'].update(spec.get('training', {}))
    config['data']['split_sha256'] = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    config['data']['relations'] = config['relations']
    tokenizer = tokenizer_for(args.model_path, config)
    if args.stage == 'execution':
        # Validate the manifest against the dataset through the same loader.
        source = RelationRoutes(args.data, manifest, 'train', 'abstraction', config)
        data = Routes(args.data, True, config=config, baseline=args.stage, tokenizer=tokenizer)
        data.rows = [data.rows[i] for i in source.indices]
        collate = None
        collection = data.rows
    else:
        bundled = 'trajectory_sampling' in config['relations']
        dataset = TrainingRelationRoutes if bundled else RelationRoutes
        if args.stage == 'abstraction' and config['relations'].get('geometry_mixture'):
            from grounded_llm.tasks.geometric_relations import GeometryMixtureRoutes
            dataset = GeometryMixtureRoutes
        if args.stage == 'alignment' and config['relations'].get('wide_alignment'):
            data = WideAlignmentRoutes(args.data, manifest, 'train', args.stage, config, tokenizer, training_bundles=True)
            bundled = True
        else:
            data = dataset(args.data, manifest, 'train', args.stage, config, tokenizer)
        collate = collate_abstraction if args.stage == 'abstraction' else partial(collate_alignment, pad_token_id=tokenizer.pad_token_id)
        if bundled:
            collate = partial(collate_trajectories, collate=collate)
        collection = data.indices
    from grounded_llm.tasks.text import section_text
    prompts = [section_text(task, '地图关系问答：'+kind) for task in config['data']['tasks']
               for kind in ('回答格式', '到达', '远近')]
    config['data']['relation_prompts_sha256'] = hashlib.sha256('\n'.join(prompts).encode()).hexdigest()
    batch = config['training']['global_batch']
    batch_plan=config.get('recovery',{}).get('batch_change')
    if batch_plan:
        limit=batch_plan['samples_per_epoch']
        if len(collection)<limit:raise ValueError('Original source pool is incomplete')
        remainder=len(collection)-limit
        del collection[limit:]
    else:
        remainder = len(collection) % batch
        if remainder:del collection[-remainder:]
    if not len(data):raise ValueError('Not enough source trajectories for one configured global batch')
    config['data']['samples_per_epoch'] = len(data)
    legacy_pairs = args.stage == 'alignment' and 'trajectory_sampling' not in config['relations']
    config['data']['batch_unit'] = 'opposite_answer_pair' if legacy_pairs else 'source_trajectory'
    config['data']['trimmed_sources'] = remainder
    extending = getattr(args, 'extend_epochs', None) is not None
    reconfigured=bool(getattr(args,'reconfigure_training',None))
    if (not args.resume or extending or reconfigured) and int(os.environ.get('RANK', 0)) == 0:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if (out/'config.json').exists():raise ValueError('Output already has a config; use --resume or a new output directory')
        atomic_json(out/'config.json', config)
    train(config, args.stage, args.model_path, data, args.out, pad_token_id=tokenizer.pad_token_id,
          collate_fn=collate, resume=args.resume, smoke_steps=args.smoke_steps,
          extend_training=extending,reconfigure_training=reconfigured)


def abstraction_records(model, data, limit, device):
    for index in range(min(limit, len(data))):
        batch, inputs = collate_abstraction([data[index]])
        batch = to_device(batch, device)
        distances = inputs['distances'].to(device)
        identities, arrival, scores = model.readout(batch)
        targets = torch.where(batch.roles == SUCCESSOR, batch.candidate_ids+1, batch.roles)
        pairs = ordering_pairs(distances, batch.valid & (batch.roles != GOAL))
        correct = (scores[:, :, None] > scores[:, None, :]) & pairs
        truth = bool(inputs['reached'].item())
        predicted = bool(arrival.item() >= 0)
        candidate_mask = batch.valid & (batch.roles == SUCCESSOR) & torch.isfinite(distances)
        best_hit = None
        if candidate_mask.any():
            choice = scores.masked_fill(~candidate_mask, -torch.inf).argmax(-1)
            minimum = distances.masked_fill(~candidate_mask, torch.inf).min(-1).values
            best_hit = bool(torch.isclose(distances[0, choice[0]], minimum[0], rtol=1e-10, atol=1e-12))
        yield dict(task=data.rows[data.indices[index]]['task'], kind='abstraction',
                   identity_accuracy=float(((identities.argmax(-1) == targets) & batch.valid).sum()/batch.valid.sum()),
                   arrival_correct=predicted == truth, reached=truth, predicted_reached=predicted,
                   ordered_pairs=int(pairs.sum()), correct_pairs=int(correct.sum()), best_hit=best_hit)


def answer_record(model, question, answers, device, tokenizer=None):
    prefix = question.encoded.input_ids[:-1]
    inputs = torch.tensor([prefix], device=device)
    output = model(map_batch=to_device(question.step.map_batch, device), input_ids=inputs,
                   attention_mask=torch.ones_like(inputs), use_cache=False)
    logits = output.logits[0, -1].float()
    target = answers['Yes' if question.answer else 'No'][0]
    predicted = int(logits.argmax())
    allowed = [answers['No'][0], answers['Yes'][0]]
    result = dict(correct=predicted == target, valid_answer_token=predicted in allowed,
                forced_choice_correct=bool(logits[allowed].argmax()) == question.answer,
                nll=float(-logits.log_softmax(-1)[target]), predicted_token=predicted)
    if tokenizer is not None:
        generated = model.generate(map_batch=to_device(question.step.map_batch, device), input_ids=inputs,
                                   attention_mask=torch.ones_like(inputs), max_new_tokens=4,
                                   do_sample=False, pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(generated[0, len(prefix):], skip_special_tokens=True).strip()
        result.update(output=text, format_correct=text in ('Yes','No'),
                      exact_match=text == ('Yes' if question.answer else 'No'))
    return result


def alignment_records(model, data, limit, device):
    from dataclasses import replace
    import numpy as np
    for index in range(min(limit, len(data))):
        pair = data[index]
        for member, question in enumerate(pair):
            normal = answer_record(model, question, data.answers, device, data.tokenizer)
            with map_disabled(model):
                disabled = answer_record(model, question, data.answers, device, data.tokenizer)
            shuffled, _ = storage_shuffle(question.step, np.random.default_rng(index+member))
            storage = answer_record(model, replace(question, step=shuffled), data.answers, device)
            renamed = data.renumber_question(question, np.random.default_rng(index+member+100))
            numbering = answer_record(model, renamed, data.answers, device)
            source = data.indices[index]
            row = data.rows[source]
            yield dict(source=source, member=member, task=question.task, kind=question.kind,
                       augmentation=row.get('augmentation', {}).get('kind'),
                       candidates=len(question.step.candidate_actions),
                       answer=question.answer, map_on=normal, map_off=disabled,
                       storage_same_prediction=normal['predicted_token'] == storage['predicted_token'],
                       renumber_correct=numbering['correct'],
                       renumber_same_prediction=normal['predicted_token'] == numbering['predicted_token'])


def summarize(records, stage):
    grouped = defaultdict(list)
    for record in records:
        grouped['all'].append(record)
        grouped[f"{record['task']}/{record['kind']}"].append(record)
        if stage == 'alignment':
            if record['kind'] in ('candidate', 'candidate_hard'):
                grouped['alignment/same_prompt_swapped_candidates'].append(record)
            if record['kind'] == 'goal_switch':
                grouped['alignment/same_prompt_swapped_goal'].append(record)
            if record.get('augmentation') == 'off_route':
                grouped['alignment/off_route/'+record['kind']].append(record)
            if record['task'] == 'blocks' and record.get('candidates', 0) >= 193:
                grouped['alignment/blocks_193plus/'+record['kind']].append(record)
    summary = {}
    for key, rows in grouped.items():
        mean = lambda values: sum(values)/len(values) if values else None
        if stage == 'abstraction':
            count = sum(r['ordered_pairs'] for r in rows)
            positive, negative = [r for r in rows if r['reached']], [r for r in rows if not r['reached']]
            summary[key] = dict(examples=len(rows), identity_accuracy=mean([r['identity_accuracy'] for r in rows]),
                arrival_accuracy=mean([r['arrival_correct'] for r in rows]),
                arrival_false_positive=mean([r['predicted_reached'] for r in negative]),
                arrival_false_negative=mean([not r['predicted_reached'] for r in positive]),
                rank_accuracy=sum(r['correct_pairs'] for r in rows)/count if count else None,
                ordered_pairs=count, best_candidate_hit=mean([r['best_hit'] for r in rows if r['best_hit'] is not None]))
        else:
            entry = dict(questions=len(rows), storage_invariance=mean([r['storage_same_prediction'] for r in rows]),
                         renumber_accuracy=mean([r['renumber_correct'] for r in rows]),
                         renumber_invariance=mean([r['renumber_same_prediction'] for r in rows]))
            for condition in ('map_on', 'map_off'):
                by_pair = defaultdict(list)
                for r in rows:by_pair[r['source']].append(r[condition]['correct'])
                entry[condition] = dict(accuracy=mean([r[condition]['correct'] for r in rows]),
                    answer_token_rate=mean([r[condition]['valid_answer_token'] for r in rows]),
                    format_accuracy=mean([r[condition]['format_correct'] for r in rows]),
                    exact_match=mean([r[condition]['exact_match'] for r in rows]),
                    forced_choice_accuracy=mean([r[condition]['forced_choice_correct'] for r in rows]),
                    nll=mean([r[condition]['nll'] for r in rows]),
                    both_correct=mean([all(values) for values in by_pair.values()]))
                for label, answer in [('yes', True), ('no', False)]:
                    entry[condition][label + '_accuracy'] = mean(
                        [r[condition]['correct'] for r in rows if r['answer'] == answer])
            entry['map_gain_both_correct'] = entry['map_on']['both_correct'] - entry['map_off']['both_correct']
            entry['map_nll_reduction'] = entry['map_off']['nll'] - entry['map_on']['nll']
            summary[key] = entry
    return summary


def evaluate(args):
    state = json.loads((Path(args.checkpoint)/'state.json').read_text())
    config, baseline = state['config'], state['baseline']
    stage = config['baselines'][baseline]['stage']
    data_stage = 'abstraction' if stage == 'abstraction' else 'alignment'
    tokenizer = tokenizer_for(args.model_path)
    manifest = json.loads(Path(args.split).read_text())
    routes = WideAlignmentRoutes if data_stage == 'alignment' and config['relations'].get('wide_alignment') else RelationRoutes
    data = routes(args.data, manifest, args.partition, data_stage, config, tokenizer, args.heldout_prompt)
    if not len(data):raise ValueError('No eligible relation sources in the requested partition')
    device = torch.device(args.device)
    model = build(config, baseline, args.model_path, training=device.type == 'cpu', checkpoint_path=args.checkpoint).to(device).eval()
    autocast = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    with torch.inference_mode(), autocast:
        function = abstraction_records if data_stage == 'abstraction' else alignment_records
        records = list(function(model, data, args.limit, device))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    report = dict(checkpoint=str(args.checkpoint), partition=args.partition,
                  heldout_prompt=args.heldout_prompt, eligible_sources=len(data),
                  split=manifest, metrics=summarize(records, data_stage))
    atomic_json(out/'metrics.json', report)
    print(json.dumps(report['metrics'], indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--data', required=True)
    prepare.add_argument('--config', default='experiments/map_encoder_sft/configs/three_stage.json')
    prepare.add_argument('--out', required=True)
    prepare.add_argument('--limit-per-task', type=int)
    training = commands.add_parser('train')
    training.add_argument('--config', default='experiments/map_encoder_sft/configs/three_stage.json')
    training.add_argument('--stage', choices=('abstraction','alignment','execution'), required=True)
    training.add_argument('--initialize-from')
    training.add_argument('--resume')
    training.add_argument('--reconfigure-training',help='Explicit single-GPU abstraction batch/epoch profile; preserve optimizer and source-exposure cursor in a new --out directory')
    training.add_argument('--extend-epochs', type=int,
                          help='Extend total epochs with the original cosine horizon; completed schedules stay at their floor. Use a new --out directory.')
    training.add_argument('--readout-head', choices=('linear', 'mlp'))
    training.add_argument('--smoke-steps', type=int)
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--checkpoint', required=True)
    evaluation.add_argument('--partition', choices=('train','dev'), default='dev')
    evaluation.add_argument('--heldout-prompt', action='store_true')
    evaluation.add_argument('--limit', type=int, default=500)
    evaluation.add_argument('--device', default='cuda')
    probe = commands.add_parser('probe')
    probe.add_argument('--checkpoint', required=True)
    probe.add_argument('--limit', type=int, default=256)
    probe.add_argument('--updates', type=int, default=200)
    probe.add_argument('--learning-rate', type=float, default=.001)
    probe.add_argument('--hidden', type=int, default=0, help='0 = linear; positive = MLP hidden width')
    probe.add_argument('--device', default='cuda')
    probe.add_argument('--heldout-prompt', action='store_true')
    for command in (training, evaluation, probe):
        command.add_argument('--data', required=True)
        command.add_argument('--split', required=True)
        command.add_argument('--model-path', required=True)
        command.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == 'prepare':
        config = read_config(args)
        manifest = prepare_split(args.data, config['seed'], config['data']['dev_fraction'], args.limit_per_task)
        atomic_json(Path(args.out), manifest)
        print(json.dumps({k:v for k,v in manifest.items() if k not in ('train','dev','dev_steps')}, indent=2))
    elif args.command == 'train':train_stage(args)
    elif args.command == 'evaluate':evaluate(args)
    else:
        from .relation_probes import run
        run(args)


if __name__ == '__main__':main()
