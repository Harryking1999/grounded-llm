"""Fit fresh diagnostic readouts while leaving the trained map path unchanged."""
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch import nn

from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.training import train_update
from grounded_llm.tasks.map_relations import RelationRoutes, collate_abstraction


def head(width, outputs, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, outputs)) if hidden else nn.Linear(width, outputs)


def language_features(model, data, limit, device):
    """Read the prompt's last position, before any gold answer is supplied."""
    depth = len(model.base_model.model.layers)
    middle = depth//2
    groups = dict(middle=list(range(max(1,middle-1), min(depth,middle+1)+1)),
                  last_three=list(range(max(1,depth-2), depth+1)))
    features, labels, metadata = defaultdict(list), [], []
    autocast = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    with torch.no_grad(), autocast:
        for index in range(min(limit, len(data))):
            for question in data[index]:
                ids = torch.tensor([question.encoded.input_ids[:-1]], device=device)
                with model.conditioned(to_device(question.step.map_batch, device)):
                    outputs = model.base_model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                                     output_hidden_states=True, use_cache=False)
                for name, layers in groups.items():
                    features[name].append(torch.stack([outputs.hidden_states[i][0,-1].float() for i in layers]).mean(0).cpu())
                labels.append(float(question.answer))
                metadata.append(f'{question.task}/{question.kind}')
    return {k:torch.stack(v) for k,v in features.items()}, torch.tensor(labels), metadata, groups


def run(args):
    from .three_stage import tokenizer_for, abstraction_records, summarize
    state = json.loads((Path(args.checkpoint)/'state.json').read_text())
    config, stage = state['config'], state['baseline']
    manifest = json.loads(Path(args.split).read_text())
    tokenizer = tokenizer_for(args.model_path)
    device = torch.device(args.device)
    data_stage = 'abstraction' if config['baselines'][stage]['stage'] == 'abstraction' else 'alignment'
    train_data = RelationRoutes(args.data, manifest, 'train', data_stage, config, tokenizer)
    dev_data = RelationRoutes(args.data, manifest, 'dev', data_stage, config, tokenizer, args.heldout_prompt)
    if not len(train_data) or not len(dev_data):raise ValueError('Probes need nonempty train and dev sources')
    torch.manual_seed(config['seed'])
    model = build(config, stage, args.model_path, training=device.type == 'cpu', checkpoint_path=args.checkpoint).to(device).eval()
    model.requires_grad_(False)
    weights, metrics = {}, {}
    if data_stage == 'abstraction':
        width = model.memory_encoder.value_dim
        for name, input_width, outputs in (('identity',width,model.memory_encoder.max_candidates+2),
                                           ('arrival',width*2,1),('ranking',width,1)):
            setattr(model, name, head(input_width, outputs, args.hidden).to(device))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
        for update in range(args.updates):
            index = update % min(args.limit, len(train_data))
            batch = collate_abstraction([train_data[index]])
            train_update(model, [batch], optimizer, None, device=device, interface=True, gradient_clip_norm=1.)
        autocast = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
        with torch.no_grad(), autocast:
            metrics = summarize(list(abstraction_records(model, dev_data, args.limit, device)), 'abstraction')
        weights = model.adapter_state_dict()['heads']
        groups = None
    else:
        train_features, train_y, _, groups = language_features(model, train_data, args.limit, device)
        dev_features, dev_y, metadata, _ = language_features(model, dev_data, args.limit, device)
        # Fit only small CPU readouts. Normalization statistics come from training inputs.
        for name, features in train_features.items():
            mean, scale = features.mean(0), features.std(0).clamp_min(1e-5)
            readout = head(features.shape[1], 1, args.hidden)
            optimizer = torch.optim.AdamW(readout.parameters(), lr=args.learning_rate)
            for _ in range(args.updates):
                loss = nn.functional.binary_cross_entropy_with_logits(readout((features-mean)/scale).squeeze(-1), train_y)
                optimizer.zero_grad();loss.backward();optimizer.step()
            with torch.no_grad():
                correct = (readout((dev_features[name]-mean)/scale).squeeze(-1) >= 0) == dev_y.bool()
            grouped = defaultdict(list)
            for key, hit in zip(metadata, correct.tolist()):grouped[key].append(hit)
            metrics[name] = dict(accuracy=float(correct.float().mean()), examples=len(correct),
                by_task_kind={key:dict(examples=len(hits),accuracy=sum(hits)/len(hits)) for key,hits in grouped.items()})
            weights[name] = dict(head=readout.state_dict(), mean=mean, scale=scale)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out/'probe_weights.pt')
    atomic_json(out/'metrics.json', dict(checkpoint=args.checkpoint, updates=args.updates,
        learning_rate=args.learning_rate, hidden=args.hidden, limit=args.limit,
        heldout_prompt=args.heldout_prompt, layers=groups, metrics=metrics))
    print(json.dumps(metrics, indent=2))
