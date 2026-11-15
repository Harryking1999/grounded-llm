"""CPU integration check using real prepared maps/text and a tiny random Qwen."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import collate_examples
from grounded_llm.core.sft.modeling import build, infer_weights
from grounded_llm.core.sft.training import train_update
from grounded_llm.core.sft.transcript import EncodedTrajectory
from grounded_llm.tasks.map_relations import TrainingRelationRoutes, collate_abstraction, collate_alignment, prepare_split
from experiments.map_sft_baselines.src.multitask_data import Routes
from .three_stage import tokenizer_for, evaluate


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', default='experiments/map_encoder_sft/configs/three_stage.json')
    for name in ('data','model-path','out'):parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(41)
    tokenizer = tokenizer_for(args.model_path)
    tiny = out/'tiny_model'
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)).save_pretrained(tiny)
    tokenizer.save_pretrained(tiny)
    config = read_config(Path(args.config))
    config['map'].update(projection_dim=32, role_and_id_dim=8, attention_heads=2, attention_head_dim=8)
    config['map']['encoder'].update(layers=2, heads=2, hidden_dim=64)
    config['baselines']['execution']['lora'].update(rank=2, alpha=4)
    manifest = prepare_split(args.data, config['seed'], .25, limit_per_task=8)
    atomic_json(out/'split.json', manifest)
    previous, report = None, {}
    for stage in ('abstraction','alignment','execution'):
        stage_config = deepcopy(config)
        if previous:stage_config['baselines'][stage]['initialize_from'] = str(previous)
        model = build(stage_config, stage, tiny)
        params = {n:p for n,p in model.named_parameters() if p.requires_grad}
        if stage == 'alignment':assert all('.map_attention.' in n for n in params)
        if stage == 'execution':assert all(n.endswith(('lora_A','lora_B')) for n in params)
        data = TrainingRelationRoutes(args.data, manifest, 'train', stage, stage_config, tokenizer)
        batches = []
        kinds = {}
        if stage == 'execution':
            routes = Routes(args.data, True, config=stage_config, baseline=stage, tokenizer=tokenizer)
            encoded, steps = routes[manifest['train'][0]]
            position = next(i for i,x in enumerate(encoded.labels) if x != -100)
            start, stop = max(0,position-16), position+8
            snippet = EncodedTrajectory(encoded.input_ids[start:stop], encoded.labels[start:stop],
                                        [0]*(stop-start), sum(x != -100 for x in encoded.labels[start:stop]))
            batches.append(collate_examples([(snippet,[steps[encoded.token_map_ids[position]]])], tokenizer.pad_token_id))
        else:
            # Visit every selected source, exercising all five task adapters and question kinds.
            for i in range(len(data)):
                item = data[i]
                if stage == 'alignment':
                    for group in item:
                        kind = group[0].kind
                        if len(group) == 1:
                            kind += '_yes' if group[0].answer else '_no'
                        else:
                            assert group[0].answer != group[1].answer
                        kinds[kind] = kinds.get(kind, 0) + 1
                batch = collate_abstraction(item) if stage == 'abstraction' else collate_alignment(item, tokenizer.pad_token_id)
                if i < 5:batches.append(batch)
        optimizer = torch.optim.AdamW(params.values(), lr=.001)
        updates = []
        for batch in batches:
            loss, grad, count = train_update(model,[batch],optimizer,None,device='cpu',interface=True,gradient_clip_norm=1.)
            updates.append(dict(loss=float(loss), grad=float(grad), supervised_units=int(count)))
        previous = out/stage
        previous.mkdir()
        torch.save(infer_weights(model,stage_config,stage),previous/'weights.pt')
        atomic_json(previous/'state.json',dict(baseline=stage, config=stage_config, step=len(batches)))
        restored = build(stage_config,stage,tiny,checkpoint_path=previous)
        assert set(n for n,p in restored.named_parameters() if p.requires_grad) == set(params)
        report[stage] = dict(trainable_parameters=sum(p.numel() for p in params.values()), updates=updates, pair_kinds=kinds)
        del model, restored, optimizer
    # Exercise the actual evaluation CLI functions, including generation and no-map gates.
    for stage in ('abstraction','alignment','execution'):
        evaluation = argparse.Namespace(checkpoint=str(out/stage), model_path=str(tiny), data=args.data,
            split=str(out/'split.json'), partition='dev', heldout_prompt=True, device='cpu',limit=5,out=str(out/f'eval_{stage}'))
        evaluate(evaluation)
    from .relation_probes import run
    for stage in ('abstraction','alignment'):
        run(argparse.Namespace(checkpoint=str(out/stage), model_path=str(tiny), data=args.data,
            split=str(out/'split.json'), heldout_prompt=True, device='cpu', limit=5, updates=2,
            hidden=0, learning_rate=.001, out=str(out/f'probe_{stage}')))
    atomic_json(out/'smoke.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':main()
