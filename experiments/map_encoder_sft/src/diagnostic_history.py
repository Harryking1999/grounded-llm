"""Fixed-position correct-history versus self-history ranking diagnosis."""
import argparse
import json
from pathlib import Path

import torch
from transformers import StoppingCriteriaList

from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.sft.modeling import build
from grounded_llm.tasks.sequence_ranking import SequenceRanks
from .sequence_ranking import ItemBoundaryStop
from .three_stage import tokenizer_for


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ['data', 'checkpoint', 'model-path', 'predictions', 'out']:
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.checkpoint/'state.json').read_text())['config']
    tokenizer = tokenizer_for(args.model_path)
    data = SequenceRanks(args.data, config, tokenizer, 'dev')
    predictions = {x['id']: x for x in map(json.loads, args.predictions.read_text().splitlines())
                   if x['task'] == 'blocks'}
    model = build(config, 'alignment', args.model_path, training=False,
                  checkpoint_path=args.checkpoint).to('cuda').eval()
    rows = []
    for i in range(len(data)):
        record = int(data.indices[i])
        identity = int(data.original_ids[record])
        if identity not in predictions:
            continue
        sample, original = data[i], predictions[identity]
        if sample['target'] != original['target'] or sample['groups'] != original['groups']:
            raise ValueError('Fixed query labels changed between generation and history diagnosis')
        k = max(1, min(16, sample['output_items']//2))
        for mode, history in [('correct', sample['target'][:k]),
                               ('self', original['output'].split()[:k])]:
            if len(history) < k:
                rows.append(dict(id=identity, mode=mode, position=k, repeat=False,
                                 valid=False, best_remaining=False, history_short=True))
                continue
            prefix = sample['prefix'] + tokenizer.encode(' '.join(history)+' ', add_special_tokens=False)
            ids = torch.tensor([prefix], device='cuda')
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generated = model.generate(map_batch=to_device(sample['map'], 'cuda'), input_ids=ids,
                    attention_mask=torch.ones_like(ids), max_new_tokens=16, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    stopping_criteria=StoppingCriteriaList([ItemBoundaryStop(tokenizer, len(prefix), 1)]))
            text = tokenizer.decode(generated[0, len(prefix):], skip_special_tokens=True).strip()
            item = text.split()[0] if text.split() else ''
            remaining = [x for x in sample['items'] if x not in history]
            best = min(sample['groups'][sample['items'].index(x)] for x in remaining)
            rows.append(dict(id=identity, mode=mode, position=k, next_item=item,
                repeat=item in history, valid=item in remaining,
                best_remaining=item in remaining and sample['groups'][sample['items'].index(item)] == best,
                history_short=False, raw_next_output=text))
    if len(rows) != 2*len(predictions):
        raise ValueError('History diagnosis did not cover every fixed blocks question')
    metrics = {}
    for mode in ['correct', 'self']:
        selected = [x for x in rows if x['mode'] == mode]
        metrics[mode] = dict(examples=len(selected),
            next_correct=sum(x['best_remaining'] for x in selected)/len(selected),
            repeat_rate=sum(x['repeat'] for x in selected)/len(selected),
            valid_rate=sum(x['valid'] for x in selected)/len(selected))
    metrics['correct_self_gap'] = metrics['correct']['next_correct']-metrics['self']['next_correct']
    (args.out/'predictions.jsonl').write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    (args.out/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')


if __name__ == '__main__':
    main()
