"""Evaluate model-generated actions and completion with three format examples."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import StoppingCriteriaList

from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.memory import MapBatch
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.state_graph_sft import StateTask, prompt as task_prompt
from grounded_llm.tasks.blocks.protocol import parse_control
from grounded_llm.tasks.text import section_text
from experiments.map_sft_baselines.src.evaluate import Boundary
from .three_stage import tokenizer_for, map_disabled


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for key in ['all', row['task'], row['cohort']+'/'+row['task']]:
            groups[key].append(row)
    return {key: dict(tasks=len(values), arrival=sum(r['arrived'] for r in values),
        completion=sum(r['arrived'] and r['stopped'] for r in values),
        optimal_completion=sum(r['arrived'] and r['stopped'] and abs(r['cost']-r['reference_cost'])<1e-6 for r in values),
        format_errors=sum(r['reason']=='invalid_control' for r in values),
        dead_ends=sum(r['reason']=='dead_end' for r in values),
        episodes_with_revisit=sum(r.get('revisits', int(r['reason']=='cycle'))>0 for r in values)) for key, values in groups.items()}


def evaluate(args):
    config = json.loads((args.checkpoint/'state.json').read_text())['config']
    tokenizer = tokenizer_for(args.model_path)
    torch.set_num_threads(2)
    model = build(config, 'alignment', args.model_path, training=False, checkpoint_path=args.checkpoint).cuda().eval()
    records = json.loads((args.data/'evaluation.json').read_text())
    records = [r for r in records if r.get('cohort', 'id') in args.cohorts.split(',')]
    if args.task:
        records = [r for r in records if r['task'] == args.task]
    records = records[args.start:args.stop]
    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out/'protocol.json', dict(checkpoint=str(args.checkpoint), data=str(args.data),
        condition=args.condition, action_budget=args.action_budget, tasks=len(records),
        input='Original task prompt, three fixed format demonstrations, all current/goal/candidate vectors plus action addresses',
        protocol=args.protocol,
        cycle_policy='Record repeated states and continue within the same32-action budget; action renumbering can change the subsequent choice.',
        policy='Three format demonstrations; model chooses an action ID or emits completion.',
        teacher='Environment equality and reference cost used only for scoring; Qmap distances only for offline diagnostics.'))
    results = []
    with (args.out/'cases.jsonl').open('w') as stream, torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for record in records:
            env = StateTask(record, args.data/record['task'])
            current, goal = env.state(record['start']), env.state(record['goal'])
            cost, stopped, seen, turns, executed = 0., False, {current}, [], []
            revisits=0
            arrived = current == goal
            seed = int.from_bytes(hashlib.sha256(record['trajectory_id'].encode()).digest()[:8], 'little')
            rng = np.random.default_rng(np.random.SeedSequence([config['seed'], seed & 0xffffffff, seed >> 32]))
            reason = 'budget'
            for index in range(args.action_budget+1):
                step = env.make_step(current, goal)
                if not step.candidate_actions and current!=goal:
                    reason='dead_end';break
                step = numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist())
                messages=json.loads(section_text(record['task'],'两阶段直接执行：few-shot 格式示例'))
                messages=messages+[dict(role='user',content=task_prompt(record['task'],env,step,executed,record['start'],True,True))]
                prefix = torch.tensor([chat_ids(tokenizer, messages, add_generation_prompt=True)], device='cuda')
                # Shuffle storage independently of action IDs, exactly as in stage2.
                batch = step.map_batch
                order = rng.permutation(batch.vectors.shape[1])
                batch = MapBatch(*(getattr(batch, key)[:, order] for key in ['vectors','roles','candidate_ids','valid']))
                context = map_disabled(model) if args.condition == 'map_off' else __import__('contextlib').nullcontext()
                with context:
                    stopping=Boundary(tokenizer,prefix.shape[1])
                    output = model.generate(map_batch=to_device(batch, 'cuda'), input_ids=prefix,
                        attention_mask=torch.ones_like(prefix), max_new_tokens=256, do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        stopping_criteria=StoppingCriteriaList([stopping]))
                text = tokenizer.decode(output[0, prefix.shape[1]:], skip_special_tokens=True).strip()
                choice,error=parse_control(text,len(step.candidate_actions))
                if error is None and choice is None:choice=0
                elif error:choice=None
                turns.append(dict(current=str(current), output=text, choice=choice,
                    candidates=len(step.candidate_actions), goal_equal=current==goal,
                    follows_qmap=choice in step.map_minimal_candidates if choice else None))
                if choice is None:
                    reason = 'invalid_control'; break
                if choice == 0:
                    stopped = True; reason = 'model_stop'; break
                if index == args.action_budget:
                    break
                action, child = step.execute(choice)
                executed.append(action)
                cost += next(c for a, s, c in env.transitions(current) if a == action and s == child)
                current = child
                arrived |= current == goal
                if current in seen and current != goal:
                    revisits+=1
                seen.add(current)
            row = dict(trajectory_id=record['trajectory_id'], task=record['task'], cohort=record.get('cohort','id'),
                variant=record.get('variant'), arrived=arrived, stopped=stopped and current==goal,
                reason=reason, cost=cost, reference_cost=record.get('reference_cost', record.get('shortest_moves')),
                turns=turns,revisits=revisits)
            stream.write(json.dumps(row)+'\n'); stream.flush(); results.append(row)
            atomic_json(args.out/'progress.json', dict(observed=time.time(), completed=len(results), total=len(records)))
    atomic_json(args.out/'metrics.json', dict(metrics=summarize(results)))


if __name__ == '__main__':
    p=argparse.ArgumentParser(__doc__)
    for name in ['data','checkpoint','out']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--model-path', required=True)
    p.add_argument('--cohorts', default='id,small_ood')
    p.add_argument('--task')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    p.add_argument('--action-budget', type=int, default=32)
    p.add_argument('--stop-policy', choices=['current'], default='current', help=argparse.SUPPRESS)
    p.add_argument('--protocol', choices=['fewshot_execution'], default='fewshot_execution')
    p.add_argument('--condition', choices=['normal','map_off'], default='normal')
    args=p.parse_args()
    evaluate(args)
