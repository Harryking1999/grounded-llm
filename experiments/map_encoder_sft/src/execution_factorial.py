"""Matched prompt, decoding-length and stopping interventions on frozen readers."""
import argparse,hashlib,json,time
from collections import Counter,defaultdict
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from transformers import StoppingCriteriaList
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.memory import MapBatch
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.sequence_ranking import ranking_prompt
from grounded_llm.tasks.state_graph_sft import StateTask,prompt as task_prompt
from grounded_llm.tasks.text import section_text
from .sequence_ranking import ItemBoundaryStop
from .three_stage import tokenizer_for,map_disabled

def choose(text,n,stop_policy):
    items=text.split()
    if stop_policy=='environment':items=[x for x in items if x!='current']
    if not items:return None
    if items[0]=='current':return 0
    return int(items[0]) if items[0] in set(map(str,range(1,n+1))) else None

def messages_for(task,n,env,step,record,executed,seed,turn,prompt):
    messages=ranking_prompt(task,n,np.random.default_rng(seed+turn),'test',variant=10)
    if prompt=='original':
        examples=json.loads(section_text(task,'两阶段直接执行：排序控制 few-shot'))
        return [dict(role='system',content=messages[0]['content']+'\n'+examples[0]['content']),*examples[1:],messages[1]]
    complete=task_prompt(task,env,step,executed,record['start'],True,True)
    opening,sep,update=complete.rpartition('\n\n[Environment update]\n')
    assert sep
    rules,sep,instruction=opening.rpartition('\n\n');assert sep and '<action>' in instruction
    # Identical text for both actual stop policies; only executor changes.
    execution='Output the complete map-distance ranking in the original space-separated format. The environment executes the first candidate ID. If current is first, the environment stops. After each executed action you receive the updated state and candidates. Do not output action tags or explanations.'
    messages[-1]['content']=rules+'\n\n'+execution+'\n\n'+messages[-1]['content']+'\n\n[Environment update]\n'+update
    return messages

def evaluate(a):
    config=json.loads((a.checkpoint/'state.json').read_text())['config'];torch.set_num_threads(2)
    tokenizer=tokenizer_for(a.model_path)
    model=build(config,'alignment',a.model_path,training=False,checkpoint_path=a.checkpoint).cuda().eval()
    records=[r for r in json.loads((a.data/'evaluation.json').read_text()) if r['task']!='blocks' and r.get('cohort','id') in ['id','small_ood']]
    if a.task:records=[r for r in records if r['task']==a.task]
    a.out.mkdir(parents=True,exist_ok=False)
    atomic_json(a.out/'protocol.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},cases=len(records),unique_cases=len({r['trajectory_id'] for r in records}),
        factorial='Same weight, cases, Qmaps, action numbering and storage seeds. Prompt, actual stop rule, generated length and map ablation are explicit factors.',
        stopping_instruction='Task prompt retains E text in both actual stop conditions, to isolate execution-rule intervention. Full generation budget is identical within decoding condition.'))
    results=[]
    with (a.out/'cases.jsonl').open('w') as stream,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for record in records:
            task=record['task'];env=StateTask(record,a.data/task);current,goal=env.state(record['start']),env.state(record['goal'])
            seed=int.from_bytes(hashlib.sha256(record['trajectory_id'].encode()).digest()[:8],'little')
            executed=[];turns=[];cost=0.;reason='budget';seen={current};revisits=0
            for turn in range(a.action_budget):
                if current==goal:reason='arrived';break
                step=env.make_step(current,goal);n=len(step.candidate_actions)
                if not n:reason='dead_end';break
                rng=np.random.default_rng(np.random.SeedSequence([config['seed'],seed&0xffffffff,seed>>32,turn,a.binding_seed]))
                step=numbered_step(step,rng.permutation(n).tolist());order=rng.permutation(n+2)
                batch=to_device(MapBatch(*(getattr(step.map_batch,k)[:,order] for k in ['vectors','roles','candidate_ids','valid'])),'cuda')
                messages=messages_for(task,n,env,step,record,executed,seed,turn,a.prompt)
                prefix=torch.tensor([chat_ids(tokenizer,messages,add_generation_prompt=True)],device='cuda')
                items=n+1 if a.decode=='full' else 2
                with map_disabled(model) if a.map_off else nullcontext():
                    output=model.generate(map_batch=batch,input_ids=prefix,attention_mask=torch.ones_like(prefix),
                        max_new_tokens=6*(n+1)+64 if a.decode=='full' else 24,do_sample=False,pad_token_id=tokenizer.pad_token_id,
                        stopping_criteria=StoppingCriteriaList([ItemBoundaryStop(tokenizer,prefix.shape[1],items)]))
                text=tokenizer.decode(output[0,prefix.shape[1]:],skip_special_tokens=True).strip();choice=choose(text,n,a.stop_policy)
                turns.append(dict(current=str(current),output=text,choice=choice,candidates=n,goal_equal=current==goal))
                if choice is None:reason='invalid_first';break
                if choice==0:reason='current_first';break
                action,child=step.execute(choice);cost+=next(c for act,s,c in env.transitions(current) if act==action and s==child)
                executed.append(action);current=child;revisits+=int(current in seen and current!=goal);seen.add(current)
            arrived=current==goal
            row=dict(case=record['trajectory_id'],task=task,cohort=record.get('cohort','id'),arrived=arrived,
                reason='arrived' if arrived else reason,steps=len(executed),cost=cost,reference_cost=record.get('reference_cost',record.get('shortest_moves')),revisits=revisits,turns=turns)
            results.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
            atomic_json(a.out/'progress.json',dict(completed=len(results),total=len(records),observed=time.time()))
    groups=defaultdict(list)
    for row in results:
        for key in ['all',row['task'],row['cohort'],row['cohort']+'/'+row['task']]:groups[key].append(row)
    atomic_json(a.out/'metrics.json',{k:dict(count=len(v),arrived=sum(x['arrived'] for x in v),arrival_rate=sum(x['arrived'] for x in v)/len(v),
        optimal=sum(x['arrived'] and x['reference_cost'] is not None and abs(x['cost']-x['reference_cost'])<1e-6 for x in v),reasons=dict(Counter(x['reason'] for x in v))) for k,v in groups.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    for key in ['data','checkpoint','out']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--model-path',required=True);p.add_argument('--prompt',choices=['original','task'],required=True)
    p.add_argument('--stop-policy',choices=['current','environment'],required=True);p.add_argument('--decode',choices=['prefix','full'],required=True)
    p.add_argument('--action-budget',type=int,default=32);p.add_argument('--binding-seed',type=int,default=0)
    p.add_argument('--map-off',action='store_true');p.add_argument('--task');evaluate(p.parse_args())
