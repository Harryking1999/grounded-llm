"""Train and actually generate complete rankings through the shared SFT runtime."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.sft.modeling import build
from grounded_llm.core.sft.ranking import generated_ndcg
from grounded_llm.core.sft.training import train
from grounded_llm.tasks.sequence_ranking import TASKS, OOD_TASKS, SequenceRanks, RECORD, collate_ranks, ranking_scores, prompt_texts, bucket
from .three_stage import tokenizer_for, map_disabled


def training(args):
    micro_changed=False
    if args.resume:
        config=json.loads((args.resume/'state.json').read_text())['config']
        if args.micro_batch is not None:
            t=config['training'];micro_changed=t['micro_batch']!=args.micro_batch
            if t['global_batch']%(t['world_size']*args.micro_batch):raise ValueError('Micro batch must divide the fixed global batch')
            t.update(micro_batch=args.micro_batch,gradient_accumulation_steps=t['global_batch']//(t['world_size']*args.micro_batch))
    else:
        config=read_config(args.config)
        alignment_source = getattr(args, 'initialize_alignment', None)
        source = alignment_source or args.initialize_from
        if source is None:
            raise ValueError('A fresh sequence run requires an initialization checkpoint')
        first=json.loads((source/'state.json').read_text())['config']
        config['map']=first['map']
        key = 'initialize_alignment_from' if alignment_source else 'initialize_from'
        config['baselines']['alignment'][key]=str(source)
    tokenizer=tokenizer_for(args.model_path, config)
    indices_path = getattr(args, 'train_indices', None) or config['data'].get('training_indices')
    subset = None
    if indices_path:
        indices_path = Path(indices_path)
        raw = indices_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if args.resume and config['data'].get('training_indices_sha256') != digest:
            raise ValueError('Resume changed the selected training rows')
        subset = np.load(indices_path, allow_pickle=False)
        original = np.load(args.data/'train.npy', mmap_mode='r')
        if (subset.ndim != 1 or not len(subset) or (subset < -1).any()
                or np.count_nonzero(subset == -1) > np.count_nonzero(original == -1)
                or not np.isin(subset, original).all()):
            raise ValueError('Training indices must come from the original train split')
        config['data'].update(training_indices=str(indices_path), training_indices_sha256=digest)
    data=SequenceRanks(args.data,config,tokenizer,subset=subset)
    remainder=len(data)%config['training']['global_batch']
    if remainder:
        data.indices=np.asarray(data.indices[:-remainder])
    config['data']['trimmed_training_tail']=remainder
    config['data'].update(samples_per_epoch=len(data),sequence_dataset_sha256=data.ready['dataset_sha256'],
                          real_steps=int(np.count_nonzero(data.indices >= 0)),
                          batch_unit='real_decision_step')
    if config.get('map_tokens'):
        from grounded_llm.tasks.map_token_alignment import MapTokenAlignment, ArrivalQuestions
        arrivals = ArrivalQuestions(config['data']['arrival_source'], config, tokenizer, 'train')
        config['data']['ranking_rows_per_epoch'] = len(data)
        data = MapTokenAlignment(data, arrivals)
        config['data'].update(samples_per_epoch=len(data), batch_unit='ranking_or_arrival_question')
    prefix = config['relations'].get('prefix_output_prompt', False)
    limited = config['relations'].get('output_limit_by_task', {})
    config['data']['prompt_sha256']=hashlib.sha256(
        json.dumps([prompt_texts(t, prefix and t in limited, config['relations'].get('legal_action_first', False)) for t in config['data']['tasks']]).encode()).hexdigest()
    if config['relations'].get('nearest_input_limit_by_task'):
        from grounded_llm.tasks.text import section_text
        config['data']['nearest_input_prompt_sha256']=hashlib.sha256(json.dumps([
            (t,section_text(t,'第二阶段序列排序：最近候选规则'),section_text(t,'第二阶段序列排序：最近候选输入'))
            for t in config['relations']['nearest_input_limit_by_task']],ensure_ascii=False).encode()).hexdigest()
    steps_epoch=len(data)//config['training']['global_batch']
    total=steps_epoch*config['training']['epochs']
    fractions=config.get('evaluation',{}).get('checkpoint_epoch_fractions')
    checkpoints=([math.ceil((epoch+fraction)*steps_epoch)
                  for epoch in range(config['training']['epochs']) for fraction in fractions
                  if math.ceil((epoch+fraction)*steps_epoch)<total]
                 if fractions else [(total*k+3)//4 for k in [1,2,3]])
    config['training'].update(save_steps=total,checkpoint_steps=checkpoints)
    probe=config.get('evaluation',{}).get('format_probe_step')
    if probe and probe<total:config['training']['checkpoint_steps'].append(probe)
    if args.smoke_steps:config['training']['save_checkpoints']=False
    if int(os.environ.get('RANK',0))==0 and not args.resume:
        args.out.mkdir(parents=True,exist_ok=True)
        if (args.out/'config.json').exists():raise ValueError('Use a fresh output or --resume')
        atomic_json(args.out/'config.json',config)
    train(config,'alignment',args.model_path,data,args.out,pad_token_id=tokenizer.pad_token_id,
          collate_fn=partial(collate_ranks,pad_token_id=tokenizer.pad_token_id),
          smoke_steps=args.smoke_steps,resume=args.resume,allow_micro_batch_change=micro_changed)


class ItemBoundaryStop(StoppingCriteria):
    def __init__(self,tokenizer,prefix,items):self.tokenizer,self.position,self.items,self.text=tokenizer,prefix,items,''
    def __call__(self,ids,scores,**kwargs):
        self.text+=self.tokenizer.decode(ids[0,self.position:].tolist(),skip_special_tokens=True)
        self.position=ids.shape[1]
        # Wait for a boundary: stopping at a final ID's first digit would truncate it.
        return bool(self.text and self.text[-1].isspace() and len(self.text.split())>=self.items)


def partial_order_scores(row):
    levels = dict(zip(row['items'], row['groups']))
    seen = dict.fromkeys(item for item in row['output'].split() if item in levels)
    expected = sum(n*(len(levels)-n) for n in Counter(levels.values()).values())//2
    if not expected:
        return {}
    groups = np.asarray([levels[item] for item in seen])
    covered = sum(n*(len(groups)-n) for n in Counter(groups).values())//2
    correct = np.count_nonzero(np.triu(groups[:, None] < groups, 1))
    return dict(pair_coverage=covered/expected, correct_pair_fraction=correct/expected,
                ndcg_all=generated_ndcg(row['groups'], row['items'], row['output']))


def summaries(rows):
    grouped=defaultdict(list)
    for row in rows:
        grouped['all'].append(row);grouped[row['task']].append(row)
        if 'cohort' in row:
            cohort = 'cohort/'+row['cohort']
            grouped[cohort].append(row)
            grouped[cohort+'/'+row['task']].append(row)
        if row['candidates']>=193:grouped['candidates_193plus'].append(row)
        if row['task']=='blocks':grouped['blocks_candidate_bin_'+str(bucket(row['candidates']))].append(row)
        if row['mode']=='off_route':grouped['off_route'].append(row)
        if row['mode']=='goal_pair':grouped['goal_pair_source'].append(row)
    result={}
    for name,group in grouped.items():
        eligible=[r for r in group if r['scores']['eligible']]
        result[name]={'examples':len(group),'eligible':len(eligible),'valid_rate':sum(r['scores']['valid'] for r in group)/len(group)}
        if all('raw_format_valid' in r for r in group):
            result[name]['raw_format_valid_rate']=sum(r['raw_format_valid'] for r in group)/len(group)
            result[name]['model_ended_answer_rate']=sum(r['model_ended_answer'] for r in group)/len(group)
        for metric in ['first_hit','pair_accuracy','whole_correct','current_pair_accuracy','topk_membership','ndcg_at_output_limit']:
            values=[r['scores'][metric] for r in eligible if r['scores'].get(metric) is not None]
            result[name][metric]=sum(values)/len(values) if values else None
        if eligible and 'pair_coverage' in eligible[0]['scores']:
            coverage = sum(r['scores']['pair_coverage'] for r in eligible)
            correct = sum(r['scores']['correct_pair_fraction'] for r in eligible)
            result[name].update(pair_coverage=coverage/len(eligible),
                                observed_pair_accuracy=correct/coverage if coverage else None,
                                ndcg_all=sum(r['scores']['ndcg_all'] for r in eligible)/len(eligible))
    tasks=[result[t] for t in (*TASKS,*OOD_TASKS) if t in result]
    result['task_macro']={}
    for key in ['first_hit','pair_accuracy','whole_correct']:
        values=[t[key] for t in tasks if t[key] is not None]
        result['task_macro'][key]=sum(values)/len(values) if values else None
    return result


def stress(args):
    config=read_config(args.config);first=json.loads((args.initialize_from/'state.json').read_text())['config']
    config['map']=first['map'];config['baselines']['alignment']['initialize_from']=str(args.initialize_from)
    tokenizer=tokenizer_for(args.model_path);data=SequenceRanks(args.data,config,tokenizer)
    eligible=[int(i) for i in data.indices if int(i)>=0]
    longest=max(eligible,key=lambda i:int(data.records[i]['candidates']))
    sample=data.sample(longest);batch,inputs=collate_ranks([sample]*config['training']['micro_batch'],tokenizer.pad_token_id)
    separators=config.get('relations',{}).get('supervise_separators',False)
    if separators:
        prefix=len(sample['prefix']);assert sample['labels'][:prefix]==[-100]*prefix
        assert sample['labels'][prefix:]==sample['input_ids'][prefix:]
    inputs.pop('_loss_weight');torch.manual_seed(config['seed'])
    model=build(config,'alignment',args.model_path).to('cuda').train()
    saved=torch.load(args.initialize_from/'weights.pt',map_location='cpu',weights_only=True)['weights']['memory_encoder']
    assert all(torch.equal(p.cpu(),saved[name].to(p.dtype)) for name,p in model.memory_encoder.state_dict().items())
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(map_batch=to_device(batch,'cuda'),**{k:v.to('cuda') for k,v in inputs.items()}).loss
    loss.backward();assert torch.isfinite(loss)
    assert not any(p.grad is not None for p in model.memory_encoder.parameters())
    atomic_json(args.out,dict(loss=float(loss),candidates=sample['candidates'],sequence_tokens=len(sample['input_ids']),
                micro_batch=config['training']['micro_batch'],peak_gib=torch.cuda.max_memory_allocated()/2**30,encoder_matches_first_stage=True,
                supervise_separators=separators,supervised_answer_tokens=sum(x!=-100 for x in sample['labels'])))


def format_probe_indices(data,limit):
    pools=defaultdict(list);rng=np.random.default_rng(data.config['seed']+1000)
    for index in data.indices:
        record=data.records[int(index)];task=int(record['task'])
        pools[task,bucket(int(record['candidates'])) if task==0 else 0].append(int(index))
    for values in pools.values():rng.shuffle(values)
    selected=[]
    while len(selected)<limit:
        before=len(selected)
        for key in sorted(pools):
            if pools[key] and len(selected)<limit:selected.append(pools[key].pop())
        if len(selected)==before:break
    return np.asarray(selected,dtype=np.int64)


def evaluate(args):
    state=json.loads((args.checkpoint/'state.json').read_text());config=state['config']
    tokenizer=tokenizer_for(args.model_path, config)
    subset=np.load(args.data/'special.npy') if args.condition not in ['normal','format_probe','map_off'] and (args.data/'special.npy').exists() else None
    if config.get('map_tokens') and args.condition == 'renumber':
        subset = None  # Pair both numberings on exactly the same declared partition.
    data=SequenceRanks(args.data,config,tokenizer,args.partition,subset=subset)
    maximum_candidates=config.get('evaluation',{}).get('maximum_natural_candidates')
    if maximum_candidates is not None:
        data.indices=np.asarray(data.indices)[data.records['candidates'][data.indices]<=maximum_candidates]
    if args.condition=='format_probe':data.indices=format_probe_indices(data,args.limit)
    goal_pairs=[]
    if args.condition=='goal':
        for pair in data.ready['goal_pairs']:
            first,second=[data.sample(i) for i in pair]
            if first['candidate_order']!=second['candidate_order']:raise ValueError('Goal pair changed candidate bindings')
            a,b=np.asarray(first['groups']),np.asarray(second['groups'])
            if len(a)==len(b) and np.any((a[:,None]<a[None,:]) & (b[:,None]>b[None,:])):goal_pairs.append(pair)
        data.indices=np.asarray(goal_pairs,dtype=np.int64).reshape(-1)
    assert config['data']['sequence_dataset_sha256']==data.ready.get('training_dataset_sha256',data.ready['dataset_sha256'])
    model=build(config,'alignment',args.model_path,training=False,checkpoint_path=args.checkpoint).to('cuda').eval()
    cache = {}
    if args.reuse_predictions:
        with args.reuse_predictions.open('rb') as stream:
            for line in stream:
                if line.endswith(b'\n'):
                    row = json.loads(line)
                    cache[row['id']] = row
    limit=min(args.limit,len(data));rows=[];reused=0;started=time.time();args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'predictions.jsonl').open('w') as stream,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(limit):
            local=int(data.indices[i]);prompt_seed=None
            if args.condition=='goal':
                first_local=int(data.indices[i-i%2]);prompt_seed=int(data.original_ids[first_local]) if data.original_ids is not None else first_local
            sample=data.sample(local,renumber=int(args.condition=='renumber'),storage=int(args.condition=='storage'),
                    prompt_variant=(10+(i%2)) if args.condition=='prompt' else None,prompt_seed=prompt_seed)
            if args.condition=='prompt' and sample['messages']==data.sample(local)['messages']:
                sample=data.sample(local,prompt_variant=11-(i%2))
            row={k:sample[k] for k in ['id','source','step','task','mode','candidates','items','groups','candidate_order','target']}
            row.update({k:sample[k] for k in ['input_candidates','available_candidate_ids','input_selection'] if k in sample})
            saved = cache.get(row['id'])
            if saved and all(saved.get(k) == value for k, value in row.items()):
                text = saved['output']
                reused += 1
            else:
                prefix=torch.tensor([sample['prefix']],device='cuda')
                stop=ItemBoundaryStop(tokenizer,prefix.shape[1],sample['output_items'])
                context=map_disabled(model) if args.condition=='map_off' else __import__('contextlib').nullcontext()
                with context:
                    output=model.generate(map_batch=to_device(sample['map'],'cuda'),input_ids=prefix,
                            attention_mask=torch.ones_like(prefix),max_new_tokens=6*sample['output_items']+64,
                            do_sample=False,pad_token_id=tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([stop]))
                text=tokenizer.decode(output[0,len(sample['prefix']):],skip_special_tokens=True).strip()
                row['raw_output']=text
                row['raw_format_valid']=ranking_scores(text,sample['items'],sample['groups'],sample['output_items'])['valid']
                row['model_ended_answer']=bool(output[0,-1].item()==tokenizer.eos_token_id)
                # A boundary can include the next token; score only the requested prefix.
                if sample['output_items'] < len(sample['items']):
                    text=' '.join(text.split()[:sample['output_items']])
            if 'cohort' in sample:
                row['cohort'] = sample['cohort']
            row['output_items']=sample['output_items']
            row.update(output=text,scores=ranking_scores(text,sample['items'],sample['groups'],sample['output_items']))
            row['scores']['ndcg_at_output_limit']=generated_ndcg(sample['groups'],sample['items'],text,k=sample['output_items'])
            if 'cohort' in row:
                row['scores'].update(partial_order_scores(row))
            if args.condition=='goal':row['goal_pair']=i//2
            stream.write(json.dumps(row)+'\n');stream.flush();rows.append(row)
            if (i+1)%20==0:atomic_json(args.out/'progress.json',dict(examples=i+1,total=limit,elapsed_seconds=time.time()-started))
    atomic_json(args.out/'metrics.json',dict(checkpoint=str(args.checkpoint),condition=args.condition,partition=args.partition,
                 dataset_sha256=config['data']['sequence_dataset_sha256'],evaluation_dataset_sha256=data.ready['dataset_sha256'],
                 reused_predictions=reused,metrics=summaries(rows)))


def export(args):
    source=args.data;ready=json.loads((source/'ready.json').read_text());args.out.mkdir(exist_ok=False)
    records=np.memmap(source/'records.bin',mode='r',dtype=RECORD);slots=np.memmap(source/'slots.u32',mode='r',dtype='<u4')
    dev,test=np.load(source/'dev.npy'),np.load(source/'test.npy')
    rng=np.random.default_rng(ready['seed']);special=rng.choice(test,min(1000,len(test)),replace=False)
    roots=np.asarray(ready['goal_pairs'],dtype=np.int64).reshape(-1)
    original_ids=np.unique(np.r_[dev,test,special,roots]);lookup={int(value):i for i,value in enumerate(original_ids)}
    all_slots=[np.asarray(slots[int(records[i]['offset']):int(records[i]['offset'])+int(records[i]['candidates'])+2]) for i in original_ids]
    unique=np.unique(np.concatenate(all_slots));base=ready['base_bank']
    old=np.memmap(base['path'],mode='r',dtype='<f4',shape=(base['rows'],base['width']))
    delta=np.memmap(source/'delta.f32',mode='r',dtype='<f4',shape=(ready['delta_rows'],base['width'])) if ready['delta_rows'] else None
    with (args.out/'bank.f32').open('wb') as stream:
        for start in range(0,len(unique),100000):
            ids=unique[start:start+100000];mask=ids<base['rows'];values=np.empty((len(ids),base['width']),dtype=np.float32)
            values[mask]=old[ids[mask]]
            if (~mask).any():values[~mask]=delta[ids[~mask]-base['rows']]
            stream.write(values.tobytes())
    reduced=records[original_ids].copy();offset=0
    with (args.out/'slots.u32').open('wb') as stream:
        for i,ids in enumerate(all_slots):
            reduced[i]['offset']=offset;offset+=len(ids);stream.write(np.searchsorted(unique,ids).astype('<u4').tobytes())
    reduced.tofile(args.out/'records.bin');np.save(args.out/'original_ids.npy',original_ids)
    for name,indices in [('dev',dev),('test',test),('special',special)]:np.save(args.out/(name+'.npy'),np.asarray([lookup[int(i)] for i in indices],dtype=np.int64))
    np.save(args.out/'train.npy',np.asarray([],dtype=np.int64))
    packed=dict(ready,training_dataset_sha256=ready['dataset_sha256'],base_bank=dict(path='bank.f32',rows=len(unique),width=base['width']),delta_rows=0,
                goal_pairs=[[lookup[int(i)] for i in pair] for pair in ready['goal_pairs']])
    def file_sha(path):
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
        return digest.hexdigest()
    packed['file_sha256']={p.name:file_sha(p) for p in args.out.iterdir()}
    packed['dataset_sha256']=hashlib.sha256(json.dumps(packed['file_sha256'],sort_keys=True).encode()).hexdigest()
    atomic_json(args.out/'ready.json',packed)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ['train','evaluate','export','stress']:
        q=sub.add_parser(name);q.add_argument('--data',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
        if name=='export':continue
        q.add_argument('--model-path',required=True)
        if name in ['train','stress']:
            q.add_argument('--config',type=Path);q.add_argument('--initialize-from',type=Path);q.add_argument('--resume',type=Path);q.add_argument('--smoke-steps',type=int)
            q.add_argument('--micro-batch',type=int)
            q.add_argument('--initialize-alignment',type=Path)
            q.add_argument('--train-indices',type=Path)
        else:
            q.add_argument('--checkpoint',type=Path,required=True);q.add_argument('--partition',choices=['dev','test'],default='dev');q.add_argument('--limit',type=int,default=2000)
            q.add_argument('--reuse-predictions',type=Path)
            q.add_argument('--condition',choices=['normal','map_off','renumber','storage','prompt','goal','format_probe'],default='normal')
    a=p.parse_args();torch.set_num_threads(2)
    {'train':training,'evaluate':evaluate,'export':export,'stress':stress}[a.command](a)
