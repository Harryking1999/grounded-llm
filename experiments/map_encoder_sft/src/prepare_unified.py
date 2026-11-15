"""Prepare one frozen unified-distance corpus and matched hard-sampling split."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import to_device
from grounded_llm.core.reader.contextual import augment_coordinates
from grounded_llm.core.reader.memory import GOAL, MapBatch
from grounded_llm.core.sft.modeling import build
from grounded_llm.tasks.map_relations import load_steps, strict_pairs
from grounded_llm.tasks.unified_relations import reencode


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def setup(root, spec):
    torch.set_num_threads(2)
    data=root/'data';data.mkdir(exist_ok=True)
    source=Path(spec['source'])
    original=json.loads((source/'dataset.json').read_text())
    rows=original['rows'];split=json.loads((source/'split.json').read_text())
    assert digest(source/'dataset.json')==split['dataset_sha256']
    maps=spec['maps']
    for mid,item in maps.items():
        if item.get('reuse_vectors'):continue
        item['sha256']=digest(item['checkpoint'])
        if item['metric'] not in ('linf','directed_max'):raise ValueError(mid)
    for file in ['dataset.json','trajectories']:
        (data/file).symlink_to(source/file,target_is_directory=file=='trajectories')
    cache=root/'encoded_trajectories'
    override=dict(source=str(source),cache=str(cache),maps=maps)
    atomic_json(data/'vector_overrides.json',override)
    cases=torch.load(spec['fixed_file'],map_location='cpu',weights_only=False)
    protected={row['key'] for group in cases.values() for row in group}
    for mid,group in cases.items():
        entry=maps[mid] if mid in maps else spec['evaluation_maps'][mid]
        if not entry.get('reuse_vectors'):entry['sha256']=digest(entry['checkpoint'])
        for row in group:
            row['step']=reencode(row['step'],row['task'],entry,entry.get('context',{}))
            if not strict_pairs([row['step'].current_map_distance,*row['step'].candidate_map_distances]).size:
                raise ValueError('Fixed case lost all strict comparisons: '+row['key'])
    fixed=root/'fixed_acceptance.pt';torch.save(cases,fixed)
    fixed_spec=dict(file=str(fixed),sha256=digest(fixed),counts={mid:len(group) for mid,group in cases.items()},
                    model=spec['model'],long_diagnostic=True)
    atomic_json(root/'fixed_acceptance.json',fixed_spec)
    train=split['train']
    assert len(train)==450320
    overlap=[i for i in set(train) if protected.intersection(rows[i].get('snapshot_relation_keys',[]))]
    if overlap:raise ValueError('Fixed physical queries appear in training metadata')
    atomic_json(data/'split.json',split)
    coverage={}
    pools=defaultdict(list)
    for i in train:pools[rows[i]['physical_map_id']].append(i)
    if set(pools)!=set(maps):raise ValueError('Training registry differs from physical-map coverage')
    rng=np.random.default_rng(20261112)
    seen={};screen=[]
    for mid,pool in pools.items():
        unique=list(dict.fromkeys(pool));chosen=rng.choice(unique,min(1024,len(unique)),replace=False).tolist()
        screen.extend(chosen);seen[mid]=[]
        for i in chosen[:100]:
            steps=load_steps(data,rows[i])
            live=[s for s in steps if not s.done]
            if not live:raise ValueError('Training trajectory has no live state')
            for step in steps:
                if len(set(step.candidate_actions))!=len(step.candidate_actions):
                    raise ValueError('Duplicate candidate action')
                if step.map_batch.vectors.shape[1]!=len(step.candidate_actions)+2:
                    raise ValueError('Candidate/vector alignment mismatch')
            if len(seen[mid])<32:
                step=min(live,key=lambda s:s.current_map_distance)
                if strict_pairs([step.current_map_distance,*step.candidate_map_distances]).size:
                    key=hashlib.sha256(repr((mid,step.current,step.goal)).encode()).hexdigest()
                    seen[mid].append(dict(step=step,key=key,task=rows[i]['task']))
        if len(seen[mid])!=32:raise ValueError('Incomplete fixed training fit probe')
        coverage[mid]=dict(task=rows[pool[0]]['task'],samples_per_epoch=len(pool),
            distinct_trajectories=len({rows[i]['trajectory_id'] for i in pool}),
            distinct_snapshot_relations=len({key for i in pool for key in rows[i].get('snapshot_relation_keys',[])}),
            checkpoint=maps[mid].get('checkpoint'),sha256=maps[mid]['sha256'],metric=maps[mid]['metric'],audit_trajectories=min(100,len(chosen)))
        atomic_json(root/'preparation_progress.json',dict(phase='checking_unified_maps',completed_maps=coverage))
    by_task=Counter(rows[i]['task'] for i in train)
    if len(set(by_task.values()))!=1:raise ValueError('Task quotas are not equal')
    probe=root/'train_probe.pt';torch.save(seen,probe)
    fixed_spec.update(seen_file=str(probe),seen_sha256=digest(probe))
    atomic_json(root/'fixed_acceptance.json',fixed_spec)
    atomic_json(root/'screening_indices.json',screen)
    required={str(data/'dataset.json'):digest(data/'dataset.json'),str(data/'split.json'):digest(data/'split.json'),
              str(data/'vector_overrides.json'):digest(data/'vector_overrides.json'),str(fixed):digest(fixed)}
    required.update({v['checkpoint']:v['sha256'] for v in maps.values() if not v.get('reuse_vectors')})
    atomic_json(root/'data_audit.json',dict(status='passed',maps=coverage,tasks=by_task,
        fixed_physical_query_overlap=0,source_dataset_sha256=split['dataset_sha256'],
        label_source='L-infinity or directed maximum computed from the supplied frozen vectors; environmental exact distances are not model inputs',
        required_sha256=required))


def mine(root,spec,device):
    torch.set_num_threads(2);torch.manual_seed(20261112)
    rows=json.loads((root/'data/dataset.json').read_text())['rows']
    indices=json.loads((root/'screening_indices.json').read_text())
    parent=Path(spec['failure_reader'])
    config=json.loads((parent/'state.json').read_text())['config']
    model=build(config,'abstraction',spec['model'],training=False,checkpoint_path=parent).to(device).eval()
    flags=defaultdict(lambda:dict(wrong=[],inconsistent=[]))
    rng=np.random.default_rng(20261112)
    with torch.inference_mode():
        for ordinal,i in enumerate(indices):
            row=rows[i];steps=[s for s in load_steps(root/'data',row) if not s.done]
            step=steps[int(rng.integers(len(steps)))]
            truth=np.asarray([step.current_map_distance,*step.candidate_map_distances])
            batch=to_device(step.map_batch,device)
            def predict(vectors):
                changed=MapBatch(vectors,batch.roles,batch.candidate_ids,batch.valid)
                scores=model.readout(changed)[2]
                return int(scores[(batch.roles!=GOAL)&batch.valid].argmax())
            base=predict(batch.vectors)
            augmented=augment_coordinates(batch.vectors,dict(axis_permutation=True,positive_scale=[.25,4.],scale_distribution='log_uniform'))
            changed=predict(augmented)
            entry=flags[row['physical_map_id']]
            if not np.isclose(truth[base],truth.min()):entry['wrong'].append(i)
            if base!=changed:entry['inconsistent'].append(i)
            if (ordinal+1)%256==0:
                atomic_json(root/'screening_progress.json',dict(checked=ordinal+1,total=len(indices),counts={k:{n:len(v) for n,v in value.items()} for k,value in flags.items()}))
    split=json.loads((root/'data/split.json').read_text());pools=defaultdict(list)
    for i in split['train']:pools[rows[i]['physical_map_id']].append(i)
    hard=[];counts={}
    for mid,pool in pools.items():
        n=len(pool);a=round(n*.2);b=round(n*.1);ordinary=n-a-b
        if not flags[mid]['wrong'] or not flags[mid]['inconsistent']:
            raise ValueError('Hard sampling group empty for '+mid)
        chosen=rng.choice(pool,ordinary,replace=False).tolist()
        chosen+=rng.choice(flags[mid]['wrong'],a,replace=True).tolist()
        chosen+=rng.choice(flags[mid]['inconsistent'],b,replace=True).tolist()
        hard.extend(chosen);counts[mid]=dict(uniform=ordinary,wrong=a,inconsistent=b,distinct=len(set(chosen)),screened_wrong=len(flags[mid]['wrong']),screened_inconsistent=len(flags[mid]['inconsistent']))
    rng.shuffle(hard);assert len(hard)==len(split['train'])
    atomic_json(root/'data/hard_split.json',dict(split,train=hard))
    atomic_json(root/'hard_sampling.json',dict(parent=str(parent),screened=len(indices),maps=counts,
        note='Same frozen screening reader and hard split for paired and joint groups; no evaluation cases mined.'))
    atomic_json(root/'hard_audit.json',dict(status='passed',required_sha256={str(root/'data/hard_split.json'):digest(root/'data/hard_split.json')}))


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('command',choices=['setup','mine'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--device',default='cpu')
    args=parser.parse_args();spec=json.loads((args.root/'setup.json').read_text())
    setup(args.root,spec) if args.command=='setup' else mine(args.root,spec,args.device)


if __name__=='__main__':main()
