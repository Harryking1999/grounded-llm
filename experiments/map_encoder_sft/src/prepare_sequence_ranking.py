"""Replay every real decision step; reference the existing Q bank plus one delta."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.core.qmap.model import distance as q_distance
from grounded_llm.tasks.sequence_ranking import TASKS, MODES, RECORD, bucket, distance_groups
from grounded_llm.tasks.state_graph_sft import StateTask
from .augment_relations import normalized_key
from .augment_wide_relations import namespace, q_keys

WORK = None


def replay(index):
    source, rows, namespaces, old_index, old_vectors = WORK
    row = rows[index]
    env = StateTask(row, source/row['task'])
    current, goal = env.state(row['start']), env.state(row['goal'])
    states = []
    if row.get('augmentation', {}).get('kind') == 'off_route':
        spec = row['augmentation']
        parent = env.state(spec['departure_state'])
        assert env.step(parent, spec['departure_action']) == current
        states.append((-1, parent))
    for step, action in enumerate(row['reference_actions']):
        if current == goal:raise ValueError('Recorded trajectory continues after reaching goal')
        states.append((step, current));current = env.step(current, action)
    if current != goal or len(row['reference_actions']) != row['shortest_moves']:
        raise ValueError('Complete legal replay did not reach the recorded goal')
    prefix = namespaces[namespace(row)]
    packed, missing = [], {}
    for step, state in states:
        candidates = list(env.transitions(state))
        actions, children, _ = zip(*candidates) if candidates else ((), (), ())
        if not 1 <= len(children) <= 664:raise ValueError('Unexpected real one-step candidate count')
        keys, encoded = q_keys(env, prefix, [state, goal, *children], goal)
        for key, value in zip(keys, encoded):
            if key not in old_index:missing[key] = value
        query = bytes.fromhex(normalized_key(env, state, goal))[:16]
        binding = int.from_bytes(hashlib.blake2b(json.dumps((row['task'],str(state),actions)).encode(),digest_size=8).digest(),'little')
        packed.append((step, len(children), keys, query, binding))
    # Each row uses a fixed inference batch; worker completion order cannot change Q values.
    new = {}
    if missing:
        with torch.inference_mode():values = env.reader.encode(list(missing.values())).cpu().numpy()
        if values.dtype != np.float32 or not np.isfinite(values).all():raise ValueError('Invalid FP32 Q vectors')
        new = dict(zip(missing,values))
    result = []
    for step,n,keys,query,binding in packed:
        vectors = torch.from_numpy(np.stack([old_vectors[old_index[k]] if k in old_index else new[k] for k in keys]))
        scores = q_distance(vectors, vectors[1], env.reader.metric, env.reader.encoder.group_size).numpy()
        eligible = int(distance_groups(scores[np.r_[0,np.arange(2,n+2)]]).max()) > 0
        result.append((step,n,keys,query,binding,eligible))
    return index, result, new, dict(metric=env.reader.metric,group_size=env.reader.encoder.group_size)


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()


def main(args):
    global WORK
    source,out = args.source.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    started=time.time();torch.set_num_threads(1)
    raw=(source/'dataset.json').read_bytes();rows=json.loads(raw)['rows']
    split=json.loads(args.split.read_text())
    assert hashlib.sha256(raw).hexdigest()==split['dataset_sha256']
    spec=json.loads((source/'vector_bank.json').read_text())
    namespaces={(task,checkpoint,frame,tuple(times)):i for i,(task,checkpoint,frame,times) in enumerate(spec['namespaces'])}
    atomic_json(out/'progress.json',dict(phase='loading_shared_vector_index',source_trajectories=len(rows)))
    old_index={}
    with (source/'q_keys.bin').open('rb') as stream:
        index=0
        while True:
            block=stream.read(17*100000)
            if not block:break
            for offset in range(0,len(block),17):old_index[int.from_bytes(block[offset:offset+17],'little')]=index;index+=1
    assert len(old_index)==spec['rows']
    old_vectors=np.memmap(source/'q_vectors.f32',mode='r',dtype='<f4',shape=(spec['rows'],spec['width']))
    WORK=source,rows,namespaces,old_index,old_vectors
    train_sources,heldout_sources=list(split['train']),list(split['dev'])
    if args.pilot:
        def select(indices,per_group):
            picked=defaultdict(list)
            for i in indices:
                r=rows[i];key=(r['task'],r['augmentation']['kind'],bucket(r['initial_candidates']) if r['task']=='blocks' else 0)
                if len(picked[key])<per_group:picked[key].append(i)
            result=sorted(i for group in picked.values() for i in group)
            for task in TASKS:
                choices=[i for i in indices if rows[i]['task']==task]
                result.append(max(choices,key=lambda i:rows[i]['shortest_moves']))
            result.append(max(indices,key=lambda i:rows[i]['initial_candidates']))
            return sorted(set(result))
        train_sources,heldout_sources=select(train_sources,3),select(heldout_sources,2)
    sources=train_sources+heldout_sources;train_set=set(train_sources)
    metrics={};delta={};train_queries=set();heldout_queries=set();pools={'dev':defaultdict(list),'test':defaultdict(list)}
    task_counts=Counter();block_counts=Counter();counts=Counter();record_count=slot_count=train_count=delta_count=0
    goal_roots=defaultdict(list)
    ctx=mp.get_context('fork')
    with (out/'records.bin').open('wb') as records,(out/'slots.u32').open('wb') as slots,(out/'delta.f32').open('wb') as vectors,ctx.Pool(args.workers) as pool:
        for ordinal,(source_id,steps,new,metric) in enumerate(pool.imap(replay,sources,chunksize=1)):
            row=rows[source_id];task=TASKS.index(row['task']);mode=MODES.index(row['augmentation']['kind']);is_train=source_id in train_set
            assert str(task) not in metrics or metrics[str(task)]==metric
            metrics[str(task)]=metric
            family=(row['task'],row['source_trajectory'])
            partition='dev' if int(hashlib.sha256(json.dumps(family).encode()).hexdigest()[:8],16)%2==0 else 'test'
            for local_step,n,keys,query,binding,eligible in steps:
                indices=[]
                for key in keys:
                    value=old_index.get(key)
                    if value is None:
                        value=delta.get(key)
                        if value is None:
                            value=spec['rows']+delta_count;delta[key]=value;delta_count+=1
                            vectors.write(new[key].astype('<f4',copy=False).tobytes())
                    indices.append(value)
                slots.write(np.asarray(indices,dtype='<u4').tobytes())
                item=np.zeros(1,dtype=RECORD)
                item[0]=(source_id,local_step,n,slot_count,task,mode,binding,query)
                records.write(item.tobytes());slot_count+=len(indices)
                if is_train:
                    train_queries.add(query);train_count+=1;task_counts[task]+=1
                    if task==0:block_counts[bucket(n)]+=1
                elif eligible and query not in train_queries and query not in heldout_queries:
                    heldout_queries.add(query);pools[partition][task,bucket(n) if task==0 else 0].append(record_count)
                    if mode==1 and local_step==0:goal_roots[row['augmentation']['pair_id']].append(record_count)
                counts[row['task']+'|'+row['augmentation']['kind']]+=1
                record_count+=1
            if (ordinal+1)%250==0 or ordinal+1==len(sources):
                records.flush();slots.flush();vectors.flush()
                size=sum(p.stat().st_size for p in out.iterdir() if p.is_file())
                if size>args.maximum_gib*2**30:raise RuntimeError('Preparation exceeded its temporary-data budget')
                if shutil.disk_usage(out).free<16*2**30:raise RuntimeError('Preparation filesystem reserve reached')
                atomic_json(out/'progress.json',dict(phase='replaying_full_trajectories',trajectories=ordinal+1,total_trajectories=len(sources),decision_steps=record_count,train_steps=train_count,delta_vectors=delta_count,bytes=size,elapsed_seconds=time.time()-started))
    train_indices=np.r_[np.arange(train_count,dtype=np.int64),np.full((-train_count)%16,-1,dtype=np.int64)]
    np.save(out/'train.npy',train_indices)
    rng=np.random.default_rng(args.seed)
    selected={}
    for partition,limit in [('dev',2000),('test',10000)]:
        choices=[]
        for (task,band),values in sorted(pools[partition].items()):
            rng.shuffle(values);quota=limit//5//(5 if task==0 else 1);choices.extend(values[:quota])
        selected[partition]=np.asarray(choices,dtype=np.int64);np.save(out/(partition+'.npy'),selected[partition])
    weights={}
    task_weights=(.4,.21,.21,.09,.09)
    for task in range(5):
        weights[str(task)]={str(band):task_weights[task]*train_count/(5*count) for band,count in block_counts.items()} if task==0 else {'all':task_weights[task]*train_count/task_counts[task]}
    files={p.name:file_sha(p) for p in out.iterdir() if p.name in ['records.bin','slots.u32','delta.f32','train.npy','dev.npy','test.npy']}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    ready=dict(version=1,source=str(source),source_dataset_sha256=split['dataset_sha256'],source_split_sha256=file_sha(args.split),dataset_sha256=digest,file_sha256=files,pilot=args.pilot,
               base_bank=dict(path=str(source/'q_vectors.f32'),rows=spec['rows'],width=spec['width']),delta_rows=delta_count,
               train_steps=train_count,padded_train_steps=len(train_indices),all_steps=record_count,metrics=metrics,weights=weights,
               task_train_counts=dict(task_counts),blocks_train_counts=dict(block_counts),counts=dict(counts),
               evaluation_counts={k:len(v) for k,v in selected.items()},goal_pairs=[v for v in goal_roots.values() if len(v)==2][:500],
               workers=args.workers,seed=args.seed)
    if not args.pilot and train_count!=3453273:raise ValueError(f'Full replay step count changed: {train_count}')
    if min(ready['evaluation_counts'].values())==0:raise ValueError('No independent evaluation steps')
    atomic_json(out/'ready.json',ready)
    atomic_json(out/'progress.json',dict(phase='completed',train_steps=train_count,all_steps=record_count,delta_vectors=delta_count,elapsed_seconds=time.time()-started))
    print(json.dumps({k:ready[k] for k in ['dataset_sha256','train_steps','all_steps','delta_rows','evaluation_counts']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--split',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=24);parser.add_argument('--seed',type=int,default=20261106);parser.add_argument('--maximum-gib',type=float,default=120)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args())
