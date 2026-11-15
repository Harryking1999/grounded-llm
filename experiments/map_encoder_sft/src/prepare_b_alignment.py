"""Export all stored nonterminal unified-map snapshots for frozen-B alignment."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.map_relations import load_steps, state_key
from grounded_llm.tasks.sequence_ranking import RECORD, TASKS, MODES, bucket, distance_groups

SOURCE = ROWS = None


def initialize_worker(source):
    global SOURCE,ROWS
    torch.set_num_threads(1)
    SOURCE=Path(source)
    ROWS=json.loads((SOURCE/'dataset.json').read_text())['rows']


def export_row(index):
    row=ROWS[index]
    steps=[s for s in load_steps(SOURCE,row) if not s.done]
    result=[]
    for ordinal,s in enumerate(steps):
        vectors=s.map_batch.vectors[0].float().numpy()
        n=len(vectors)-2
        distances=[s.current_map_distance,*s.candidate_map_distances]
        result.append((ordinal,n,vectors,state_key(row,s),int(distance_groups(distances).max())>0))
    return index,result


def prepare(source,out,workers):
    global SOURCE,ROWS
    SOURCE=source;ROWS=json.loads((source/'dataset.json').read_text())['rows']
    split=json.loads((source/'split.json').read_text())
    assert hashlib.sha256((source/'dataset.json').read_bytes()).hexdigest()==split['dataset_sha256']
    out.mkdir(exist_ok=False,parents=True)
    started=time.time();torch.set_num_threads(1)
    train_sources=list(split['train']);dev_sources=list(dict.fromkeys(split['dev']))
    pools=defaultdict(list);train=[];counts=Counter();record_count=slot_count=0;protected=set();used=set()
    with (out/'bank.f32').open('wb') as bank,(out/'records.bin').open('wb') as records,(out/'slots.u32').open('wb') as slots,mp.get_context('spawn').Pool(workers,initializer=initialize_worker,initargs=(str(source),)) as pool:
        for partition,indices in [('train',train_sources),('dev',dev_sources)]:
            for ordinal,(source_id,steps) in enumerate(pool.imap(export_row,indices,chunksize=16)):
                row=ROWS[source_id];task=TASKS.index(row['task'])
                for step,n,vectors,key,eligible in steps:
                    if partition=='dev' and (not eligible or key in protected or key in used):continue
                    if partition=='train':protected.add(key);train.append(record_count)
                    else:
                        used.add(key);pools[task,bucket(n) if task==0 else 0].append(record_count)
                    bank.write(vectors.astype('<f4',copy=False).tobytes())
                    slots.write(np.arange(slot_count,slot_count+n+2,dtype='<u4').tobytes())
                    query=hashlib.sha256(key.encode()).digest()[:16]
                    binding=int.from_bytes(hashlib.blake2b(json.dumps((row['task'],source_id,step)).encode(),digest_size=8).digest(),'little')
                    record=np.zeros(1,dtype=RECORD);record[0]=(source_id,step,n,slot_count,task,MODES.index(row.get('augmentation',{}).get('kind','general')),binding,query);records.write(record.tobytes())
                    counts[str(task)+':'+str(bucket(n) if task==0 else 'all')]+=partition=='train'
                    slot_count+=n+2;record_count+=1
                if ordinal%1000==0:
                    atomic_json(out/'progress.json',dict(phase=partition,trajectories=ordinal,total=len(indices),records=record_count,vector_rows=slot_count,seconds=time.time()-started))
    train=np.asarray(train,dtype=np.int64);all_records=np.memmap(out/'records.bin',dtype=RECORD,mode='r')
    np.save(out/'train.npy',train)
    natural=train[all_records['candidates'][train]<=32];np.save(out/'natural32_train.npy',natural)
    rng=np.random.default_rng(20261115);dev=[];test=[]
    for (task,band),values in sorted(pools.items()):
        rng.shuffle(values);quota=80 if task==0 else 400
        dev.extend(values[:quota]);test.extend(values[quota:2*quota])
    np.save(out/'dev.npy',np.asarray(dev,dtype=np.int64));np.save(out/'test.npy',np.asarray(test,dtype=np.int64))
    natural_dev=np.asarray([i for i in dev if all_records[i]['candidates']<=32],dtype=np.int64)
    np.save(out/'natural32_dev.npy',natural_dev)
    weights={str(t):{str(b):1. for b in range(5)} if t==0 else {'all':1.} for t in range(5)}
    # Preserve the existing task weights; natural32 groups share the exact same subset.
    task_weights=(.4,.21,.21,.09,.09)
    for t in range(5):
        for band in weights[str(t)]:
            count=counts[str(t)+':'+band]
            weights[str(t)][band]=task_weights[t]*len(train)/((5 if t==0 else 1)*count) if count else 0.
    files={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in out.iterdir() if p.suffix in ('.npy','.bin','.f32','.u32')}
    ready=dict(dataset_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),file_sha256=files,source=str(source),source_dataset_sha256=split['dataset_sha256'],base_bank=dict(path='bank.f32',rows=slot_count,width=128),delta_rows=0,metrics={str(t):dict(metric='linf',group_size=8) for t in range(5)},weights=weights,goal_pairs=[],train_steps=len(train),natural32_train_steps=len(natural),evaluation_counts=dict(dev=len(dev),test=len(test),natural32_dev=len(natural_dev)),scope='All stored nonterminal snapshots of the unified stage1 corpus; existing source train/dev separation, no small pilot.')
    atomic_json(out/'ready.json',ready);atomic_json(out/'progress.json',dict(phase='completed',seconds=time.time()-started,train=len(train),natural32_train=len(natural),records=record_count))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=24);a=p.parse_args();prepare(a.source,a.out,a.workers)
