"""Reuse protected source splits and expand fixed fitting/generalization probes."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.map_relations import load_steps,state_key,strict_pairs
from .prepare_unified import setup,digest

def prepare(root):
    spec=json.loads((root/'setup.json').read_text());setup(root,spec)
    override=root/'data/vector_overrides.json';v=json.loads(override.read_text());v['cache_format']='torch_zstd';atomic_json(override,v)
    rows=json.loads((root/'data/dataset.json').read_text())['rows'];split=json.loads((root/'data/split.json').read_text())
    fixed=torch.load(root/'fixed_acceptance.pt',weights_only=False);seen={mid:[] for mid in spec['maps']};used={mid:{r['key'] for r in group} for mid,group in fixed.items()}
    protected={k for i in split['train'] for k,terminal in zip(rows[i].get('snapshot_relation_keys',[]),rows[i].get('snapshot_terminal',[])) if not terminal}
    rng=np.random.default_rng(2026111201);counts={}
    for partition,destination,quota in [('dev',fixed,1000),('train',seen,512)]:
        pools=defaultdict(list)
        for i in dict.fromkeys(split[partition]):pools[rows[i]['physical_map_id']].append(i)
        for mid,pool in pools.items():
            destination.setdefault(mid,[]);local_used=set(used.get(mid,set())) if partition=='dev' else set()
            rng.shuffle(pool)
            for i in pool:
                if len(destination[mid])>=quota:break
                row=rows[i];steps=[s for s in load_steps(root/'data',row) if not s.done]
                rng.shuffle(steps)
                for step in steps:
                    key=state_key(row,step)
                    if key in local_used or (partition=='dev' and key in protected):continue
                    if not len(strict_pairs([step.current_map_distance,*step.candidate_map_distances])):continue
                    destination[mid].append(dict(step=step,key=key,task=row['task']));local_used.add(key)
                    if len(destination[mid])>=quota:break
            counts[partition+'/'+mid]=len(destination[mid])
            atomic_json(root/'expanded_preparation.json',dict(counts=counts,phase=partition))
    torch.save(fixed,root/'fixed_acceptance.pt');torch.save(seen,root/'train_probe.pt')
    acceptance=json.loads((root/'fixed_acceptance.json').read_text());acceptance.update(sha256=digest(root/'fixed_acceptance.pt'),counts={k:len(v) for k,v in fixed.items()},seen_sha256=digest(root/'train_probe.pt'))
    atomic_json(root/'fixed_acceptance.json',acceptance)
    audit=json.loads((root/'data_audit.json').read_text());audit['required_sha256'][str(root/'fixed_acceptance.pt')]=acceptance['sha256'];audit['required_sha256'][str(override)]=digest(override);audit['expanded_probe_counts']=counts
    atomic_json(root/'data_audit.json',audit);atomic_json(root/'prepared.json',dict(status='passed',counts=counts))

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);prepare(p.parse_args().root)
