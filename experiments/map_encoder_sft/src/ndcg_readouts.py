"""Supplementary NDCG: cached stage-two outputs and read-only CPU stage one."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.sft.ranking import generated_ndcg, ndcg


PROTOCOL = dict(gain='mean reciprocal true position within each ground-truth tie group',
                discount='1/log2(position+1)',include_current=True,exclude_goal=True,
                exclude_no_strict_order=True,
                generated_invalid_positions='First known occurrence earns gain; duplicates and unknown tokens earn zero and consume positions; missing items are not appended.',
                score_ties='Average over tied predicted positions',cutoffs=[10,'all'],
                reference='https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html')


def ordinal_distances_for_map(row):
    from grounded_llm.core.reader.memory import GOAL,CURRENT
    batch=row['map']
    return [float('nan') if int(role)==GOAL else float(row['groups'][0 if int(role)==CURRENT else int(cid)])
            for role,cid in zip(batch.roles[0],batch.candidate_ids[0])]


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups['all'].append(row);groups[row['task']].append(row)
        if row['task']=='blocks':
            n=row['candidates'];band=next((s for lo,hi,s in [(1,32,'1-32'),(33,96,'33-96'),(97,192,'97-192'),(193,384,'193-384'),(385,664,'385-664')] if lo<=n<=hi),'other')
            groups['blocks/'+band].append(row)
        if 'reached' in row:groups['terminal' if row['reached'] else 'nonterminal'].append(row)
    result={}
    for name,group in groups.items():
        eligible=[r for r in group if r['ndcg_all'] is not None]
        result[name]=dict(examples=len(group),eligible=len(eligible))
        if eligible:
            for key in ['ndcg_10','ndcg_all','strict_ndcg_10','strict_ndcg_all','chance_10','chance_all']:
                values=[r[key] for r in eligible if key in r]
                if values:result[name][key]=sum(values)/len(values)
    tasks=[result[t] for t in ['blocks','cube2','puzzle8','path','bridge'] if t in result and result[t]['eligible']]
    result['task_macro']={key:sum(t[key] for t in tasks)/len(tasks) for key in ['ndcg_10','ndcg_all']}
    return result


def stage2(v,out):
    out.mkdir(parents=True,exist_ok=True);result={}
    for p in (Path(v['root'])/'evaluation').glob('*/predictions.jsonl'):
        if not (p.parent/'metrics.json').exists() or not p.parent.name.endswith('__dev'):continue
        records=[]
        for line in p.read_text().splitlines():
            row=json.loads(line);values={name:generated_ndcg(row['groups'],row['items'],row['output'],k)
                                        for name,k in [('ndcg_10',10),('ndcg_all',None)]}
            values.update(strict_ndcg_10=values['ndcg_10'] if row['scores']['valid'] else 0.,
                          strict_ndcg_all=values['ndcg_all'] if row['scores']['valid'] else 0.)
            records.append(dict(task=row['task'],candidates=row['candidates'],**values))
        result[p.parent.name]=dict(predictions=str(p),metrics=summarize(records))
    atomic_json(out/'metrics.json',dict(protocol=PROTOCOL,models=result))
    print(json.dumps({name:value['metrics'] for name,value in result.items()}),flush=True)


def stage1(v,out):
    import torch
    import zstandard
    from grounded_llm.core.sft.modeling import build
    from grounded_llm.tasks.map_relations import RelationRoutes,collate_abstraction
    from grounded_llm.core.reader.memory import GOAL,CURRENT
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(16);torch.set_num_interop_threads(1)
    started=time.monotonic();configs={};models={}
    for name,item in v['conditions'].items():
        ck=Path(item['first_stage']);cfg=json.loads((ck/'state.json').read_text())['config'];configs[name]=cfg
        models[name]=build(cfg,'abstraction',v['model'],training=False,checkpoint_path=ck).eval()
    first=next(iter(configs.values()))
    assert all(c['seed']==first['seed'] for c in configs.values())
    matched=v.get('ndcg_matched_stage2',False)
    if matched:
        from grounded_llm.tasks.sequence_ranking import SequenceRanks
        from .three_stage import tokenizer_for
        cfg=read_config(Path(v['root'])/'joint_linear/alignment/config.json')
        data=SequenceRanks(v['evaluation_source'],cfg,tokenizer_for(v['model']),'dev')
    else:
        manifest=json.loads(Path(v['split']).read_text())
        data=RelationRoutes(v['source'],manifest,'dev','abstraction',first)
    assert len(data)==(2000 if matched else 32069)
    streams={name:zstandard.ZstdCompressor(level=3).stream_writer((out/(name+'.scores.jsonl.zst')).open('wb')) for name in models}
    target=zstandard.ZstdCompressor(level=3).stream_writer((out/'targets.jsonl.zst').open('wb'))
    records={name:[] for name in models};atomic_json(out/'progress.json',dict(phase='running',processed=0,total=len(data)))
    try:
        with torch.inference_mode():
            for start in range(0,len(data),16):
                samples=[data[i] for i in range(start,min(start+16,len(data)))]
                if matched:
                    from types import SimpleNamespace
                    converted=[]
                    for row in samples:
                        batch_row=row['map'];d=ordinal_distances_for_map(row)
                        converted.append((SimpleNamespace(map_batch=batch_row),torch.tensor(d,dtype=torch.float64),0.))
                    batch,inputs=collate_abstraction(converted)
                else:batch,inputs=collate_abstraction(samples)
                masks=batch.valid & (batch.roles!=GOAL) & torch.isfinite(inputs['distances'])
                truths=[];items=[];base=[]
                for i,mask in enumerate(masks):
                    d=inputs['distances'][i,mask].tolist();truths.append(d)
                    names=['current' if int(role)==CURRENT else str(int(cid)) for role,cid in zip(batch.roles[i,mask],batch.candidate_ids[i,mask])];items.append(names)
                    source=int(samples[i]['source']) if matched else data.indices[start+i]
                    task=samples[i]['task'] if matched else data.rows[source]['task']
                    row=dict(index=int(samples[i]['id']) if matched else start+i,source=source,task=task,candidates=len(names)-1,reached=bool(inputs['reached'][i]))
                    base.append(row);target.write((json.dumps(dict(row,items=names,distances=d))+'\n').encode())
                for name,model in models.items():
                    with torch.autocast('cpu',dtype=torch.bfloat16):scores=model.ranking(model.memory_encoder(batch).values).squeeze(-1).float()
                    for i,mask in enumerate(masks):
                        predicted=scores[i,mask].tolist();d=truths[i];values={}
                        eligible=len(d)>1 and not math.isclose(min(d),max(d),rel_tol=1e-10,abs_tol=1e-12)
                        if eligible:
                            ranks=np.unique(-np.asarray(predicted),return_inverse=True)[1]
                            rank_map={j+1:int(rank) for j,rank in enumerate(ranks)}
                            for suffix,k in [('10',10),('all',len(d))]:
                                value,chance=ndcg(d,rank_map,k=k,gain='inverse_rank');values['ndcg_'+suffix]=value;values['chance_'+suffix]=chance
                        else:values=dict(ndcg_10=None,ndcg_all=None)
                        record=dict(base[i],**values);records[name].append(record)
                        streams[name].write((json.dumps(dict(index=base[i]['index'],scores=predicted,**values))+'\n').encode())
                processed=start+len(samples)
                if processed%128==0 or processed==len(data):
                    elapsed=time.monotonic()-started
                    atomic_json(out/'progress.json',dict(phase='running',processed=processed,total=len(data),elapsed_seconds=elapsed,eta_seconds=(len(data)-processed)*elapsed/processed))
        metrics={name:dict(checkpoint=v['conditions'][name]['first_stage'],metrics=summarize(rows)) for name,rows in records.items()}
        assert all(x['metrics']['all']['eligible']==(2000 if matched else 31087) for x in metrics.values())
        atomic_json(out/'metrics.json',dict(protocol=PROTOCOL,precision='CPU bfloat16 autocast; original GPU score ties may differ slightly',models=metrics))
        atomic_json(out/'progress.json',dict(phase='completed',processed=len(data),total=len(data),elapsed_seconds=time.monotonic()-started))
    finally:
        for stream in streams.values():stream.close()
        target.close()


if __name__=='__main__':
    v=json.loads(Path(sys.argv[1]).read_text());out=Path(sys.argv[3])
    if sys.argv[2]=='stage1_matched':v['ndcg_matched_stage2']=True
    {'stage1':stage1,'stage1_matched':stage1,'stage2':stage2}[sys.argv[2]](v,out)
