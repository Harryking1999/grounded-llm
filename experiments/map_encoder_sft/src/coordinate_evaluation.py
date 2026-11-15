"""Read vector-only relations under equivalent coordinates and independent Qmaps."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.memory import MapBatch, CURRENT, GOAL
from grounded_llm.core.sft.modeling import build
from grounded_llm.tasks.sequence_ranking import SequenceRanks, ranking_scores
from .three_stage import tokenizer_for

FIXED_VARIANTS = ('base', 'translation', 'axis_permutation', 'scale_quarter', 'scale_four')
SCALE_DISTRIBUTIONS = ('scale_uniform', 'scale_log_uniform')


def prepare(args):
    from .prepare_sequence_ood import pack
    training=json.loads((args.training_data/'ready.json').read_text())
    rows=json.loads((args.bank/'path/evaluation.json').read_text())
    recipes=json.loads(args.recipes.read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    for name,spec in recipes.items():
        selected=[dict(row,map_checkpoint=spec['checkpoint']) for row in rows if row['cohort']==spec['cohort']][:100]
        if len(selected)!=100:raise ValueError('Need 100 fixed physical path queries per map')
        destination=args.out/name
        if (destination/'ready.json').exists():continue
        packed=pack(destination,[(r,args.bank) for r in selected],name,training,training['all_steps'])
        atomic_json(destination/'map_condition.json',spec)


def evaluate(args):
    torch.set_num_threads(2)
    config=json.loads((args.checkpoint/'state.json').read_text())['config']
    tokenizer=tokenizer_for(args.model_path)
    model=build(config,'abstraction',args.model_path,training=False,checkpoint_path=args.checkpoint).cpu().eval()
    data=SequenceRanks(args.data,config,tokenizer,'test')
    variants = getattr(args, 'variants', None) or FIXED_VARIANTS
    grouped=defaultdict(list)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'predictions.jsonl').open('w') as stream,torch.inference_mode():
        for i in range(min(args.limit,len(data))):
            sample=data[i];batch=sample['map'];base_scores=None
            for variant in variants:
                vectors=batch.vectors
                scale = None
                if variant=='translation':vectors=vectors+13
                elif variant=='axis_permutation':
                    generator=torch.Generator().manual_seed(config['seed']+sample['id'])
                    vectors=vectors[...,torch.randperm(vectors.shape[-1],generator=generator)]
                elif variant=='scale_quarter':vectors=vectors*.25
                elif variant=='scale_four':vectors=vectors*4
                elif variant == 'permutation_and_scale':
                    generator = torch.Generator().manual_seed(20261111 + sample['id'])
                    permutation = torch.randperm(vectors.shape[-1], generator=generator)
                    rng = np.random.default_rng(np.random.SeedSequence([20261111, sample['id'], 55]))
                    scale = math.exp(math.log(.25) + rng.random() * math.log(16))
                    vectors = vectors[..., permutation] * scale
                elif variant in SCALE_DISTRIBUTIONS:
                    # A separate fixed draw per example, shared by all slots
                    # and all checkpoints, even across training recipes.
                    rng = np.random.default_rng(np.random.SeedSequence([20261110, sample['id'], 41]))
                    unit = rng.random()
                    scale = (.25 + unit * (4 - .25) if variant == 'scale_uniform'
                             else math.exp(math.log(.25) + unit * math.log(16)))
                    vectors = vectors * scale
                changed=MapBatch(vectors,batch.roles,batch.candidate_ids,batch.valid)
                identity,arrival,scores=model.readout(changed)
                slot_ids=torch.where(batch.roles[0]==CURRENT,0,batch.candidate_ids[0])
                valid=(batch.roles[0]!=GOAL)&batch.valid[0]
                canonical=scores[0,valid][slot_ids[valid].argsort()].float().numpy()
                order=np.argsort(-canonical,kind='stable')
                output=' '.join(sample['items'][int(j)] for j in order)
                if variant=='base':base_scores=canonical
                row=dict(id=sample['id'],task=sample['task'],cohort=sample.get('cohort'),variant=variant,
                    scores=ranking_scores(output,sample['items'],sample['groups']),
                    arrival_false_positive=bool(arrival.item()>0),
                    maximum_score_drift=float(np.abs(canonical-base_scores).max()) if base_scores is not None else None)
                if scale is not None:
                    row['positive_scale'] = scale
                stream.write(json.dumps(row)+'\n')
                for key in [variant,variant+'/'+sample['task'],variant+'/'+str(sample.get('cohort'))+'/'+sample['task']]:
                    grouped[key].append(row)
    result={}
    for key,rows in grouped.items():
        eligible=[r for r in rows if r['scores']['eligible']]
        result[key]=dict(examples=len(rows),eligible=len(eligible),
            first_hit=float(np.mean([r['scores']['first_hit'] for r in eligible])) if eligible else None,
            pair_accuracy=float(np.mean([r['scores']['pair_accuracy'] for r in eligible])) if eligible else None,
            maximum_score_drift=max((r['maximum_score_drift'] for r in rows
                                      if r['maximum_score_drift'] is not None), default=None),
            arrival_false_positive=float(np.mean([r['arrival_false_positive'] for r in rows])))
    condition=args.data/'map_condition.json'
    atomic_json(args.out/'metrics.json',dict(checkpoint=str(args.checkpoint),data=str(args.data),metrics=result,
        map_condition=json.loads(condition.read_text()) if condition.exists() else None,
        teacher='Frozen Qmap remaining distance for offline ordering; no distances/ranks/teacher decisions are input features. Sequence packs contain nonterminal queries only.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare')
    for name in ['training-data','bank','recipes','out']:a.add_argument('--'+name,type=Path,required=True)
    a=sub.add_parser('evaluate')
    for name in ['checkpoint','data','out']:a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--model-path',required=True);a.add_argument('--limit',type=int,default=1300)
    a.add_argument('--variants', nargs='+', choices=(*FIXED_VARIANTS, *SCALE_DISTRIBUTIONS))
    args=p.parse_args();(prepare if args.command=='prepare' else evaluate)(args)
