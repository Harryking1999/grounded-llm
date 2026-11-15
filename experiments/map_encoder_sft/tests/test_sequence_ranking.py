from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM

from grounded_llm.core.reader.memory import q_map_batch
from grounded_llm.core.sft.modeling import build,infer_weights
from grounded_llm.tasks.sequence_ranking import ranking_prompt,encode_ranking,ranking_scores,collate_ranks


class Characters:
    def apply_chat_template(self,messages,**kwargs):return [1,2,3]
    def __call__(self,text,**kwargs):return {'input_ids':[ord(c) for c in text],'offset_mapping':[(i,i+1) for i in range(len(text))]}


def test_prompts_have_single_example_no_fields_and_current():
    for partition in ['train','dev','test']:
        for seed in range(40):
            messages=ranking_prompt('blocks',664,np.random.default_rng(seed),partition)
            text='\n'.join(x['content'] for x in messages)
            assert text.count('Example: ')==1
            assert 'format only' not in text.lower() and 'format-only' not in text.lower()
            assert not any(s in text for s in ['Reference:','Items:','Direction:','Question:'])
            assert 'current' in text and '665 items in total' in text
            example=text.split('Example: ',1)[1].splitlines()[0].split()
            assert len(set(example))==len(example) and example.count('current')==1


def test_only_position_tokens_supervised_and_no_truncation():
    ids,labels,prefix=encode_ranking(Characters(),[{'role':'user','content':'question'}],['2','current','1'],100)
    assert labels[:3]==[-100]*3 and prefix==[1,2,3]
    text='2 current 1'
    assert [label==-100 for label in labels[3:]]==[c==' ' for c in text]
    with pytest.raises(ValueError):encode_ranking(Characters(),[],['current','123'],4)


def test_full_answer_supervision_includes_spaces_and_merged_current_token():
    class QwenPieces(Characters):
        def __call__(self,text,**kwargs):
            assert text=='28 20 current 1'
            return dict(input_ids=[17,23,220,17,15,1482,220,16],
                        offset_mapping=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,13),(13,14),(14,15)])
    tokenizer=QwenPieces();items=['28','20','current','1']
    ids,labels,prefix=encode_ranking(tokenizer,[],items,100,supervise_separators=True)
    assert labels[:len(prefix)]==[-100]*len(prefix)
    assert labels[len(prefix):]==ids[len(prefix):]
    assert labels.count(220)==2 and 1482 in labels
    _,legacy,_=encode_ranking(tokenizer,[],items,100)
    assert legacy[len(prefix):]==[17,23,-100,17,15,1482,-100,16]
    # The live config explicitly opts into the corrected policy; old checkpoints retain their recorded policy.
    cfg=json.loads((Path(__file__).parents[1]/'configs/stage2_sequence_ranking.json').read_text())
    assert cfg['relations']['supervise_separators'] is True


def test_current_one_candidate_ties_and_invalid_permutations():
    assert ranking_scores('current 1',['current','1'],[0,1])['whole_correct']==1
    assert ranking_scores('1 current',['current','1'],[0,1])['pair_accuracy']==0
    assert not ranking_scores('1 current',['current','1'],[0,0])['eligible']
    assert ranking_scores('2 current 1',['current','1','2'],[1,1,0])['whole_correct']==1
    for text in ['1 2','current 1 1','current 1 3','current 1 2 extra']:
        result=ranking_scores(text,['current','1','2'],[1,0,2])
        assert not result['valid'] and result['pair_accuracy']==0


def test_prefix_acceptance_includes_cutoff_ties_and_rejects_bad_membership():
    items=['current','1','2','3','4'];groups=[3,0,1,1,2]
    assert ranking_scores('1 3',items,groups,2)['whole_correct']==1
    assert ranking_scores('1 2',items,groups,2)['whole_correct']==1
    assert ranking_scores('1 4',items,groups,2)['topk_membership']==0
    assert ranking_scores('3 1',items,groups,2)['whole_correct']==0
    for output in ['1','1 1','1 9','1 2 3']:
        assert not ranking_scores(output,items,groups,2)['valid']


def test_sample_weighted_loss_keeps_padding_zero_and_old_mode_compatible(tmp_path):
    torch.manual_seed(4);torch.set_num_threads(1)
    model_path=tmp_path/'model'
    Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,pad_token_id=0)).save_pretrained(model_path)
    cfg=json.loads((Path(__file__).parents[1]/'configs/three_stage.json').read_text())
    cfg['map'].update(state_dim=4,projection_dim=8,role_and_id_dim=2,attention_heads=2,attention_head_dim=4,maximum_candidates=4)
    cfg['map']['encoder'].update(layers=1,heads=2,hidden_dim=16)
    cfg['training'].update(sequence_mean_loss=True,loss_chunk_tokens=4,checkpoint_layers=False)
    first=build(cfg,'abstraction',model_path);checkpoint=tmp_path/'first';checkpoint.mkdir();torch.save(infer_weights(first,cfg,'abstraction'),checkpoint/'weights.pt')
    cfg['baselines']['alignment']['initialize_from']=str(checkpoint)
    model=build(cfg,'alignment',model_path).train()
    rows=[]
    for i in range(2):rows.append(dict(map=q_map_batch(torch.randn(4,4)),input_ids=[1,2,3,4,5],labels=[-100,-100,3,4,5] if i==0 else [-100,-100,-100,-100,5],weight=1. if i==0 else 0.))
    batch,inputs=collate_ranks(rows,0);inputs.pop('_loss_weight')
    both=model(map_batch=batch,**inputs).loss
    one_batch,one=collate_ranks(rows[:1],0);one.pop('_loss_weight')
    alone=model(map_batch=one_batch,**one).loss
    torch.testing.assert_close(both*2,alone,rtol=1e-5,atol=1e-6)
    both.backward()
    assert not any(p.grad is not None for p in model.memory_encoder.parameters())
    assert all('.map_attention.' in name for name,p in model.named_parameters() if p.requires_grad)


def test_portable_evaluation_preserves_queries_labels_prompts_and_map(tmp_path):
    from types import SimpleNamespace
    from grounded_llm.tasks.sequence_ranking import SequenceRanks, RECORD
    from experiments.map_encoder_sft.src.sequence_ranking import export
    source=tmp_path/'source';source.mkdir()
    vectors=np.random.default_rng(7).normal(size=(9,4)).astype('<f4')
    vectors[:6].tofile(source/'base.f32');vectors[6:].tofile(source/'delta.f32')
    records=np.zeros(3,dtype=RECORD)
    for i,(n,offset) in enumerate([(2,0),(1,4),(3,7)]):
        records[i]['candidates']=n;records[i]['offset']=offset
        records[i]['binding']=901+i;records[i]['source']=10+i
    records.tofile(source/'records.bin')
    np.asarray([0,1,2,6, 3,1,7, 2,1,4,5,8],dtype='<u4').tofile(source/'slots.u32')
    for name,values in [('train',[0]),('dev',[1]),('test',[2])]:np.save(source/(name+'.npy'),np.asarray(values,dtype=np.int64))
    ready=dict(seed=19,base_bank=dict(path=str(source/'base.f32'),rows=6,width=4),delta_rows=3,
               dataset_sha256='original',metrics={'0':dict(metric='l1',group_size=1)},
               goal_pairs=[[1,2]],weights={'0':{'0':1.}})
    (source/'ready.json').write_text(json.dumps(ready))
    portable=tmp_path/'portable';export(SimpleNamespace(data=source,out=portable))
    cfg=dict(seed=19,maximum_sequence_tokens=8192,relations=dict(supervise_separators=True))
    before=SequenceRanks(source,cfg,Characters(),'test');after=SequenceRanks(portable,cfg,Characters(),'test')
    for variant in [{},{'renumber':1},{'storage':1},{'prompt_variant':11}]:
        a=before.sample(2,**variant);b=after.sample(int(after.indices[0]),**variant)
        assert a['labels'][len(a['prefix']):]==a['input_ids'][len(a['prefix']):]
        for key in ['id','messages','target','groups','candidate_order','input_ids','labels']:assert a[key]==b[key]
        for key in ['vectors','roles','candidate_ids','valid']:torch.testing.assert_close(getattr(a['map'],key),getattr(b['map'],key),rtol=0,atol=0)
    assert after.ready['training_dataset_sha256']=='original'
    shortened=deepcopy(cfg)
    shortened['relations']['output_limit_by_task']={'blocks':2}
    prefix_data=SequenceRanks(source,shortened,Characters(),'test')
    full,short=before.sample(2),prefix_data.sample(2)
    for key in ['messages','prefix','items','groups','candidate_order']:
        assert full[key]==short[key]
    for key in ['vectors','roles','candidate_ids','valid']:
        torch.testing.assert_close(getattr(full['map'],key),getattr(short['map'],key),rtol=0,atol=0)
    assert short['target']==full['target'][:2] and short['output_items']==2


def test_early_format_probe_covers_tasks_and_candidate_bands_without_duplicates():
    from types import SimpleNamespace
    from grounded_llm.tasks.sequence_ranking import RECORD,bucket
    from experiments.map_encoder_sft.src.sequence_ranking import format_probe_indices
    records=np.zeros(90,dtype=RECORD)
    strata=[(0,n) for n in [1,33,97,193,385]]+[(i,4) for i in range(1,5)]
    for i in range(len(records)):records[i]['task'],records[i]['candidates']=strata[i%len(strata)]
    data=SimpleNamespace(records=records,indices=np.arange(90),config={'seed':19})
    selected=format_probe_indices(data,64)
    assert len(selected)==len(set(selected))==64
    assert set(int(records[i]['task']) for i in selected)==set(range(5))
    assert {bucket(int(records[i]['candidates'])) for i in selected if records[i]['task']==0}==set(range(5))
    np.testing.assert_array_equal(selected,format_probe_indices(data,64))


def test_micro_batch_resume_preserves_optimizer_budget_and_data_recipe():
    from grounded_llm.core.sft.schedule import validate_resume_contract,training_steps
    cfg=json.loads((Path(__file__).parents[1]/'configs/stage2_sequence_ranking.json').read_text())
    cfg['training'].update(micro_batch=8,gradient_accumulation_steps=1)
    old=deepcopy(cfg);old['training'].update(micro_batch=4,gradient_accumulation_steps=2)
    saved=dict(baseline='alignment',step=1800,config=old)
    with pytest.raises(ValueError):validate_resume_contract(saved,cfg,'alignment')
    validate_resume_contract(saved,cfg,'alignment',allow_micro_batch_change=True)
    wrong_policy=deepcopy(cfg);wrong_policy['relations']['supervise_separators']=False
    with pytest.raises(ValueError):validate_resume_contract(saved,wrong_policy,'alignment',allow_micro_batch_change=True)
    assert training_steps(old)==training_steps(cfg)==215830
    for change in ['global','world','learning_rate','seed','data']:
        bad=deepcopy(cfg)
        if change=='global':bad['training'].update(global_batch=32,gradient_accumulation_steps=2)
        elif change=='world':bad['training'].update(world_size=1,gradient_accumulation_steps=2)
        elif change=='learning_rate':bad['training']['learning_rate']*=2
        elif change=='seed':bad['seed']+=1
        else:bad['data']['samples_per_epoch']+=16
        with pytest.raises(ValueError):validate_resume_contract(saved,bad,'alignment',allow_micro_batch_change=True)
