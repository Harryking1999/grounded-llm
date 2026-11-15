import json
from copy import deepcopy
import numpy as np
import torch
from grounded_llm.tasks.sequence_ranking import SequenceRanks,RECORD
from grounded_llm.tasks.sequence_ranking import ranking_prompt

class Characters:
    def apply_chat_template(self,messages,**kwargs):return [1,2,3]
    def __call__(self,text,**kwargs):return dict(input_ids=[ord(c) for c in text],offset_mapping=[(i,i+1) for i in range(len(text))])

def test_full_and_reduced_comparison_preserve_pair_labels_addresses_and_vectors(tmp_path):
    vectors=np.random.default_rng(4).normal(size=(8,128)).astype('<f4');vectors.tofile(tmp_path/'bank.f32')
    row=np.zeros(1,dtype=RECORD);row['candidates']=6;row['binding']=19;row.tofile(tmp_path/'records.bin')
    np.arange(8,dtype='<u4').tofile(tmp_path/'slots.u32');np.save(tmp_path/'train.npy',np.array([0]))
    (tmp_path/'ready.json').write_text(json.dumps(dict(base_bank=dict(path='bank.f32',rows=8,width=128),delta_rows=0,metrics={'0':dict(metric='linf',group_size=8)},weights={'0':{'0':1.}})))
    config=dict(seed=9,maximum_sequence_tokens=2000,relations=dict(candidate_comparison='full_input',supervise_separators=True))
    full=SequenceRanks(tmp_path,config,Characters()).sample(0)
    reduced_config=deepcopy(config);reduced_config['relations']['candidate_comparison']='pair_input'
    reduced=SequenceRanks(tmp_path,reduced_config,Characters()).sample(0)
    assert full['target']==reduced['target'] and full['messages']==reduced['messages']
    assert full['groups']==reduced['groups'] and full['comparison_pair']==reduced['comparison_pair']
    assert full['map'].vectors.shape[1]==8 and reduced['map'].vectors.shape[1]==4
    for slot in range(4):
        role=reduced['map'].roles[0,slot];address=reduced['map'].candidate_ids[0,slot]
        found=(full['map'].roles[0]==role)&(full['map'].candidate_ids[0]==address)
        torch.testing.assert_close(reduced['map'].vectors[0,slot],full['map'].vectors[0,found][0])
    assert not any(x in full['messages'][1]['content'] for x in ['distance=','score='])

def test_first_item_prompts_exist_for_all_five_tasks_and_show_one_item_example():
    for task in ['blocks','cube2','puzzle8','path','bridge']:
        messages=ranking_prompt(task,20,np.random.default_rng(3),output_limit=1)
        example='\n'.join(x['content'] for x in messages).split('Example: ')[1].splitlines()[0]
        assert len(example.split())==1


def test_nearest_shortlist_preserves_supervision_addresses_and_current(tmp_path):
    # Numerous exact ties exercise the cutoff: every supervised ID must remain visible.
    vectors=np.zeros((66,128),dtype='<f4')
    vectors[0,0]=9
    vectors[2:,0]=np.arange(64)%5
    vectors.tofile(tmp_path/'bank.f32')
    row=np.zeros(1,dtype=RECORD);row['candidates']=64;row['binding']=19;row.tofile(tmp_path/'records.bin')
    np.arange(66,dtype='<u4').tofile(tmp_path/'slots.u32');np.save(tmp_path/'train.npy',np.array([0]))
    (tmp_path/'ready.json').write_text(json.dumps(dict(base_bank=dict(path='bank.f32',rows=66,width=128),delta_rows=0,metrics={'0':dict(metric='linf',group_size=8)},weights={'0':{'1':1.}})))
    config=dict(seed=9,maximum_sequence_tokens=2000,relations=dict(output_limit_by_task={'blocks':32},prefix_output_prompt=True,supervise_separators=True))
    baseline=SequenceRanks(tmp_path,config,Characters())
    reduced_config=deepcopy(config);reduced_config['relations']['nearest_input_limit_by_task']={'blocks':32}
    reduced=SequenceRanks(tmp_path,reduced_config,Characters())
    for epoch in [0,1,3]:
        baseline.epoch=reduced.epoch=epoch
        full=baseline.sample(0);small=reduced.sample(0)
        assert full['target']==small['target'] and full['groups']==small['groups']
        assert small['map'].vectors.shape[1]==34
        selected=small['available_candidate_ids']
        assert set(small['target'])<=set(map(str,selected))|{'current'}
        selected_levels=[full['groups'][i] for i in selected]
        omitted=[full['groups'][i] for i in range(1,65) if i not in selected]
        assert max(selected_levels)<=min(omitted)
        for slot in range(34):
            role=small['map'].roles[0,slot];address=small['map'].candidate_ids[0,slot]
            found=(full['map'].roles[0]==role)&(full['map'].candidate_ids[0]==address)
            torch.testing.assert_close(small['map'].vectors[0,slot],full['map'].vectors[0,found][0])
        again=reduced.sample(0,storage=3)
        assert again['target']==small['target'] and again['available_candidate_ids']==selected
        assert not torch.equal(again['map'].candidate_ids,small['map'].candidate_ids)
