"""Pair semantics and the complete three-stage gradient/checkpoint handoff."""
from dataclasses import replace
import json
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grounded_llm.core.reader.memory import q_map_batch
from grounded_llm.core.sft.modeling import build, infer_weights
from grounded_llm.core.sft.training import train_update
from grounded_llm.tasks.state_graph_sft import Step
from grounded_llm.tasks.map_relations import (RelationRoutes, prepare_split,
    collate_abstraction, collate_alignment, storage_shuffle)


class Tokenizer:
    def encode(self, text, **kwargs):return [6 if text == 'Yes' else 7]
    def apply_chat_template(self, messages, **kwargs):return [1, 2, 3, 4]


def test_batch_change_preserves_source_cursor_and_partial_tails(tmp_path):
    from grounded_llm.core.sft.schedule import (make_batch_change_plan,batch_change_exposure,
        batch_change_lr_factor,validate_resume_contract)
    from grounded_llm.core.sft.training import OffsetDistributedSampler
    from torch.utils.data import DataLoader
    cfg=json.loads((Path(__file__).parents[1]/'configs/three_stage.json').read_text())
    cfg['training'].update(cfg['baselines']['abstraction']['training'])
    cfg['data']['samples_per_epoch']=100
    saved=dict(config=cfg,baseline='abstraction',step=28)
    new=deepcopy(cfg);new['training'].update(epochs=3,micro_batch=16,gradient_accumulation_steps=1,
        global_batch=16,allow_partial_global_batch=True)
    new['baselines']['abstraction']['training']['epochs']=3
    plan=make_batch_change_plan(saved,new,'abstraction',9e-5)
    assert (plan['source_epoch'],plan['source_offset'],plan['target_step'])==(1,12,41)
    assert [batch_change_exposure(plan,k) for k in range(14)]==[112,128,144,160,176,192,200,216,232,248,264,280,296,300]
    assert batch_change_lr_factor(plan,0)==pytest.approx(.9)
    assert batch_change_lr_factor(plan,13)==pytest.approx(.1)
    new['recovery']={'batch_change':plan}
    validate_resume_contract(saved,new,'abstraction',allow_batch_change=True)
    with pytest.raises(ValueError):validate_resume_contract(saved,new,'abstraction')
    with pytest.raises(ValueError):
        bad=deepcopy(new);bad['seed']+=1
        validate_resume_contract(saved,bad,'abstraction',allow_batch_change=True)
    sampler=OffsetDistributedSampler(list(range(100)),num_replicas=1,rank=0,seed=cfg['seed'])
    sampler.set_epoch(1);sampler.offset=12
    batches=list(DataLoader(list(range(100)),batch_size=16,sampler=sampler))
    assert [len(x) for x in batches]==[16,16,16,16,16,8]
    expected=torch.randperm(100,generator=torch.Generator().manual_seed(cfg['seed']+1)).tolist()[12:]
    assert torch.cat(batches).tolist()==expected


def test_batch_change_cli_preserves_checkpoint_and_records_plan(tmp_path):
    from experiments.map_encoder_sft.src.three_stage import read_config
    cfg=json.loads((Path(__file__).parents[1]/'configs/three_stage.json').read_text())
    cfg['training'].update(cfg['baselines']['abstraction']['training']);cfg['data']['samples_per_epoch']=100
    state=dict(config=cfg,baseline='abstraction',step=28)
    ck=tmp_path/'checkpoint';ck.mkdir();raw=json.dumps(state);(ck/'state.json').write_text(raw)
    torch.save({'optimizer':{'param_groups':[{'lr':9e-5}]}},ck/'resume.pt')
    profile=Path(__file__).parents[1]/'configs/stage1_bs16_20epoch.json'
    new=read_config(SimpleNamespace(resume=str(ck),stage='abstraction',reconfigure_training=str(profile),extend_epochs=None))
    assert new['training']['epochs']==20 and new['training']['micro_batch']==16
    assert new['data']==cfg['data'] and new['recovery']['batch_change']['source_samples']==112
    assert (ck/'state.json').read_text()==raw


def test_batch_change_checkpoint_saves_real_epoch_and_source_position(tmp_path,monkeypatch):
    from grounded_llm.core.sft.training import save
    model_path,cfg,path,split=setup(tmp_path)
    model=build(cfg,'abstraction',model_path);optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda:torch.tensor([1,2],dtype=torch.uint8))
    monkeypatch.setattr(torch.distributed,'barrier',lambda:None)
    progress=dict(epoch=1.28,source_samples=128,source_epoch=1,source_offset=28)
    save(model,optimizer,scheduler,tmp_path/'out',cfg,'abstraction',29,7,0,progress)
    state=json.loads((tmp_path/'out/checkpoint-29/state.json').read_text())
    ready=json.loads((tmp_path/'out/checkpoint-29/evaluation_ready.json').read_text())
    assert all(state[k]==v for k,v in progress.items())
    assert ready['epoch']==1.28 and state['step']==29


def test_completed_stage_extension_preserves_schedule_and_optimizer(tmp_path):
    from experiments.map_encoder_sft.src.three_stage import read_config
    from grounded_llm.core.sft.schedule import (training_steps, learning_rate_factor,
                                               validate_resume_contract)
    config = json.loads((Path(__file__).parents[1]/'configs/three_stage.json').read_text())
    config['data']['samples_per_epoch'] = 12
    config['training'].update(config['baselines']['abstraction']['training'])
    total = training_steps(config)
    saved = dict(config=config, baseline='abstraction', step=total)
    checkpoint = tmp_path/'checkpoint'
    checkpoint.mkdir()
    (checkpoint/'state.json').write_text(json.dumps(saved))
    args = SimpleNamespace(resume=str(checkpoint), stage='abstraction', extend_epochs=10)
    extended = read_config(args)
    assert training_steps(extended) == 2*total
    assert extended['baselines']['abstraction']['training']['epochs'] == 10
    for step in range(total+1):
        assert learning_rate_factor(step,total,config['training']) == learning_rate_factor(step,2*total,extended['training'])
    for step in (total+1,2*total):
        assert learning_rate_factor(step,2*total,extended['training']) == .1
    for field in ('learning_rate','weight_decay'):
        changed = deepcopy(extended)
        changed['training'][field] *= 2
        with pytest.raises(ValueError):
            validate_resume_contract(saved,changed,'abstraction',allow_horizon_extension=True)
    changed = deepcopy(extended)
    changed['baselines']['abstraction']['readout'] = {'kind':'mlp','hidden_dim':256}
    with pytest.raises(ValueError):
        validate_resume_contract(saved,changed,'abstraction',allow_horizon_extension=True)
    with pytest.raises(ValueError):
        validate_resume_contract(dict(saved,step=total-1),extended,'abstraction',allow_horizon_extension=True)
    with pytest.raises(ValueError):
        read_config(SimpleNamespace(resume=None,stage='abstraction',extend_epochs=10))

    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter],lr=config['training']['learning_rate'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:learning_rate_factor(s,total,config['training']))
    for _ in range(total):
        optimizer.zero_grad();parameter.square().sum().backward();optimizer.step();scheduler.step()
    resumed_parameter = torch.nn.Parameter(parameter.detach().clone())
    resumed_optimizer = torch.optim.AdamW([resumed_parameter],lr=extended['training']['learning_rate'])
    resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(resumed_optimizer,lambda s:learning_rate_factor(s,2*total,extended['training']))
    resumed_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    resumed_scheduler.load_state_dict(deepcopy(scheduler.state_dict()))
    assert resumed_scheduler.last_epoch == total
    for p,o,s in ((parameter,optimizer,scheduler),(resumed_parameter,resumed_optimizer,resumed_scheduler)):
        o.zero_grad();p.square().sum().backward();o.step();s.step()
        assert float(o.state[p]['step']) == total+1
        assert o.param_groups[0]['lr'] == pytest.approx(1e-5)
    torch.testing.assert_close(parameter,resumed_parameter,rtol=0,atol=0)


def setup(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(19)
    model_path = tmp_path/'base'
    Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        pad_token_id=0)).save_pretrained(model_path)
    config = json.loads((Path(__file__).parents[1]/'configs/three_stage.json').read_text())
    config['map'].update(state_dim=8, projection_dim=16, role_and_id_dim=4,
                         attention_heads=2, attention_head_dim=4, maximum_candidates=4)
    config['map']['encoder'].update(layers=2, heads=2, hidden_dim=32)
    config['baselines']['execution']['lora'].update(rank=2, alpha=4)
    path = tmp_path/'data'
    (path/'trajectories').mkdir(parents=True)
    rows = []
    for index in range(12):
        vectors = torch.randn(5, 8)
        step = Step(current=index*10, goal=index*10+3, candidate_actions=('a','b','c'),
            candidate_destinations=(index*10+1,index*10+2,index*10+4),
            candidate_map_distances=(1.,3.,1.), current_map_distance=2.,
            map_minimal_candidates=(1,3), map_batch=q_map_batch(vectors), current_text='')
        final = replace(step, current=step.goal, candidate_actions=(), candidate_destinations=(),
            candidate_map_distances=(), current_map_distance=0., map_minimal_candidates=(),
            map_batch=q_map_batch(vectors[1:2].repeat(2,1)))
        row = dict(task='path', start=step.current, goal=step.goal, prepared_file=f'{index}.pt')
        rows.append(row)
        torch.save({'map':{'steps':[step, final]}}, path/'trajectories'/row['prepared_file'])
    (path/'dataset.json').write_text(json.dumps({'rows':rows}))
    split = prepare_split(path, config['seed'], .2)
    return model_path, config, path, split


@pytest.mark.parametrize('readout', ['linear', 'mlp'])
def test_pairs_masks_and_permuted_scores(tmp_path, readout):
    model_path, config, path, split = setup(tmp_path)
    config['baselines']['abstraction']['readout'] = config['abstraction_readouts'][readout]
    data = RelationRoutes(path, split, 'train', 'alignment', config, Tokenizer())
    for index in range(3):
        pair = data[index]
        assert pair[0].answer != pair[1].answer
        assert all(q.encoded.labels[:-1] == [-100]*4 for q in pair)
        if pair[0].kind != 'current_direction':assert pair[0].prompt == pair[1].prompt
        if pair[0].kind == 'candidate':
            a, b = [q.step.map_batch for q in pair]
            for batch in (a,b):batch.validate(4)
            # Same physical map, different ID bindings; storage order is irrelevant.
            def by_id(batch):
                mask = batch.roles[0] == 2
                return batch.vectors[0,mask][batch.candidate_ids[0,mask].argsort()]
            assert not torch.equal(by_id(a), by_id(b))
        if pair[0].kind == 'arrival':assert all(q.step.map_batch.vectors.shape[1] == 2 for q in pair)
    data.stage = 'abstraction'
    rows = [data[0], data[1]]
    batch, inputs = collate_abstraction(rows)
    model = build(config, 'abstraction', model_path)
    loss = model(map_batch=batch, distances=inputs['distances'], reached=inputs['reached']).loss
    assert torch.isfinite(loss)
    changed = batch.vectors.clone()
    changed[~batch.valid] = 1000
    other = model(map_batch=replace(batch, vectors=changed), distances=inputs['distances'], reached=inputs['reached']).loss
    torch.testing.assert_close(other, loss)
    step, distances, reached = rows[0]
    shuffled, order = storage_shuffle(step, np.random.default_rng(81))
    before = model.readout(step.map_batch)
    after = model.readout(shuffled.map_batch)
    torch.testing.assert_close(before[2][:, order], after[2], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(before[1], after[1], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('readout', ['linear', 'mlp'])
def test_three_stage_updates_and_checkpoint_handoff(tmp_path, readout):
    model_path, config, path, split = setup(tmp_path)
    config['baselines']['abstraction']['readout'] = config['abstraction_readouts'][readout]
    previous = None
    for stage in ('abstraction','alignment','execution'):
        if previous:config['baselines'][stage]['initialize_from'] = str(previous)
        model = build(config, stage, model_path)
        params = {name:p for name,p in model.named_parameters() if p.requires_grad}
        if stage == 'alignment':assert all('.map_attention.' in name for name in params)
        if stage == 'execution':assert all(name.endswith(('lora_A','lora_B')) for name in params)
        data = RelationRoutes(path, split, 'train', 'abstraction' if stage == 'abstraction' else 'alignment', config, Tokenizer())
        batch = collate_abstraction([data[0],data[1]]) if stage == 'abstraction' else collate_alignment([data[1]], 0)
        frozen = {name:p.detach().clone() for name,p in model.named_parameters() if not p.requires_grad}
        before = {name:p.detach().clone() for name,p in params.items()}
        optim = torch.optim.AdamW(params.values(), lr=.01)
        for _ in range(2):
            loss, grad, _ = train_update(model, [batch], optim, None, device='cpu',
                                        interface=True, gradient_clip_norm=1.)
            assert torch.isfinite(loss) and torch.isfinite(grad)
        assert any(not torch.equal(before[name], p) for name,p in params.items())
        for name,p in model.named_parameters():
            if name in frozen:
                assert p.grad is None
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
        previous = tmp_path/stage
        previous.mkdir()
        torch.save(infer_weights(model, config, stage), previous/'weights.pt')
        # Loading its own checkpoint must not need an earlier-stage directory.
        config['baselines'][stage].pop('initialize_from', None)
        restored = build(config, stage, model_path, checkpoint_path=previous)
        exported = infer_weights(model, config, stage)
        actual = infer_weights(restored, config, stage)
        def equal(a,b):
            if isinstance(a, torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
            elif isinstance(a,dict):
                assert a.keys() == b.keys()
                for key in a:equal(a[key],b[key])
            elif isinstance(a,list):
                for left,right in zip(a,b):equal(left,right)
            else:assert a == b
        equal(exported, actual)
