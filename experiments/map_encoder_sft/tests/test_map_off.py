import json
from pathlib import Path

import torch

from grounded_llm.core.reader.fusion import GatedMapCrossAttention
from grounded_llm.core.reader.memory import AddressedMemory
from experiments.map_sft_baselines.src.restoration_evaluate import apply_map_intervention
from experiments.map_sft_baselines.src.queue import evaluation_jobs, collect
from experiments.map_encoder_sft.src.map_off_evaluation import configuration
from types import SimpleNamespace


def test_zero_gate_removes_content_and_address_effects():
    layer = GatedMapCrossAttention(16, 2, 4, key_dim=8, value_dim=8)
    layer.gate.data.fill_(.7)
    model = SimpleNamespace(conditioned_layers=[SimpleNamespace(map_attention=layer)])
    h = torch.randn(1, 3, 16)
    memory = AddressedMemory(torch.randn(1, 4, 8), torch.randn(1, 4, 8))
    valid = torch.ones(1, 4, dtype=torch.bool)
    normal = layer(h, memory, valid)
    assert not torch.allclose(normal, h)
    zero_v = layer(h, AddressedMemory(memory.keys, torch.zeros_like(memory.values)), valid)
    apply_map_intervention(model, 'RO')
    torch.testing.assert_close(layer(h, memory, valid), normal)
    apply_map_intervention(model, 'RO_MAP_OFF')
    torch.testing.assert_close(layer(h, memory, valid), h)
    torch.testing.assert_close(layer(h, memory, valid), zero_v)


def test_only_address_endpoints_get_map_off_on_original_id(tmp_path):
    root = Path(__file__).parents[1]
    config = json.loads((root/'configs/five_task_50k.json').read_text())
    policy = json.loads((root/'configs/id_map_off.json').read_text())
    config = configuration(config, policy)
    selected = policy['baselines']
    records = [dict(baseline=b, step=s, epoch=s/12500)
               for b in config['baselines'] for s in [200000, 250000]]
    jobs = evaluation_jobs(tmp_path, config, records)
    extra = [j for j in jobs if j[3] == 'RO_MAP_OFF']
    assert {j[2] for j in extra} == set(selected)
    assert {j[0] for j in extra} == {250000}
    for b in selected:
        assert [i for j in extra if j[2] == b for i in range(j[4], j[5])] == list(range(1250))
    assert config['evaluation']['modes'] == ['RO_MAP_OFF']
    assert config['execution']['evaluation_gpus'] == [6, 7]


def test_map_off_only_collector_preserves_condition_name(tmp_path):
    root = Path(__file__).parents[1]
    base = json.loads((root/'configs/five_task_50k.json').read_text())
    policy = json.loads((root/'configs/id_map_off.json').read_text())
    config = configuration(base, policy)
    baseline = policy['baselines'][0]
    config['baselines'] = {baseline: config['baselines'][baseline]}
    config['evaluation']['tasks'] = 1
    config['data']['tasks'] = ['path']
    shard = tmp_path/'evaluation'/baseline/'checkpoint-250000/RO_MAP_OFF_0000_0001'
    shard.mkdir(parents=True)
    (shard/'summary.json').write_text('{}')
    case = dict(trajectory_id='same-id', task='path', arrived=True,
                arrived_and_stopped=True, turns=[])
    (shard/'cases.jsonl').write_text(json.dumps(case)+'\n')
    collect(tmp_path, config)
    result = json.loads((shard.parent/'summary.json').read_text())
    assert set(result['metrics']) == {'RO_MAP_OFF'}
    assert result['metrics']['RO_MAP_OFF']['arrival_and_stop'] == 1
