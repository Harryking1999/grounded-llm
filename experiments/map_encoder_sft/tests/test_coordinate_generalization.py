import torch
import pytest

from grounded_llm.core.reader.contextual import ContextualMapMemoryEncoder, augment_coordinates
from grounded_llm.core.reader.memory import MapBatch, q_map_batch
from grounded_llm.core.qmap.model import distance


@pytest.mark.parametrize('distribution', ['uniform', 'log_uniform'])
def test_coordinate_augmentation_is_one_transform_for_all_query_slots(distribution):
    torch.manual_seed(17)
    # Every slot is a known multiple of the same axis signature. Applying
    # different permutations/scales to slots would break these identities.
    base=torch.arange(1,9).float()[None,None].expand(3,1,8)
    vectors=base*torch.arange(1,6).float()[None,:,None]
    changed=augment_coordinates(vectors,dict(positive_scale=[.25,4.],scale_distribution=distribution))
    for slot in range(5):
        torch.testing.assert_close(changed[:,slot],changed[:,0]*(slot+1))
    scales=changed[:,0].sort(-1).values/base[:,0]
    torch.testing.assert_close(scales,scales[:,:1].expand_as(scales))
    assert bool(((scales>=.25)&(scales<=4)).all())


@pytest.mark.parametrize('grouping', ['joint', 'paired'])
def test_original_encoder_parameters_and_inference_preserved(grouping):
    torch.manual_seed(7)
    model = ContextualMapMemoryEncoder(8, 16, 6, 16, 4, layers=1,
        heads=2, hidden=32, grouping=grouping, content_keys=False,
        reference_frame='current_relative').eval()
    torch.manual_seed(7)
    augmented = ContextualMapMemoryEncoder(8, 16, 6, 16, 4, layers=1,
        heads=2, hidden=32, grouping=grouping, content_keys=False,
        reference_frame='current_relative',coordinate_augmentation=dict(positive_scale=[.25,4.])).eval()
    batch = q_map_batch(torch.randn(7, 8))
    assert model.state_dict().keys()==augmented.state_dict().keys()
    for key,value in model.state_dict().items():torch.testing.assert_close(value,augmented.state_dict()[key],rtol=0,atol=0)
    assert not any('axis_' in key for key in augmented.state_dict())
    a,b=model(batch),augmented(batch)
    torch.testing.assert_close(a.keys, b.keys, rtol=0, atol=0)
    torch.testing.assert_close(a.values, b.values, rtol=0, atol=0)
    a.values.square().sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize('metric', ['l1', 'directed_sum', 'linf', 'directed_max'])
def test_query_wide_positive_scale_and_permutation_preserve_teacher_order(metric):
    torch.manual_seed(19)
    vectors = torch.randn(40, 128)
    changed = (vectors[:, torch.randperm(128)]-3)*4.7
    a, b = distance(vectors, vectors[1], metric), distance(changed, changed[1], metric)
    torch.testing.assert_close(b, 4.7*a, rtol=1e-5, atol=1e-5)
    assert torch.equal(a.argsort(), b.argsort())


def test_resampling_changes_exposure_when_only_three_live_snapshots_are_stored(monkeypatch):
    from types import SimpleNamespace
    from grounded_llm.tasks import map_relations as relations
    monkeypatch.setattr(relations,'abstraction_item',lambda step,rng:step.current)
    dataset=object.__new__(relations.TrainingRelationRoutes)
    dataset.indices=[0];dataset.stage='abstraction'
    steps=[SimpleNamespace(current=i,done=i==0,current_map_distance=float(i)) for i in range(4)]
    dataset.steps=lambda source:steps
    dataset.config=dict(seed=19,relations=dict(trajectory_sampling=dict(other_nonterminal_snapshots=2,nonterminal_selection='uniform_with_replacement')))
    duplicates=0;seen=set()
    for epoch in range(100):
        dataset.epoch=epoch;items=dataset[0]
        assert len(items)==4 and items[0]==0
        assert set(items[1:])<={1,2,3}
        duplicates+=len(set(items[1:]))<3;seen.update(items[1:])
    assert duplicates>30 and seen=={1,2,3}


@pytest.mark.parametrize('grouping',['joint','paired'])
def test_shared_coordinates_preserve_axis_permutation_and_train_all_parameters(grouping):
    torch.manual_seed(29)
    model=ContextualMapMemoryEncoder(8,16,6,16,4,layers=1,heads=2,hidden=32,
        grouping=grouping,content_keys=False,reference_frame='current_relative',
        coordinate_features='shared_max_mean',coordinate_hidden=12).eval()
    batch=q_map_batch(torch.randn(7,8));changed=MapBatch(batch.vectors[...,torch.randperm(8)],batch.roles,batch.candidate_ids,batch.valid)
    original,permuted=model(batch),model(changed)
    torch.testing.assert_close(original.values,permuted.values,rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(original.keys,permuted.keys,rtol=0,atol=0)
    original.values.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
