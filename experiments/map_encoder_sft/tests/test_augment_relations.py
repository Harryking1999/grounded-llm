"""Physical branch augmentation and representation-aware split isolation."""
import numpy as np
import pytest

from experiments.map_encoder_sft.src.augment_relations import background_for, even_labels, physical_key
from grounded_llm.tasks.blocks import rules
from grounded_llm.tasks.map_relations import state_key
from types import SimpleNamespace


@pytest.mark.parametrize('low,high',[(1,32),(33,96),(97,192),(193,384),(385,664)])
def test_background_preserves_removal_witness_and_candidate_bin(low,high):
    start=rules.PLACEMENTS[0][0]
    background=background_for(start,low,high,np.random.default_rng(13))
    assert background is not None and not (background & start)
    assert low<=len(rules.legal_indices(start|background))<=high
    assert rules.apply(start|background,rules.PLACEMENTS[0][1])==background
    assert ((start|background)^background)==start


def test_even_tile_relabel_is_a_bijection_fixing_blank():
    rng=np.random.default_rng(15)
    for _ in range(40):
        labels=even_labels(rng)
        assert labels[0]==0 and sorted(labels)==list(range(9))
        assert sum(labels[i]>labels[j] for i in range(1,9) for j in range(i+1,9))%2==0


def test_dense_background_preserves_off_route_departure():
    tile, action = rules.PLACEMENTS[0]
    child = next(mask for mask, _ in rules.PLACEMENTS if not mask & tile)
    background = background_for(child, 385, 664, np.random.default_rng(13), reserved=tile)
    assert background is not None
    assert rules.apply(child | tile | background, action) == child | background


def test_normalized_split_key_ignores_physical_pose_and_variant():
    a=dict(task='cube2',variant='restoration',relation_keys={'13':'shared'})
    b=dict(task='cube2',variant='multi_goal',relation_keys={'42':'shared'})
    assert state_key(a,SimpleNamespace(current=13))==state_key(b,SimpleNamespace(current=42))
    base=dict(task='blocks',context={'coordinate_frame':'goal_xor'},start='13',goal='0',variant='x')
    changed=dict(base,variant='y',context={})
    assert physical_key(base)==physical_key(changed)
