import math
import pytest
from grounded_llm.core.sft.ranking import generated_ndcg,ndcg


def test_complete_order_matches_existing_ndcg_and_ties():
    distances=[0,1,1,2];items=['current','1','2','3']
    for output in ['current 1 2 3','3 2 1 current','1 current 3 2']:
        ranks={items.index(token)+1:rank for rank,token in enumerate(output.split())}
        for cutoff in [1,3,4]:
            expected=ndcg(distances,ranks,k=cutoff,gain='inverse_rank')[0]
            assert generated_ndcg(distances,items,output,cutoff)==pytest.approx(expected)
    assert generated_ndcg(distances,items,'current 2 1 3')==pytest.approx(1.)


def test_duplicate_unknown_and_missing_positions_do_not_get_repaired():
    distances=[0,1,2];items=['current','1','2']
    ideal=1+.5/math.log2(3)+(1/3)/2
    expected=(1+.5/2)/ideal
    assert generated_ndcg(distances,items,'current current 1')==pytest.approx(expected)
    assert generated_ndcg(distances,items,'current garbage 1')==pytest.approx(expected)
    assert generated_ndcg(distances,items,'current')==pytest.approx(1/ideal)
    assert generated_ndcg(distances,items,'')==0.
    assert generated_ndcg(distances,items,'current current current')<1.
    assert generated_ndcg([0,0],['current','1'],'1 current') is None


def test_matched_truth_follows_one_based_candidate_ids_after_storage_shuffle():
    import torch
    from grounded_llm.core.reader.memory import q_map_batch,MapBatch
    from experiments.map_encoder_sft.src.ndcg_readouts import ordinal_distances_for_map
    batch=q_map_batch(torch.zeros(5,4));order=[4,1,0,2,3]
    batch=MapBatch(*(getattr(batch,k)[:,order] for k in ['vectors','roles','candidate_ids','valid']))
    values=ordinal_distances_for_map(dict(map=batch,groups=[2,0,3,1]))
    assert math.isnan(values[1])
    assert values[:1]+values[2:]==[1.,2.,0.,3.]
