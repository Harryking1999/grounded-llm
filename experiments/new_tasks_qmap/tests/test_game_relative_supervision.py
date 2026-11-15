from types import SimpleNamespace
import numpy as np
import torch
from experiments.new_tasks_qmap.src.relation_data import ArithmeticRelativeAnchors
from experiments.new_tasks_qmap.src.relation_evaluate import (relative_candidate_loss,
    arithmetic_feasible_rank_loss, arithmetic_reachability_loss)


def test_negative_distance_has_no_gradient_after_relative_margin():
    score=torch.tensor([[1.,1.,1.3,9.]],requires_grad=True)
    truth=torch.tensor([[1.,1.,float('inf'),float('inf')]])
    loss=relative_candidate_loss(score,truth,torch.ones_like(score,dtype=torch.bool),1.,.25)
    loss.backward()
    assert torch.equal(score.grad,torch.zeros_like(score))


def test_bad_candidate_is_pushed_farther_without_proxy_twelve():
    score=torch.tensor([[1.,.8,0.]],requires_grad=True)
    truth=torch.tensor([[1.,float('inf'),float('inf')]])
    valid=torch.tensor([[True,True,False]])
    loss=relative_candidate_loss(score,truth,valid,1.,.25)
    loss.backward()
    assert score.grad[0,1]<0 and score.grad[0,0]>0 and score.grad[0,2]==0
    shifted=relative_candidate_loss(score.detach()+5,truth,valid,1.,.25)
    assert torch.allclose(loss,shifted)


def test_empty_finite_row_has_finite_zero_loss():
    score=torch.ones((1,3),requires_grad=True)
    loss=relative_candidate_loss(score,torch.full_like(score,float('inf')),
        torch.ones_like(score,dtype=torch.bool),1.,.25)
    loss.backward()
    assert loss==0 and torch.equal(score.grad,torch.zeros_like(score))


def test_anchor_matches_numerical_goal_and_layer_across_physical_scenes():
    scene=lambda values:SimpleNamespace(values=values,goals=np.array([0]),metadata={'training_goals':1})
    corpus=SimpleNamespace(scenes=[scene([(24,),(4,6),(1,2,3)]),
        scene([(24,),(7,8),(1,2,8)]),scene([(21,),(3,7)])],offsets=np.array([0,3,6,8]),size=8)
    bank=ArithmeticRelativeAnchors(corpus,np.array([[1,0],[2,0],[7,6]]),np.array([],dtype=np.int64))
    positions,anchors,report=bank.draw(np.array([[4,3],[5,3],[7,6]]),
        np.array([np.inf,np.inf,1]),np.random.default_rng(1))
    assert positions.tolist()==[0,1]
    assert anchors.tolist()==[[1,0],[2,0]]
    assert report['matched_count']==2


def test_reachability_supervises_dead_only_points_without_a_feasible_anchor():
    prediction=torch.tensor([2.,3.],requires_grad=True)
    loss=arithmetic_reachability_loss(prediction,torch.full_like(prediction,float('inf')),8.,1.)
    loss.backward()
    assert bool((prediction.grad<0).all())


def test_reachability_is_balanced_between_classes():
    first=arithmetic_reachability_loss(torch.tensor([7.,9.]),torch.tensor([1.,float('inf')]),8.,1.)
    second=arithmetic_reachability_loss(torch.tensor([7.,9.,9.,9.]),
        torch.tensor([1.,float('inf'),float('inf'),float('inf')]),8.,1.)
    assert torch.allclose(first,second)


def test_feasible_rank_does_not_order_reachable_ties():
    prediction=torch.tensor([[2.,3.,4.]],requires_grad=True)
    loss=arithmetic_feasible_rank_loss(prediction,torch.tensor([[1.,1.,float('inf')]]),
        torch.ones_like(prediction,dtype=torch.bool),.25)
    loss.backward()
    assert loss==0 and torch.equal(prediction.grad,torch.zeros_like(prediction))


def test_normalized_rank_has_unit_violation_at_tie():
    prediction=torch.tensor([[1.,1.]],requires_grad=True)
    loss=arithmetic_feasible_rank_loss(prediction,torch.tensor([[1.,float('inf')]]),
        torch.ones_like(prediction,dtype=torch.bool),.25)
    loss.backward()
    assert loss==.5 and torch.allclose(prediction.grad,torch.tensor([[4.,-4.]]))
