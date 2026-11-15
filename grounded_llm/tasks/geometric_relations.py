"""Fresh point-set supervision for the unchanged map relation reader.

These are mathematical distance questions, not additional physical task maps.
Only vectors and the existing slot addresses enter the reader.
"""
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.reader.memory import q_map_batch
from grounded_llm.tasks.map_relations import TrainingRelationRoutes, abstraction_item
from grounded_llm.tasks.restoration_sft import Step


RADII = np.array([1, 2, 4, 8, 16, 24, 32])
DENSITIES = np.array([1, 4, 16, 64, 128])
HELD_COMBINATIONS = {(4, 24), (64, 4), (128, 2)}


def geometry_step(rng, count, *, terminal=False, near=False, held=False):
    """Vary density independently of maximum offset; prevent norm shortcuts."""
    pairs = [(d, r) for d in DENSITIES for r in RADII
             if ((int(d), int(r)) in HELD_COMBINATIONS) == held]
    chosen = np.asarray(pairs)[rng.integers(len(pairs), size=count+1)]
    density, radius = chosen[:, 0], chosen[:, 1]
    order = rng.random((count+1, 128)).argsort(axis=1).argsort(axis=1)
    offsets = (rng.random((count+1, 128))*(2*radius[:, None]+1)).astype(np.int64)-radius[:, None]
    offsets[order >= density[:, None]] = 0
    winner = order.argmin(axis=1)
    offsets[np.arange(count+1), winner] = radius*rng.choice([-1, 1], count+1)
    # Explicit dense/sparse counterexamples in both directions. Their ordering
    # under L2 is opposite to their ordering under the supervised maximum norm.
    if not held and count >= 2:
        a, b = rng.choice(count, 2, replace=False)+1
        offsets[a] = 0
        offsets[a, rng.integers(128)] = rng.choice([-1, 1])*16
        offsets[b] = rng.choice([-1, 1], 128)*8
        if rng.random() < .5:
            offsets[a, np.flatnonzero(offsets[a])] = rng.choice([-1, 1])*4
    if terminal:
        offsets[0] = 0
    elif near:
        offsets[0] = 0
        offsets[0, rng.integers(128)] = rng.choice([-1, 1])
        if rng.random() < .25:
            offsets[rng.integers(1, count+1)] = 0
    goal = rng.integers(-32, 33, 128)
    vectors = np.concatenate([(goal+offsets[:1]), goal[None], goal+offsets[1:]])
    distances = np.max(np.abs(offsets), axis=1).astype(float)
    candidates = tuple(map(float, distances[1:]))
    minimal = tuple((np.flatnonzero(distances[1:] == distances[1:].min())+1).tolist())
    return Step(current=0 if terminal else 1, goal=0,
                candidate_actions=tuple(range(count)), candidate_destinations=tuple(range(2, count+2)),
                candidate_map_distances=candidates, current_map_distance=float(distances[0]),
                map_minimal_candidates=minimal,
                map_batch=q_map_batch(torch.from_numpy(vectors.astype(np.float32))))


def geometry_bundle(seed, epoch, index, extra=2):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 91731, epoch, index]))
    lo, hi = [(1, 64), (65, 192), (193, 664)][index % 3]
    count = int(rng.integers(lo, hi+1))
    return [abstraction_item(geometry_step(rng, count, terminal=True), rng),
            abstraction_item(geometry_step(rng, count, near=True), rng),
            *[abstraction_item(geometry_step(rng, count), rng) for _ in range(extra)]]


class GeometryMixtureRoutes(TrainingRelationRoutes):
    """A frozen schedule preserves real-map quotas; geometry changes each epoch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.stage != 'abstraction':
            raise ValueError('Fresh geometry is authorized only for stage-one abstraction')
        plan = json.loads(Path(self.config['relations']['geometry_mixture']['plan']).read_text())
        if plan['dataset_sha256'] != hashlib.sha256((self.path/'dataset.json').read_bytes()).hexdigest():
            raise ValueError('Geometry mixture plan belongs to a different real corpus')
        self.indices = plan['sources']
        self.hard_positions = set(plan.get('hard_positions', []))
        if len(self.indices) != self.config['data']['samples_per_epoch']:
            raise ValueError('Geometry mixture changes the configured update budget')

    def __getitem__(self, index):
        if self.indices[index] < 0:
            extra = self.config['relations']['trajectory_sampling']['other_nonterminal_snapshots']
            return geometry_bundle(self.config['seed'], self.epoch, index, extra)
        if index in self.hard_positions:
            source = self.indices[index]
            steps = self.steps(source)
            terminal = next(s for s in steps if s.done)
            live = [s for s in steps if not s.done]
            screening_rng = np.random.default_rng(np.random.SeedSequence([20261112, source]))
            failed = int(screening_rng.integers(len(live)))
            rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, source]))
            nearest = min(rng.permutation(len(live)), key=lambda i: live[i].current_map_distance)
            selected = list(dict.fromkeys([nearest, failed]))
            remaining = [i for i in range(len(live)) if i not in selected]
            count = min(len(live), 1+self.config['relations']['trajectory_sampling']['other_nonterminal_snapshots'])
            if len(selected) < count:
                selected.extend(rng.choice(remaining, count-len(selected), replace=False).tolist())
            return [abstraction_item(s, rng) for s in [terminal, *[live[i] for i in selected]]]
        return super().__getitem__(index)
