"""Exact complete candidate forks for the original blocks training tasks."""
import argparse
import json
from pathlib import Path

import numpy as np

from grounded_llm.tasks.blocks.oracle import DistanceOracle, successors
from .full_graph_sampling import packed_masks
from .tree_supervision_eval import QScorer


def build(manifest, clear_cases, checkpoint, out, device, goal_xor_replay=False, finite_order_focus=False):
    records = json.loads(manifest.read_text())['records']
    excluded = {int(row['start']) for row in records if row['split'] != 'train'}
    fixed_clear = json.loads(clear_cases.read_text())['cases']
    excluded.update(int(row['source']) for row in fixed_clear)
    if finite_order_focus and not goal_xor_replay:
        raise ValueError('Finite-order replay requires the existing goal-XOR reader')
    protected = set()
    if finite_order_focus:
        held = [(int(row['start']),int(row['goal'])) for row in records if row['split']!='train']
        held.extend((int(row['source']),0) for row in fixed_clear)
        for source,goal in held:
            protected.add((source,goal))
            protected.update((child,goal) for _,child in successors(source))
    protected_residuals = {source^goal for source,goal in protected}
    eligible = sorted({(int(row['start']), int(row['goal'])) for row in records
                       if row['split'] == 'train' and int(row['start']) not in excluded})
    oracle = DistanceOracle(cache_limit=4_000_000, seconds=3600)
    scorer = QScorer(checkpoint, device, coordinate_frame='goal_xor' if goal_xor_replay else 'absolute')
    if goal_xor_replay:
        historical_starts = {start for start, _ in eligible}
        eligible = sorted(set(eligible) | {(start, 0) for start in historical_starts
                                           if oracle.distance(start, 0) >= 0})
    rng = np.random.default_rng(20261110)
    forks = {}
    informative, changed_label, blocked = set(), set(), set()
    for start, goal in eligible:
        parent = start
        while parent != goal:
            _, children = zip(*successors(parent))
            labels = np.asarray([oracle.distance(child, goal) for child in children])
            good = np.flatnonzero(labels >= 0)
            if not len(good):
                raise ValueError('Original training goal cannot be reached')
            best = good[labels[good] == labels[good].min()]
            if len(children) > 1 and parent not in excluded:
                if finite_order_focus and (parent^goal in protected_residuals or
                        any(child^goal in protected_residuals for child in children)):
                    blocked.add((parent,goal))
                    parent = children[int(rng.choice(best))]
                    continue
                scores = scorer.scores(children, goal)
                predicted = int(scores.argmin())
                depth = int(labels[best[0]]) + 1
                weight = (3 if predicted not in best else 1) * (2 if 6 <= depth <= 9 else 1)
                if finite_order_focus:
                    nearer = labels[good,None] < labels[None,good]
                    wrong = nearer & (scores[good,None]>=scores[None,good])
                    if wrong.any():
                        informative.add((parent,goal))
                        weight *= 1 + 4 * wrong.sum()/nearer.sum()
                if goal_xor_replay and goal:
                    residuals = tuple(child ^ goal for child in children)
                    remaining = np.asarray([oracle.distance(child, 0) for child in residuals])
                    reachable = remaining >= 0
                    if reachable.any():
                        residual_best = np.flatnonzero(reachable & (remaining == remaining[reachable].min()))
                        # One residual board must always carry its own clearing
                        # label. Skip a fork when XOR would change the physical best set.
                        exact_labels = np.array_equal(remaining, labels)
                        if finite_order_focus and not exact_labels:
                            changed_label.add((parent,goal))
                        if np.array_equal(residual_best, best) and (exact_labels or not finite_order_focus):
                            forks[parent, goal] = (residuals, remaining, weight)
                else:
                    if goal_xor_replay:
                        weight *= 6 if predicted not in best else 2
                    forks[parent, goal] = (children, labels, weight)
            parent = children[int(rng.choice(best))]
        if len(scorer.cache) > 30000:
            scorer.cache.clear()
    if not forks:
        raise ValueError('No eligible historical training forks')
    children, labels, goals, counts, weights = [], [], [], [], []
    for (_, goal), (child, label, weight) in forks.items():
        children.extend(child)
        labels.extend(label)
        goals.append(0 if goal_xor_replay else goal)
        counts.append(len(child))
        weights.append(weight)
    np.savez_compressed(out, children=packed_masks(children), goals=packed_masks(goals),
                        labels=np.asarray(labels, dtype=np.int16), weights=np.asarray(weights, dtype=float),
                        offsets=np.r_[0, np.cumsum(counts)])
    print(json.dumps(dict(training_routes=len(eligible), distinct_forks=len(forks),
                          nonempty_goal_forks=sum(goal != 0 for _, goal in forks), candidates=len(labels),
                          goal_xor_replay=goal_xor_replay,
                          finite_order_forks=sum(key in informative for key in forks),
                          rejected_label_changes=len(changed_label), rejected_protected=len(blocked))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    for key in ('manifest', 'clear-cases', 'checkpoint', 'out'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--goal-xor-replay', action='store_true')
    parser.add_argument('--finite-order-focus', action='store_true')
    build(**vars(parser.parse_args()))
