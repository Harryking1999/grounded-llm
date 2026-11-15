"""Prepare diverse long token-swap trajectories with complete, protected stars."""
from grounded_llm.core.config import read_config
import argparse
import json
from pathlib import Path

import numpy as np

from .relation_data import load
from .token_branches import permitted, point_pairs, save_bank


def outward_paths(corpus, data, partition, goals, depth_limit, frontier_size, rng):
    """Retain several distinct exact predecessors before committing to a path."""
    owners = np.arange(len(goals))
    paths = goals[:, None].copy()
    longest = np.full((len(goals), depth_limit + 1), -1, dtype=np.int64)
    longest[:, 0] = goals
    lengths = np.zeros(len(goals), dtype=np.int64)
    for depth in range(1, depth_limit + 1):
        child = corpus.successors(paths[:, -1])
        exact = corpus.distance(child, goals[owners, None])
        source_row, slot = np.where(exact == depth)
        root = child[source_row, slot]
        goal_id = owners[source_row]
        unique_keys = root + corpus.size * goal_id
        order = rng.permutation(len(root))
        _, first = np.unique(unique_keys[order], return_index=True)
        chosen = order[first]
        rows = np.column_stack((root[chosen], goals[goal_id[chosen]]))
        chosen = chosen[permitted(corpus, data, partition, rows)]
        if not len(chosen):
            break
        order = chosen[np.lexsort((rng.random(len(chosen)), goal_id[chosen]))]
        _, first, counts = np.unique(goal_id[order], return_index=True, return_counts=True)
        within_goal = np.arange(len(order)) - np.repeat(first, counts)
        keep = order[within_goal < frontier_size]
        owners = goal_id[keep]
        paths = np.column_stack((paths[source_row[keep]], root[keep]))
        active_goals, first = np.unique(owners, return_index=True)
        longest[active_goals, :depth + 1] = paths[first]
        lengths[active_goals] = depth
        print(json.dumps(dict(depth=depth, active_goals=len(active_goals),
                              retained_frontier_states=len(paths))), flush=True)
    return longest, lengths


def prepare(config, reference, previous_bank, output):
    output.mkdir()
    corpus, data, _ = load(config, reference)
    partition = np.load(reference / 'endpoint_partition.npy')
    rng = np.random.default_rng(2026111207)
    eligible_goals = data.get('training_goal_pool', np.flatnonzero(partition == 0))
    eligible_goals = eligible_goals[partition[eligible_goals] == 0]
    goals = rng.choice(eligible_goals, min(2048, len(eligible_goals)), replace=False)
    paths, lengths = outward_paths(corpus, data, partition, goals, 24, 12, rng)
    owner, step = np.where(paths[:, 1:] >= 0)
    step += 1
    source = paths[owner, step]
    primary = np.column_stack((source, goals[owner]))
    if not np.array_equal(corpus.distance(*primary.T), step):
        raise ValueError('Teacher steps are not exact shortest-path prefixes')
    pairs = [primary]
    for divisor in (2, 4):
        offset = step // divisor
        use = offset > 0
        rows = np.column_stack((source[use], paths[owner[use], offset[use]]))
        admissible = permitted(corpus, data, partition, rows)
        if not np.array_equal(corpus.distance(*rows[admissible].T), (step - offset)[use][admissible]):
            raise ValueError('An interior teacher goal has an incorrect label')
        pairs.append(rows[admissible])
    added = np.unique(np.vstack(pairs), axis=0)
    if not permitted(corpus, data, partition, added).all():
        raise ValueError('Teacher bank crosses the protected split')
    with np.load(previous_bank, allow_pickle=False) as prior:
        previous, seeds = prior['tasks_branches'], prior['tasks_seed']
    complete = np.unique(np.vstack((previous, added)), axis=0)
    if not permitted(corpus, data, partition, complete).all():
        raise ValueError('Combined teacher bank crosses the protected split')
    new_points = point_pairs(corpus, complete)
    bank = dict(tasks_seed=seeds, pairs_seed=point_pairs(corpus, seeds),
                tasks_branches=complete, pairs_branches=new_points)
    save_bank(corpus, bank, output)
    np.savez_compressed(output / 'paths.npz', paths=paths, lengths=lengths)
    depths = corpus.distance(*added.T).astype(int)
    sources, source_counts = np.unique(added[:, 0], return_counts=True)
    summary = dict(previous_bank=str(previous_bank), total_goals=len(goals),
                   paths_at_least_11=int((lengths >= 11).sum()), paths_at_least_20=int((lengths >= 20).sum()),
                   paths_at_least_24=int((lengths >= 24).sum()),
                   distinct_teacher_decisions=len(added), new_complete_decisions=len(complete) - len(previous),
                   teacher_sources=len(sources), teacher_sources_with_multiple_goals=int((source_counts > 1).sum()),
                   teacher_goals=len(np.unique(added[:, 1])), teacher_decisions_by_distance=np.bincount(depths).tolist(),
                   total_complete_decisions=len(complete), total_point_relations=len(new_points),
                   scope='Every retained decision keeps all legal candidates and exact shortest distances. Original split and prior broad branch bank retained.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--previous-bank', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(read_config(args.config), args.reference, args.previous_bank, args.out)


if __name__ == '__main__':
    main()
