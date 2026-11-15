"""Build broad, certified relation data, including goal pairs and recovery states."""
import argparse
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import time

import numpy as np
import torch
import zstandard

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.core.qmap.model import distance as q_distance
from grounded_llm.tasks.blocks import rules
from grounded_llm.tasks.map_relations import fingerprint, load_steps, prepare_split
from grounded_llm.tasks.state_graph_sft import StateTask, Step
from .augment_relations import background_for, normalized_key, physical_key


def family(row):
    return row['task'], row.get('source_trajectory', row['trajectory_id'])


def namespace(row):
    context = row.get('context', {})
    return row['task'], row['map_checkpoint'], context.get('coordinate_frame', ''), tuple(context.get('times', ()))


def initialize(source, rows, pools, cfg, protected, queries, namespaces):
    global WORK
    torch.set_num_threads(1)
    WORK = source, rows, pools, cfg, protected, queries, namespaces, OrderedDict()


@lru_cache(maxsize=32)
def source_snapshots(index):
    source, rows, *_ = WORK
    return load_steps(source, rows[index])


def encoding_states(env, states, goal):
    frame = getattr(env.reader, 'coordinate_frame', 'absolute')
    if frame == 'goal_xor':
        return env.reader.query_states(states, goal)
    if frame == 'goal_relative':
        return list(map(int, env.env.relative(goal, states)))
    if frame == 'goal_normalized':
        return list(map(int, env.env.goal_frame(states, goal)[0]))
    if frame != 'absolute':
        raise ValueError(f'Unsupported Q encoding frame: {frame}')
    return list(map(int, states))


def q_keys(env, prefix, states, goal):
    canonical = encoding_states(env, states, goal)
    return [(prefix << 100) | value for value in canonical], canonical


def source_vectors(env, prefix, snapshots):
    vectors = {}
    for step in snapshots:
        states = [step.current, step.goal, *step.candidate_destinations]
        keys, _ = q_keys(env, prefix, states, step.goal)
        vectors.update(zip(keys, step.map_batch.vectors[0].numpy()))
    return vectors


def cached_vectors(env, keys, encoded, existing, cache):
    values = {}
    missing = {}
    reused = 0
    for key, state in zip(keys, encoded):
        if key in existing:
            values[key] = existing[key]
            reused += 1
        elif key in cache:
            values[key] = cache[key]
            cache.move_to_end(key)
        else:
            missing[key] = state
    if missing:
        inferred = env.reader.encode(list(missing.values())).cpu().numpy()
        values.update(zip(missing, inferred))
        cache.update(zip(missing, inferred))
        while len(cache) > 16384:
            cache.popitem(last=False)
    vectors = np.stack([values[k] for k in keys])
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError('Shared bank requires finite FP32 Q vectors')
    return vectors, reused


def block_tiles(path, rng):
    if rng.random() < 0.5:
        start = int(rng.integers(len(path) - 1))
        end = min(len(path) - 1, start + int(rng.integers(1, 13)))
        return path[start], [a ^ b for a, b in zip(path[start:end], path[start + 1:end + 1])]
    board = 0
    tiles = []
    wanted = int(rng.integers(1, 13))
    for index in rng.permutation(len(rules.PLACEMENTS)):
        tile = rules.PLACEMENTS[index][0]
        if not board & tile:
            tiles.append(tile)
            board |= tile
            if len(tiles) == wanted:
                break
    return board, tiles


def block_endpoints(path, mode, bounds, rng):
    if mode == 'off_route':
        left = int(rng.integers(len(path) - 2)) if len(path) > 2 else 0
        right = min(len(path) - 1, left + int(rng.integers(2, 9)))
        goal = path[right]
        forbidden = set(path)
        branches = [(path[left] ^ tile, tile, action) for tile, action in rules.PLACEMENTS
                    if tile & path[left] == tile and not tile & goal
                    and path[left] ^ tile not in forbidden]
        rng.shuffle(branches)
        solve = rules.solver()
        chosen = next((branch for branch in branches[:12] if solve(branch[0] ^ goal)[0] is not None), None)
        if chosen is None:
            return None
        start, removed, action = chosen
        background = background_for(start, *bounds, rng, reserved=removed)
        if background is None or any(start | background == state | background for state in path):
            return None
        parent = path[left] | background
        if rules.apply(parent, action) != start | background:
            raise ValueError('The background must preserve the legal departure edge')
        edge = f"remove({action['shape_id']},{action['row']},{action['col']})"
        return start | background, [goal | background], (parent, edge)

    start, tiles = block_tiles(path, rng)
    if mode == 'goal_pair' and len(tiles) < 2:
        return None
    background = background_for(start, *bounds, rng)
    if background is None:
        return None
    start |= background
    if mode != 'goal_pair':
        removal = sum(tiles)
        return start, [start ^ removal], None
    rng.shuffle(tiles)
    cut = int(rng.integers(1, len(tiles)))
    return start, [start ^ sum(tiles[:cut]), start ^ sum(tiles[cut:])], None


def graph_endpoints(env, path, mode, rng):
    size = 2 ** (env.env.n + 1) if env.task == 'bridge' else env.env.size
    if mode == 'off_route':
        positions = list(range(len(path) - 1))
        rng.shuffle(positions)
        on_path = set(path)
        for i in positions:
            branches = [(action, child) for action, child, _ in env.transitions(path[i]) if child not in on_path]
            if branches:
                goal = path[int(rng.integers(i + 1, len(path)))]
                if env.task in ('path', 'bridge') and rng.random() < .7:
                    goal = int(rng.integers(size))
                action, child = branches[int(rng.integers(len(branches)))]
                return child, [goal], (path[i], action)
        return None
    if mode == 'goal_pair':
        return int(rng.integers(size)), list(map(int, rng.choice(size, 2, replace=False))), None
    if rng.random() < .5:
        left, right = sorted(rng.choice(len(path), 2, replace=False).tolist())
        return (path[left], [path[right]], None) if rng.random() < .5 else (path[right], [path[left]], None)
    return int(rng.integers(size)), [int(rng.integers(size))], None


@lru_cache(maxsize=4)
def puzzle_distances(env):
    _, anchors = env.goal_frame(0, [0, env.step(0, 'Up'), env.step(env.step(0, 'Up'), 'Left')])
    env.prepare_goals(anchors.tolist())


def exact_route(env, start, goal):
    if start == goal:
        return None
    if env.task == 'blocks':
        if start & goal != goal:
            return None
        cost, witness = env.solve(start ^ goal)
        if cost is None:
            return None
        states = [start]
        actions = []
        for index in witness:
            tile, action = rules.PLACEMENTS[index]
            child = rules.apply(states[-1], action)
            actions.append(f"remove({action['shape_id']},{action['row']},{action['col']})")
            if child != states[-1] ^ tile or child & goal != goal:
                raise ValueError('Invalid exact block witness')
            states.append(child)
        if states[-1] != goal or len(actions) != cost:
            raise ValueError('Incorrect block witness cost or goal')
        return states, actions, cost

    if env.task == 'puzzle8':
        puzzle_distances(env.env)

    def distances(states):
        if env.task == 'puzzle8':
            normalized, anchor = env.env.goal_frame(states, goal)
            return env.env.distance(normalized, anchor)
        if env.task == 'bridge':
            return np.asarray([env.distance(state, goal) for state in states])
        return env.env.distance(states, goal)

    optimum = float(distances([start])[0])
    if not math.isfinite(optimum) or optimum <= 0:
        return None
    states = [start]
    actions = []
    remaining = optimum
    while states[-1] != goal:
        candidates = list(env.transitions(states[-1]))
        costs = distances([child for _, child, _ in candidates])
        for (action, child, weight), cost in zip(candidates, costs):
            if weight + cost == remaining and cost < remaining:
                states.append(child)
                actions.append(action)
                remaining = float(cost)
                break
        else:
            raise ValueError('Exact distance lacks a descending legal edge')
    if remaining != 0:
        raise ValueError('Exact route did not consume its certified cost')
    return states, actions, optimum


def snapshot_positions(length, rng):
    # Keep the root, the immediate predecessor of the goal, and one interior state.
    return sorted({0, length - 2, length - 1, int(rng.integers(1, length - 2)) if length > 3 else 0})


def build_group(job):
    ordinal, task, bucket, mode = job
    source, rows, pools, cfg, protected, queries, namespaces, cache = WORK
    rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], ordinal]))
    index = int(rng.choice(pools[task]))
    original = rows[index]
    originals = source_snapshots(index)
    path = [int(step.current) for step in originals]
    env = StateTask(original, source/task)
    prefix = namespaces[namespace(original)]
    bounds = cfg['augmentation']['blocks_candidate_bins'][bucket] if task == 'blocks' else None
    endpoints = (block_endpoints(path, mode, bounds, rng) if bounds is not None
                 else graph_endpoints(env, path, mode, rng))
    if endpoints is None:
        return 'no_eligible_endpoints', []
    start, goals, departure = endpoints
    if departure is not None and env.step(*departure) != start:
        raise ValueError('Off-route start must be one legal move from its departure state')
    group = []
    existing = None
    for member, goal in enumerate(goals):
        route = exact_route(env, start, goal)
        if route is None:
            return 'no_certified_route', []
        states, actions, cost = route
        snapshots = [states[i] for i in snapshot_positions(len(states), rng)]
        base = {k: original[k] for k in ('task', 'variant', 'operation', 'map_checkpoint', 'context') if k in original}
        name = f'{task}_{ordinal:09d}_{member}'
        row = dict(base, start=str(start) if task == 'blocks' else start,
                   goal=str(goal) if task == 'blocks' else goal, trajectory_id=name,
                   source_trajectory=family(original)[1], source_file=original['prepared_file'],
                   prepared_file=f'{task}/{name}.qidx.zst', graph_sft=True,
                   reference_actions=actions, shortest_moves=len(actions), reference_cost=cost,
                   certificate='exact_legal_optimum', augmentation={'kind': mode})
        if departure is not None:
            parent, action = departure
            row['augmentation'].update(departure_state=str(parent) if task == 'blocks' else parent,
                                       departure_action=action)
        keys = [normalized_key(env, state, goal) for state in snapshots]
        if any(k in protected for k in keys[:-1]) or any(physical_key(row, s) in queries for s in snapshots[:-1]):
            return 'protected_evaluation_relation', []
        row.update(relation_keys={str(s): k for s, k in zip(snapshots, keys)},
                   snapshot_relation_keys=keys, snapshot_terminal=[False]*(len(keys)-1)+[True])
        if existing is None:
            existing = source_vectors(env, prefix, originals)
        packed_steps, counts, original_slots = [], [], 0
        for state in snapshots:
            candidates = list(env.transitions(state))
            actions, children, costs = zip(*candidates) if candidates else ((), (), ())
            slot_keys, encoded = q_keys(env, prefix, [state, goal, *children], goal)
            vectors, reused = cached_vectors(env, slot_keys, encoded, existing, cache)
            original_slots += reused
            count = len(children)
            if count > cfg['map']['maximum_candidates'] or vectors.shape != (count+2, cfg['map']['state_dim']):
                raise ValueError('Unexpected complete-candidate Q vector dimensions')
            counts.append(count)
            step = Step(state, goal, actions, children, (), 0., (), None, env.render(state))
            packed_steps.append((step, slot_keys, vectors, np.asarray(costs, dtype=np.float32)))
        if bounds is not None and not bounds[0] <= counts[0] <= bounds[1]:
            raise ValueError('Candidate quota does not match physical legal branches')
        row['initial_candidates'] = counts[0]
        if mode == 'goal_pair':
            row['augmentation']['pair_id'] = f'{task}_{ordinal}'
        group.append(dict(row=row, candidates=counts, query=physical_key(row), original_slots=original_slots,
                          snapshots=packed_steps, metric=env.reader.metric,
                          group_size=env.reader.encoder.group_size))
    return None, group


class VectorBank:
    """One append-only FP32 vector per checkpoint, feature context and Q input."""

    key_bytes = 17

    def __init__(self, path, width, count):
        self.path, self.width, self.count = path, width, count
        self.vector_file = self._open('q_vectors.f32', count*width*4)
        self.key_file = self._open('q_keys.bin', count*self.key_bytes)
        self.indices = {}
        self.key_file.seek(0)
        for index in range(count):
            self.indices[int.from_bytes(self.key_file.read(self.key_bytes), 'little')] = index

    def _open(self, name, size):
        path = self.path/name
        stream = path.open('r+b' if path.exists() else 'w+b')
        if stream.seek(0, os.SEEK_END) < size:
            raise ValueError(f'Incomplete committed vector bank: {path}')
        stream.truncate(size)
        stream.seek(size)
        return stream

    def intern(self, keys, vectors):
        indices = np.empty(len(keys), dtype=np.uint32)
        missing = []
        new_keys = bytearray()
        for position, key in enumerate(keys):
            index = self.indices.get(key)
            if index is None:
                index = self.count
                self.count += 1
                self.indices[key] = index
                missing.append(position)
                new_keys.extend(key.to_bytes(self.key_bytes, 'little'))
            indices[position] = index
        if missing:
            self.key_file.write(new_keys)
            self.vector_file.write(vectors[missing].astype('<f4', copy=False).tobytes())
        return indices

    def checkpoint(self):
        for stream in (self.key_file, self.vector_file):
            stream.flush()
            os.fsync(stream.fileno())

    def view(self):
        return np.memmap(self.path/'q_vectors.f32', mode='r', dtype='<f4', shape=(self.count, self.width))

    @property
    def bytes(self):
        return self.count*(4*self.width + self.key_bytes)


def q_best(vectors, metric, group_size):
    vectors = torch.from_numpy(vectors)
    scores = q_distance(vectors[2:], vectors[1], metric, group_size).numpy().astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite candidate Q distance')
    return set(np.flatnonzero(np.isclose(scores, scores.min(), rtol=1e-10, atol=1e-12))) if len(scores) else set()


def protected_dev(data, split_file, normalized):
    raw = (data/'dataset.json').read_bytes()
    rows = json.loads(raw)['rows']
    split = json.loads(split_file.read_text())
    if split['dataset_sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f'Split does not match {data}')
    keys, families = set(), set()
    for index in split['dev']:
        row = rows[index]
        families.add(family(row))
        allowed = set(split['dev_steps'][str(index)])
        if normalized:
            keys.update(row['relation_keys'][str(s.current)] for j, s in enumerate(load_steps(data, row))
                        if j in allowed and not s.done)
        else:
            env = StateTask(row, data/row['task'])
            keys.update(normalized_key(env, s.current, s.goal) for j, s in enumerate(load_steps(data, row))
                        if j in allowed and not s.done)
    return rows, split, keys, families


def quotas(augmentation):
    targets = {}
    for task, size in augmentation['samples_per_task'].items():
        bins = list(range(len(augmentation['blocks_candidate_bins']))) if task == 'blocks' else [None]
        unit, remainder = divmod(size, len(bins)*10)
        if remainder:
            raise ValueError('Every candidate stratum needs a multiple of ten rows')
        for bucket in bins:
            targets[task, bucket, 'general'] = 6*unit
            targets[task, bucket, 'goal_pair'] = 2*unit
            targets[task, bucket, 'off_route'] = 2*unit
    return targets


def enrich_cube_snapshots(rows, source, out, bank, namespaces, protected, queries, minimum, compress):
    """Fill a normalized coverage shortfall using states on existing exact routes."""
    cube = [row for row in rows if row['task'] == 'cube2']
    covered = {key for row in cube for key in row['snapshot_relation_keys'][:-1]}
    if len(covered) >= minimum:
        return [], [], 0
    replaced, counts = [], []
    change_bytes = 0
    decompress = zstandard.ZstdDecompressor()
    for row in cube:
        if len(covered) >= minimum:
            break
        if row['shortest_moves'] < 5 or row['augmentation']['kind'] == 'goal_pair':
            continue
        env = StateTask(row, source/'cube2')
        prefix = namespaces[namespace(row)]
        current, goal = row['start'], row['goal']
        route = [current]
        for action in row['reference_actions']:
            current = env.step(current, action)
            route.append(current)
        if current != goal:
            raise ValueError('Could not replay the exact cube witness')
        novel = []
        for current in route[1:-1]:
            key = normalized_key(env, current, goal)
            if key in covered or key in protected or physical_key(row, current) in queries:
                continue
            novel.append((current, key))
            covered.add(key)
            if len(novel) == 2 or len(covered) >= minimum:
                break
        if not novel:
            continue
        original_file = row['prepared_file']
        original = out/'trajectories'/original_file
        metric, group_size, snapshots = pickle.loads(decompress.decompress(original.read_bytes()))
        for current, relation in novel:
            actions, children, costs = zip(*env.transitions(current))
            keys, inputs = q_keys(env, prefix, [current, goal, *children], goal)
            missing = [i for i, key in enumerate(keys) if key not in bank.indices]
            vectors = np.empty((len(keys), bank.width), dtype=np.float32)
            if missing:
                vectors[missing] = env.reader.encode([inputs[i] for i in missing]).cpu().numpy()
                if not np.isfinite(vectors[missing]).all():
                    raise ValueError('Nonfinite Q vectors in exact cube witness')
            indices = bank.intern(keys, vectors)
            step = Step(current, goal, actions, children, (), 0., (), None, env.render(current))
            snapshots.append((step, indices, np.asarray(costs, dtype=np.float32)))
            row['relation_keys'][str(current)] = relation
            counts.append(len(children))
        positions = {state: i for i, state in enumerate(route)}
        snapshots.sort(key=lambda item: positions[item[0].current])
        row['snapshot_relation_keys'] = [row['relation_keys'][str(item[0].current)] for item in snapshots]
        row['snapshot_terminal'] = [item[0].done for item in snapshots]
        row['prepared_file'] = original_file.replace('.qidx.zst', '.enriched.qidx.zst')
        payload = compress.compress(pickle.dumps((metric, group_size, snapshots), protocol=5))
        (out/'trajectories'/row['prepared_file']).write_bytes(payload)
        replaced.append(original_file)
        change_bytes += len(payload)-original.stat().st_size
    bank.checkpoint()
    return replaced, counts, change_bytes


def prepare(args):
    torch.set_num_threads(1)
    cfg = read_config(args.config)
    augmentation = cfg['augmentation']
    out = args.out
    if args.resume and (out/'ready.json').exists():
        return
    out.mkdir(parents=True, exist_ok=args.resume)
    if not args.resume and shutil.disk_usage(out).free < augmentation['minimum_free_bytes']:
        raise ValueError('Insufficient storage for the compressed cache')
    targets = quotas(augmentation)
    rows, split, protected, original_dev_families = protected_dev(args.source, args.frozen_split, False)
    _, _, previous_keys, previous_dev_families = protected_dev(args.previous_data, args.previous_split, True)
    protected |= previous_keys
    excluded_families = original_dev_families | previous_dev_families
    pools = {task: [i for i in split['train'] if rows[i]['task'] == task and family(rows[i]) not in excluded_families]
             for task in augmentation['samples_per_task']}
    namespace_keys = sorted({namespace(rows[index]) for pool in pools.values() for index in pool})
    namespaces = {key: index for index, key in enumerate(namespace_keys)}
    queries = set()
    for p in [args.source/'evaluation.json', args.source/'final_evaluation/evaluation.json']:
        if p.exists():
            queries.update(physical_key(r) for r in json.loads(p.read_text()) if r['task'] in pools)
    for task in pools:
        (out/'trajectories'/task).mkdir(parents=True, exist_ok=args.resume)
        if not (out/task).is_symlink():
            (out/task).symlink_to((args.source/task).resolve(), target_is_directory=True)
    provenance = dict(config_sha256=fingerprint(cfg), source=str(args.source.resolve()),
                      frozen_split=str(args.frozen_split.resolve()), previous_split=str(args.previous_split.resolve()),
                      source_pool={t: len(p) for t, p in pools.items()}, frozen_relations=len(protected),
                      frozen_source_families=len(excluded_families), protected_queries=len(queries))
    if args.resume:
        if json.loads((out/'provenance.json').read_text()) != provenance:
            raise ValueError('Resume inputs differ from the original data generation')
    else:
        atomic_json(out/'provenance.json', provenance)

    accepted, rejected, families, selected, seen = Counter(), Counter(), Counter(), [], set()
    candidate_hist = defaultdict(Counter)
    root_relations = defaultdict(set)
    written = ordinal = bank_count = vector_slots = original_slots = 0
    journal = out/'accepted.jsonl'

    def record(key, result):
        nonlocal written, vector_slots, original_slots
        for item in result:
            row = item['row']
            selected.append(row)
            families[family(row)] += 1
            seen.add(item['query'])
            root_relations[row['task']].add(row['snapshot_relation_keys'][0])
            candidate_hist[row['task']].update(item['candidates'][:-1])
            written += item['bytes']
            vector_slots += sum(n+2 for n in item['candidates'])
            original_slots += item['original_slots']
        accepted[key] += len(result)

    if args.resume:
        with journal.open('rb+') as stream:
            while line := stream.readline():
                if not line.endswith(b'\n'):
                    stream.seek(-len(line), 1)
                    stream.truncate()
                    break
                entry = json.loads(line)
                ordinal = entry['next_ordinal']
                bank_count = entry['bank_count']
                rejected.update(entry['rejected'])
                for key, result in entry['accepted']:
                    record(tuple(key), result)

    bank = VectorBank(out, cfg['map']['state_dim'], bank_count)
    compress = zstandard.ZstdCompressor(level=1)
    began = time.time()
    with journal.open('a', encoding='utf-8') as stream, ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize,
        initargs=(args.source, rows, pools, cfg, protected, queries, namespaces)
    ) as pool:
        while any(accepted[key] < target for key, target in targets.items()):
            jobs, pending = [], Counter()
            for _ in range(args.workers*8):
                needed = [key for key, target in targets.items() if accepted[key] + pending[key] < target]
                if not needed:
                    break
                key = needed[ordinal % len(needed)]
                jobs.append((ordinal, *key))
                pending[key] += 2 if key[2] == 'goal_pair' else 1
                ordinal += 1
            batch_rejected, batch_accepted = Counter(), []
            for job, (reason, result) in zip(jobs, pool.map(build_group, jobs, chunksize=2)):
                key = job[1:]
                if result:
                    row = result[0]['row']
                    if any(item['query'] in seen for item in result):
                        reason = 'duplicate_physical_query'
                    elif families[family(row)] + len(result) > augmentation['maximum_per_family']:
                        reason = 'family_cap'
                    elif accepted[key] + len(result) > targets[key]:
                        reason = 'quota_filled'
                if reason:
                    batch_rejected[reason] += 1
                else:
                    for item in result:
                        item['snapshots'] = [(step, bank.intern(keys, vectors), costs)
                                             for step, keys, vectors, costs in item['snapshots']]
                    batch_accepted.append((key, result))
                    # Reserve before processing the next group in this batch.
                    for item in result:
                        seen.add(item['query'])
                    families[family(row)] += len(result)
                    accepted[key] += len(result)
            if batch_accepted:
                bank.checkpoint()
                view = bank.view()
                for key, result in batch_accepted:
                    if len(result) == 2:
                        best = [q_best(view[item['snapshots'][0][1]], item['metric'], item['group_size'])
                                for item in result]
                        switch = bool(all(best) and not (best[0] & best[1]))
                        for item in result:
                            item['row']['augmentation']['disjoint_q_best'] = switch
                    for item in result:
                        payload = item.pop('metric'), item.pop('group_size'), item.pop('snapshots')
                        packed = compress.compress(pickle.dumps(payload, protocol=5))
                        (out/'trajectories'/item['row']['prepared_file']).write_bytes(packed)
                        item['bytes'] = len(packed)
                    families[family(result[0]['row'])] -= len(result)
                    accepted[key] -= len(result)
                    record(key, result)
                del view
            stream.write(json.dumps(dict(next_ordinal=ordinal, bank_count=bank.count,
                                         accepted=batch_accepted, rejected=batch_rejected))+'\n')
            stream.flush()
            os.fsync(stream.fileno())
            rejected.update(batch_rejected)
            atomic_json(out/'progress.json', dict(accepted=len(selected), attempts=ordinal, bytes=written+bank.bytes,
                        unique_q_vectors=bank.count, q_vector_slots=vector_slots, matched_original_q_slots=original_slots,
                        strata={str(k): accepted[k] for k in targets}, rejected=rejected,
                        elapsed_seconds=time.time()-began))
            if written + bank.bytes > augmentation['maximum_cache_bytes'] or shutil.disk_usage(out).free < 8*2**30:
                raise ValueError('Indexed data reached the storage limit')
            if ordinal > augmentation['maximum_attempts']:
                raise ValueError('Augmentation attempt cap reached')

    selected.sort(key=lambda row: row['trajectory_id'])
    replaced, extra_cube_counts, refined_bytes = enrich_cube_snapshots(
        selected, args.source, out, bank, namespaces, protected, queries,
        augmentation['minimum_normalized_relations']['cube2'], compress)
    written += refined_bytes
    vector_slots += sum(n+2 for n in extra_cube_counts)
    candidate_hist['cube2'].update(extra_cube_counts)
    if replaced:
        atomic_json(out/'superseded_payloads.json', replaced)
    atomic_json(out/'vector_bank.json', dict(rows=bank.count, width=bank.width, namespaces=namespace_keys))
    atomic_json(out/'dataset.json', dict(rows=selected, relation_only=True))
    manifest = prepare_split(out, cfg['seed'], cfg['data']['dev_fraction'])
    atomic_json(args.split, manifest)
    eligible = [i for i in manifest['dev'] if len(manifest['dev_steps'][str(i)]) >= 2]
    by_task = Counter(row['task'] for row in selected)
    train_by_task = Counter(selected[i]['task'] for i in manifest['train'])
    eligible_dev = Counter(selected[i]['task'] for i in eligible)
    unique_relations, goals, goal_contexts = defaultdict(set), defaultdict(set), defaultdict(set)
    modes, switches = defaultdict(Counter), Counter()
    for row in selected:
        task = row['task']
        unique_relations[task].update(row['snapshot_relation_keys'][:-1])
        goals[task].add(row['goal'])
        goal_contexts[task].add(fingerprint((row.get('context'), row['goal'])))
        modes[task][row['augmentation']['kind']] += 1
        switches[task] += int(row['augmentation'].get('disjoint_q_best', False))
    for task in by_task:
        if eligible_dev[task] < augmentation['minimum_eligible_dev_per_task']:
            raise ValueError(f'Insufficient eligible development sources for {task}: {eligible_dev[task]}')
        if len(unique_relations[task]) < augmentation['minimum_normalized_relations'][task]:
            raise ValueError(f'Insufficient normalized relation coverage for {task}: {len(unique_relations[task])}')
        if switches[task]//2 < augmentation['minimum_goal_switch_pairs'][task]:
            raise ValueError(f'Insufficient disjoint Q-best goal pairs for {task}: {switches[task]//2}')
    acceptance = dict(samples=len(selected), by_task=by_task, train_by_task=train_by_task,
                      eligible_dev_by_task=eligible_dev, modes=modes, unique_physical_queries=len(seen),
                      family_count=len(families), same_state_goal_pairs={t: modes[t]['goal_pair']//2 for t in by_task},
                      disjoint_q_best_pairs={t: switches[t]//2 for t in by_task},
                      goals={t: len(goals[t]) for t in by_task}, contextual_goals={t: len(goal_contexts[t]) for t in by_task},
                      normalized_nonterminal_relations={t: len(unique_relations[t]) for t in by_task},
                      normalized_root_relations={t: len(root_relations[t]) for t in by_task},
                      nonterminal_candidate_histograms={t: dict(sorted(h.items())) for t, h in candidate_hist.items()},
                      quotas={str(k): accepted[k] for k in targets}, provenance=provenance,
                      exact_route_certified=True, frozen_dev_relations_protected=True,
                      q_vector_slots=vector_slots, unique_q_vectors=bank.count, matched_original_q_slots=original_slots,
                      additional_exact_cube_snapshots=len(extra_cube_counts),
                      bytes=written+bank.bytes, rejected=rejected,
                      label_source='adopted Qmap, computed from shared FP32 vectors; arrival from environment equality')
    atomic_json(out/'acceptance.json', acceptance)
    atomic_json(out/'ready.json', dict(samples=len(selected), relation_only=True))


def main():
    parser = argparse.ArgumentParser(__doc__)
    for option in ('config', 'source', 'frozen-split', 'previous-data', 'previous-split', 'out', 'split'):
        parser.add_argument('--'+option, required=True, type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
