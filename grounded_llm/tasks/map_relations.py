"""Relation questions derived from prepared, legal task trajectories."""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import zip_longest
import hashlib
import pickle
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from grounded_llm.core.reader.batching import batch_maps, collate_examples
from grounded_llm.core.qmap.model import distance as q_distance
from grounded_llm.core.reader.memory import MapBatch, q_map_batch
from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.core.sft.transcript import EncodedTrajectory
from grounded_llm.tasks.text import section_text


FIELDS = ('vectors', 'roles', 'candidate_ids', 'valid')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def state_key(row, step):
    if 'relation_keys' in row:
        return row['relation_keys'][str(step.current)]
    return fingerprint((row['task'], row.get('variant'), row.get('context'), step.current, step.goal))


def load_steps(path, row):
    if row.get("certified_step_cache"):
        from .execution_format import read_certified_steps
        return read_certified_steps(Path(path) / 'trajectories' / row['prepared_file'])
    if "rush_scene" in row:
        from .rush_hour.scoped_routes import route_steps
        return route_steps(Path(path).parent, row)
    if "exercise_graph" in row:
        from .exercise_graph import graph_steps
        return graph_steps(Path(path).parent, row)
    overrides = vector_overrides(Path(path).resolve())
    if overrides is not None:
        from .unified_relations import load_unified_steps
        return load_unified_steps(path, row, overrides)
    source = Path(path)/'trajectories'/row['prepared_file']
    if source.name.endswith('.qidx.zst'):
        import zstandard
        bank = relation_vector_bank(Path(path).resolve())
        metric, group_size, snapshots = pickle.loads(zstandard.ZstdDecompressor().decompress(source.read_bytes()))
        steps = []
        for step, indices, costs in snapshots:
            vectors = torch.from_numpy(bank[indices])
            scores = q_distance(vectors, vectors[1], metric, group_size).numpy()
            totals = costs + scores[2:]
            minimal = np.flatnonzero(np.isclose(totals, totals.min())) + 1 if len(totals) else ()
            steps.append(replace(step, map_batch=q_map_batch(vectors), current_map_distance=float(scores[0]),
                                 candidate_map_distances=tuple(map(float, scores[2:])),
                                 map_minimal_candidates=tuple(map(int, minimal))))
        return steps
    return torch.load(source, map_location='cpu', weights_only=False)['map']['steps']


@lru_cache(maxsize=8)
def vector_overrides(path):
    manifest = path/'vector_overrides.json'
    return json.loads(manifest.read_text()) if manifest.is_file() else None


@lru_cache(maxsize=4)
def relation_vector_bank(path):
    spec = json.loads((path/'vector_bank.json').read_text())
    return np.memmap(path/'q_vectors.f32', mode='r', dtype='<f4', shape=(spec['rows'], spec['width']))


def split_step_keys(path, row):
    if 'snapshot_relation_keys' in row:
        return zip(row['snapshot_relation_keys'], row['snapshot_terminal'])
    return ((state_key(row, step), step.done) for step in load_steps(path, row))


def prepare_split(path, seed, dev_fraction, limit_per_task=None):
    """Keep source/query groups together; exclude repeated nonterminal dev states."""
    raw = (Path(path)/'dataset.json').read_bytes()
    rows = json.loads(raw)['rows']
    selected, counts = [], {}
    for index, row in enumerate(rows):
        task = row['task']
        if limit_per_task is None or counts.get(task, 0) < limit_per_task:
            selected.append(index)
            counts[task] = counts.get(task, 0) + 1
    parents = {i: i for i in selected}
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i in selected:
        row = rows[i]
        keys = [('query', fingerprint((row['task'], row.get('variant'), row.get('context'),
                                       row.get('start', row.get('initial')), row['goal'])))]
        if row.get('source_trajectory'):
            keys.append(('source', row['task'], row['source_trajectory']))
        for key in keys:
            if key in seen:parents[root(i)] = root(seen[key])
            seen[key] = i
    groups = {}
    for i in selected:groups.setdefault((rows[i]['task'], root(i)), []).append(i)
    rng = np.random.default_rng(seed)
    dev = set()
    for task in counts:
        task_groups = [v for (name, _), v in groups.items() if name == task]
        rng.shuffle(task_groups)
        n = max(1, round(len(task_groups)*dev_fraction)) if len(task_groups) > 1 else 0
        dev.update(i for group in task_groups[:n] for i in group)
    train = [i for i in selected if i not in dev]
    train_states = set()
    for i in train:
        train_states.update(key for key, _ in split_step_keys(path, rows[i]))
    allowed, shared_terminal, excluded = {}, 0, 0
    for i in sorted(dev):
        allowed[str(i)] = []
        for j, (key, terminal) in enumerate(split_step_keys(path, rows[i])):
            repeated = key in train_states
            if repeated and not terminal:
                excluded += 1
            else:
                allowed[str(i)].append(j)
                shared_terminal += int(repeated and terminal)
    return dict(version=1, dataset_sha256=hashlib.sha256(raw).hexdigest(), seed=seed,
                train=train, dev=sorted(dev), dev_steps=allowed, tasks=counts,
                excluded_repeated_dev_nonterminal_states=excluded,
                shared_dev_terminal_states=shared_terminal,
                limit_per_task=limit_per_task)


def storage_shuffle(step, rng):
    order = rng.permutation(step.map_batch.vectors.shape[1]).tolist()
    batch = MapBatch(*(getattr(step.map_batch, field)[:, order] for field in FIELDS))
    return replace(step, map_batch=batch), order


def arrival_map(step):
    batch = MapBatch(*(getattr(step.map_batch, name)[:, :2] for name in FIELDS))
    return replace(step, map_batch=batch, candidate_actions=(), candidate_destinations=(),
                   candidate_map_distances=(), map_minimal_candidates=())


def strict_pairs(distances):
    values = np.asarray(distances, dtype=np.float64)
    return np.argwhere(np.isfinite(values[:, None]) & np.isfinite(values[None, :])
                       & (values[:, None] < values[None, :])
                       & ~np.isclose(values[:, None], values[None, :], rtol=1e-10, atol=1e-12))


def abstraction_item(step, rng):
    step = numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist())
    distances = torch.tensor([step.current_map_distance, float('nan'), *step.candidate_map_distances],
                             dtype=torch.float64)
    step, order = storage_shuffle(step, rng)
    return step, distances[order], float(step.done)


def best_runner_up(values, rng):
    """Pick two candidates across the first strict distance boundary."""
    distances = np.asarray(values, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(distances))
    if not len(finite):
        return None
    best = distances[finite].min()
    tied = np.isclose(distances[finite], best, rtol=1e-10, atol=1e-12)
    others = finite[~tied]
    if not len(others):
        return None
    second = distances[others].min()
    winners = finite[distances[finite] == best]
    return float(second - best), (int(rng.choice(winners)), int(rng.choice(others[distances[others] == second])))


@dataclass
class Question:
    task: str
    kind: str
    prompt: str
    answer: bool
    step: object
    encoded: EncodedTrajectory


class RelationRoutes(Dataset):
    """An alignment item is an indivisible, opposite-answer pair."""
    deterministic_augmentation = True

    def __init__(self, path, manifest, split, stage, config, tokenizer=None, heldout_prompt=False):
        self.path = Path(path)
        raw = (self.path/'dataset.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest['dataset_sha256']:
            raise ValueError('Relation split belongs to a different prepared dataset')
        self.rows = json.loads(raw)['rows']
        self.indices = manifest[split]
        self.allowed = manifest.get('dev_steps', {}) if split == 'dev' else {}
        self.indices = [i for i in self.indices if str(i) not in self.allowed or len(self.allowed[str(i)]) >= 2]
        by_task = {}
        for i in self.indices:by_task.setdefault(self.rows[i]['task'], []).append(i)
        self.indices = [i for group in zip_longest(*by_task.values()) for i in group if i is not None]
        self.stage, self.config, self.tokenizer = stage, config, tokenizer
        self.epoch = 0
        self.heldout_prompt = heldout_prompt
        if tokenizer is not None:
            self.answers = {answer: tokenizer.encode(answer, add_special_tokens=False) for answer in ('Yes','No')}
            if any(len(ids) != 1 for ids in self.answers.values()):
                raise ValueError('This relation recipe requires single-token Yes and No answers')

    def __len__(self):return len(self.indices)

    @lru_cache(maxsize=32)
    def steps(self, source):
        steps = load_steps(self.path, self.rows[source])
        allowed = self.allowed.get(str(source), range(len(steps)))
        return [steps[i] for i in allowed]

    @lru_cache(maxsize=None)
    def templates(self, task, kind):
        heading = '地图关系问答：' + ('到达' if kind == 'arrival' else '远近')
        return section_text(task, heading).splitlines()

    @lru_cache(maxsize=None)
    def answer_instruction(self, task):
        return section_text(task, '地图关系问答：回答格式')

    def question(self, task, kind, prompt, answer, step, rng):
        step, _ = storage_shuffle(step, rng)
        messages = [{'role': 'system', 'content': self.answer_instruction(task)},
                    {'role': 'user', 'content': prompt}]
        prefix = chat_ids(self.tokenizer, messages, add_generation_prompt=True)
        target = self.answers['Yes' if answer else 'No']
        encoded = EncodedTrajectory(prefix+target, [-100]*len(prefix)+target,
                                    [0]*(len(prefix)+len(target)), len(target))
        return Question(task, kind, prompt, bool(answer), step, encoded)

    def renumber_question(self, question, rng):
        """Rename candidate references and bindings together, preserving the answer."""
        step = question.step
        batch = step.map_batch
        address = torch.where(batch.roles[0] == 2, batch.candidate_ids[0]+1, batch.roles[0])
        canonical = address.argsort().tolist()
        step = replace(step, map_batch=MapBatch(*(getattr(batch, name)[:, canonical] for name in FIELDS)))
        order = rng.permutation(len(step.candidate_actions)).tolist()
        old_to_new = {old+1:new+1 for new, old in enumerate(order)}
        prompt = re.sub(r'candidate (\d+)', lambda match: f'candidate {old_to_new[int(match[1])]}', question.prompt)
        return self.question(question.task, question.kind, prompt, question.answer,
                             numbered_step(step, order), rng)

    def __getitem__(self, index):
        source = self.indices[index]
        row, steps = self.rows[source], self.steps(source)
        rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, source]))
        if self.stage == 'abstraction':
            positive = [s for s in steps if s.done]
            negative = [s for s in steps if not s.done]
            pool = (positive if (index+self.epoch)%2 else negative) or steps
            step = pool[int(rng.integers(len(pool))) ]
            return abstraction_item(step, rng)
        kinds = self.config['relations']['kind_cycle']
        kind = kinds[(index+self.epoch) % len(kinds)]
        template_indices = self.config['relations']['heldout_prompt_indices' if self.heldout_prompt else 'train_prompt_indices']
        template_index = int(rng.choice(template_indices))
        nonterminal = [s for s in steps if not s.done]
        rng.shuffle(nonterminal)
        selected = None
        if kind in ('candidate', 'current'):
            for step in nonterminal:
                step = numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist())
                values = step.candidate_map_distances if kind == 'candidate' else (step.current_map_distance, *step.candidate_map_distances)
                pairs = strict_pairs(values)
                if kind == 'current':pairs = pairs[(pairs == 0).any(axis=1)]
                if len(pairs):
                    selected = step, pairs[int(rng.integers(len(pairs)))].tolist()
                    break
        if selected is None:
            positive = [s for s in steps if s.done]
            if not positive or not nonterminal:
                raise ValueError(f'No arrival pair for source {source}; dev states may all overlap training')
            kind = 'arrival' if kind == 'arrival' else f'arrival_fallback_from_{kind}'
            return self.arrival_pair(row['task'], kind, template_index, positive[0], nonterminal[0], rng)
        step, (a, b) = selected
        return self.comparison_pair(row['task'], kind, template_index, step, a, b, rng)

    def arrival_pair(self, task, kind, template_index, reached, live, rng):
        prompt = self.templates(task, 'arrival')[template_index]
        pair = [(arrival_map(reached), True), (arrival_map(live), False)]
        rng.shuffle(pair)
        return [self.question(task, kind, prompt, answer, step, rng) for step, answer in pair]

    def comparison_pair(self, task, kind, template_index, step, a, b, rng):
        if rng.integers(2):a, b = b, a
        if kind in ('candidate', 'candidate_hard'):
            prompt = self.templates(task, kind)[template_index].format(left=f'candidate {a+1}', right=f'candidate {b+1}')
            order = list(range(len(step.candidate_actions)))
            order[a], order[b] = order[b], order[a]
            answer = step.candidate_map_distances[a] < step.candidate_map_distances[b]
            return [self.question(task, kind, prompt, answer, step, rng),
                    self.question(task, kind, prompt, not answer, numbered_step(step, order), rng)]
        names = lambda i: 'current' if i == 0 else f'candidate {i}'
        values = (step.current_map_distance, *step.candidate_map_distances)
        return [self.question(task, 'current_direction',
                    self.templates(task, kind)[template_index].format(left=names(i), right=names(j)),
                    values[i] < values[j], step, rng) for i,j in ((a,b),(b,a))]


class WideAlignmentRoutes(RelationRoutes):
    """Generate balanced question pairs from shared maps and frozen source splits."""

    def __init__(self, *args, training_bundles=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.training_bundles = training_bundles
        by_pair = {}
        for source in self.indices:
            spec = self.rows[source].get('augmentation', {})
            if spec.get('disjoint_q_best') and (not self.allowed or 0 in self.allowed[str(source)]):
                by_pair.setdefault(spec['pair_id'], []).append(source)
        self.partners = {min(pair): max(pair) for pair in by_pair.values() if len(pair) == 2}
        if not training_bundles:
            groups = {}
            for source in self.indices:
                row = self.rows[source]
                mode = 'goal_switch' if source in self.partners else row.get('augmentation', {}).get('kind', 'general')
                groups.setdefault((row['task'], mode), []).append(source)
            rng = np.random.default_rng(self.config['seed'])
            for sources in groups.values():
                rng.shuffle(sources)
            self.indices = [i for group in zip_longest(*groups.values()) for i in group if i is not None]

    def goal_switch(self, task, first, second, template, rng):
        if (first.current != second.current or first.goal == second.goal or first.done or second.done
                or first.candidate_actions != second.candidate_actions
                or first.candidate_destinations != second.candidate_destinations):
            raise ValueError('A goal switch must share the current state and legal successors')
        x, y = (np.asarray(s.candidate_map_distances, dtype=np.float64) for s in (first, second))
        a = np.flatnonzero(np.isclose(x, x.min(), rtol=1e-10, atol=1e-12))
        b = np.flatnonzero(np.isclose(y, y.min(), rtol=1e-10, atol=1e-12))
        if np.intersect1d(a, b).size:
            raise ValueError('Registered goal switch must have disjoint closest candidates')
        order = rng.permutation(len(x)).tolist()
        left, right = order.index(rng.choice(a)), order.index(rng.choice(b))
        if rng.integers(2):
            left, right = right, left
        prompt = self.templates(task, 'candidate')[template].format(left=f'candidate {left+1}', right=f'candidate {right+1}')
        answers = [values[order[left]] < values[order[right]] for values in (x, y)]
        if answers[0] == answers[1]:
            raise ValueError('Goal switch must flip the answer')
        return [self.question(task, 'goal_switch', prompt, answer, numbered_step(step, order), rng)
                for step, answer in zip((first, second), answers)]

    def comparisons(self, task, live, family, template, rng, root_first):
        indices = rng.permutation(len(live)).tolist()
        if root_first:
            indices.remove(0)
            indices.insert(0, 0)
        for kind in (family, 'current' if family != 'current' else 'candidate_hard'):
            for index in indices:
                step = live[index]
                values = np.asarray(step.candidate_map_distances, dtype=np.float64)
                if kind == 'current':
                    current = step.current_map_distance
                    eligible = np.flatnonzero(np.isfinite(values) & ~np.isclose(values, current, rtol=1e-10, atol=1e-12))
                    pair = (0, 1+int(rng.choice(eligible))) if len(eligible) and np.isfinite(current) else None
                else:
                    result = best_runner_up(values, rng)
                    pair = result[1] if result else None
                    if kind == 'candidate' and pair:
                        for _ in range(8):
                            a, b = rng.choice(len(values), 2, replace=False)
                            if np.isfinite(values[[a, b]]).all() and not np.isclose(values[a], values[b], rtol=1e-10, atol=1e-12):
                                pair = int(a), int(b)
                                break
                if pair is not None:
                    order = rng.permutation(len(values)).tolist()
                    numbered = numbered_step(step, order)
                    if kind == 'current':
                        a, b = 0, order.index(pair[1]-1)+1
                    else:
                        a, b = (order.index(x) for x in pair)
                    return self.comparison_pair(task, kind, template, numbered, a, b, rng)
        return None

    @lru_cache(maxsize=4)
    def pair_budget(self, size):
        extra = sum(source in self.partners for source in self.indices)
        pairs = 2*size + extra
        arrival = round(pairs * (1 - self.config['relations']['comparison_share']))
        stride = 8191
        while math.gcd(stride, size) != 1:
            stride += 1
        return pairs, arrival, stride

    def __getitem__(self, index):
        source = self.indices[index]
        row = self.rows[source]
        task = row['task']
        mode = row.get('augmentation', {}).get('kind')
        rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, source]))
        steps = self.steps(source)
        terminal = next(step for step in steps if step.done)
        live = [step for step in steps if not step.done]
        closest = min(live, key=lambda step: step.current_map_distance)
        template_key = 'heldout_prompt_indices' if self.heldout_prompt else 'train_prompt_indices'
        template = int(rng.choice(self.config['relations'][template_key]))
        goal_pair = None
        if source in self.partners:
            goal_pair = self.goal_switch(task, steps[0], self.steps(self.partners[source])[0], template, rng)
            if not self.training_bundles:
                return goal_pair
        use_root = mode in ('off_route', 'goal_pair') and str(live[0].current) == str(row['start'])
        negative = live[0] if use_root and (source + self.epoch) % 2 else closest
        def arrival():
            return self.arrival_pair(task, 'arrival', template, terminal, negative, rng)
        kinds = ('candidate_hard', 'candidate', 'current') if self.training_bundles else ('candidate_hard', 'candidate', 'current', 'arrival')
        family = kinds[(source + self.epoch) % len(kinds)]
        if family == 'arrival':
            return arrival()
        comparison = self.comparisons(task, live, family, template, rng, use_root)
        if not self.training_bundles:
            return comparison or arrival()
        if 'comparison_share' in self.config['relations']:
            size = len(self.indices)
            _, arrival_quota, stride = self.pair_budget(size)
            position = (index*stride + self.epoch*(size//10+1)) % size
            if position < arrival_quota:
                second = arrival()
            else:
                next_family = kinds[(source + self.epoch + 1) % len(kinds)]
                second = self.comparisons(task, live, next_family, template, rng, use_root) or arrival()
            return [pair for pair in (comparison or arrival(), second, goal_pair) if pair is not None]
        return [pair for pair in (arrival(), comparison, goal_pair) if pair is not None]


class TrainingRelationRoutes(RelationRoutes):
    """One loader item contains several observations from one source trajectory."""

    def __getitem__(self, index):
        source = self.indices[index]
        rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, source]))
        steps = self.steps(source)
        terminal = next(step for step in steps if step.done)
        live = [step for step in steps if not step.done]
        finite = [i for i, step in enumerate(live) if np.isfinite(step.current_map_distance)]
        nearest = min(rng.permutation(finite), key=lambda i: live[i].current_map_distance) if finite else len(live)-1
        recipe = self.config['relations']['trajectory_sampling']
        if self.stage == 'abstraction':
            sampling = recipe.get('nonterminal_selection', 'nearest_and_stratified')
            if sampling in ('uniform', 'uniform_with_replacement'):
                count = min(len(live), 1 + recipe['other_nonterminal_snapshots'])
                selected = [terminal, *[live[int(i)] for i in rng.choice(
                    len(live), count, replace=sampling=='uniform_with_replacement')]]
                return [abstraction_item(step, rng) for step in selected]
            if sampling != 'nearest_and_stratified':
                raise ValueError('Unknown nonterminal snapshot sampling')
            remaining = [i for i in range(len(live)) if i != nearest]
            count = min(len(remaining), recipe['other_nonterminal_snapshots'])
            selected = [terminal, live[nearest]]
            if count:
                for segment in np.array_split(remaining, count):
                    selected.append(live[rng.choice(segment)])
            return [abstraction_item(step, rng) for step in selected]

        task = self.rows[source]['task']
        templates = self.config['relations']['train_prompt_indices']
        def template():
            return int(rng.choice(templates))
        if 'comparison_states' in recipe:
            return self.alignment_questions(task, live, terminal, nearest, recipe, rng)

        arrival_kind = 'arrival_near' if finite else 'arrival'
        pairs = [self.arrival_pair(task, arrival_kind, template(), terminal, live[nearest], rng)]
        used = {nearest}
        candidate_pairs = {}
        # Shuffle IDs once per snapshot before deriving any question or difficulty label.
        maps = [numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist()) for step in live]
        for kind in recipe['comparison_slots']:
            positions = rng.permutation(len(maps)).tolist()
            positions.sort(key=lambda i: i in used)
            if kind == 'candidate_hard':
                choices = []
                for i in positions:
                    result = best_runner_up(maps[i].candidate_map_distances, rng)
                    if result:
                        gap, (a, b) = result
                        choices.append((i in used, gap, i, a, b))
                if not choices:
                    continue
                _, _, i, a, b = min(choices, key=lambda choice: choice[:2])
            else:
                for i in positions:
                    step = maps[i]
                    distances = step.candidate_map_distances
                    if kind == 'current':
                        distances = (step.current_map_distance, *distances)
                    eligible = strict_pairs(distances)
                    if kind == 'current':
                        eligible = eligible[(eligible == 0).any(axis=1)]
                    elif i in candidate_pairs:
                        eligible = eligible[(eligible != candidate_pairs[i]).any(axis=1)]
                    if len(eligible):
                        a, b = eligible[rng.integers(len(eligible))]
                        break
                else:
                    continue
            pairs.append(self.comparison_pair(task, kind, template(), maps[i], int(a), int(b), rng))
            if kind.startswith('candidate'):
                candidate_pairs[i] = (a, b)
            used.add(i)
        return pairs

    def alignment_questions(self, task, live, terminal, nearest, recipe, rng):
        """Single arrival judgements and matched distance questions share one trajectory."""
        templates = self.config['relations']['train_prompt_indices']
        # The same wording spans positive and negative examples to avoid a label cue.
        prompt = self.templates(task, 'arrival')[rng.choice(templates)]
        groups = [[self.question(task, 'arrival', prompt, True, arrival_map(terminal), rng)]]
        remaining = [i for i in range(len(live)) if i != nearest]
        n_extra = min(len(remaining), recipe['arrival_negatives'] - 1)
        negatives = [nearest, *rng.choice(remaining, size=n_extra, replace=False).tolist()]
        for i in negatives:
            groups.append([self.question(task, 'arrival', prompt, False, arrival_map(live[i]), rng)])
        # A single-step route has only one physical negative. Ask it once more
        # with a different training wording.
        if len(negatives) == 1:
            variants = [p for p in [self.templates(task, 'arrival')[j] for j in templates] if p != prompt]
            alternate = variants[rng.integers(len(variants))] if variants else prompt
            groups.append([self.question(task, 'arrival', alternate, False, arrival_map(live[nearest]), rng)])

        count = min(len(live), recipe['comparison_states'])
        for segment in np.array_split(np.arange(len(live)), count):
            for position in rng.permutation(segment):
                step = live[position]
                step = numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist())
                relations = sample_comparisons(step, recipe['comparisons_per_state'], rng)
                if relations:
                    for kind, a, b in relations:
                        groups.append(self.comparison_pair(task, kind, int(rng.choice(templates)), step, a, b, rng))
                    break
        rng.shuffle(groups)
        return groups


def sample_comparisons(step, limit, rng):
    """Choose distinct physical comparisons; index zero denotes current."""
    values = np.asarray((step.current_map_distance, *step.candidate_map_distances))
    pairs = strict_pairs(values)
    if not len(pairs):
        return []
    available = np.ones(len(pairs), dtype=bool)
    candidate = (pairs != 0).all(axis=1)
    gaps = values[pairs[:, 1]] - values[pairs[:, 0]]
    result = []

    def take(mask, *, closest=False, hard=False):
        eligible = np.flatnonzero(available & mask)
        if not len(eligible) or len(result) >= limit:
            return
        if closest:
            eligible = eligible[gaps[eligible] == gaps[eligible].min()]
        index = rng.choice(eligible)
        a, b = pairs[index]
        if candidate[index]:
            result.append(('candidate_hard' if hard else 'candidate', int(a-1), int(b-1)))
        else:
            result.append(('current', int(a), int(b)))
        available[index] = False

    if candidate.any():
        best = values[pairs[candidate, 0]].min()
        take(candidate & (values[pairs[:, 0]] == best), closest=True, hard=True)
    take(~candidate)
    take(candidate, closest=True, hard=True)
    while available.any() and len(result) < limit:
        take(available)
    return result


def collate_trajectories(bundles, collate):
    return collate([sample for bundle in bundles for sample in bundle])


def collate_abstraction(rows):
    steps, distances, reached = zip(*rows)
    return batch_maps(list(steps)), dict(
        distances=pad_sequence(distances, batch_first=True, padding_value=float('nan')),
        reached=torch.tensor(reached), _loss_weight=torch.tensor(len(rows)))


def collate_alignment(rows, pad_token_id):
    return collate_examples([(q.encoded, [q.step]) for pair in rows for q in pair], pad_token_id)
