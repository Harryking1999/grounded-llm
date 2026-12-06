"""Complete current-plus-successor ranking on replayed real trajectory steps."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

from grounded_llm.core.qmap.model import distance as q_distance
from grounded_llm.core.reader.batching import batch_maps
from grounded_llm.core.reader.memory import MapBatch, q_map_batch
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.text import section_text

TASKS = ('blocks', 'cube2', 'puzzle8', 'path', 'bridge')
OOD_TASKS = ('token_swapping', 'rush_hour', 'game24')
MODES = ('general', 'goal_pair', 'off_route')
RECORD = np.dtype([('source', '<u4'), ('step', '<i2'), ('candidates', '<u2'),
                   ('offset', '<u8'), ('task', 'u1'), ('mode', 'u1'),
                   ('binding', '<u8'), ('query', 'V16')])


def bucket(n):
    return next(i for i, upper in enumerate((32, 96, 192, 384, 664)) if n <= upper)


def distance_groups(values, rtol=1e-7, atol=1e-8):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Ranking requires finite Q distances')
    groups = np.empty(len(values), dtype=np.int32)
    anchor, group = None, -1
    for i in np.argsort(values, kind='stable'):
        if anchor is None or not np.isclose(values[i], anchor, rtol=rtol, atol=atol):
            anchor, group = values[i], group + 1
        groups[i] = group
    return groups


@lru_cache(maxsize=8)
def prompt_texts(task, prefix_output=False, legal_action=False):
    if legal_action:
        rules = section_text('blocks', '第二阶段最近合法动作：规则').strip()
        questions = section_text('blocks', '第二阶段最近合法动作：问法').strip().splitlines()
        if len(questions) != 12:
            raise ValueError('Expected 12 legal-action prompt variants')
        return rules, questions
    if task in OOD_TASKS:
        task = 'blocks'  # The sequence prompt is task-neutral.
    rules = section_text(task, '第二阶段序列排序：前缀规则' if prefix_output else '第二阶段序列排序：规则').strip()
    questions = section_text(task, '第二阶段序列排序：前缀问法' if prefix_output else '第二阶段序列排序：问法').strip().splitlines()
    if len(questions) != 12:
        raise ValueError('Need 8 training, 2 development and 2 final-test phrasings')
    return rules, questions


def ranking_prompt(task, n, rng, partition='train', variant=None, *, output_limit=None, legal_action=False):
    rules, questions = prompt_texts(task, output_limit is not None, legal_action)
    allowed = {'train': range(8), 'dev': range(8, 10), 'test': range(10, 12)}[partition]
    question = questions[int(rng.choice(list(allowed)))] if variant is None else questions[variant]
    if legal_action:
        if output_limit != 1 or n < 1:
            raise ValueError('Nearest legal action requires at least one candidate and a single output')
        question = question.format(N=n)
        scope = f'This step has {n} legal candidates, numbered 1 through {n}.'
        example = f'Example: {int(rng.integers(1, min(4, n)+1))}'
        if rng.integers(2):
            return [dict(role='system', content=rules), dict(role='user', content=question+'\n'+scope+'\n'+example)]
        return [dict(role='system', content=rules+'\n'+example), dict(role='user', content=scope+'\n'+question)]
    count = min(output_limit, n + 1) if output_limit is not None else n + 1
    question = question.format(N=n, total=n+1, K=count)
    example_n = int(rng.integers(2, 5))
    example = ['current', *map(str, range(1, example_n+1))]
    rng.shuffle(example)
    if output_limit is not None:example=example[:min(output_limit,len(example))]
    demonstration = 'Example: ' + ' '.join(example)
    scope = f'This step has {n} legal candidates, numbered 1 through {n}.'
    if output_limit is not None:
        scope += f' Compare current and all {n} candidates. Return only the {count} closest items, in order.'
    else:
        scope += f' Include current and all {n} candidate IDs exactly once, {n+1} items in total.'
    if rng.integers(2):
        return [{'role': 'system', 'content': rules},
                {'role': 'user', 'content': question+'\n'+scope+'\n'+demonstration}]
    return [{'role': 'system', 'content': rules+'\n'+demonstration},
            {'role': 'user', 'content': scope+'\n'+question}]


def encode_ranking(tokenizer, messages, items, maximum_tokens, *, supervise_separators=False,supervise_eos=False):
    prefix = chat_ids(tokenizer, messages, add_generation_prompt=True)
    answer = ' '.join(items)
    target = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    spans = [(m.start(), m.end()) for m in re.finditer(r'current|[0-9]+', answer)]
    labels = [-100]*len(prefix)
    labels += [token if supervise_separators or any(a < end and b > start for start, end in spans) else -100
               for token, (a, b) in zip(target['input_ids'], target['offset_mapping'])]
    ids = prefix+target['input_ids']
    if supervise_eos:
        if tokenizer.eos_token_id is None:raise ValueError('Explicit sequence ending requires EOS')
        ids.append(tokenizer.eos_token_id);labels.append(tokenizer.eos_token_id)
    if len(ids) > maximum_tokens:
        raise ValueError(f'Complete ranking has {len(ids)} tokens; truncation is forbidden')
    return ids, labels, prefix


class SequenceRanks(Dataset):
    deterministic_augmentation = True

    def __init__(self, path, config, tokenizer, partition='train', subset=None):
        self.path, self.config, self.tokenizer = Path(path), config, tokenizer
        self.partition, self.epoch = partition, 0
        self.ready = json.loads((self.path/'ready.json').read_text())
        self.tasks = tuple(self.ready.get('tasks', TASKS))
        self.records = np.memmap(self.path/'records.bin', mode='r', dtype=RECORD)
        self.slots = np.memmap(self.path/'slots.u32', mode='r', dtype='<u4')
        self.indices = np.load(self.path/(partition+'.npy'), mmap_mode='r') if subset is None else np.asarray(subset, dtype=np.int64)
        bank = self.ready['base_bank']
        self.base_count = bank['rows']
        bank_path = Path(bank['path'])
        if not bank_path.is_absolute():bank_path = self.path/bank_path
        self.base_vectors = np.memmap(bank_path, mode='r', dtype='<f4', shape=(bank['rows'], bank['width']))
        self.original_ids = np.load(self.path/'original_ids.npy',mmap_mode='r') if (self.path/'original_ids.npy').exists() else None
        cohort_path = self.path/'cohorts.npy'
        self.cohorts = np.load(cohort_path, mmap_mode='r') if cohort_path.exists() else None
        self.delta_vectors = (np.memmap(self.path/'delta.f32', mode='r', dtype='<f4',
                             shape=(self.ready['delta_rows'], bank['width'])) if self.ready['delta_rows'] else None)

    def __len__(self):return len(self.indices)

    def sample(self, record_id, *, renumber=0, storage=0, prompt_variant=None, prompt_seed=None):
        padded = record_id < 0
        record_id = 0 if padded else int(record_id)
        seed_id = int(self.original_ids[record_id]) if self.original_ids is not None else record_id
        record = self.records[record_id]
        n, offset = int(record['candidates']), int(record['offset'])
        ids = np.asarray(self.slots[offset:offset+n+2])
        vectors = np.empty((n+2, self.base_vectors.shape[1]), dtype=np.float32)
        original = ids < self.base_count
        vectors[original] = self.base_vectors[ids[original]]
        if (~original).any():vectors[~original] = self.delta_vectors[ids[~original]-self.base_count]
        tensor = torch.from_numpy(vectors)
        metric = self.ready['metrics'][str(int(record['task']))]
        scores = q_distance(tensor, tensor[1], metric['metric'], metric['group_size']).numpy()
        binding = int(record['binding'])
        rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, binding & 0xffffffff, binding >> 32, renumber]))
        order = rng.permutation(n)
        vectors = vectors[np.r_[0, 1, order+2]]
        distances = scores[np.r_[0, order+2]]
        groups = distance_groups(distances)
        labels = ['current', *map(str, range(1, n+1))]
        answer_rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, seed_id, 7]))
        target = []
        for group in range(int(groups.max())+1):
            members = np.flatnonzero(groups == group)
            answer_rng.shuffle(members)
            target.extend(labels[i] for i in members)
        prompts = np.random.default_rng(np.random.SeedSequence([self.config['seed'], self.epoch, seed_id if prompt_seed is None else prompt_seed, 17]))
        task = self.tasks[int(record['task'])]
        limits=self.config.get('relations', {}).get('output_limit_by_task', {})
        # The all-five-task single-item objective carries to unseen task names.
        default_limit=1 if len(limits)>=len(TASKS) and set(limits.values())=={1} else None
        output_limit = limits.get(task,default_limit)
        legal_action = self.config.get('relations', {}).get('legal_action_first', False)
        if legal_action:
            labels = labels[1:]
            groups = groups[1:]
            target = [word for word in target if word != 'current']
        if output_limit is not None:
            if type(output_limit) is not int or output_limit < 1:
                raise ValueError('Output limit must be a positive integer')
            target = target[:output_limit]
        prompt_limit = output_limit if self.config.get('relations', {}).get('prefix_output_prompt') else None
        messages = ranking_prompt(task, n, prompts, self.partition, prompt_variant, output_limit=prompt_limit, legal_action=legal_action)
        input_limit = self.config.get('relations', {}).get('nearest_input_limit_by_task', {}).get(task)
        selected_candidates = None
        if input_limit is not None:
            if type(input_limit) is not int or input_limit < 1:
                raise ValueError('Nearest input limit must be a positive integer')
            if output_limit is None or output_limit > input_limit:
                raise ValueError('Nearest input selection must cover the requested output prefix')
            if self.config.get('relations', {}).get('candidate_comparison'):
                raise ValueError('Nearest input and specified-pair comparison are separate conditions')
            # Select the nearest candidates, retaining their original random addresses.
            # Break cutoff ties with the existing answer order so supervision is visible.
            full_target = sorted(range(1, n+1), key=lambda i: (groups[i], target.index(labels[i]) if labels[i] in target else len(labels)+i))
            selected_candidates = sorted(full_target[:input_limit])
            available = ', '.join(str(i) for i in selected_candidates)
            count = min(output_limit, n+1)
            scope = section_text(task, '第二阶段序列排序：最近候选输入').strip().format(
                N=n, M=len(selected_candidates), IDS=available, K=count)
            messages = [dict(role='system',content=section_text(task, '第二阶段序列排序：最近候选规则').strip()),
                        dict(role='user',content=scope)]
        input_ids, targets, prefix = encode_ranking(self.tokenizer, messages, target, self.config['maximum_sequence_tokens'],
                supervise_separators=self.config.get('relations',{}).get('supervise_separators',False),
                supervise_eos=self.config.get('relations',{}).get('supervise_eos',False))
        batch = q_map_batch(torch.from_numpy(vectors))
        shuffle = np.random.default_rng(np.random.SeedSequence([self.config['seed'], seed_id, 23, storage])).permutation(n+2)
        batch = MapBatch(*(getattr(batch, key)[:, shuffle] for key in ('vectors','roles','candidate_ids','valid')))
        if selected_candidates is not None:
            keep=(batch.roles!=2)|torch.isin(batch.candidate_ids,torch.tensor(selected_candidates,dtype=batch.candidate_ids.dtype))
            batch=MapBatch(*(getattr(batch,key)[keep].unsqueeze(0) for key in ('vectors','roles','candidate_ids','valid')))
        weight = 0. if padded else self.ready['weights'][str(int(record['task']))][str(bucket(n)) if task == 'blocks' else 'all']
        sample = {'map': batch, 'input_ids': input_ids, 'labels': targets, 'prefix': prefix,
                'messages': messages, 'target': target, 'groups': groups.tolist(),
                'items': labels, 'output_items': min(output_limit or len(labels), len(labels)),
                'candidate_order': order.tolist(), 'weight': weight,
                'id': seed_id, 'source': int(record['source']), 'step': int(record['step']),
                'task': task, 'mode': MODES[int(record['mode'])], 'candidates': n}
        if selected_candidates is not None:
            sample.update(input_candidates=len(selected_candidates), available_candidate_ids=selected_candidates,
                          input_selection='qmap_nearest')

        comparison = self.config.get('relations', {}).get('candidate_comparison')
        if comparison:
            selection_rng=np.random.default_rng(np.random.SeedSequence([self.config['seed'],self.epoch,seed_id,991]))
            eligible=np.arange(1,n+1)
            if n>=2:
                ordered=eligible[np.argsort(distances[eligible],kind='stable')]
                adjacent=[(int(a),int(b)) for a,b in zip(ordered[:-1],ordered[1:]) if groups[a]!=groups[b]]
                if adjacent and selection_rng.random()<.5:
                    pair=list(adjacent[int(selection_rng.integers(len(adjacent)))])
                else:pair=selection_rng.choice(eligible,2,replace=False).tolist()
            else:pair=[0,1]
            selection_rng.shuffle(pair)
            selected_items=[labels[i] for i in pair];selected_groups=groups[pair]
            target=[labels[i] for i in sorted(pair,key=lambda i:(groups[i],int(selection_rng.integers(2**31))))]
            prompt_task = 'blocks' if task in OOD_TASKS else task
            rules=section_text(prompt_task,'第二阶段候选比较：规则').strip()
            question=section_text(prompt_task,'第二阶段候选比较：问法').strip().format(A=selected_items[0],B=selected_items[1],N=n)
            messages=[dict(role='system',content=rules),dict(role='user',content=question)]
            input_ids,targets,prefix=encode_ranking(self.tokenizer,messages,target,self.config['maximum_sequence_tokens'],
                supervise_separators=self.config.get('relations',{}).get('supervise_separators',False),
                supervise_eos=self.config.get('relations',{}).get('supervise_eos',False))
            if comparison=='pair_input':
                keep=(batch.roles!=2)|torch.isin(batch.candidate_ids,torch.tensor(pair,dtype=batch.candidate_ids.dtype))
                batch=MapBatch(*(getattr(batch,key)[keep].unsqueeze(0) for key in ('vectors','roles','candidate_ids','valid')))
            elif comparison!='full_input':raise ValueError('Unknown candidate comparison condition')
            sample.update(map=batch,input_ids=input_ids,labels=targets,prefix=prefix,messages=messages,target=target,
                groups=selected_groups.tolist(),items=selected_items,output_items=2,comparison_pair=selected_items)
        if self.cohorts is not None:
            sample['cohort'] = str(self.cohorts[record_id])
        return sample

    def __getitem__(self, index):return self.sample(int(self.indices[index]))


def collate_ranks(rows, pad_token_id):
    length = max(len(row['input_ids']) for row in rows)
    ids = torch.full((len(rows), length), pad_token_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        size = len(row['input_ids']);ids[i,:size] = torch.tensor(row['input_ids'])
        labels[i,:size] = torch.tensor(row['labels']);attention[i,:size] = 1
    return batch_maps([SimpleNamespace(map_batch=row['map']) for row in rows]), {
        'input_ids': ids, 'labels': labels, 'attention_mask': attention,
        'sample_weights': torch.tensor([row['weight'] for row in rows], dtype=torch.float32),
        '_loss_weight': torch.tensor(len(rows))}


def ranking_scores(text, items, groups, output_limit=None):
    output = text.strip().split()
    if output_limit is not None and output_limit < len(items):
        k = output_limit
        valid = len(output) == k and len(set(output)) == k and set(output) <= set(items)
        if not valid:
            return dict(valid=False, eligible=len(set(groups)) > 1, first_hit=0.,
                        pair_accuracy=0., whole_correct=0., current_pair_accuracy=0., topk_membership=0.)
        selected = [items.index(item) for item in output]
        selected_groups = [groups[i] for i in selected]
        cutoff = sorted(groups)[k-1]
        required = {items[i] for i, group in enumerate(groups) if group < cutoff}
        membership = required <= set(output) and max(selected_groups) <= cutoff
        pairs = [(a, b) for a in range(k) for b in range(a+1, k) if selected_groups[a] != selected_groups[b]]
        current = [(a, b) for a, b in pairs if output[a] == 'current' or output[b] == 'current']
        accuracy = lambda pairs: sum(selected_groups[a] < selected_groups[b] for a,b in pairs)/len(pairs) if pairs else None
        return dict(valid=True, eligible=len(set(groups)) > 1, first_hit=float(selected_groups[0] == min(groups)),
                    pair_accuracy=accuracy(pairs), whole_correct=float(membership and selected_groups == sorted(selected_groups)),
                    current_pair_accuracy=accuracy(current), topk_membership=float(membership))
    valid = len(output) == len(items) and len(set(output)) == len(items) and set(output) == set(items)
    strict = [(a,b) for a in range(len(items)) for b in range(len(items)) if groups[a] < groups[b]]
    eligible = bool(strict)
    if not valid:
        return dict(valid=False, eligible=eligible, first_hit=0., pair_accuracy=0., whole_correct=0., current_pair_accuracy=0.)
    positions = {item:i for i,item in enumerate(output)}
    correct = [positions[items[a]] < positions[items[b]] for a,b in strict]
    current = [c for c,(a,b) in zip(correct,strict) if items[a] == 'current' or items[b] == 'current']
    return dict(valid=True, eligible=eligible, first_hit=float(groups[items.index(output[0])] == min(groups)),
                pair_accuracy=sum(correct)/len(correct) if correct else None,
                whole_correct=float(all(correct)),
                current_pair_accuracy=sum(current)/len(current) if current else None)
