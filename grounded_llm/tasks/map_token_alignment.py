"""Mix all existing ranking rows with goal-match questions from the training split."""

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from grounded_llm.core.reader.numbering import numbered_step
from grounded_llm.core.sft.text import chat_ids
from grounded_llm.tasks.map_relations import RelationRoutes, storage_shuffle


class ArrivalQuestions:
    def __init__(self, path, config, tokenizer, partition):
        path = Path(path)
        split = json.loads((path / "split.json").read_text())
        self.routes = RelationRoutes(path, split, partition, "alignment", config, tokenizer)
        self.tokenizer = tokenizer
        self.partition = partition
        self.seed = config["seed"]

    def sample(self, index, epoch=0):
        # Each adjacent pair uses the same route and phrasing, once for either label.
        rng = np.random.default_rng([self.seed, epoch, index // 2, 43])
        source = self.routes.indices[int(rng.integers(len(self.routes)))]
        task = self.routes.rows[source]["task"]
        steps = self.routes.steps(source)
        reached = bool(index % 2)
        eligible = [s for s in steps if bool(s.done) == reached]
        if not eligible:
            raise ValueError(f"Trajectory {source} lacks an arrival class")
        step = eligible[int(rng.integers(len(eligible)))]
        step = numbered_step(step, rng.permutation(len(step.candidate_actions)).tolist())
        step, _ = storage_shuffle(step, rng)
        templates = self.routes.templates(task, "arrival")
        variant = int(rng.integers(3)) if self.partition == "train" else 3
        messages = [
            dict(role="system", content=self.routes.answer_instruction(task)),
            dict(role="user", content=templates[variant]),
        ]
        prefix = chat_ids(self.tokenizer, messages, add_generation_prompt=True)
        answer = "Yes" if reached else "No"
        target = self.tokenizer.encode(answer, add_special_tokens=False) + [
            self.tokenizer.eos_token_id
        ]
        return dict(
            map=step.map_batch,
            input_ids=prefix + target,
            labels=[-100] * len(prefix) + target,
            prefix=prefix,
            answer=answer,
            weight=1.0,
            task=task,
            source=source,
        )


class MapTokenAlignment(Dataset):
    deterministic_augmentation = True

    def __init__(self, rankings, arrivals):
        self.rankings, self.arrivals = rankings, arrivals
        if len(rankings) % 3:
            raise ValueError("Matched alignment expects three ranking rows per arrival row")

    @property
    def epoch(self):
        return self.rankings.epoch

    @epoch.setter
    def epoch(self, value):
        self.rankings.epoch = value

    def __len__(self):
        return len(self.rankings) // 3 * 4

    def __getitem__(self, index):
        group, kind = divmod(index, 4)
        return (
            self.arrivals.sample(group, self.epoch)
            if kind == 3
            else self.rankings[3 * group + kind]
        )
