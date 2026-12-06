"""A fixed coordinate map with deterministic legal moves and L-infinity labels."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.reader.memory import q_map_batch
from grounded_llm.tasks.state_graph_sft import Step


class ExerciseGraph:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as graph:
            self.points = graph["points"]
            self.offsets = graph["offsets"]
            self.children = graph["children"]
            self.names = graph["names"].tolist()
            self.actions = graph["actions"].tolist()

    def successors(self, state):
        return self.children[self.offsets[state] : self.offsets[state + 1]]

    def transitions(self, state):
        return ((self.actions[child], int(child), 1) for child in self.successors(state))

    def make_step(self, state, goal):
        children = self.successors(state)
        vectors = self.points[np.r_[state, goal, children]]
        distances = np.abs(vectors - vectors[1]).max(axis=1)
        best = np.flatnonzero(distances[2:] == distances[2:].min()) + 1 if len(children) else ()
        return Step(
            state,
            goal,
            tuple(self.actions[i] for i in children),
            tuple(children.tolist()),
            tuple(distances[2:].tolist()),
            float(distances[0]),
            tuple(map(int, best)),
            q_map_batch(torch.from_numpy(vectors)),
            self.names[state],
        )

    @staticmethod
    def state(value):
        return int(value)


@lru_cache(maxsize=24)
def open_graph(path):
    return ExerciseGraph(Path(path))


def graph_steps(directory, row):
    graph = open_graph(Path(directory) / row["exercise_graph"])
    return [graph.make_step(state, row["goal"]) for state in row["states"]]
