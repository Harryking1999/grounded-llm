"""Decode cached legal Rush Hour moves on familiar layouts with a frozen Qmap."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.reader.memory import q_map_batch
from grounded_llm.tasks.state_graph_sft import Step


@lru_cache(maxsize=32)
def scene_data(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def route_steps(root, row):
    scene = scene_data(Path(root) / row["rush_scene"])
    goal = row["states"][-1]
    result = []
    for current in row["states"]:
        neighbors = scene["children"][current]
        neighbors = neighbors[neighbors >= 0]
        vectors = scene["points"][np.r_[current, goal, neighbors]]
        scores = np.abs(vectors - vectors[1]).max(axis=1)
        actions = scene["labels"][scene["actions"][current, : len(neighbors)]]
        result.append(
            Step(
                current,
                goal,
                tuple(actions.tolist()),
                tuple(neighbors.tolist()),
                tuple(scores[2:].tolist()),
                float(scores[0]),
                tuple((np.flatnonzero(scores[2:] == scores[2:].min()) + 1).tolist()),
                q_map_batch(torch.from_numpy(vectors)),
                str(scene["boards"][current]),
            )
        )
    return result
