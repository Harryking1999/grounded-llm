"""Rebuild the Exercise2 pipeline using the adopted reference geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from grounded_llm.artifacts import read_json
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.map_relations import load_steps
from grounded_llm.tasks.unified_relations import matched_step
from .exercise_data import prepare
from .exercise_density import geometry, prepare as dense
from .exercise_hard import augment
from .exercise_horizons import prepare as match_horizons
from .release_data import bind_row, release_registry


class ReleaseFrames:
    def __init__(self, index, selected, environment, registry, workers):
        dataset = selected/"dataset.json"
        with np.load(index, allow_pickle=False) as packed:
            if hashlib.sha256(dataset.read_bytes()).hexdigest() != str(packed["dataset_sha256"]):
                raise ValueError("Original ranking indices and physical rows differ")
            self.records = np.rec.fromarrays([packed[name] for name in ("source","step","candidates")],
                                              names=("source","step","candidates"))
            _, self.unique_ids = np.unique(packed["original_ids"], return_index=True)
        self.ids = np.arange(len(self.records))
        self.rows = read_json(dataset)["rows"]
        self.selected = selected
        self.environment = environment
        self.registry = registry
        self.workers = workers

    @lru_cache(maxsize=16)
    def physical(self, source):
        row = self.rows[source]
        if row["task"] != "blocks" or row["physical_map_id"] != "blocks_primary":
            raise ValueError("Exercise2 high-degree anchors must come from the reference Blocks map")
        bound = bind_row(dict(row, evaluation_map="blocks_primary", trajectory_id=str(source)),
                         self.registry, self.environment)
        return bound, load_steps(self.selected, bound)

    def vectors(self, index):
        source, step, n = self.records[index]
        bound, steps = self.physical(int(source))
        frame = matched_step(steps[int(step)], bound, self.registry).map_batch.vectors[0].numpy()
        if len(frame) != int(n) + 2:
            raise ValueError("A reference frame changed its physical candidate list")
        return frame

    def measure(self, indices):
        with ProcessPoolExecutor(self.workers, initializer=set_measure_source, initargs=(self,)) as pool:
            yield from pool.map(measure, indices, chunksize=32)


def set_measure_source(frames):
    global FRAMES
    FRAMES = frames
    torch.set_num_threads(1)


def measure(index):
    return geometry(FRAMES.vectors(index))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("index","selected","environment","release","calibrated","hard","out","profile","matrix"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    registry = release_registry(a.release)
    profile = read_json(a.profile/"profiles.json")
    if profile["release"] != registry["version"] or set(profile["trajectory_lengths"]) != {
        "blocks", "bridge", "cube2", "path"
    }:
        raise ValueError("Exercise2 calibration does not use the approved four-task release")
    if len(read_json(a.calibrated/"graph_audit.json")) != 144:
        raise ValueError("Expected the 144 calibrated predecessor graphs")
    frames = ReleaseFrames(a.index, a.selected, a.environment, registry, a.workers)
    settings = read_config(f"{a.matrix}#exercise_hard")["generation"]
    scope = read_config(f"{a.matrix}#exercise_density")
    if not (a.hard/"graph_audit.json").is_file():
        augment(a.selected, a.calibrated, a.hard, a.profile, settings, frames)
    if not (a.hard/"dataset_ready.json").is_file():
        prepare(a.hard, scope["exposures"], scope["seed"], 1250)
    if not (a.hard/"stage3/horizon_coverage.json").is_file():
        match_horizons(a.hard, None, a.calibrated/"stage3", 20261126,
                       reference_lengths=profile["trajectory_lengths"], profile=a.profile)
    # Keep the original Stage 1 mix and preserve the predecessor for Stage 2/3.
    dense(a.selected, a.hard, a.out, a.matrix, scope, frames)
    atomic_json(a.out/"release_source.json", dict(release=registry["version"],
                geometry=str(a.profile), dense_index=str(a.index),
                predecessor=str(a.hard), exposures=scope["exposures"]))


if __name__ == "__main__":
    main()
