"""Re-encode and check the existing six-task teacher trajectories under the frozen release."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path

import numpy as np
import torch
import zstandard

from grounded_llm.artifacts import read_json
from grounded_llm.core.files import atomic_json
from grounded_llm.tasks.execution_format import read_certified_steps
from grounded_llm.tasks.sequence_ranking import distance_groups
from grounded_llm.tasks.unified_relations import map_key, matched_step
from .release_data import bind_row, release_registry


def initialize(source, output, environment, registry, audit_teacher):
    global SOURCE, OUTPUT, ENVIRONMENT, REGISTRY, AUDIT_TEACHER
    SOURCE, OUTPUT, ENVIRONMENT, REGISTRY = source, output, environment, registry
    AUDIT_TEACHER = audit_teacher
    torch.set_num_threads(1)


def check_route(row):
    name = row["task"]
    bound = bind_row(dict(row, evaluation_map=map_key(row)), REGISTRY, ENVIRONMENT)
    previous = read_certified_steps(SOURCE / "trajectories" / row["prepared_file"])
    actions = row["reference_actions"]
    if len(previous) != len(actions) + 1 or not previous[-1].done:
        raise ValueError(row["trajectory_id"])
    encoded = []
    for idx, step in enumerate(previous):
        current = matched_step(step, bound, REGISTRY)
        encoded.append(current)
        if current.done:
            if idx != len(actions):
                raise ValueError(row["trajectory_id"])
            break
        action = actions[idx]
        pos = current.candidate_actions.index(action)
        if current.candidate_destinations[pos] != previous[idx+1].current:
            raise ValueError(f"Teacher state/action mismatch: {row['trajectory_id']}")
        if not AUDIT_TEACHER:
            continue
        scores = current.candidate_map_distances
        if name == "token_swapping":
            # The source generator takes the first unvisited tied minimum.
            groups = distance_groups(scores)
            seen = {s.current for s in previous[:idx+1]}
            choice = next((i for i in np.flatnonzero(groups == groups.min())
                           if current.candidate_destinations[i] not in seen), None)
            passed = choice == pos
        else:
            groups = distance_groups([current.current_map_distance, *scores])
            passed = groups[pos+1] == groups.min()
            if name != "bridge":
                passed = passed and pos+1 in current.map_minimal_candidates
        if not passed:
            return row["trajectory_id"], idx, None
    # The earlier certification already checked the same transitions against the
    # physical teacher. No old vectors are serialized into the replacement file.
    file = Path(name) / (row["trajectory_id"] + ".pt.zst")
    buffer = io.BytesIO()
    torch.save(dict(steps=encoded), buffer)
    dest = OUTPUT / "trajectories" / file
    pending = dest.with_suffix(".part")
    pending.write_bytes(zstandard.ZstdCompressor(level=1).compress(buffer.getvalue()))
    pending.replace(dest)
    return row["trajectory_id"], None, dict(bound, prepared_file=str(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "environment", "release", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--audit-teacher", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=[
        "blocks", "cube2", "path", "bridge", "puzzle8", "token_swapping"
    ])
    args = parser.parse_args()
    registry = release_registry(args.release)
    rows = [row for row in read_json(args.source / "dataset.json")["rows"] if row["task"] in args.tasks]
    tasks = Counter(row["task"] for row in rows)
    if tasks != dict.fromkeys(args.tasks, 6250):
        raise ValueError(tasks)
    if len({r["trajectory_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicated training IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    for task in tasks:
        (args.out / "trajectories" / task).mkdir(parents=True)
    atomic_json(args.out / "registry.json", registry)
    changed, retained = {}, []
    with ProcessPoolExecutor(args.workers, initializer=initialize,
            initargs=(args.source, args.out, args.environment, registry, args.audit_teacher)) as pool:
        for name, mismatch, updated in pool.map(check_route, rows, chunksize=8):
            if updated is None:
                changed[name] = mismatch
            else:
                retained.append(updated)
            count = len(changed) + len(retained)
            if count % 100 == 0:
                atomic_json(args.out / "progress.json", dict(checked=count, incompatible=len(changed)))
    if args.audit_teacher:
        atomic_json(args.out / "incompatible.json", changed)
        atomic_json(args.out / "retained.json", dict(rows=retained))
        atomic_json(args.out / "audit.json", dict(checked=len(rows), retained=len(retained),
                    incompatible=len(changed), by_task=dict(Counter(r["task"] for r in retained))))
    else:
        atomic_json(args.out / "dataset.json", dict(rows=retained))
        atomic_json(args.out / "ready.json", dict(source=str(args.source), count=len(retained),
                    by_task=tasks, release=registry["version"], teacher="source_reference_actions"))


if __name__ == "__main__":
    main()
