"""Measure certified trajectory lengths on four V3 reference maps."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from grounded_llm.artifacts import read_json
from grounded_llm.core.files import atomic_json
from .release_data import release_registry
from .release_teacher_repair import find_route, initialize
from .release_exercise_profile import TASKS


def length(row):
    task = row["task"]
    _, found, _ = find_route(row, require_optimal=task != "bridge")
    return task, None if found is None else len(found[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference","environment","release","profile","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--protect", type=Path, nargs="+", required=True)
    p.add_argument("--workers", type=int, required=True)
    a = p.parse_args()
    rows = [r for t in TASKS for r in read_json(a.reference/f"{t}_rows.json") if r["task"] == t]
    if Counter(r["task"] for r in rows) != dict.fromkeys(TASKS, 10000):
        raise ValueError("Wrong reference task inventory")
    registry = release_registry(a.release)
    from .release_teacher_repair import case_key
    protected = {case_key(r) for p in a.protect for r in read_json(p) if r["task"] in TASKS}
    measured = {t: Counter() for t in TASKS}
    missing = Counter()
    with ProcessPoolExecutor(a.workers, initializer=initialize,
                             initargs=(registry,a.environment,protected,a.out)) as executor:
        for i, (task, n) in enumerate(executor.map(length,rows,chunksize=8),1):
            if n is None:
                missing[task] += 1
            else:
                measured[task][n] += 1
            if i%1000 == 0:
                print(i, {t:sum(c.values()) for t,c in measured.items()}, flush=True)
    if any(not v for v in measured.values()):
        raise ValueError("At least one reference task supplied no V3-supported trajectories")
    profile = read_json(a.profile)
    profile["trajectory_lengths"] = measured
    profile["trajectory_length_source"] = dict(rows=len(rows), uncertified=missing,
                                               source=str(a.reference), teacher="V3")
    atomic_json(a.out,profile)


if __name__ == "__main__":
    main()
