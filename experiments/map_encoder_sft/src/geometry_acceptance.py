"""Append a fixed new-point diagnostic while preserving real-task acceptance."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .diagnostic_acceptance import evaluate_stage1_cases
from .diagnostic_queue import read, write


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ['checkpoint', 'out', 'spec']:
        p.add_argument('--'+key, required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = read(args.spec)
    for name in ['real', 'geometry']:
        dest = args.out/name
        dest.mkdir(exist_ok=True)
        evaluate_stage1_cases(SimpleNamespace(checkpoint=args.checkpoint, out=dest), spec[name])
    real, geometry = [read(args.out/k/'acceptance.json') for k in ['real', 'geometry']]
    diagnostic_only = spec['diagnostic_only']
    selected = geometry if diagnostic_only else real
    write(args.out/'acceptance.json', dict(complete=True, cells=selected['cells'],
        selection_key=selected['selection_key'], train_cells=real.get('train_cells', {}),
        real=real, geometry=geometry, diagnostic_only=diagnostic_only,
        diagnostic_answers=dict(real_tasks=real['cells'], new_points=geometry['cells'],
            selection='new-point diagnostic only' if diagnostic_only else 'original fixed real-task cells',
            final_task_pass=False if diagnostic_only else min(real['cells'].values()) >= .9)))


if __name__ == '__main__':
    main()
