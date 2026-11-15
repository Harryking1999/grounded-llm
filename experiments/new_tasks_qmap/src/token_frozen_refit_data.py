"""Reuse a reconstructed token split and attach its original frozen test groups."""
from grounded_llm.core.config import read_config
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from .relation_data import closure, load, materialize
from .token_branches import distance_coverage, point_pairs, save_bank


def prepare(recovery, out, seed_bank):
    source = recovery/'reference'
    config = read_config(source/'config.json')
    original = json.loads((recovery/'original_preparation.json').read_text())['data']
    rebuilt = json.loads((source/'preparation.json').read_text())['data']
    verified = json.loads((recovery/'verified_frozen_baseline.json').read_text())
    if rebuilt != original or not verified['original_results_reproduced']:
        raise ValueError('The reconstructed split or old frozen decisions differ from the adopted map')
    corpus, data, _ = load(config,source/'data')
    partition = np.load(source/'data/endpoint_partition.npy')
    suite = json.loads((recovery/'fixed_suite.json').read_text())
    if corpus.scope != suite['source_scope']:
        raise ValueError('The frozen test suite belongs to another topology')
    groups = {name:np.asarray(rows,dtype=np.int64) for name,rows in suite['groups'].items()}
    protected = groups['protected_relation_test']
    if not ((partition[protected]==0).all() and np.isin(closure(corpus,protected),data['reserved_relations']).all()):
        raise ValueError('Frozen candidate closure is not protected by the original split')
    for name, end in [('fresh_unseen_endpoint_test',0),('fresh_unseen_both_test',2)]:
        rows = groups[name]
        if not ((partition[rows[:,0]]==2).all() and (partition[rows[:,1]]==end).all()):
            raise ValueError('Frozen endpoint holdout changed')
    out.mkdir()
    shutil.copytree(source/'data',out/'data',copy_function=os.link)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    original_summary = json.loads((source/'data/summary.json').read_text())
    for name,rows in groups.items():
        values = materialize(corpus,rows)
        for key,array in values.items():
            data[f'{key}_{name}'] = array
        original_summary['cohorts'][name] = dict(count=len(rows),reachable=int(values['reachability'].sum()))
    # Publish only new files, preserving the hard-linked source corpus.
    for name in ('relations.npz','summary.json'):
        (out/'data'/name).unlink()
    np.savez_compressed(out/'data/relations.npz',**data)
    (out/'data/summary.json').write_text(json.dumps(original_summary,indent=2))
    rows = distance_coverage(corpus,data,partition,4096,[1,2,5,10,20,64],np.random.default_rng(2026111127))
    seed_bank.mkdir()
    points = point_pairs(corpus,rows)
    save_bank(corpus,dict(tasks_seed=rows,pairs_seed=points,tasks_branches=rows,pairs_branches=points),seed_bank)
    print(json.dumps(dict(seed_branches=len(rows),point_relations=len(points),frozen={k:len(v) for k,v in groups.items()})),flush=True)


if __name__ == '__main__':
    prepare(*map(Path,sys.argv[1:4]))
