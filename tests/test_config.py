"""Configuration boundaries that can silently change an experiment condition."""
import json
from pathlib import Path

import pytest

from grounded_llm.core.config import ROOT, load_config, read_config


MATRIX = ROOT / 'experiments/map_encoder_sft/configs/relation_parallel_20261112/matrix.json'


def test_reader_conditions_do_not_inherit_other_answers_or_mutations():
    first = read_config(str(MATRIX) + '#paired_first')
    pair = read_config(str(MATRIX) + '#compare_pair')
    prefix = read_config(str(MATRIX) + '#paired_prefix')
    assert first['relations']['output_limit_by_task']['cube2'] == 1
    assert 'output_limit_by_task' not in pair['relations']
    assert pair['relations']['candidate_comparison'] == 'pair_input'
    assert prefix['relations']['output_limit_by_task'] == {'blocks': 32}
    first['training']['epochs'] = -1
    assert read_config(str(MATRIX) + '#paired_first')['training']['epochs'] == 4


def test_old_path_and_serialized_run_config_remain_usable(tmp_path):
    expected = read_config(str(MATRIX) + '#paired_shared')
    assert read_config(MATRIX.with_name('B_paired32.json')) == expected
    saved = tmp_path / 'config.json'
    saved.write_text(json.dumps(expected), encoding='utf-8')
    assert read_config(saved) == expected
    # An actual saved file takes precedence over the compatibility alias.
    (tmp_path / 'matrix.json').write_text(MATRIX.read_text(encoding='utf-8'), encoding='utf-8')
    saved = tmp_path / 'B_paired32.json'
    saved.write_text('{"saved_run": true}', encoding='utf-8')
    assert read_config(saved) == {'saved_run': True}


def test_flat_reader_does_not_activate_historical_inheritance(tmp_path):
    (tmp_path / 'base.json').write_text('{"training": {"epochs": 99}}', encoding='utf-8')
    raw = {'base_config': 'base.json', 'training': {'batch': 16}}
    (tmp_path / 'child.json').write_text(json.dumps(raw), encoding='utf-8')
    assert read_config('child.json', root=tmp_path) == raw
    assert load_config('child.json', root=tmp_path)['training'] == {'epochs': 99, 'batch': 16}
    (tmp_path / 'base.json').write_text('{"base_config": "child.json"}', encoding='utf-8')
    with pytest.raises(ValueError, match='cycle'):
        load_config('child.json', root=tmp_path)


def test_missing_or_ambiguous_condition_does_not_choose_a_default(tmp_path):
    with pytest.raises(ValueError, match='Select'):
        read_config(MATRIX)
    with pytest.raises(ValueError, match='Select'):
        read_config(str(MATRIX) + '#typo')
    value = json.loads(MATRIX.read_text(encoding='utf-8'))
    value['groups']['reader']['conditions']['paired_first']['legacy_names'] = ['B_paired32']
    path = tmp_path / 'matrix.json'
    path.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        read_config(str(path) + '#paired_first')


def test_hash_in_directory_and_saved_filename(tmp_path):
    directory = tmp_path / "batch#1"
    directory.mkdir()
    matrix = directory / "matrix.json"
    matrix.write_bytes(MATRIX.read_bytes())
    expected = read_config(str(MATRIX) + "#paired_shared")
    assert read_config(str(matrix) + "#paired_shared") == expected
    assert read_config(directory / "B_paired32.json") == expected
    saved = directory / "run#1.json"
    saved.write_text('{"step": 17}', encoding="utf-8")
    assert read_config(saved) == {"step": 17}
