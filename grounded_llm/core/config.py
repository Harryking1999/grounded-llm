"""Shared config inheritance and named conditions; no model or runtime imports.

A matrix stores each group's common parameters once and explicit per-condition
overrides. ``matrix.json#condition`` resolves to the same ordinary dictionary
used by training, checkpoint serialization and evaluation.
"""
import argparse
import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def merge(base, changed):
    result = copy.deepcopy(base)
    for key, value in changed.items():
        result[key] = (merge(result[key], value)
                       if isinstance(value, dict) and isinstance(result.get(key), dict)
                       else copy.deepcopy(value))
    return result


def _read(path):
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.json':
        value = json.loads(text)
    else:
        import yaml
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f'Config must be a mapping: {path}')
    return value


def matrix_conditions(matrix):
    """Yield group/name/spec in source order, rejecting ambiguous condition IDs."""
    seen = set()
    for group, spec in matrix['groups'].items():
        for name, condition in spec['conditions'].items():
            names = [name, *condition.get('legacy_names', [])]
            if len(set(names)) != len(names) or seen.intersection(names):
                raise ValueError(f'Duplicate matrix condition or alias: {name}')
            seen.update(names)
            yield group, name, spec, condition


def _select(path, root):
    root = Path(root)
    requested = str(path)
    path = root / requested
    condition_name = ""
    # A real serialized file wins, including paths with a literal '#' in them.
    if not path.is_file():
        filename, marker, name = requested.rpartition("#")
        if marker and "/" not in name and "\\" not in name:
            path, condition_name = root / filename, name
    path = path.resolve()
    config = None
    if not path.is_file() and not condition_name and path.suffix == ".json":
        matrix_path = path.with_name("matrix.json")
        if matrix_path.is_file():
            matrix = _read(matrix_path)
            if matrix.get("config_matrix") == 1:
                aliases = {alias for _, name, _, condition in matrix_conditions(matrix)
                           for alias in (name, *condition.get("legacy_names", ()))}
                if path.stem in aliases:
                    path, condition_name, config = matrix_path, path.stem, matrix
    if config is None:
        config = _read(path)
    if config.get('config_matrix') == 1:
        entries = list(matrix_conditions(config))
        selected = next((entry for entry in entries
                         if condition_name in [entry[1], *entry[3].get('legacy_names', [])]), None)
        if selected is None:
            choices = ', '.join(entry[1] for entry in entries)
            raise ValueError(f'Select {path.name}#condition; available: {choices}')
        _, name, group, condition = selected
        lineage = [condition]
        seen = {name}
        while parent := lineage[-1].get('extends'):
            if parent in seen or parent not in group['conditions']:
                raise ValueError(f'Invalid parent condition {parent} for {name}')
            seen.add(parent)
            lineage.append(group['conditions'][parent])
        config = group['base']
        for ancestor in reversed(lineage):
            config = merge(config, ancestor['overrides'])
    elif condition_name:
        raise ValueError(f'Named conditions require a matrix: {path}')
    return (path, condition_name), config


def read_config(path, root=None):
    """Read ordinary JSON/YAML or resolve a matrix into a complete config.

    This replaces direct JSON reads without activating ``base_config`` fields
    that were metadata in some experiment runners. Use load_config for the
    existing inherited harness contract.
    """
    return _select(path, Path.cwd() if root is None else root)[1]


def load_config(path, root=ROOT, _seen=None):
    """Preserve the original inherited harness config API, plus matrices."""
    identity, config = _select(path, root)
    seen = set() if _seen is None else set(_seen)
    if identity in seen:
        raise ValueError(f'Config inheritance cycle: {path}')
    seen.add(identity)
    base = load_config(config['base_config'], root, seen) if config.get('base_config') else {}
    result = merge(base, config)
    # Preserve the existing harness's prompt/data inheritance contract.
    for stage in ('train', 'eval'):
        spec = result.get(stage, {})
        if spec.get('prompt_config'):
            wording = load_config(spec['prompt_config'], root, seen)
            spec['prompts'] = wording['prompts']
            spec['generation'] = wording['generation']
    if result.get('train', {}).get('data_config'):
        data_contract = load_config(result['train']['data_config'], root, seen)
        result['train'] = merge(data_contract['training'], result['train'])
        result['train']['data_spec'] = {key: data_contract[key] for key in ('action_data', 'report_replay')}
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list', help='List conditions with implementation and result links')
    listing.add_argument('path', type=Path)
    showing = commands.add_parser('show', help='Resolve one condition without starting a run')
    showing.add_argument('config')
    showing.add_argument('--out', type=Path, help='Write a full config for an external or older runner')
    args = parser.parse_args()
    if args.command == 'show':
        resolved = read_config(args.config)
        if args.out:
            from .files import atomic_json
            atomic_json(args.out, resolved)
        else:
            print(json.dumps(resolved, ensure_ascii=False, indent=2))
        return
    paths = sorted(args.path.rglob('matrix.json')) if args.path.is_dir() else [args.path]
    for path in paths:
        matrix = _read(path)
        print(f'\n{path.as_posix()} — {matrix.get("description", "")}')
        for group, spec in matrix['groups'].items():
            print(f'  {group}: {spec["description"]}')
            print(f'    implementation: {spec["entrypoint"]}')
            print(f'    results: {spec["results"]}')
            for name, condition in spec['conditions'].items():
                print(f'    #{name}: {condition["label"]}')


if __name__ == '__main__':
    main()
