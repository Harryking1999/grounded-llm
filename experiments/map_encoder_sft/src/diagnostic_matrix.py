"""Build the user-specified 8+4 diagnostic matrix; never launch un-audited data."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from grounded_llm.core.config import read_config


MIXTURE = dict(original=.25, permutation=.25, scale=.25, permutation_and_scale=.25)


def build_configs(stage1, stage2, roots):
    """Epoch sizes, optimizer and schedules are matched within each stage."""
    configs = {}
    for letter, grouping in [('P', 'paired'), ('J', 'joint')]:
        for number, distribution, augmented in [(1, 'old', False), (2, 'old', True),
                                                (3, 'all_maps_balanced', False),
                                                (4, 'all_maps_balanced', True)]:
            name = letter + str(number)
            cfg = deepcopy(stage1)
            cfg['study'] = name
            cfg['map']['encoder'].update(grouping=grouping, reference_frame='current_relative')
            cfg['map']['encoder'].pop('coordinate_augmentation', None)
            if augmented:
                cfg['map']['encoder']['coordinate_augmentation'] = dict(
                    axis_permutation=True, positive_scale=[.25, 4.],
                    scale_distribution='log_uniform', mixture=MIXTURE)
            cfg['relations']['trajectory_sampling']['nonterminal_selection'] = 'nearest_and_stratified'
            cfg['training'].update(epochs=10, world_size=1, micro_batch=8,
                                  gradient_accumulation_steps=2, global_batch=16,
                                  learning_rate=1e-4, save_steps=10**9,
                                  keep_resume_checkpoints=100, record_initialization=True,
                                  save_initial_weights=True, save_epoch_end=True,
                                  wait_for_fixed_evaluation=True)
            for key in ['maximum_updates', 'scheduler_total_steps']:
                cfg['training'].pop(key, None)
            count = 450320
            steps = count // 16
            cfg['training']['checkpoint_steps'] = sorted({math.ceil(k * steps / 2) for k in range(1, 21)})
            cfg['baselines']['abstraction']['training'].update(epochs=10, learning_rate=1e-4)
            cfg['baselines']['abstraction'].pop('initialize_from', None)
            cfg['baselines']['abstraction']['readout'] = {'kind': 'linear'}
            cfg['data'].update(samples_per_epoch=count, relations=cfg['relations'])
            cfg['diagnostic'] = dict(stage=1, condition=name, distribution=distribution,
                balanced_task_fractions={x: .2 for x in ['blocks', 'cube2', 'puzzle8', 'bridge', 'path']},
                within_task='equal_real_map_quota', samples_per_epoch=count,
                updates_per_epoch=steps, maximum_updates=steps * 10,
                data=roots['029'] + '/data/' + distribution,
                manifest=roots['029'] + '/data/' + distribution + '/split.json',
                required_audit=roots['029'] + '/audits/' + distribution + '.json',
                fixed_acceptance=roots['029'] + '/fixed_acceptance.json',
                initialization='same_original_seed_and_parameter_hash_for_all_eight',
                evaluation_every_epochs=.5, patience_evaluations=4,
                selection='lowest_fixed_task_map_coordinate_first_hit; retain_previously_90percent_cells',
                output=roots['029'] + '/runs/' + name)
            configs[name] = cfg
    for grouping in ['paired', 'joint']:
        for distribution in ['S1', 'S2']:
            name = grouping + '_' + distribution
            cfg = deepcopy(stage2)
            cfg['study'] = name
            cfg['map']['encoder'].update(grouping=grouping, reference_frame='current_relative')
            cfg['training'].update(epochs=2, world_size=1, micro_batch=4,
                gradient_accumulation_steps=4, global_batch=16,
                keep_resume_checkpoints=100, record_initialization=True, save_initial_weights=True,
                wait_for_fixed_evaluation=True)
            cfg['baselines']['alignment']['training'].update(epochs=2, learning_rate=2e-5)
            initial = roots['stage2_initial'][grouping]
            cfg['baselines']['alignment']['initialize_from'] = initial
            cfg['evaluation']['checkpoint_epoch_fractions'] = [.25, .5, .75, 1.]
            cfg['relations'].update(output_limit_by_task={'blocks': 32}, prefix_output_prompt=True)
            cfg['data']['training_indices'] = roots['028'] + '/data/' + distribution + '.npy'
            cfg['diagnostic'] = dict(stage=2, condition=name, distribution=distribution,
                preserve_other_task_distribution=True,
                blocks_candidate_bins=[[1, 64], [65, 192], [193, 664]],
                blocks_bin_probabilities=[1/3]*3 if distribution == 'S2' else 'original',
                initialize_from=initial, initialization='same_stage1_weights_within_encoder_group',
                data='/dev/shm/grounded_llm_stage2_sequence_20261106',
                required_audit=roots['028'] + '/audits/' + distribution + '.json',
                fixed_acceptance=roots['028'] + '/fixed_acceptance.json',
                evaluation_every_epochs=.25, patience_evaluations=4,
                selection='whole_correct, first_hit, valid_rate; report_all_candidate_bins',
                output=roots['028'] + '/runs/' + name)
            configs[name] = cfg
    return configs


def validate_matrix(configs):
    assert set(configs) == {f'{g}{n}' for g in 'PJ' for n in range(1, 5)} | {
        g + '_' + s for g in ['paired', 'joint'] for s in ['S1', 'S2']}
    s1 = [v for v in configs.values() if v['diagnostic']['stage'] == 1]
    for key in ['seed', 'training']:
        assert all(c[key] == s1[0][key] for c in s1), key
    for c in s1:
        assert c['baselines']['abstraction']['loss'] == s1[0]['baselines']['abstraction']['loss']
        assert c['training']['global_batch'] == 16
        assert len(c['training']['checkpoint_steps']) == 20
    for group in ['paired', 'joint']:
        a, b = configs[group+'_S1'], configs[group+'_S2']
        assert a['training'] == b['training']
        assert a['map'] == b['map']
        assert a['baselines'] == b['baselines']
    return {'conditions': 12, 'stage1_conditions': 8, 'stage2_conditions': 4,
            'effective_batch': 16, 'status': 'configuration_contract_passed'}


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ['stage1', 'stage2', 'roots', 'out']:
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    configs = build_configs(read_config(args.stage1),
                            read_config(args.stage2), json.loads(args.roots.read_text()))
    result = validate_matrix(configs)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, cfg in configs.items():
        (args.out/(name+'.json')).write_text(json.dumps(cfg, indent=2)+'\n')
    (args.out/'configuration_check.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
