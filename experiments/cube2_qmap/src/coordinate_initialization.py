"""Warm-start existing unused max-distance coordinates from an active orbit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grounded_llm.tasks.cube2.environment import Cube2
from grounded_llm.tasks.cube2.model import QMap


@torch.inference_mode()
def score(model, env, device, width=32768):
    goal = model.encode(torch.as_tensor(env.features([0]), device=device))
    values = np.empty(env.size, dtype=np.float32)
    counts = np.zeros(model.network[-1].out_features, dtype=np.int64)
    for start in range(0, env.size, width):
        ids = np.arange(start, min(start + width, env.size))
        encoded = model.encode(torch.as_tensor(env.features(ids), device=device))
        differences = (encoded - goal).abs()
        value, winner = differences.max(-1)
        values[ids] = value.cpu().numpy()
        counts += np.bincount(winner.cpu().numpy(), minlength=len(counts))
    return values, counts


def initialize(oracle, parent, output, commit, device):
    output.mkdir()
    torch.set_num_threads(2)
    env = Cube2(oracle, metric='QTM_URF_6')
    saved = torch.load(parent, map_location='cpu', weights_only=False)
    config = saved['model_config']
    if config['metric'] != 'linf' or config['symmetry'] != 'cube_axis_permutation_average':
        raise ValueError('The initialization requires the existing axis-equivariant L∞ cube map')
    model = QMap(env.feature_dim, **config, cap=saved['cap']).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(saved['optimizer'])
    baseline, old_counts = score(model, env, device)
    dominant = int(old_counts.argmax())
    if dominant not in (126, 127) or old_counts[dominant] < .999 * env.size:
        raise ValueError('Expected an invariant coordinate to dominate the full state space')
    available = [i for i in range(0, 126, 6) if old_counts[i:i + 6].sum() == 0]
    if len(available) < 4:
        raise ValueError('Four fully unused axis orbits are required')
    replacement = torch.tensor([j for i in available[:4] for j in range(i, i + 6)], device=device)
    layer = model.network[-1]
    rng = torch.Generator().manual_seed(2026111208)
    perturbation = torch.randn((len(replacement), layer.in_features), generator=rng).to(device)
    perturbation -= perturbation.mean(dim=0, keepdim=True)
    with torch.no_grad():
        weight = layer.weight[dominant].clone()
        bias = layer.bias[dominant].clone()
        for scale in (0.0002, 0.00005):
            layer.weight[replacement] = weight + scale * weight.std() * perturbation
            layer.bias[replacement] = bias
            updated, new_counts = score(model, env, device)
            drift = np.abs(updated - baseline)
            if drift.max() <= .025 and new_counts[replacement.cpu().numpy()].sum() > .01 * env.size:
                break
        else:
            raise ValueError('Initialization could not activate new coordinates with bounded distance drift')
        for parameter in (layer.weight, layer.bias):
            for buffer in optimizer.state[parameter].values():
                if torch.is_tensor(buffer) and buffer.shape == parameter.shape:
                    buffer[replacement] = 0

    receipt = dict(parent=str(parent), parent_commit=saved['source_commit'], source_commit=commit,
                   states=env.size, dominant_coordinate=dominant, cloned_coordinates=replacement.tolist(),
                   initial_max_distance_change=float(drift.max()),
                   initial_mean_distance_change=float(drift.mean()), perturbation_scale=scale,
                   parent_winning_counts=old_counts.tolist(), initialized_winning_counts=new_counts.tolist(),
                   scope='Initialization only. Same architecture, symmetry, rules, metric and loss; no fitting on audited states.')
    saved.update(model={k: v.cpu() for k, v in model.state_dict().items()}, optimizer=optimizer.state_dict(),
                 source_commit=commit, coordinate_initialization=receipt)
    target = output / 'warm_start.pt'
    temp = target.with_suffix('.pending')
    torch.save(saved, temp)
    temp.replace(target)
    (output / 'verification.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k: v for k, v in receipt.items() if 'winning_counts' not in k}), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    initialize(args.oracle, args.parent, args.out, args.source_commit, args.device)


if __name__ == '__main__':
    main()
