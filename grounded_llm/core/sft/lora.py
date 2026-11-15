"""LoRA on the original decoder projections, leaving the map reader frozen."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        return self.base(inputs) + self.scale * (inputs @ self.lora_A.T @ self.lora_B.T)


def install_lora(base_model, spec):
    """Select by original projection name; never select map_attention children."""
    targets = set(spec['targets'])
    for layer in base_model.model.layers:
        decoder = getattr(layer, 'decoder_layer', layer)
        for name, module in list(decoder.named_modules()):
            if isinstance(module, nn.Linear) and name.rsplit('.', 1)[-1] in targets:
                parent_name, _, child_name = name.rpartition('.')
                parent = decoder.get_submodule(parent_name) if parent_name else decoder
                setattr(parent, child_name, LoRALinear(module, spec['rank'], spec['alpha']))


def lora_state_dict(model):
    return {name: param.detach() for name, param in model.named_parameters()
            if name.endswith(('lora_A', 'lora_B'))}


def load_lora_state_dict(model, state):
    params = dict(model.named_parameters())
    expected = set(lora_state_dict(model))
    if set(state) != expected:
        raise ValueError('LoRA checkpoint does not match the configured projections')
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)
