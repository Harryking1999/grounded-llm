"""Read slot identity, exact arrival, and strict goal-distance order."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .memory import CURRENT, GOAL, SUCCESSOR, MapBatch


def ordering_pairs(distances, valid, rtol=1e-10, atol=1e-12):
    left, right = distances[:, :, None], distances[:, None, :]
    return (valid[:, :, None] & valid[:, None, :] & torch.isfinite(left)
            & torch.isfinite(right) & (left < right)
            & ~torch.isclose(left, right, rtol=rtol, atol=atol))


class RelationEncoder(nn.Module):
    def __init__(self, memory_encoder, spec, readout=None):
        super().__init__()
        self.memory_encoder = memory_encoder
        width = memory_encoder.value_dim
        readout = readout or {'kind': 'linear'}
        kind = readout['kind']
        if kind not in ('linear', 'mlp'):
            raise ValueError(f'Unknown relation readout: {kind}')
        def head(inputs, outputs):
            if kind == 'linear':
                return nn.Linear(inputs, outputs)
            hidden = readout['hidden_dim']
            if not isinstance(hidden, int) or hidden < 1:
                raise ValueError('MLP readout needs a positive hidden_dim')
            return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
        self.identity = head(width, memory_encoder.max_candidates + 2)
        self.arrival = head(2 * width, 1)
        self.ranking = head(width, 1)
        self.spec = spec

    def readout(self, batch):
        features = self.memory_encoder(batch).values
        rows = torch.arange(len(features), device=features.device)
        current = ((batch.roles == CURRENT) & batch.valid).long().argmax(-1)
        goal = ((batch.roles == GOAL) & batch.valid).long().argmax(-1)
        # Arrival always sees two slots, so terminal candidate counts cannot reveal its label.
        slots = torch.stack((current, goal), dim=1)
        pair = MapBatch(*(getattr(batch, name)[rows[:, None], slots]
                          for name in ('vectors', 'roles', 'candidate_ids', 'valid')))
        pair_features = self.memory_encoder(pair).values
        reached = self.arrival(pair_features.flatten(1)).squeeze(-1)
        return self.identity(features), reached, self.ranking(features).squeeze(-1)

    def forward(self, map_batch, distances, reached):
        identity, arrival, scores = self.readout(map_batch)
        targets = torch.where(map_batch.roles == SUCCESSOR,
                              map_batch.candidate_ids + 1, map_batch.roles)
        identity_loss = F.cross_entropy(identity.transpose(1, 2), targets, reduction='none')
        identity_loss = ((identity_loss * map_batch.valid).sum(-1)
                         / map_batch.valid.sum(-1)).mean()
        arrival_loss = F.binary_cross_entropy_with_logits(arrival.float(), reached.float())
        valid = map_batch.valid & (map_batch.roles != GOAL)
        pairs = ordering_pairs(distances, valid)
        differences = (scores[:, None, :].float() - scores[:, :, None].float()) / self.spec['temperature']
        differences = differences.masked_fill(~pairs, -torch.inf).flatten(1)
        rank_loss = torch.logsumexp(torch.cat((scores.new_zeros(len(scores), 1), differences), 1), 1).mean()
        losses = dict(identity=identity_loss, arrival=arrival_loss, ranking=rank_loss)
        loss = sum(self.spec['weights'][name] * value for name, value in losses.items())
        return SimpleNamespace(loss=loss, components=losses)

    def adapter_state_dict(self):
        return {'memory_encoder': self.memory_encoder.state_dict(),
                'heads': {name: getattr(self, name).state_dict()
                          for name in ('identity', 'arrival', 'ranking')}}

    def load_adapter_state_dict(self, state):
        self.memory_encoder.load_state_dict(state['memory_encoder'])
        for name, weights in state['heads'].items():
            getattr(self, name).load_state_dict(weights)
