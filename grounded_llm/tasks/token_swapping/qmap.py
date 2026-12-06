"""Fixed-tree Qmap. Complete permutations, arbitrary query goals."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grounded_llm.core.qmap.model import StateEncoder
from grounded_llm.core.qmap.transitions import TransitionQMap


class TokenEncoder(StateEncoder):
    """Optional ordered radial intervals in a goal-relative permutation frame."""
    def __init__(self, *, tree_progress_edges=None, **kwargs):
        super().__init__(**kwargs)
        self.radial_gaps = None
        if tree_progress_edges is None:
            return
        n = round(kwargs['input_dim'] ** .5)
        edges = np.asarray(tree_progress_edges, dtype=int)
        if (kwargs['metric'] != 'linf' or n*n != kwargs['input_dim']
                or edges.shape != (n-1, 2) or np.any(edges < 0) or np.any(edges >= n)):
            raise ValueError('Tree progress requires a complete permutation on a fixed tree and symmetric Linf')
        hops = np.full((n, n), n, dtype=np.int64)
        np.fill_diagonal(hops, 0)
        a, b = edges.T
        hops[a,b] = hops[b,a] = 1
        for v in range(n):
            hops = np.minimum(hops, hops[:,v,None] + hops[None,v,:])
        if hops.max() >= n:
            raise ValueError('Disconnected token tree')
        self.register_buffer('board_hops', torch.from_numpy(hops.copy()), persistent=False)
        levels = (n+1) * (n * int(hops.max()) // 2) + n + 1
        self.radial_gaps = nn.Parameter(torch.zeros(levels))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def encode(self, bits):
        if self.radial_gaps is None:
            return super().encode(bits)
        n = self.board_hops.shape[0]
        matrix = bits.reshape(*bits.shape[:-1],n,n)
        fixed = matrix.diagonal(dim1=-2,dim2=-1).sum(-1).long()
        transport = (matrix * self.board_hops).sum((-1,-2)).long() // 2
        level = transport * (n+1) + fixed
        widths = (.01 + F.softplus(self.radial_gaps)) * self.log_scale.exp() / (n+1)
        boundaries = F.pad(widths.cumsum(0),(1,0))
        # Disjoint intervals preserve progress; the MLP learns the order within each interval.
        fraction = .01 + .98 * super().encode(bits) / self.cap
        result = boundaries[level,None] + widths[level,None] * fraction
        return torch.where((fixed == n).unsqueeze(-1), 0., result)


class MapReader(TransitionQMap):
    def __init__(self, env, checkpoint, device='cpu'):
        super().__init__(env, checkpoint, 'token_swapping', device, encoder_type=TokenEncoder)
        if env.n != self.scope['vertex_count'] or list(map(list, env.edges)) != self.scope['edges']:
            raise ValueError('Checkpoint is bound to a different labelled tree')
        self.coordinate_frame = self.config.get('coordinate_frame', 'absolute')
        if self.coordinate_frame not in ('absolute', 'goal_relative'):
            raise ValueError('Unknown token coordinate frame')
        edges = self.config['model'].get('tree_progress_edges')
        if edges is not None and (self.coordinate_frame != 'goal_relative' or edges != self.scope['edges']):
            raise ValueError('Token progress intervals require the matching goal-relative tree')

    def query_states(self, states, goal):
        if self.coordinate_frame == 'absolute':
            return states
        return [self.env.relative_permutation(state, goal) for state in states]

    def query_vectors(self, states, goal):
        return self.encode(self.query_states(states, goal))

    def scores(self, source, goal):
        if self.coordinate_frame == 'absolute':
            return super().scores(source, goal)
        sources, goals = np.broadcast_arrays(np.asarray(source), np.asarray(goal))
        relative = np.take_along_axis(np.argsort(goals, axis=-1), sources, axis=-1)
        return super().scores(relative, [self.env.goal])
