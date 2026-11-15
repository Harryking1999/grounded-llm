"""Learn contextual map features before language-model cross-attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .memory import (CURRENT, GOAL, SUCCESSOR, AddressedMapMemoryEncoder,
                     AddressedMemory, MapBatch)


def augment_coordinates(vectors, spec):
    """Use one permutation and one positive scalar per complete query."""
    low, high = spec['positive_scale']
    distribution = spec.get('scale_distribution', 'uniform')
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
        raise ValueError('Coordinate scale bounds must be finite and positive')
    if distribution not in ('uniform', 'log_uniform'):
        raise ValueError('Expected uniform or log_uniform coordinate scaling')
    mixture = spec.get('mixture')
    permutation_mask = scale_mask = None
    if mixture is not None:
        names = ('original', 'permutation', 'scale', 'permutation_and_scale')
        if set(mixture) != set(names):
            raise ValueError('Coordinate mixture requires exactly the four declared conditions')
        probabilities = [float(mixture[name]) for name in names]
        if min(probabilities) < 0 or not math.isclose(sum(probabilities), 1., abs_tol=1e-8):
            raise ValueError('Coordinate mixture probabilities must sum to one')
        kinds = torch.multinomial(torch.tensor(probabilities, device=vectors.device),
                                  len(vectors), replacement=True)
        permutation_mask = ((kinds == 1) | (kinds == 3))[:, None, None]
        scale_mask = ((kinds == 2) | (kinds == 3))[:, None, None]
    if spec.get('axis_permutation', True):
        permutation = torch.rand(len(vectors), vectors.shape[-1], device=vectors.device).argsort(-1)
        permuted = vectors.gather(-1, permutation[:, None].expand_as(vectors))
        vectors = permuted if permutation_mask is None else torch.where(permutation_mask, permuted, vectors)
    unit = torch.rand(len(vectors), 1, 1, device=vectors.device)
    scale = (low + (high-low)*unit if distribution == 'uniform' else
             (math.log(low) + (math.log(high)-math.log(low))*unit).exp())
    if scale_mask is not None:
        scale = torch.where(scale_mask, scale, torch.ones_like(scale))
    return vectors * scale


class MapEncoderBlock(nn.Module):
    def __init__(self, dimension, heads, hidden):
        super().__init__()
        if dimension % heads:
            raise ValueError('Map encoder dimension must be divisible by heads')
        self.heads = heads
        self.attention_norm = nn.LayerNorm(dimension)
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.output = nn.Linear(dimension, dimension)
        self.ffn_norm = nn.LayerNorm(dimension)
        self.ffn = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU(),
                                 nn.Linear(hidden, dimension))

    def forward(self, features, valid):
        batch, slots, dimension = features.shape
        qkv = self.qkv(self.attention_norm(features)).reshape(
            batch, slots, 3, self.heads, dimension // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        read = F.scaled_dot_product_attention(query, key, value,
            attn_mask=valid[:, None, None, :], dropout_p=0.0)
        features = features + self.output(read.transpose(1, 2).reshape(batch, slots, dimension))
        features = features + self.ffn(self.ffn_norm(features))
        return features.masked_fill(~valid[..., None], 0)


class ContextualMapMemoryEncoder(AddressedMapMemoryEncoder):
    """Keep all slot addresses; contextualize jointly or in shared triplets.

    Paired mode encodes [current, goal] once for their two output slots, and
    [current, goal, candidate] independently for each candidate output. Padding
    never becomes a candidate. The same blocks encode both pairs and triplets.
    Each timeline snapshot is an independent item, as in the existing reader.
    """
    def __init__(self, map_dim, language_dim, max_candidates, projection_dim,
                 label_dim, *, layers, heads, hidden, grouping, content_keys,
                 reference_frame='absolute', coordinate_augmentation=None,
                 coordinate_features='dense', coordinate_hidden=32):
        super().__init__(map_dim, language_dim, max_candidates, projection_dim, label_dim)
        if layers < 1 or grouping not in ('joint', 'paired'):
            raise ValueError('Expected positive encoder depth and joint/paired grouping')
        self.grouping = grouping
        if reference_frame not in ('absolute', 'current_relative'):
            raise ValueError('Expected absolute or current_relative map reference frame')
        self.reference_frame = reference_frame
        self.coordinate_augmentation = coordinate_augmentation
        if coordinate_features not in ('dense', 'shared_max_mean'):
            raise ValueError('Unknown coordinate feature encoder')
        self.coordinate_features = coordinate_features
        if coordinate_features == 'shared_max_mean':
            if coordinate_hidden < 1:raise ValueError('Coordinate hidden width must be positive')
            self.coordinate_network = nn.Sequential(nn.Linear(3, coordinate_hidden), nn.GELU(),
                nn.Linear(coordinate_hidden, coordinate_hidden), nn.GELU())
            self.coordinate_projection = nn.Linear(2 * coordinate_hidden, projection_dim)
            # This alternative consumes pooled features instead of the dense projection.
            self.project.requires_grad_(False)
        self.content_keys = content_keys
        self.key_dim = projection_dim if content_keys else 2 * label_dim
        self.input_projection = nn.Linear(projection_dim + 2 * label_dim, projection_dim)
        self.blocks = nn.ModuleList(MapEncoderBlock(projection_dim, heads, hidden)
                                    for _ in range(layers))
        self.final_norm = nn.LayerNorm(projection_dim)

    def encode_features(self, features, valid):
        for block in self.blocks:
            features = block(features, valid)
        return self.final_norm(features).masked_fill(~valid[..., None], 0)

    def forward(self, batch: MapBatch):
        batch.validate(self.max_candidates)
        if batch.vectors.shape[-1] != self.map_dim:
            raise ValueError('Map vector dimension differs from encoder')
        addresses = torch.cat((self.role_embedding(batch.roles),
                               self.id_embedding(batch.candidate_ids)), dim=-1)
        vectors = batch.vectors
        if self.reference_frame == 'current_relative':
            current = ((batch.roles == CURRENT) & batch.valid).long().argmax(-1)
            origin = vectors[torch.arange(len(vectors), device=vectors.device), current]
            vectors = (vectors - origin[:, None]).masked_fill(~batch.valid[..., None], 0)
        if self.training and self.coordinate_augmentation:
            vectors = augment_coordinates(vectors, self.coordinate_augmentation)
        if self.coordinate_features == 'shared_max_mean':
            goal = ((batch.roles == GOAL) & batch.valid).long().argmax(-1)
            target = vectors[torch.arange(len(vectors), device=vectors.device), goal]
            target = target[:, None].expand_as(vectors)
            coordinates = torch.stack((vectors, target, vectors - target), dim=-1)
            encoded_coordinates = self.coordinate_network(coordinates)
            pooled = torch.cat((encoded_coordinates.amax(dim=-2), encoded_coordinates.mean(dim=-2)), dim=-1)
            projected = self.coordinate_projection(pooled)
        else:
            projected = self.project(vectors)
        features = self.input_projection(torch.cat((projected, addresses), dim=-1))
        features = features.masked_fill(~batch.valid[..., None], 0)
        if self.grouping == 'joint':
            encoded = self.encode_features(features, batch.valid)
        else:
            indices = torch.arange(len(features), device=features.device)
            current = ((batch.roles == CURRENT) & batch.valid).long().argmax(-1)
            goal = ((batch.roles == GOAL) & batch.valid).long().argmax(-1)
            pair = torch.stack((features[indices, current], features[indices, goal]), dim=1)
            # Pad the base pair to three slots to batch it with all real triplets.
            base = F.pad(pair, (0, 0, 0, 1))
            owners, candidates = ((batch.roles == SUCCESSOR) & batch.valid).nonzero(as_tuple=True)
            triplets = torch.cat((pair[owners], features[owners, candidates, None]), dim=1)
            grouped = torch.cat((base, triplets), dim=0)
            grouped_valid = torch.ones(grouped.shape[:2], device=features.device, dtype=torch.bool)
            grouped_valid[:len(features), 2] = False
            result = self.encode_features(grouped, grouped_valid)
            encoded = result.new_zeros(features.shape)
            encoded[indices, current] = result[:len(features), 0]
            encoded[indices, goal] = result[:len(features), 1]
            encoded[owners, candidates] = result[len(features):, 2]
        mask = ~batch.valid[..., None]
        keys = encoded if self.content_keys else addresses
        return AddressedMemory(keys.masked_fill(mask, 0), encoded.masked_fill(mask, 0))
