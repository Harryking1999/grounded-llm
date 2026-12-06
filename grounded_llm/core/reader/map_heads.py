"""Learn the two map summaries that will be projected into the language model."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .memory import CURRENT, GOAL, SUCCESSOR
from .relations import ordering_pairs


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def membership_and_order_loss(membership, present, ranking, distances, valid):
    bce = F.binary_cross_entropy_with_logits(membership.float(), present.float(), reduction="none")
    pos = (bce * present).sum(1) / present.sum(1).clamp_min(1)
    neg = (bce * ~present).sum(1) / (~present).sum(1).clamp_min(1)
    membership_loss = ((pos + neg) / (present.any(1).int() + (~present).any(1).int())).mean()
    pairs = ordering_pairs(distances, valid)
    rank = ranking.float()
    difference = (rank[:, None, :] - rank[:, :, None]).masked_fill(~pairs, -torch.inf)
    row_loss = torch.logsumexp(
        torch.cat((rank.new_zeros(len(rank), 1), difference.flatten(1)), 1), 1
    )
    return membership_loss, row_loss.sum() / pairs.flatten(1).any(1).sum().clamp_min(1)


class MapHeads(nn.Module):
    def __init__(self, memory_encoder, hidden=256):
        super().__init__()
        if memory_encoder.grouping != "paired":
            raise ValueError("Arrival requires a current/goal pair independent of the candidates")
        self.memory_encoder = memory_encoder
        width = memory_encoder.value_dim
        self.capacity = memory_encoder.max_candidates
        self.arrival = mlp(2 * width, hidden, 1)
        self.nearest = mlp(width, hidden, 1)
        self.membership = mlp(2 * width, hidden, self.capacity)
        self.ranking = mlp(width, hidden, 1)

    def read_heads(self, batch):
        features = self.memory_encoder(batch).values
        current = batch.valid & (batch.roles == CURRENT)
        goal = batch.valid & (batch.roles == GOAL)
        candidates = batch.valid & (batch.roles == SUCCESSOR)
        arrival = self.arrival(torch.cat((features[current], features[goal]), dim=-1))
        mask = candidates.unsqueeze(-1)
        mean = features.masked_fill(~mask, 0).sum(1) / mask.sum(1).clamp_min(1)
        maximum = features.masked_fill(~mask, torch.finfo(features.dtype).min).amax(1)
        maximum = torch.where(mask.any(1), maximum, 0.0)
        membership = self.membership(torch.cat((mean, maximum), dim=-1))
        nearest = self.nearest(features).squeeze(-1)
        ranking = self.ranking(features).squeeze(-1)
        return arrival.squeeze(-1), nearest, membership, ranking

    def by_id(self, batch, values):
        candidates = batch.valid & (batch.roles == SUCCESSOR)
        addressed = values.new_zeros((len(values), self.capacity + 1))
        return addressed.scatter_add(1, batch.candidate_ids, values.masked_fill(~candidates, 0))[
            :, 1:
        ]

    def vectors(self, batch):
        arrival, nearest, membership, ranking = self.read_heads(batch)
        current = batch.valid & (batch.roles == CURRENT)
        return (
            torch.cat((arrival[:, None], self.by_id(batch, nearest)), dim=1),
            torch.cat((membership, ranking[current][:, None], self.by_id(batch, ranking)), dim=1),
        )

    def forward(self, map_batch, distances, reached):
        arrival, nearest, membership, ranking = self.read_heads(map_batch)
        candidates = map_batch.valid & (map_batch.roles == SUCCESSOR)
        finite = candidates & torch.isfinite(distances)
        minimum = distances.masked_fill(~finite, torch.inf).amin(1, keepdim=True)
        tied = finite & torch.isclose(distances, minimum, rtol=1e-10, atol=1e-12)
        live = finite.any(1) & ~reached.bool()
        log_probs = F.log_softmax(nearest.float().masked_fill(~finite, -1e9), dim=1)
        per_row = -(log_probs * tied).sum(1) / tied.sum(1).clamp_min(1)
        nearest_loss = (per_row * live).sum() / live.sum().clamp_min(1)
        arrival_loss = F.binary_cross_entropy_with_logits(arrival.float(), reached.float())
        present = self.by_id(map_batch, torch.ones_like(nearest)).bool()
        membership_loss, ranking_loss = membership_and_order_loss(
            membership, present, ranking, distances, map_batch.valid & (map_batch.roles != GOAL)
        )
        losses = dict(
            arrival=arrival_loss,
            nearest=nearest_loss,
            membership=membership_loss,
            ranking=ranking_loss,
        )
        return SimpleNamespace(loss=sum(losses.values()) / 2, components=losses)

    def adapter_state_dict(self):
        return {"map_heads": self.state_dict()}

    def load_adapter_state_dict(self, state):
        self.load_state_dict(state["map_heads"])


class TwoVectorEncoder(nn.Module):
    """Keep turn-local candidate bindings while summarizing the entire observation."""

    def __init__(self, memory_encoder, vector_dim, slot_dim):
        super().__init__()
        self.memory_encoder = memory_encoder
        self.capacity = memory_encoder.max_candidates
        width = memory_encoder.value_dim
        self.slot_features = nn.Linear(width, slot_dim)
        summary_dim = 2 * width + self.capacity * slot_dim
        self.to_a = nn.Sequential(nn.Linear(summary_dim, vector_dim), nn.LayerNorm(vector_dim))
        self.to_b = nn.Sequential(nn.Linear(summary_dim, vector_dim), nn.LayerNorm(vector_dim))

    def vectors(self, batch):
        features = self.memory_encoder(batch).values
        valid = batch.valid
        current = features[valid & (batch.roles == CURRENT)]
        goal = features[valid & (batch.roles == GOAL)]
        projected = self.slot_features(features)
        legal = valid & (batch.roles == SUCCESSOR)
        values = projected.masked_fill(~legal[..., None], 0)
        # Slot position carries the candidate ID. Missing IDs keep a zero slot.
        slots = values.new_zeros((len(features), self.capacity + 1, values.shape[-1]))
        indices = batch.candidate_ids[..., None].expand_as(values)
        by_id = slots.scatter_add(1, indices, values)[:, 1:]
        shared = torch.cat((current, goal, by_id.flatten(1)), dim=1)
        return self.to_a(shared), self.to_b(shared)

    def load_adapter_state_dict(self, state):
        self.load_state_dict(state["two_vector_encoder"])


class TwoVectorHeads(nn.Module):
    def __init__(self, capacity, vector_dim, settings, *, encoder=None):
        super().__init__()
        self.capacity = capacity
        if encoder is not None:
            self.encoder = encoder
        self.legal_nearest = settings.get("legal_nearest", False)
        self.absent_id_weight = settings.get("absent_id_weight", 0.0)
        self.absent_id_margin = settings.get("absent_id_margin", 1.0)
        if self.absent_id_weight < 0 or self.absent_id_margin < 0:
            raise ValueError("Absent ID weight and margin must be nonnegative")
        self.head_a = mlp(vector_dim, settings["hidden_dim"], 1 + capacity)
        self.head_b = mlp(vector_dim, settings["hidden_dim"], 1 + 2 * capacity)

    def forward(self, vectors, map_batch, distances, reached):
        a, b = self.head_a(vectors[0]), self.head_b(vectors[1])
        ids = map_batch.candidate_ids
        legal = map_batch.valid & (map_batch.roles == SUCCESSOR)
        finite = legal & torch.isfinite(distances)
        minimum = distances.masked_fill(~finite, torch.inf).amin(1, keepdim=True)
        tied = finite & torch.isclose(distances, minimum, rtol=1e-10, atol=1e-12)
        present = (
            ids.new_zeros((len(ids), self.capacity + 1))
            .scatter_add(1, ids, legal.long())[:, 1:]
            .bool()
        )
        logits = a[:, 1:].float()
        absent_id_loss = None
        if self.absent_id_weight:
            comparable = present.any(dim=1) & (~present).any(dim=1)
            comparable_logits, comparable_ids = logits[comparable], present[comparable]
            highest_absent = comparable_logits.masked_fill(comparable_ids, -torch.inf).amax(dim=1)
            lowest_present = comparable_logits.masked_fill(~comparable_ids, torch.inf).amin(dim=1)
            gap = (highest_absent - lowest_present + self.absent_id_margin).relu()
            absent_id_loss = gap.sum() / comparable.sum().clamp_min(1)
        if self.legal_nearest:
            logits = logits.masked_fill(~present, torch.finfo(logits.dtype).min)
        log_probs = F.log_softmax(logits, dim=1)
        slot_probs = F.pad(log_probs, (1, 0)).gather(1, ids)
        per_row = -(slot_probs * tied).sum(1) / tied.sum(1).clamp_min(1)
        live = finite.any(1) & ~reached.bool()
        nearest = (per_row * live).sum() / live.sum().clamp_min(1)
        arrival = F.binary_cross_entropy_with_logits(a[:, 0].float(), reached.float())
        scores = b[:, self.capacity :].gather(1, ids)
        membership, order = membership_and_order_loss(
            b[:, : self.capacity],
            present,
            scores,
            distances,
            map_batch.valid & (map_batch.roles != GOAL),
        )
        losses = dict(arrival=arrival, nearest=nearest, membership=membership, ranking=order)
        loss = sum(losses.values()) / 2
        if absent_id_loss is not None:
            losses["absent_id"] = absent_id_loss
            loss = loss + self.absent_id_weight * absent_id_loss
        return SimpleNamespace(loss=loss, components=losses)


class TwoVectorReadout(TwoVectorHeads):
    def __init__(self, memory, settings):
        dim = settings["vector_dim"]
        encoder = TwoVectorEncoder(memory, dim, settings["slot_dim"])
        super().__init__(memory.max_candidates, dim, settings, encoder=encoder)

    def readout(self, batch):
        a, b = self.encoder.vectors(batch)
        return self.head_a(a), self.head_b(b)

    def forward(self, map_batch, distances, reached):
        return super().forward(self.encoder.vectors(map_batch), map_batch, distances, reached)

    def adapter_state_dict(self):
        return dict(
            two_vector_encoder=self.encoder.state_dict(),
            head_a=self.head_a.state_dict(),
            head_b=self.head_b.state_dict(),
        )

    def load_adapter_state_dict(self, state):
        self.encoder.load_adapter_state_dict(state)
        self.head_a.load_state_dict(state["head_a"])
        self.head_b.load_state_dict(state["head_b"])
