"""Replace two reserved Qwen input positions with the predicted map summaries."""

from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .fusion import MapReader
from .map_heads import MapHeads, TwoVectorEncoder, TwoVectorHeads, mlp
from .memory import MapTimeline


class MapTokenLayer(nn.Module):
    def __init__(self, decoder, checkpoint_training):
        super().__init__()
        self.decoder_layer = decoder
        self.attention_type = getattr(decoder, "attention_type", None)
        self.checkpoint_training = checkpoint_training
        self.map_input = None

    def forward(self, hidden_states, *args, **kwargs):
        if self.map_input is not None:
            rows, positions, vectors, prefix_length = self.map_input
            # A cached decoding call contains only the new token. A full-prefix
            # recomputation must still populate the original map positions.
            if hidden_states.shape[1] >= prefix_length:
                hidden_states = hidden_states.index_put(
                    (rows, positions), vectors.to(hidden_states.dtype)
                )
        if self.training and self.checkpoint_training and torch.is_grad_enabled():
            return checkpoint(
                self.decoder_layer, hidden_states, *args, use_reentrant=False, **kwargs
            )
        return self.decoder_layer(hidden_states, *args, **kwargs)


class MapTokenReader(MapReader):
    """Share the language loss and generation entry points with the standard reader."""

    def __init__(self, base, memory, settings, training, *, train_encoder=False, readout=None):
        nn.Module.__init__(self)
        self.base_model = base.requires_grad_(False)
        if "vector_dim" in settings:
            self.memory_encoder = TwoVectorEncoder(
                memory, settings["vector_dim"], settings["slot_dim"]
            )
            size_a = size_b = settings["vector_dim"]
        else:
            self.memory_encoder = MapHeads(memory, settings["head_hidden"])
            size_a, size_b = 1 + memory.max_candidates, 1 + 2 * memory.max_candidates
        self.train_encoder = train_encoder
        if not train_encoder:
            self.memory_encoder.requires_grad_(False)
            self.memory_encoder.eval()
        self.mode = settings["mode"]
        if self.mode not in ("input", "every_layer"):
            raise ValueError("Unknown map token injection mode")
        self.token_ids = tuple(settings["token_ids"])
        self.labeled_tokens = settings.get("labeled_tokens", False)
        width = base.config.hidden_size

        def projector(size):
            return nn.Sequential(
                nn.LayerNorm(size), mlp(size, settings["projection_hidden"], width)
            )

        self.project_a = projector(size_a)
        self.project_b = projector(size_b)
        self.a_only = settings.get("a_only", False)
        if self.a_only:
            self.project_b.requires_grad_(False)
        self.sequence_mean_loss = training.get("sequence_mean_loss", False)
        self.loss_chunk_tokens = training["loss_chunk_tokens"]
        self.map_off = False
        for index, layer in enumerate(base.model.layers):
            base.model.layers[index] = MapTokenLayer(
                layer, training.get("checkpoint_layers", False)
            )
        if readout is not None and not (
            train_encoder and "vector_dim" in settings and not self.a_only
        ):
            raise ValueError("A/B readout requires a trainable two-vector encoder")
        self.readout = None
        if readout is not None:
            with torch.random.fork_rng(devices=[]):
                self.readout = TwoVectorHeads(memory.max_candidates, size_a, readout)
        self.readout_weight = readout["weight"] if readout is not None else 0

    def train(self, mode=True):
        super().train(mode)
        if not self.train_encoder:
            self.memory_encoder.eval()
        return self

    def forward(self, map_batch, *, map_distances=None, map_reached=None, **inputs):
        if self.training:
            inputs["use_cache"] = False
        if self.readout is None or not self.training or "labels" not in inputs:
            return super().forward(map_batch, **inputs)
        if map_distances is None or map_reached is None:
            raise ValueError("A/B readout needs map distances and arrival labels")
        with self.conditioned(map_batch, input_ids=inputs["input_ids"]) as vectors:
            output = self.language_forward(**inputs)
        output.loss = (
            output.loss
            + self.readout_weight
            * self.readout(vectors, map_batch.snapshots, map_distances, map_reached).loss
        )
        return output

    @contextmanager
    def conditioned(self, batch, generated_suffix=False, input_ids=None):
        if isinstance(batch, MapTimeline):
            snapshots = batch.snapshots
            counts = batch.snapshot_counts or (len(snapshots.vectors),)
        else:
            snapshots = batch
            counts = (1,) * len(snapshots.vectors)
        first = input_ids == self.token_ids[0]
        second = input_ids == self.token_ids[1]
        rows, positions = first.nonzero(as_tuple=True)
        b_rows, b_positions = second.nonzero(as_tuple=True)
        if first.sum(1).tolist() != list(counts) or not torch.equal(rows, b_rows):
            raise ValueError("Each snapshot requires one A and one B marker in the same example")
        if self.labeled_tokens:
            if (positions >= b_positions).any() or (
                (rows[1:] == rows[:-1]) & (positions[1:] <= b_positions[:-1])
            ).any():
                raise ValueError("Map markers must alternate A then B for each snapshot")
        elif not torch.equal(b_positions, positions + 1):
            raise ValueError("Each turn must contain one adjacent A/B pair bound to its snapshot")
        with nullcontext() if self.train_encoder else torch.no_grad():
            vec_a, vec_b = self.memory_encoder.vectors(snapshots)
        a = self.project_a(vec_a.to(self.project_a[0].weight.dtype))
        b = (
            torch.zeros_like(a)
            if self.a_only
            else self.project_b(vec_b.to(self.project_b[0].weight.dtype))
        )
        vectors = torch.stack((a, b), 1).flatten(0, 1)
        if self.map_off:
            vectors = torch.zeros_like(vectors)
        binding = (
            rows.repeat_interleave(2),
            torch.stack((positions, b_positions), 1).flatten(),
            vectors,
            input_ids.shape[1],
        )
        layers = self.base_model.model.layers
        written = layers if self.mode == "every_layer" else layers[:1]
        try:
            for layer in written:
                layer.map_input = binding
            yield vec_a, vec_b
        finally:
            for layer in written:
                layer.map_input = None

    def adapter_state_dict(self):
        return dict(
            map_heads=self.memory_encoder.state_dict(),
            project_a=self.project_a.state_dict(),
            project_b=self.project_b.state_dict(),
            mode=self.mode,
            inputs="a" if self.a_only else "ab",
            prompt_layout="labeled" if self.labeled_tokens else "adjacent",
        )

    def load_adapter_state_dict(self, state):
        if state["mode"] != self.mode or state.get("inputs", "ab") != (
            "a" if self.a_only else "ab"
        ):
            raise ValueError("Checkpoint uses a different token injection mode")
        if state.get("prompt_layout", "adjacent") != (
            "labeled" if self.labeled_tokens else "adjacent"
        ):
            raise ValueError("Checkpoint uses a different map token prompt layout")
        self.memory_encoder.load_state_dict(state["map_heads"])
        self.project_a.load_state_dict(state["project_a"])
        self.project_b.load_state_dict(state["project_b"])
