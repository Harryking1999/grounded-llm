"""Re-encode existing physical questions with a frozen, explicit map registry."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import os
import io
from pathlib import Path

import numpy as np
import torch

from grounded_llm.core.qmap.model import distance
from grounded_llm.core.reader.memory import q_map_batch


@lru_cache(maxsize=16)
def reader_for(task, checkpoint, context):
    from .state_graph_sft import frozen_reader
    if task == 'path':
        from .path.reader import FrozenPathMap
        return FrozenPathMap.load(Path(checkpoint))
    return frozen_reader(task, checkpoint, context, 'cpu')


@torch.inference_mode()
def reencode(step, task, spec, context):
    if spec.get('reuse_vectors'):
        vectors = step.map_batch.vectors[0].float()
    else:
        reader = reader_for(task, spec['checkpoint'], json.dumps(context, sort_keys=True))
        states = [step.current, step.goal, *step.candidate_destinations]
        vectors = (reader.query_vectors(states, step.goal) if task in ('blocks','cube2','puzzle8')
                   else reader.encode(states)).cpu().float()
    if vectors.shape != step.map_batch.vectors.shape[1:] or not torch.isfinite(vectors).all():
        raise ValueError('Unified map changed slot shape or produced non-finite vectors')
    scores = distance(vectors, vectors[1], spec['metric']).numpy()
    if task == 'bridge' and 'times' not in context:
        return replace(step, map_batch=q_map_batch(vectors), current_map_distance=float(scores[0]),
                       candidate_map_distances=tuple(map(float,scores[2:])))
    if task == 'bridge':
        costs = np.asarray([max(context['times'][i] for i in json.loads(a))
                            for a in step.candidate_actions])
    else:
        costs = np.ones(len(step.candidate_actions))
    totals = scores[2:] + costs
    optimal = tuple(map(int, np.flatnonzero(np.isclose(totals, totals.min()))+1)) if len(totals) else ()
    return replace(step, map_batch=q_map_batch(vectors), current_map_distance=float(scores[0]),
                   candidate_map_distances=tuple(map(float,scores[2:])), map_minimal_candidates=optimal)


def load_unified_steps(path, row, manifest):
    from .map_relations import load_steps
    mid = row['physical_map_id']
    spec = manifest['maps'][mid]
    identity = hashlib.sha256((mid+'\0'+row['prepared_file']).encode()).hexdigest()
    cached = Path(manifest['cache'])/identity[:2]/(identity+'.pt')
    compressed = manifest.get('cache_format') == 'torch_zstd'
    if compressed:cached = cached.with_suffix('.pt.zst')
    if cached.is_file():
        if compressed:
            import zstandard
            payload=io.BytesIO(zstandard.ZstdDecompressor().decompress(cached.read_bytes()))
        else:payload=cached
        return torch.load(payload, map_location='cpu', weights_only=False)['map']['steps']
    original = load_steps(manifest['source'], row)
    context = dict(row.get('context', {}))
    context.update(spec.get('context', {}))
    steps = [reencode(step, row['task'], spec, context) for step in original]
    cached.parent.mkdir(parents=True, exist_ok=True)
    pending = cached.with_suffix('.'+str(os.getpid())+'.part')
    payload={'map':{'steps':steps},'map_sha256':spec['sha256']}
    if compressed:
        import zstandard
        buffer=io.BytesIO();torch.save(payload,buffer)
        pending.write_bytes(zstandard.ZstdCompressor(level=1).compress(buffer.getvalue()))
    else:torch.save(payload, pending)
    os.replace(pending,cached)
    return steps
