"""NumPy geometry used by fixed-graph diagnostics and representation reports."""

import numpy as np


def rankdata(values):
    """Average ranks, including tied shortest-path distances."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    return (starts + (counts - 1) / 2.0)[inverse]


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(rx @ ry / denominator) if denominator else None


def latent_distances(q):
    # Float64 arithmetic avoids cancellation in distances as the map contracts.
    q64 = q.astype(np.float64)
    norm = np.sum(q64 * q64, axis=1)
    squared = norm[:, None] + norm[None, :] - 2 * q64 @ q64.T
    return np.sqrt(np.maximum(0.0, squared))
