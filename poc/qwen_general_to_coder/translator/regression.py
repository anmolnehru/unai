"""Affine per-layer/head/key-or-value ridge regression from sufficient statistics.

Row-vector convention: predicted_target = source @ weight + bias.
The ridge hyperparameter multiplies sample count, so it regularizes mean loss.
NumPy is imported only here; model inference is confined to train.py.
"""
import numpy as np


def fit(stats, ridge):
    if ridge < 0 or stats['count'] <= 1:
        raise ValueError('Need nonnegative ridge and at least two samples')
    n = stats['count']
    sx, sy = stats['sx'].astype(np.float64), stats['sy'].astype(np.float64)
    xx, xy = stats['xx'].astype(np.float64), stats['xy'].astype(np.float64)
    cx = xx / n - sx[..., :, None] * sx[..., None, :] / n**2
    cxy = xy / n - sx[..., :, None] * sy[..., None, :] / n**2
    cx = (cx + cx.swapaxes(-1, -2)) / 2
    weights = np.linalg.solve(cx + ridge * np.eye(cx.shape[-1]), cxy)
    bias = sy / n - np.einsum('...i,...ij->...j', sx / n, weights)
    return weights, bias


def metrics(stats, weights=None, bias=None):
    """Compute SSE exactly from paired moments, without retaining activations."""
    n = stats['count']
    sx, sy, xx, xy, yy = [stats[k].astype(np.float64) for k in ('sx', 'sy', 'xx', 'xy', 'yy')]
    dimension = sx.shape[-1]
    if weights is None:
        weights = np.broadcast_to(np.eye(dimension), xx.shape)
        bias = np.zeros_like(sy)
    # Reloaded artifacts are float32; promote before squaring large biases.
    weights, bias = np.asarray(weights, dtype=np.float64), np.asarray(bias, dtype=np.float64)
    predicted_energy = np.einsum('...ij,...ik,...kj->...', weights, xx, weights)
    cross = np.einsum('...ij,...ij->...', weights, xy)
    sxw = np.einsum('...i,...ij->...j', sx, weights)
    error = (predicted_energy - 2 * cross + yy +
             2 * np.sum(bias * (sxw - sy), axis=-1) + n * np.sum(bias**2, axis=-1))
    error = np.maximum(error, 0)
    centered = np.maximum(yy - np.sum(sy**2, axis=-1) / n, 1e-20)
    # Each map represents one layer, tensor kind, and KV head.
    mse = error / (n * dimension)
    return {'mse': float(mse.mean()), 'target_energy_normalized_mse': float(error.sum() / max(yy.sum(), 1e-20)),
            'centered_normalized_mse': float(error.sum() / centered.sum()),
            'per_map_mse': mse.tolist(), 'paired_positions_per_map': n}
