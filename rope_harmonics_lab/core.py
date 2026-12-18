"""Toy model of predictable harmonics when key quantization breaks RoPE
shift invariance (arXiv:2612.27635).

One RoPE pair: key of amplitude ``a`` and query of amplitude ``b`` at a
fixed relative angle ``delta``.  A global position shift rotates both by
``phi``; exact attention is invariant.  Quantizing the *rotated* key
coordinate-wise makes the logit error a function of ``phi``.

Selection rule (derived here, checked numerically): if the scalar
quantizer is odd, ``Q(-x) = -Q(x)`` (symmetric uniform, symmetric
clipping, symmetric codebooks, sign), the error of each coordinate is an
odd-harmonic series in ``phi``; projecting onto the co-rotating query
keeps only harmonics ``0, 4, 8, ...`` of ``phi``.  An asymmetric
quantizer (nonzero zero-point) breaks oddness: its even error component
adds the odd harmonics ``1, 3, 5, ...``.  Harmonics ``2 mod 4`` are
forbidden for *any* coordinate-wise quantizer applied identically to
both coordinates of the pair.
Quantizing *before* RoPE (changing the quantization coordinate frame)
restores exact shift invariance: the error rotates with the key.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- quantizers
def quantize(x, step, offset=0.0, clip=None):
    """Uniform quantizer; ``offset`` is the zero-point in units of step.

    offset=0 -> odd/symmetric.  ``clip`` caps |level index| (symmetric
    saturation, still odd when offset=0).
    """
    x = np.asarray(x, dtype=float)
    idx = np.round(x / step - offset)
    if clip is not None:
        idx = np.clip(idx, -clip, clip)
    return step * (idx + offset)


def quantize_codebook(x, levels):
    """Nearest-level quantizer with an arbitrary (possibly asymmetric) codebook."""
    levels = np.asarray(levels, dtype=float)
    x = np.asarray(x, dtype=float)
    idx = np.abs(x[..., None] - levels).argmin(axis=-1)
    return levels[idx]


def quantize_dithered(x, step, rng, subtractive=True):
    """Uniform dither in [-step/2, step/2); optionally subtracted back out."""
    u = rng.uniform(-step / 2, step / 2, size=np.shape(x))
    y = quantize(np.asarray(x, dtype=float) + u, step)
    return y - u if subtractive else y


def quantize_stochastic(x, step, rng):
    """Stochastic rounding to the two neighbouring grid points (unbiased)."""
    x = np.asarray(x, dtype=float)
    lo = np.floor(x / step)
    frac = x / step - lo
    return step * (lo + (rng.random(np.shape(x)) < frac))


# ------------------------------------------------------------- single pair
def pair_logit_error(phi, a=1.0, b=1.0, delta=0.7, step=0.25, offset=0.0,
                     clip=None, key_phase=0.0, dynamic_scale=False,
                     codebook=None):
    """Logit error vs global shift ``phi`` for one RoPE pair.

    Key angle = phi + key_phase, query angle = phi + key_phase + delta.
    The key is quantized after rotation (the usual KV-cache layout).
    ``dynamic_scale`` rescales step by the per-token max |coordinate|
    (relative to ``a``), as in per-token dynamic quantization.
    """
    phi = np.asarray(phi, dtype=float)
    ang = phi + key_phase
    kx, ky = a * np.cos(ang), a * np.sin(ang)
    qx, qy = b * np.cos(ang + delta), b * np.sin(ang + delta)
    if codebook is not None:
        ex = quantize_codebook(kx, codebook) - kx
        ey = quantize_codebook(ky, codebook) - ky
    elif dynamic_scale:
        s = step * np.maximum(np.abs(kx), np.abs(ky)) / a
        ex = quantize(kx, s, offset, clip) - kx
        ey = quantize(ky, s, offset, clip) - ky
    else:
        ex = quantize(kx, step, offset, clip) - kx
        ey = quantize(ky, step, offset, clip) - ky
    return qx * ex + qy * ey


def harmonic_powers(err, max_order=12):
    """Power per harmonic order 0..max_order of a signal sampled uniformly
    over [0, 2*pi).  Order 0 is the mean (DC); order k>0 sums both
    quadratures.  Returns array of length max_order+1 (unnormalised)."""
    err = np.asarray(err, dtype=float)
    n = len(err)
    spec = np.fft.rfft(err) / n
    power = np.abs(spec) ** 2
    power[1:] *= 2.0  # fold negative frequencies
    out = np.zeros(max_order + 1)
    m = min(max_order + 1, len(power))
    out[:m] = power[:m]
    return out


def harmonic_coeff(err, order):
    """Complex Fourier coefficient c_order (err ~ sum c_k e^{ik phi})."""
    err = np.asarray(err, dtype=float)
    spec = np.fft.rfft(err) / len(err)
    return spec[order]


def alias_frequency(omega):
    """Fold a continuous angular frequency to [0, pi] for integer sampling."""
    w = np.mod(omega, 2 * np.pi)
    return np.minimum(w, 2 * np.pi - w)


# ------------------------------------------------------------------- RoPE
def rope_thetas(d, base=10000.0):
    return base ** (-np.arange(0, d, 2) / d)


def rope_rotate(x, positions, thetas):
    """x: (..., d) paired coordinates; positions broadcast over leading dims."""
    x = np.asarray(x, dtype=float)
    pos = np.asarray(positions, dtype=float)
    ang = pos[..., None] * thetas  # (..., d/2)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * np.cos(ang) - x1 * np.sin(ang)
    out[..., 1::2] = x0 * np.sin(ang) + x1 * np.cos(ang)
    return out


def attention_shift_experiment(rng, d=64, n_keys=128, bits=4, shifts=(0, 1, 7, 64, 1000),
                               mode="post", key_scale=1.0):
    """One query, n_keys keys; shift every position by s and measure how
    much quantized attention moves vs its own s=0 output (stability) and
    vs exact attention (fidelity).

    mode: 'post' quantize rotated keys (symmetric), 'pre' quantize keys
    before RoPE (frame change), 'asym' post with zero-point offset,
    'dither' post with subtractive dither redrawn per shift,
    'stochastic' post with stochastic rounding redrawn per shift.
    Returns dict shift -> (kl_vs_own0, kl_vs_exact, logit_err_rms).
    """
    thetas = rope_thetas(d)
    q = rng.normal(size=d)
    keys = rng.normal(size=(n_keys, d)) * key_scale
    kpos = np.arange(n_keys)
    qpos = n_keys
    step = 2.0 * 3.0 * key_scale / (2 ** bits)  # ~ +-3 sigma range

    def logits(shift):
        qr = rope_rotate(q, qpos + shift, thetas)
        if mode == "pre":
            kq = rope_rotate(quantize(keys, step), kpos + shift, thetas)
        else:
            kr = rope_rotate(keys, kpos + shift, thetas)
            if mode == "post":
                kq = quantize(kr, step)
            elif mode == "asym":
                kq = quantize(kr, step, offset=0.37)
            elif mode == "dither":
                kq = quantize_dithered(kr, step, rng, subtractive=True)
            elif mode == "stochastic":
                kq = quantize_stochastic(kr, step, rng)
            else:
                raise ValueError(mode)
        return kq @ qr / np.sqrt(d)

    def exact_logits(shift):
        qr = rope_rotate(q, qpos + shift, thetas)
        kr = rope_rotate(keys, kpos + shift, thetas)
        return kr @ qr / np.sqrt(d)

    def softmax(z):
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def kl(p, qq):
        return float(np.sum(p * np.log(p / qq)))

    base = softmax(logits(0))
    out = {}
    for s in shifts:
        lg = logits(s)
        ex = exact_logits(s)
        out[s] = (kl(softmax(lg), base), kl(softmax(lg), softmax(ex)),
                  float(np.sqrt(np.mean((lg - ex) ** 2))))
    return out


def channel_fidelity(rng, n=200_000, bits=4, var_ratio=16.0, shared_scale=False):
    """MSE of key quantization, pre- vs post-RoPE frame, when the two
    coordinates of a pair have unequal variance (var_ratio).

    Per-coordinate steps calibrated to +-3 sigma of each coordinate:
    total MSE is frame-invariant (it tracks total variance either way),
    so the frame change is free.  With one *shared* step for both
    coordinates (calibrated to the larger sigma in that frame), rotation
    equalises coordinate variances, so the post-RoPE frame gets a smaller
    step and lower MSE -- fidelity bought with shift instability.
    Returns (mse_pre, mse_post)."""
    sx, sy = np.sqrt(var_ratio), 1.0
    kx = rng.normal(scale=sx, size=n)
    ky = rng.normal(scale=sy, size=n)
    phi = rng.uniform(0, 2 * np.pi, size=n)
    rx = kx * np.cos(phi) - ky * np.sin(phi)
    ry = kx * np.sin(phi) + ky * np.cos(phi)
    s_rot = np.sqrt((var_ratio + 1) / 2)
    if shared_scale:
        step_pre = 6 * sx / 2 ** bits
        step_post = 6 * s_rot / 2 ** bits
        ex = quantize(kx, step_pre) - kx
        ey = quantize(ky, step_pre) - ky
        erx = quantize(rx, step_post) - rx
        ery = quantize(ry, step_post) - ry
    else:
        ex = quantize(kx, 6 * sx / 2 ** bits) - kx
        ey = quantize(ky, 6 * sy / 2 ** bits) - ky
        erx = quantize(rx, 6 * s_rot / 2 ** bits) - rx
        ery = quantize(ry, 6 * s_rot / 2 ** bits) - ry
    return (float(np.mean(ex ** 2 + ey ** 2)),
            float(np.mean(erx ** 2 + ery ** 2)))
