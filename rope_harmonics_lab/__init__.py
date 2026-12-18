"""Toy simulation: key-quantization harmonics vs RoPE shift invariance."""
from .core import (
    alias_frequency,
    attention_shift_experiment,
    channel_fidelity,
    harmonic_coeff,
    harmonic_powers,
    pair_logit_error,
    quantize,
    quantize_codebook,
    quantize_dithered,
    quantize_stochastic,
    rope_rotate,
    rope_thetas,
)

__all__ = [
    "alias_frequency",
    "attention_shift_experiment",
    "channel_fidelity",
    "harmonic_coeff",
    "harmonic_powers",
    "pair_logit_error",
    "quantize",
    "quantize_codebook",
    "quantize_dithered",
    "quantize_stochastic",
    "rope_rotate",
    "rope_thetas",
]
