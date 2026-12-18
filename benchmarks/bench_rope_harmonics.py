"""Benchmark tables for rope-harmonics-lab. Run: python benchmarks/bench_rope_harmonics.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rope_harmonics_lab.core import (  # noqa: E402
    alias_frequency,
    attention_shift_experiment,
    channel_fidelity,
    harmonic_coeff,
    harmonic_powers,
    pair_logit_error,
    quantize,
    quantize_dithered,
    quantize_stochastic,
)

PHI = np.linspace(0, 2 * np.pi, 8192, endpoint=False)


def shares(err, max_order=12):
    p = harmonic_powers(err, max_order)
    return p / p.sum()


def rms(e):
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


print("== 1. Selection rule: harmonic power shares (orders 0..12), a=1, step=0.25")
levels = np.array([-1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0])
cases = [
    ("symmetric uniform", dict(step=0.25)),
    ("asymmetric offset=0.37", dict(step=0.25, offset=0.37)),
    ("symmetric clip=2", dict(step=0.25, clip=2)),
    ("dynamic per-token scale", dict(step=0.25, dynamic_scale=True)),
    ("odd codebook", dict(codebook=levels)),
    ("asymmetric codebook +0.07", dict(codebook=levels + 0.07)),
]
print("case                        rms    " + " ".join(f"h{k:<5}" for k in range(13)))
for name, kw in cases:
    e = pair_logit_error(PHI, **kw)
    print(f"{name:26s} {rms(e):.4f} " + " ".join(f"{v:.3f}" for v in shares(e)))

print("\n== 2. Zero-point offset scan: odd-harmonic share vs offset (step=0.25)")
for offset in (0.0, 0.05, 0.1, 0.2, 0.3, 0.37, 0.5):
    s = shares(pair_logit_error(PHI, step=0.25, offset=offset))
    print(f"offset={offset:.2f}  odd={s[1]+s[3]+s[5]+s[7]+s[9]+s[11]:.3f}  "
          f"0mod4={s[0]+s[4]+s[8]+s[12]:.3f}  2mod4={s[2]+s[6]+s[10]:.2e}")

print("\n== 3. Bit width: RMS halves, harmonic shares migrate (a=1, step=2/2^bits)")
for bits in range(1, 9):
    e = pair_logit_error(PHI, step=2 / 2 ** bits)
    s = shares(e, 16)
    print(f"bits={bits} rms={rms(e):.5f}  DC={s[0]:.3f} h4={s[4]:.3f} "
          f"h8={s[8]:.3f} h12={s[12]:.3f} h16={s[16]:.3f}  "
          f"dominant={int(np.argmax(s[1:]) + 1)}")

print("\n== 4. Amplitude/step scan: coefficient sign flips (step=1)")
for ratio in (0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0):
    e = pair_logit_error(PHI, a=ratio, step=1.0)
    s = shares(e, 16)
    print(f"a/step={ratio:5.1f} rms/a={rms(e)/ratio:.4f}  "
          f"Re c4={harmonic_coeff(e, 4).real:+.3f} Re c8={harmonic_coeff(e, 8).real:+.3f}  "
          f"dominant={int(np.argmax(s[1:]) + 1)}")

print("\n== 5. Query-key angle delta: 4th harmonic amplitude/phase (step=0.25)")
for delta in (0.0, 0.4, 0.8, 1.2, 1.6):
    e = pair_logit_error(PHI, delta=delta)
    c = harmonic_coeff(e, 4)
    print(f"delta={delta:.1f} |c4|={abs(c):.4f} arg(c4)={np.angle(c):+.3f} rms={rms(e):.4f}")

print("\n== 6. Selective cancellation: two pairs, key phase difference")
single = harmonic_powers(pair_logit_error(PHI), 12)
for dph in (0.0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2):
    e = pair_logit_error(PHI) + pair_logit_error(PHI, key_phase=dph)
    p = harmonic_powers(e, 12)
    print(f"dphase={dph:.3f} rms={rms(e):.4f}  h4 power={p[4]:.5f} "
          f"(single {single[4]:.5f})  h8 power={p[8]:.5f} (single {single[8]:.5f})")

print("\n== 7. Integer position shifts: spectral peak vs predicted alias set {alias(4k*theta)}")
s_idx = np.arange(8192)
for theta in (0.1, 0.5, 1.0, 1.5, 2.0, 2.8):
    e = pair_logit_error(s_idx * theta)
    spec = np.abs(np.fft.rfft(e - e.mean()))
    freqs = np.fft.rfftfreq(len(s_idx)) * 2 * np.pi
    peak = freqs[np.argmax(spec)]
    predicted = [alias_frequency(4 * k * theta) for k in range(1, 9)]
    nearest = min(predicted, key=lambda p: abs(p - peak))
    print(f"theta={theta:.1f} peak={peak:.3f} nearest predicted={nearest:.3f} "
          f"alias(4theta)={alias_frequency(4 * theta):.3f}")

print("\n== 8. Attention stability vs fidelity (d=64, 128 keys, 4 bit)")
for mode in ("post", "pre", "asym", "dither", "stochastic"):
    out = attention_shift_experiment(np.random.default_rng(1), mode=mode)
    cells = "  ".join(f"s={s}: KLown={v[0]:.5f} KLexact={v[1]:.5f} rms={v[2]:.4f}"
                       for s, v in out.items() if s in (1, 64, 1000))
    print(f"{mode:11s} {cells}")

print("\n== 9. Bit width in attention: post-frame KLown at shift 1000 vs pre-frame KLexact")
for bits in (2, 3, 4, 6, 8):
    post = attention_shift_experiment(np.random.default_rng(1), mode="post", bits=bits)
    pre = attention_shift_experiment(np.random.default_rng(1), mode="pre", bits=bits)
    print(f"bits={bits} post KLown(1000)={post[1000][0]:.6f}  "
          f"pre KLown(1000)={pre[1000][0]:.2e}  pre KLexact={pre[1000][1]:.6f}  "
          f"post KLexact={post[1000][1]:.6f}")

print("\n== 10. Fidelity by frame: unequal pair-coordinate variance")
for var_ratio in (1.0, 4.0, 16.0, 64.0):
    pre, post = channel_fidelity(np.random.default_rng(2), var_ratio=var_ratio)
    pre_s, post_s = channel_fidelity(np.random.default_rng(2),
                                     var_ratio=var_ratio, shared_scale=True)
    print(f"var_ratio={var_ratio:5.1f}  per-coord step: pre={pre:.4f} post={post:.4f} | "
          f"shared step: pre={pre_s:.4f} post={post_s:.4f} (post/pre={post_s/pre_s:.3f})")

print("\n== 11. Dither / stochastic rounding: harmonic share averaged over 64 redraws")
rng = np.random.default_rng(3)
kx, ky = np.cos(PHI), np.sin(PHI)
qx, qy = np.cos(PHI + 0.7), np.sin(PHI + 0.7)
for name, fn in [
    ("plain symmetric", lambda x: quantize(x, 0.25)),
    ("subtractive dither", lambda x: quantize_dithered(x, 0.25, rng, True)),
    ("non-subtractive dither", lambda x: quantize_dithered(x, 0.25, rng, False)),
    ("stochastic rounding", lambda x: quantize_stochastic(x, 0.25, rng)),
]:
    acc, rms_acc = np.zeros(13), 0.0
    for _ in range(64):
        e = qx * (fn(kx) - kx) + qy * (fn(ky) - ky)
        acc += shares(e)
        rms_acc += rms(e)
    acc /= 64
    print(f"{name:24s} rms={rms_acc/64:.4f}  mean h4 share={acc[4]:.4f}  "
          f"mean max-order share={acc[1:].max():.4f}  DC share={acc[0]:.4f}")

print("\n== 12. Many keys, random phases: mean logit error (per-key rms unchanged)")
rng = np.random.default_rng(4)
for n in (1, 4, 16, 64, 256, 1024):
    phases = rng.uniform(0, 2 * np.pi, n)
    e = np.mean([pair_logit_error(PHI, key_phase=float(ph)) for ph in phases], axis=0)
    p = harmonic_powers(e, 12)
    print(f"N={n:5d} mean-err rms={rms(e):.4f}  h4 amplitude={2*np.sqrt(p[4]):.4f}  "
          f"DC={e.mean():+.4f}")
