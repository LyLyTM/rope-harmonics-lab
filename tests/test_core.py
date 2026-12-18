import unittest

import numpy as np

from rope_harmonics_lab.core import (
    alias_frequency,
    attention_shift_experiment,
    channel_fidelity,
    harmonic_coeff,
    harmonic_powers,
    pair_logit_error,
    quantize,
    quantize_stochastic,
    rope_rotate,
    rope_thetas,
)

PHI = np.linspace(0, 2 * np.pi, 8192, endpoint=False)


def shares(err, max_order=12):
    p = harmonic_powers(err, max_order)
    return p / p.sum()


class TestSelectionRules(unittest.TestCase):
    def test_symmetric_only_multiples_of_four(self):
        s = shares(pair_logit_error(PHI, step=0.25))
        for k in range(13):
            if k % 4:
                self.assertLess(s[k], 1e-12, k)
        self.assertGreater(s[4] + s[8] + s[12], 0.5)

    def test_asymmetric_adds_odd_never_two_mod_four(self):
        s = shares(pair_logit_error(PHI, step=0.25, offset=0.37))
        for k in (2, 6, 10):
            self.assertLess(s[k], 1e-12, k)
        self.assertGreater(s[1] + s[3] + s[5] + s[7], 0.3)

    def test_symmetric_clipping_keeps_rule(self):
        s = shares(pair_logit_error(PHI, step=0.25, clip=2))
        for k in range(13):
            if k % 4:
                self.assertLess(s[k], 1e-12, k)

    def test_odd_codebook_keeps_rule_asymmetric_breaks_it(self):
        levels = np.array([-1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0])
        s = shares(pair_logit_error(PHI, codebook=levels))
        self.assertLess(s[1] + s[3] + s[5], 1e-12)
        s2 = shares(pair_logit_error(PHI, codebook=levels + 0.07))
        self.assertGreater(s2[1] + s2[3] + s2[5], 0.1)
        self.assertLess(s2[2] + s2[6] + s2[10], 1e-12)

    def test_dynamic_scale_keeps_rule_and_lowers_rms(self):
        fixed = pair_logit_error(PHI, step=0.25)
        dyn = pair_logit_error(PHI, step=0.25, dynamic_scale=True)
        s = shares(dyn)
        self.assertLess(s[1] + s[2] + s[3] + s[5] + s[6] + s[7], 1e-12)
        self.assertLess(np.sqrt(np.mean(dyn ** 2)), np.sqrt(np.mean(fixed ** 2)))

    def test_rule_holds_for_other_amplitudes_and_angles(self):
        for a, delta in [(0.3, 0.0), (2.7, 1.9), (5.0, -0.4)]:
            s = shares(pair_logit_error(PHI, a=a, delta=delta, step=0.4))
            for k in range(13):
                if k % 4:
                    self.assertLess(s[k], 1e-10, (a, delta, k))


class TestMigrationAndCancellation(unittest.TestCase):
    def test_rms_halves_per_bit(self):
        rms = [np.sqrt(np.mean(pair_logit_error(PHI, step=2 / 2 ** b) ** 2))
               for b in range(2, 9)]
        for lo, hi in zip(rms, rms[1:]):
            self.assertAlmostEqual(hi / lo, 0.5, delta=0.06)

    def test_harmonic_share_migrates_nonmonotonically(self):
        h4 = [shares(pair_logit_error(PHI, step=2 / 2 ** b))[4]
              for b in range(1, 9)]
        self.assertLess(h4[1], h4[0])   # 2 bit: h4 nearly vanishes
        self.assertGreater(h4[4], h4[3])  # 5 bit: h4 back on top

    def test_phase_offset_pi_over_4_cancels_fourth(self):
        e = pair_logit_error(PHI) + pair_logit_error(PHI, key_phase=np.pi / 4)
        p = harmonic_powers(e, 12)
        single = harmonic_powers(pair_logit_error(PHI), 12)
        self.assertLess(p[4], 1e-12)
        self.assertAlmostEqual(p[8], 4 * single[8], delta=1e-9)

    def test_phase_offset_pi_over_8_cancels_eighth(self):
        e = pair_logit_error(PHI) + pair_logit_error(PHI, key_phase=np.pi / 8)
        p = harmonic_powers(e, 12)
        self.assertLess(p[8], 1e-12)
        self.assertGreater(p[4], 0)

    def test_many_keys_harmonic_averages_down_dc_floor(self):
        rng = np.random.default_rng(4)
        amps = []
        for n in (1, 64):
            phases = rng.uniform(0, 2 * np.pi, n)
            e = np.mean([pair_logit_error(PHI, key_phase=float(ph))
                         for ph in phases], axis=0)
            amps.append(2 * np.sqrt(harmonic_powers(e, 12)[4]))
        self.assertLess(amps[1], amps[0] / 3)


class TestAliasing(unittest.TestCase):
    def test_alias_fold(self):
        self.assertAlmostEqual(alias_frequency(0.4), 0.4)
        self.assertAlmostEqual(alias_frequency(4.0), 2 * np.pi - 4.0)
        self.assertAlmostEqual(alias_frequency(2 * np.pi + 0.3), 0.3)

    def test_integer_shift_peaks_on_predicted_alias_set(self):
        s = np.arange(8192)
        for theta in (0.1, 0.5, 1.0, 1.5, 2.0, 2.8):
            e = pair_logit_error(s * theta)
            spec = np.abs(np.fft.rfft(e - e.mean()))
            freqs = np.fft.rfftfreq(len(s)) * 2 * np.pi
            peak = freqs[np.argmax(spec)]
            predicted = [alias_frequency(4 * k * theta) for k in range(1, 9)]
            self.assertLess(min(abs(peak - p) for p in predicted), 0.01,
                            (theta, peak, predicted))


class TestFrameChange(unittest.TestCase):
    def test_rope_exact_shift_invariance(self):
        rng = np.random.default_rng(0)
        d = 32
        thetas = rope_thetas(d)
        q, k = rng.normal(size=d), rng.normal(size=d)
        base = rope_rotate(q, 50, thetas) @ rope_rotate(k, 20, thetas)
        for shift in (1, 7, 1000):
            moved = (rope_rotate(q, 50 + shift, thetas)
                     @ rope_rotate(k, 20 + shift, thetas))
            self.assertAlmostEqual(base, moved, places=10)

    def test_pre_frame_exactly_stable_post_is_not(self):
        pre = attention_shift_experiment(np.random.default_rng(1), mode="pre")
        post = attention_shift_experiment(np.random.default_rng(1), mode="post")
        for s, (kl_own, _, _) in pre.items():
            self.assertLess(abs(kl_own), 1e-12, s)
        self.assertGreater(post[1000][0], 1e-3)
        # stability is not fidelity: pre still has error vs exact
        self.assertGreater(pre[1000][1], 1e-3)

    def test_dither_trades_harmonics_for_jitter(self):
        post = attention_shift_experiment(np.random.default_rng(1), mode="post")
        dith = attention_shift_experiment(np.random.default_rng(1), mode="dither")
        # redrawn dither moves attention at least as much as the harmonics do
        self.assertGreater(dith[1000][0], post[1000][0])

    def test_channel_fidelity_frame_invariant_per_coordinate(self):
        pre, post = channel_fidelity(np.random.default_rng(2), var_ratio=16.0)
        self.assertAlmostEqual(pre / post, 1.0, delta=0.02)

    def test_shared_scale_post_frame_wins_fidelity(self):
        pre, post = channel_fidelity(np.random.default_rng(2), var_ratio=16.0,
                                     shared_scale=True)
        self.assertLess(post, 0.75 * pre)


class TestQuantizers(unittest.TestCase):
    def test_symmetric_quantizer_is_odd(self):
        x = np.linspace(-2, 2, 1001)
        np.testing.assert_allclose(quantize(-x, 0.25), -quantize(x, 0.25))

    def test_stochastic_rounding_unbiased_but_noisier(self):
        rng = np.random.default_rng(3)
        x = np.full(200_000, 0.31)
        y = quantize_stochastic(x, 0.25, rng)
        self.assertAlmostEqual(y.mean(), 0.31, delta=0.005)
        self.assertGreater(np.sqrt(np.mean((y - x) ** 2)),
                           abs(quantize(x, 0.25)[0] - 0.31))

    def test_harmonic_coeff_matches_parseval(self):
        e = pair_logit_error(PHI, offset=0.2)
        p = harmonic_powers(e, 4096)  # full rfft range: exact Parseval
        self.assertAlmostEqual(p.sum(), np.mean(e ** 2), delta=1e-6)
        self.assertAlmostEqual(abs(harmonic_coeff(e, 0)), abs(e.mean()),
                               places=10)


if __name__ == "__main__":
    unittest.main()
