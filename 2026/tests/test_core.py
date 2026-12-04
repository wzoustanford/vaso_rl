"""Run from 2026/:  ../venv/bin/python -m unittest discover tests"""
import unittest

import numpy as np

from vaso import data, rewards, wis


class Rewards(unittest.TestCase):
    def test_hand_case(self):
        mbp = np.array([60., 60, 60, 60, 70, 70, 70, 70])
        lactate = np.array([4., 4, 4, 4, 4, 4, 3, 3])
        sofa = np.array([9., 9, 9, 9, 9, 9, 9, 8])
        norepi = np.array([.3, .3, .3, .3, .2, .2, .2, .2])
        c = rewards.reward_components(mbp, lactate, sofa, norepi, died=True)
        self.assertEqual(c["base"].tolist(), [1] * 7)
        self.assertEqual(c["mbp"].tolist(), [1, 1, 1, 1, 0, 0, 0])            # below 65 now, >= 65 four hours on
        self.assertEqual(c["lactate"].tolist(), [1, 1, 1, 1, 1, 1, 0])        # row min(t+6, 7) is lower
        self.assertEqual(c["sofa"].tolist(), [0, 3, 3, 3, 3, 3, 3])
        self.assertEqual(c["norepinephrine"].tolist(), [1, 1, 1, 1, 0, 0, 0])
        self.assertEqual(c["mortality"].tolist(), [0, 0, 0, 0, 0, 0, -20])
        n = rewards.named_rewards(c)
        np.testing.assert_allclose(n["cd"] + n["terminal"], n["cd_total"])

    def test_survivor_has_no_penalty(self):
        x = np.arange(5.)
        self.assertEqual(rewards.reward_components(x, x, x, x, died=False)["mortality"].sum(), 0)


class Actions(unittest.TestCase):
    def test_bins(self):
        vp1 = np.array([0, 0, 0, 0, 1, 1])
        vp2 = np.array([0.0, 0.05, 0.1, 0.5, 0.45, 21.0])
        self.assertEqual(data.discretise_actions(vp1, vp2).tolist(), [0, 0, 1, 4, 9, 9])


class WIS(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True, True, False], [True, True, True]])
        self.pc = np.full((2, 3), 0.25)
        self.pm = np.array([[0.5, 0.125, 0.9], [0.5, 0.5, 0.25]])             # ratios [2, .5, pad], [2, 2, 1]
        self.r = {"x": np.array([[1., 0, 99], [1, 1, 1]])}                    # returns 1 and 3 (padding ignored)

    def test_hand_case_without_clipping(self):
        w, _, _ = wis.trajectory_weights(self.pm, self.pc, self.mask, clip_pct=None)
        np.testing.assert_allclose(w, [0.25, 1], rtol=1e-6)      # products 1 and 4, scaled so the largest is 1
        out = wis.evaluate(self.pm, self.pc, self.mask, self.r, clip_pct=None, n_boot=10)
        self.assertAlmostEqual(out["x"]["wis"], (1 * 1 + 4 * 3) / 5, places=6)
        self.assertAlmostEqual(out["x"]["clinician"], 2.0)

    def test_same_policy_gives_observed_mean(self):
        out = wis.evaluate(self.pc, self.pc, self.mask, self.r)
        self.assertAlmostEqual(out["x"]["wis"], 2.0, places=6)
        self.assertAlmostEqual(out["diagnostics"]["ess_frac"], 1.0, places=6)

    def test_weights_stay_inside_clip_bounds(self):
        rng = np.random.default_rng(0)
        mask = np.ones((50, 20), bool)
        w, _, (lo, hi) = wis.trajectory_weights(rng.uniform(.01, 1, (50, 20)), rng.uniform(.01, 1, (50, 20)), mask)
        self.assertTrue((w >= lo).all() and (w <= hi).all())


class Causality(unittest.TestCase):
    def test_output_ignores_current_action_and_the_future(self):
        import torch
        from vaso.model import CausalTransformer
        torch.manual_seed(0)
        m = CausalTransformer().eval()
        s, a = torch.randn(3, 30, 17), torch.randint(0, 10, (3, 30))
        t = 12
        s2, a2 = s.clone(), a.clone()
        s2[:, t + 1:] = torch.randn(3, 30 - t - 1, 17)          # later states
        a2[:, t:] = (a[:, t:] + 3) % 10                          # the action at t and every later action
        with torch.no_grad():
            y, y2 = m(s, a), m(s2, a2)
        self.assertTrue(torch.allclose(y[:, :t + 1], y2[:, :t + 1], atol=1e-6))
        self.assertFalse(torch.allclose(y[:, t + 1:], y2[:, t + 1:], atol=1e-6))
        a3 = a.clone(); a3[:, t - 1] = (a[:, t - 1] + 3) % 10    # the previous action does reach step t
        with torch.no_grad():
            self.assertFalse(torch.allclose(y[:, t], m(s, a3)[:, t], atol=1e-6))


class SameArchitecture(unittest.TestCase):
    def test_every_network_is_the_same_transformer(self):
        from vaso import qlearn
        from vaso.irl import gcl, iqlearn, maxent
        from vaso.model import CausalTransformer
        size = sum(p.numel() for p in CausalTransformer().parameters())
        nets = {"maxent": [maxent.RewardModel()], "gcl": [gcl.GCL().cost, gcl.GCL().sampler],
                "iqlearn": [iqlearn.IQ().q, iqlearn.IQ().target],
                "stage 2": [getattr(qlearn.DoubleQ(), n) for n in ("q1", "q2", "t1", "t2")]}
        for name, group in nets.items():
            for net in group:
                self.assertIsInstance(net, CausalTransformer, name)
                self.assertEqual(sum(p.numel() for p in net.parameters()), size, name)


if __name__ == "__main__":
    unittest.main()
