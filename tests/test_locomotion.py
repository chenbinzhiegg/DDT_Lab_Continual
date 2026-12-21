from types import SimpleNamespace as NS
import unittest

from locomotion import configure_legs, configure_tracking


class TestLocomotion(unittest.TestCase):
    def test_scaled_pd(self):
        actions = NS(fl_leg_pos=NS(), fr_leg_pos=NS(), fl_foot_vel=NS(scale=5.0))
        cfg = NS(actions=actions)
        configure_legs(cfg, "scaled-pd")
        for leg in (actions.fl_leg_pos, actions.fr_leg_pos):
            self.assertAlmostEqual(leg.scale[".*_hip_joint"] * 600, 10)
            self.assertAlmostEqual(leg.scale[".*_thigh_joint"] * 400, 20)
            self.assertAlmostEqual(leg.scale[".*_calf_joint"] * 400, 20)
        self.assertEqual(actions.fl_foot_vel.scale, 5.0)
        with self.assertRaises(ValueError):
            configure_legs(cfg, "unknown")

    def test_tracking(self):
        term = NS(params={})
        cfg = NS(rewards=NS(track_lin_vel_xy_exp=term))
        rc = {"policy": {}, "algorithm": {}}
        configure_tracking(cfg, rc)
        self.assertEqual((term.weight, term.params["std"]), (4.0, 0.2))
        self.assertEqual(rc["policy"]["init_noise_std"], 0.45)
        self.assertEqual(rc["algorithm"]["entropy_coef"], 0.001)
