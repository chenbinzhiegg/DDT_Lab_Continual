"""Shared low-speed flat environment. Import only after AppLauncher."""
import importlib
import gymnasium as gym
from locomotion import configure_legs, configure_tracking


def make_env(plan, seed, speed, num_envs=64):
    key = "DDT-Velocity-Flat-D1H-v0"
    entries = gym.spec(key).kwargs
    cfg = entries["env_cfg_entry_point"]()
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = num_envs, seed, "cuda:0"
    # Mirror worker.config for a flat deterministic probe, including old implicit runs.
    configure_legs(cfg, plan.get("legs", "implicit"))
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = False
    cmd.rel_heading_envs = cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    cmd.ranges.lin_vel_x = speed if isinstance(speed, tuple) else (speed, speed)
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = cfg.events.base_external_force_torque = None
    mod, attr = entries["np3o_cfg_entry_point"].split(":")
    rc = getattr(importlib.import_module(mod), attr)()
    if plan.get("precision"):
        configure_tracking(cfg, rc)
    return gym.make(key, cfg=cfg), rc
