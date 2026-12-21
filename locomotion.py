"""D1H locomotion settings shared by training and independent replay."""


def configure_legs(cfg, profile):
    if profile == "egg-dc":
        # Historical d1h_flat 2026-12-11 params/env.yaml, before the jump PD change.
        from isaaclab.actuators import DCMotorCfg
        cfg.scene.robot.actuators["legs"] = DCMotorCfg(
            joint_names_expr=[".*(hip|thigh|calf)_joint"], effort_limit=80.0,
            saturation_effort=80.0, velocity_limit=20.0, stiffness=40.0, damping=1.0,
            friction=0.0,
        )
    elif profile == "scaled-pd":
        # Match nominal Kp * action_scale to EGG locomotion without losing support.
        for leg in (cfg.actions.fl_leg_pos, cfg.actions.fr_leg_pos):
            leg.scale = {".*_hip_joint": 10.0 / 600.0, ".*_thigh_joint": 0.05, ".*_calf_joint": 0.05}
    elif profile != "implicit":
        raise ValueError(profile)


def configure_tracking(cfg, rc):
    cfg.rewards.track_lin_vel_xy_exp.weight = 4.0
    cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.2
    rc["policy"]["init_noise_std"] = 0.45
    rc["algorithm"]["entropy_coef"] = 0.001
