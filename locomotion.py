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


def configure_refinement(cfg, rc):
    """Only for low-speed fine-tuning. Keep dynamics, resets and testing intact."""
    cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.12
    rc["policy"].update(imi_flag=False, init_noise_std=0.12)
    rc["algorithm"].update(schedule="fixed", learning_rate=3e-6, entropy_coef=0.)
    # Reduce observation noise for the final tracking phase. No change to eval.
    for key in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        noise = getattr(cfg.observations.policy, key).noise
        if noise is not None:
            noise.n_min *= 0.25
            noise.n_max *= 0.25


def refine_head(alg):
    import torch
    model = alg.actor_critic
    actor = model.actor_teacher_backbone
    actor.requires_grad_(False)
    actor.actor.requires_grad_(True)
    model.std.requires_grad_(False)
    # Runner.learn calls train() recursively. Keep source statistics fixed.
    actor.register_forward_pre_hook(_keep_eval)
    head = list(actor.actor.parameters())
    head_ids = {id(x) for x in head}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    alg.optimizer = torch.optim.Adam([{"params": head, "lr": alg.learning_rate},
                                      {"params": other, "lr": 3e-4}])


def _keep_eval(module, inputs):
    module.eval()


def configure_a_ablation(cfg, rc, variant):
    """One change per A transfer screening run."""
    if variant == "noise":
        rc["policy"]["init_noise_std"] = 0.12
    elif variant == "reward":
        cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.5
    elif variant == "bn_lr":
        rc["algorithm"]["learning_rate"] = 1e-5


def apply_a_ablation(alg, variant):
    """Keep selected source statistics fixed in rollouts and PPO minibatches."""
    import torch
    actor = alg.actor_critic.actor_teacher_backbone
    if variant in ("norm", "bn_norm", "protected"):
        actor.obs_normalizer.register_forward_pre_hook(_keep_eval)
    if variant in ("bn", "bn_lr", "bn_norm", "features", "protected"):
        for block in (actor.mlp_encoder, actor.latent_layer):
            for module in block.modules():
                if isinstance(module, torch.nn.BatchNorm1d):
                    module.register_forward_pre_hook(_keep_eval)
    if variant in ("features", "protected"):
        for module in (actor.mlp_encoder, actor.latent_layer, actor.vel_layer, actor.projector):
            module.requires_grad_(False)
        alg.imi_flag = False


def configure_damping(cfg, rc):
    # Penalize body oscillation during the final low-speed policy update.
    cfg.rewards.ang_vel_xy_l2.weight = -0.2
    cfg.rewards.lin_vel_z_l2.weight = -4.
    rc["policy"]["init_noise_std"] = 0.075
    rc["algorithm"]["learning_rate"] = 1e-6


def _filter_mean(actor, inputs, mean):
    # Last 8 proprioceptive entries are the previously applied action. Isaac
    # clears them at reset, so the filter has no separate state to synchronize.
    if actor.previous_action_weight.numel() == 11:
        from feedback import correct
        return correct(inputs[0], mean, actor.previous_action_weight)
    previous = inputs[0][:, -8:]
    return mean.lerp(previous, actor.previous_action_weight)


def set_filter(model, weights):
    """Apply the same action mean to PPO sampling, likelihoods and inference."""
    actor = model.actor_teacher_backbone
    if hasattr(actor, "_filter_handle"):
        actor._filter_handle.remove()
        del actor._filter_handle
        del actor.previous_action_weight
    if weights is not None:
        if len(weights) == 2:
            leg, wheel = weights
            weights_tensor = [leg, leg, leg, wheel] * 2
        elif len(weights) == 11:
            weights_tensor = weights
        else:
            raise ValueError("Invalid D1H filter dimension")
        beta = next(actor.parameters()).new_tensor(weights_tensor)
        actor.register_buffer("previous_action_weight", beta, persistent=False)
        actor._filter_handle = actor.register_forward_hook(_filter_mean)
    actor.filter_weights = weights
