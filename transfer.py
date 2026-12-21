"""Transfer only the deterministic policy and its observation statistics."""
import torch
from locomotion import set_filter


def snapshot(runner, seconds):
    alg = runner.alg
    model = alg.actor_critic
    actor = model.actor_teacher_backbone
    return dict(actor=actor.state_dict(), action_filter=getattr(actor, "filter_weights", None),
                count=actor.obs_normalizer.count,
                critic_count=model.critic_obs_normalizer.count, model=model.state_dict(),
                optimizer=alg.optimizer.state_dict(), k=alg.k_value,
                lr=alg.learning_rate, iteration=runner.current_learning_iteration,
                seconds=seconds)


def inherit(model, data):
    actor = model.actor_teacher_backbone
    set_filter(model, data.get("action_filter"))
    actor.load_state_dict(data["actor"], strict=True)
    actor.obs_normalizer.count = data["count"]


def restore(runner, data):
    alg = runner.alg
    set_filter(alg.actor_critic, data.get("action_filter"))
    alg.actor_critic.load_state_dict(data["model"], strict=True)
    alg.actor_critic.actor_teacher_backbone.obs_normalizer.count = data["count"]
    alg.actor_critic.critic_obs_normalizer.count = data["critic_count"]
    alg.optimizer.load_state_dict(data["optimizer"])
    alg.k_value = data["k"].to(alg.device)
    alg.learning_rate = data["lr"]
    runner.current_learning_iteration = data["iteration"]
    return data["seconds"]


def freeze_first(model):
    layer = model.actor_teacher_backbone.actor[0]
    assert isinstance(layer, torch.nn.Linear)
    layer.requires_grad_(False)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def checkpoints(folder):
    return sorted(folder.glob("model_*.pt"), key=lambda f: int(f.stem.split("_")[-1]))
