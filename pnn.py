"""Two-task progressive policy for D1H, with fixed-rank LoRA and lateral adapters.

The original backbone is preserved as a frozen, task-selectable parent. The
new column starts from its weights; zero-initialized output factors preserve
the initial action function. Lateral linear maps are also low-rank to keep
the D1H adaptation small. The critic and NP3O objectives are unchanged.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from locomotion import set_filter


class LowRankLinear(nn.Module):
    def __init__(self, in_features, out_features, rank, reference, alpha=1.0):
        super().__init__()
        rank = min(rank, in_features, out_features)
        self.a = nn.Parameter(reference.new_empty((rank, in_features)))
        self.b = nn.Parameter(reference.new_zeros((out_features, rank)))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return F.linear(F.linear(x, self.a), self.b) * self.scale


class ProgressiveLinear(nn.Module):
    """A cloned feed-forward map plus a trainable update and old-column input."""
    def __init__(self, base, rank, lateral_rank, lateral):
        super().__init__()
        self.base = base
        if rank:
            self.base.requires_grad_(False)
            self.update = LowRankLinear(base.in_features, base.out_features, rank, base.weight)
        else:
            self.update = None
        self.lateral = (LowRankLinear(base.in_features, base.out_features, lateral_rank, base.weight)
                        if lateral else None)

    def forward(self, x, parent_x):
        result = self.base(x)
        if self.update is not None:
            result = result + self.update(x)
        if self.lateral is not None:
            result = result + self.lateral(parent_x)
        return result


def adapt_block(block, rank, lateral_rank, skip_first=False):
    if isinstance(block, nn.Linear):
        return ProgressiveLinear(block, rank, lateral_rank, True)
    for index, layer in enumerate(block):
        if isinstance(layer, nn.Linear):
            block[index] = ProgressiveLinear(layer, rank, lateral_rank,
                                              not (skip_first and index == 0))
    return block


def paired_block(target, parent, x, old_x):
    """Evaluate corresponding layers, keeping every parent activation detached."""
    if isinstance(target, ProgressiveLinear):
        with torch.no_grad():
            old_out = parent(old_x)
        return target(x, old_x), old_out
    for new_layer, old_layer in zip(target, parent, strict=True):
        with torch.no_grad():
            old_out = old_layer(old_x)
        x = new_layer(x, old_x) if isinstance(new_layer, ProgressiveLinear) else new_layer(x)
        old_x = old_out
    return x, old_x


class TwoColumnActor(nn.Module):
    """Task-incremental actor with explicit source and target selection."""
    def __init__(self, actor, rank, lateral_rank):
        super().__init__()
        self.parent = copy.deepcopy(actor).requires_grad_(False).eval()
        self.target = actor
        if rank:
            self.target.requires_grad_(False)
        self.target.mlp_encoder = adapt_block(actor.mlp_encoder, rank, lateral_rank, skip_first=True)
        self.target.latent_layer = adapt_block(actor.latent_layer, rank, lateral_rank)
        self.target.vel_layer = adapt_block(actor.vel_layer, rank, lateral_rank)
        self.target.actor = adapt_block(actor.actor, rank, lateral_rank)
        self.target.projector = adapt_block(actor.projector, rank, lateral_rank)
        self.active_task = "target"

    @property
    def obs_normalizer(self):
        return self.target.obs_normalizer

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def select_task(self, task):
        if task not in ("source", "target"):
            raise ValueError(task)
        self.active_task = task

    def _inputs(self, current, hist):
        x, h = self.target._normalize(current, hist)
        with torch.no_grad():
            old_x, old_h = self.parent._normalize(current, hist)
        return x, h, old_x, old_h

    @staticmethod
    def _window(current, hist):
        return torch.cat([hist[:, 1:, :], current.unsqueeze(1)], dim=1).flatten(1)

    def _encode(self, history, old_history):
        return paired_block(self.target.mlp_encoder, self.parent.mlp_encoder, history, old_history)

    def _latent(self, state, old_state):
        return paired_block(self.target.latent_layer, self.parent.latent_layer, state, old_state)

    def _velocity(self, state, old_state):
        return paired_block(self.target.vel_layer, self.parent.vel_layer, state, old_state)

    def forward(self, current, hist):
        if self.active_task == "source":
            return self.parent(current, hist)
        x, h, old_x, old_h = self._inputs(current, hist)
        # Match the NP3O backbone: the policy loss does not update the encoder.
        with torch.no_grad():
            state, old_state = self._encode(self._window(x, h), self._window(old_x, old_h))
            z, old_z = self._latent(state, old_state)
            vel, old_vel = self._velocity(state, old_state)
        new_input = torch.cat([vel, z, x.detach()], dim=-1)
        old_input = torch.cat([old_vel, old_z, old_x], dim=-1)
        result, _ = paired_block(self.target.actor, self.parent.actor, new_input, old_input)
        return result

    def barlow_twins_loss(self, current, hist, priv_vel, weight=5e-3):
        x, h, old_x, old_h = self._inputs(current, hist)
        s1, p1 = self._encode(self._window(x.detach(), h.detach()), self._window(old_x, old_h))
        s2, p2 = self._encode(h.detach().flatten(1), old_h.flatten(1))
        z1, pz1 = self._latent(s1, p1)
        vel, _ = self._velocity(s1, p1)
        z2, pz2 = self._latent(s2, p2)
        z1, _ = paired_block(self.target.projector, self.parent.projector, z1, pz1)
        z2, _ = paired_block(self.target.projector, self.parent.projector, z2, pz2)
        correlation = z1.T @ z2 / x.shape[0]
        diag = torch.diagonal(correlation)
        off_diag = correlation - torch.diag_embed(diag)
        return (diag - 1).square().sum() + weight * off_diag.square().sum() + F.mse_loss(vel, priv_vel)


def install_pnn(model, spec, seed):
    """Preserve the rollout RNG stream while creating deterministic adapters."""
    actor = model.actor_teacher_backbone
    original_filter = getattr(actor, "filter_weights", None)
    set_filter(model, None)
    device = next(actor.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed + 731)
        model.actor_teacher_backbone = TwoColumnActor(actor, spec["rank"], spec["lateral_rank"])
    set_filter(model, original_filter)
    return model.actor_teacher_backbone
