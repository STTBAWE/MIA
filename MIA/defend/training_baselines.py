
from __future__ import annotations

import math
import random

import torch
from torch import nn

IMPLEMENTATIONS = {
    "er": "smia_er_differentiable_v1",
    "dp_sgd": "smia_dp_sgd_batch_gradient_v1",
}


def validate_config(config: dict) -> dict[str, float]:

    defense = config["defense"]
    mode = defense["mode"]
    if defense.get("enabled") is not True or defense.get("target_training") is not True:
        raise ValueError(f"{mode} requires defense.enabled=true and defense.target_training=true")
    if defense.get("implementation") != IMPLEMENTATIONS[mode]:
        raise ValueError(f"{mode} requires implementation={IMPLEMENTATIONS[mode]!r}")
    keys = ("lambda_er",) if mode == "er" else ("epsilon", "delta")
    values = {}
    for key in keys:
        value = defense.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{mode}.{key} must be a finite number")
        values[key] = float(value)
    if mode == "er" and values["lambda_er"] < 0:
        raise ValueError("er.lambda_er must be nonnegative")
    if mode == "dp_sgd" and not (values["epsilon"] > 0 and 0 < values["delta"] < 1):
        raise ValueError("dp_sgd requires epsilon > 0 and 0 < delta < 1")
    return values


def evaluation_user_repr(model: nn.Module, matrices: tuple[torch.Tensor, ...]) -> torch.Tensor:

    was_training = model.training
    model.eval()
    try:
        users, _ = model.compute_all_embeddings(*matrices)
        return users
    finally:
        model.train(was_training)


def er_loss(current: torch.Tensor, previous: torch.Tensor, users: torch.Tensor) -> torch.Tensor:

    return (current[users] - previous.detach()[users]).abs().mean()


@torch.no_grad()
def perturb_batch_gradients(
    model: nn.Module, *, epsilon: float, delta: float, batch_size: int, generator: torch.Generator,
) -> None:

    multiplier = math.sqrt(2 * (math.log(1.25) - math.log(delta))) / (epsilon * batch_size)
    for parameter in model.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        norm = float(grad.norm())
        if norm == 0:
            continue
        std = norm * multiplier
        if not math.isfinite(std):
            raise ValueError("Non-finite SMIA DP-SGD noise scale")
        noise = torch.randn(grad.shape, dtype=grad.dtype, device=grad.device, generator=generator)
        grad.add_(noise.masked_fill_(grad == 0, 0), alpha=std)


def capture_training_state(rng: random.Random, interactions: list) -> dict:

    return {
        "interaction_order": list(interactions),
        "sampler_rng_state": rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_training_state(state: dict, rng: random.Random, interactions: list) -> None:

    interactions[:] = state["interaction_order"]
    rng.setstate(state["sampler_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and state["cuda_rng_states"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_states"]])
