"""Inference-time RTC math, adapted from Physical Intelligence's MIT reference.

See docs/rtc.md and third_party/rtc/LICENSE for source attribution.
Time here follows OpenPI: one is noise and zero is the clean action.
"""

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp

PrefixAttentionSchedule = Literal["exp", "linear", "ones", "zeros"]


def get_prefix_weights(start, end, total: int, schedule: PrefixAttentionSchedule = "exp") -> jax.Array:
    """Attend fully before delay, taper through the known overlap, ignore its tail."""
    end = jnp.clip(end, 0, total)
    start = jnp.clip(start, 0, end)
    positions = jnp.arange(total)
    if schedule == "ones":
        weights = jnp.ones(total)
    elif schedule == "zeros":
        weights = (positions < start).astype(jnp.float32)
    elif schedule in ("linear", "exp"):
        weights = jnp.clip((start - 1 - positions) / (end - start + 1) + 1, 0, 1)
        if schedule == "exp":
            weights = weights * jnp.expm1(weights) / jnp.expm1(1.0)
    else:
        raise ValueError(f"Invalid prefix attention schedule: {schedule}")
    return jnp.where(positions < end, weights, 0)


def guided_velocity(
    velocity: Callable, x: jax.Array, time, target: jax.Array, mask: jax.Array, max_guidance_weight
) -> jax.Array:
    """Full input VJP of the clean prediction; mask only known target coordinates."""

    def denoiser(value):
        v = velocity(value)
        return value - time * v, v

    clean, pullback, v = jax.vjp(denoiser, x, has_aux=True)
    correction = pullback((target - clean) * mask)[0]
    # Reference gain, expressed with reversed time. A safe denominator keeps both
    # endpoints finite, including when max_guidance_weight is zero.
    paper_time = 1 - time
    denominator = jnp.maximum(time * paper_time, jnp.finfo(jnp.float32).tiny)
    gain = jnp.minimum((paper_time**2 + time**2) / denominator, max_guidance_weight)
    return v - gain * correction
