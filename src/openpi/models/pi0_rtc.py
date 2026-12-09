"""Guided Pi0/Pi05 sampling, adapted from openpi_franka's RTC sampler.

The ordinary sampler is intentionally unchanged. See docs/rtc.md for pinned
references and third_party/rtc for licenses. KV prefill stays outside the VJP.
"""

import einops
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import rtc
from openpi.models.pi0 import make_attn_mask


def sample_actions_rtc(
    model,
    rng,
    observation,
    *,
    num_steps=10,
    noise=None,
    prefix_actions=None,
    prefix_weights=None,
    max_guidance_weight=5.0,
):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm(
        [prefix_tokens, None], mask=make_attn_mask(prefix_mask, prefix_ar_mask), positions=positions
    )

    def velocity(actions, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, actions, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (prefix_out, suffix_out), _ = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        assert prefix_out is None
        return model.action_out_proj(suffix_out[:, -model.action_horizon :])

    def step(carry):
        actions, time = carry
        if prefix_actions is None or prefix_weights is None:
            v = velocity(actions, time)
        else:
            weights = prefix_weights
            if weights.ndim == 1:
                weights = weights[:, None]
            v = rtc.guided_velocity(
                lambda x: velocity(x, time),
                actions,
                time,
                prefix_actions,
                weights[None, ...],
                max_guidance_weight,
            )
        return actions + dt * v, time + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    actions, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return actions
