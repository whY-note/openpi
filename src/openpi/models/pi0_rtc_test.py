import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as model_lib
from openpi.models import pi0
from openpi.shared import nnx_utils


class ToyPi0(pi0.Pi0):
    """Exercise the actual Pi0 sampler with a tiny linear action expert."""

    def __init__(self):
        self.action_horizon = 4
        self.action_dim = 2
        self.PaliGemma = types.SimpleNamespace(llm=self.llm)

    def embed_prefix(self, observation):
        return jnp.ones((1, 1, 2)), jnp.ones((1, 1), bool), jnp.zeros((1,), bool)

    def embed_suffix(self, observation, actions, time):
        return actions, jnp.ones((1, 4), bool), jnp.ones((4,), bool), None

    def llm(self, inputs, **kwargs):
        if inputs[1] is None:
            return (inputs[0], None), jnp.ones(())
        return (None, inputs[1] * 0.2), None

    def action_out_proj(self, actions):
        return actions


@pytest.mark.parametrize("weight", [None, 0.0])
def test_rtc_unguided_matches_ordinary_sampler(monkeypatch, weight):
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _, obs, train: obs)
    model = ToyPi0()
    obs = model_lib.Observation(images={}, image_masks={}, state=jnp.zeros((1, 2)))
    noise = jnp.ones((1, 4, 2))
    ordinary = model.sample_actions(jax.random.key(0), obs, noise=noise)
    kwargs = (
        {}
        if weight is None
        else {
            "prefix_actions": jnp.ones_like(noise) * 2,
            "prefix_weights": jnp.ones((4, 2)),
            "max_guidance_weight": weight,
        }
    )
    result = model.sample_actions_rtc(jax.random.key(0), obs, noise=noise, **kwargs)
    np.testing.assert_array_equal(result, ordinary)


def test_rtc_sampler_guides_towards_target(monkeypatch):
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _, obs, train: obs)
    model = ToyPi0()
    obs = model_lib.Observation(images={}, image_masks={}, state=jnp.zeros((1, 2)))
    noise = jnp.ones((1, 4, 2))
    result = model.sample_actions_rtc(
        jax.random.key(0), obs, noise=noise, prefix_actions=noise * 2, prefix_weights=jnp.array([[1.0, 0.0]] * 4)
    )
    baseline = model.sample_actions(jax.random.key(0), obs, noise=noise)
    assert np.all(np.abs(result[..., 0] - 2) < np.abs(baseline[..., 0] - 2))
    np.testing.assert_array_equal(result[..., 1], baseline[..., 1])


def test_dynamic_rtc_parameters_share_one_jit_trace(monkeypatch):
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _, obs, train: obs)
    model = ToyPi0()
    obs = model_lib.Observation(images={}, image_masks={}, state=jnp.zeros((1, 2)))
    traces = []

    def run(prefix, weights, steps, max_weight):
        traces.append(1)
        return model.sample_actions_rtc(
            jax.random.key(0),
            obs,
            noise=jnp.ones((1, 4, 2)),
            prefix_actions=prefix,
            prefix_weights=weights,
            num_steps=steps,
            max_guidance_weight=max_weight,
        )

    compiled = jax.jit(run)
    baseline = model.sample_actions(jax.random.key(0), obs, noise=jnp.ones((1, 4, 2)))
    bootstrap = compiled(jnp.zeros((1, 4, 2)), jnp.zeros((4, 2)), jnp.array(10), jnp.array(5.0))
    np.testing.assert_array_equal(bootstrap, baseline)
    for steps, weight in [(10, 5.0), (5, 3.0), (20, 1.0)]:
        guided = compiled(jnp.ones((1, 4, 2)) * 2, jnp.ones((4, 2)), jnp.array(steps), jnp.array(weight))
        assert np.isfinite(guided).all()
    assert len(traces) == 1


def test_bound_rtc_method_works_with_module_jit(monkeypatch):
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _, obs, train: obs)
    model = ToyPi0()
    compiled = nnx_utils.module_jit(model.sample_actions_rtc)
    obs = model_lib.Observation(images={}, image_masks={}, state=jnp.zeros((1, 2)))
    result = compiled(
        jax.random.key(0),
        obs,
        noise=jnp.ones((1, 4, 2)),
        prefix_actions=jnp.ones((1, 4, 2)) * 2,
        prefix_weights=jnp.ones((4, 2)),
        num_steps=jnp.array(10),
        max_guidance_weight=jnp.array(5.0),
    )
    assert np.isfinite(result).all()
    assert np.all(result > 1)
