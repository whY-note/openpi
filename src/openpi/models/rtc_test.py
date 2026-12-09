import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import rtc


@pytest.mark.parametrize("schedule", ["exp", "linear", "ones", "zeros"])
def test_weights_mask_tail_and_clamp_delay(schedule):
    weights = jax.jit(lambda start, end: rtc.get_prefix_weights(start, end, 8, schedule))(9, 3)
    np.testing.assert_allclose(weights[:3], 1, atol=1e-7)
    np.testing.assert_array_equal(weights[3:], 0)
    np.testing.assert_array_equal(rtc.get_prefix_weights(0, 0, 8, schedule), 0)


def test_linear_and_exponential_weights_match_reference():
    expected = np.array([1, 1, 0.8, 0.6, 0.4, 0.2, 0, 0], dtype=np.float32)
    np.testing.assert_allclose(rtc.get_prefix_weights(2, 6, 8, "linear"), expected, atol=1e-7)
    np.testing.assert_allclose(
        rtc.get_prefix_weights(2, 6, 8, "exp"), expected * np.expm1(expected) / np.expm1(1), atol=1e-7
    )


def test_guidance_uses_full_velocity_jacobian_and_reversed_sign():
    # clean(x)=x-time*A*x has Jacobian I-time*A, including off-diagonal terms.
    matrix = jnp.array([[0.2, 0.3], [0.4, 0.1]])
    x = jnp.array([[[0.6, -0.2]]])
    target = jnp.array([[[1.0, 10.0]]])
    time = 0.7

    def velocity(value):
        return value @ matrix.T

    mask = jnp.array([[[1.0, 0.0]]])
    actual = rtc.guided_velocity(velocity, x, time, target, mask, 5.0)
    clean = x - time * velocity(x)
    correction = ((target - clean) * mask) @ (jnp.eye(2) - time * matrix)
    gain = min((time / (1 - time)) * (((1 - time) ** 2 + time**2) / time**2), 5)
    np.testing.assert_allclose(actual, velocity(x) - gain * correction, atol=1e-6)
    # Guidance decreases the clean prediction's masked squared target error.
    updated = x - 0.01 * actual
    ordinary = x - 0.01 * velocity(x)

    def loss(value):
        return jnp.sum(((target - (value - time * velocity(value))) * mask) ** 2)

    assert loss(updated) < loss(ordinary)


def test_zero_guidance_and_endpoints_are_finite():
    x = jnp.ones((1, 2, 3))
    for time in (0.0, 0.2, 1.0):
        result = rtc.guided_velocity(lambda value: value * 0.3, x, time, x * 2, x, 0.0)
        np.testing.assert_allclose(result, x * 0.3)
        assert np.isfinite(rtc.guided_velocity(lambda value: value * 0.3, x, time, x * 2, x, 5.0)).all()
