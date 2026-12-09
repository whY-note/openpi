"""Stateless version-1 RTC wire adapter for JAX Pi0/Pi05 inference.

Previous actions are external absolute targets aligned at the new chunk's row
zero. Reuse training transforms for rebasing, normalization and model padding.
"""

import dataclasses
import numbers
import time

import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import rtc
from openpi.models.pi0 import Pi0
from openpi.policies import policy as _policy
from openpi.shared import nnx_utils


@dataclasses.dataclass(frozen=True)
class RTCRequest:
    prev_action_chunk: np.ndarray | None
    inference_delay: int
    num_flow_steps: int
    prefix_attention_schedule: rtc.PrefixAttentionSchedule
    max_guidance_weight: float

    @classmethod
    def parse(cls, envelope, *, horizon: int, action_dim: int):
        fields = {
            "version",
            "prev_action_chunk",
            "inference_delay",
            "num_flow_steps",
            "prefix_attention_schedule",
            "max_guidance_weight",
        }
        if not isinstance(envelope, dict) or set(envelope) != fields:
            raise ValueError("RTC requires a complete version-1 envelope with exactly the documented fields.")
        for name, minimum in [("version", 1), ("inference_delay", 0), ("num_flow_steps", 1)]:
            value = envelope[name]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
                raise ValueError(f"RTC {name} must be an integer >= {minimum}.")
        if envelope["version"] != 1:
            raise ValueError("RTC version must be 1.")
        schedule = envelope["prefix_attention_schedule"]
        if not isinstance(schedule, str) or schedule not in ("exp", "linear", "ones", "zeros"):
            raise ValueError("RTC prefix_attention_schedule must be exp, linear, ones or zeros.")
        weight = envelope["max_guidance_weight"]
        if (
            isinstance(weight, (bool, np.bool_))
            or not isinstance(weight, numbers.Real)
            or not np.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("RTC max_guidance_weight must be finite and positive.")
        previous = envelope["prev_action_chunk"]
        if previous is not None and (
            not isinstance(previous, np.ndarray)
            or previous.dtype != np.float32
            or previous.ndim != 2
            or not 0 < previous.shape[0] <= horizon
            or previous.shape[1] != action_dim
            or not np.isfinite(previous).all()
        ):
            raise ValueError(
                f"RTC prev_action_chunk must be None or finite float32[K,{action_dim}], 0 < K <= {horizon}."
            )
        return cls(previous, int(envelope["inference_delay"]), int(envelope["num_flow_steps"]), schedule, float(weight))


class RTCPolicy(_policy.Policy):
    """Adds RTC without changing ordinary requests or ordinary model sampling."""

    def __init__(self, model, *, action_dim: int, repack_transforms=(), transforms=(), **kwargs):
        if kwargs.get("is_pytorch", False) or not isinstance(model, Pi0):
            raise ValueError("RTC requires a JAX Pi0/Pi05 model; PyTorch and Pi0FAST are unsupported.")
        self._repack_transform = _transforms.compose(repack_transforms)
        self._rtc_input_transform = _transforms.compose(transforms)
        self._external_action_dim = action_dim
        self._action_horizon = model.action_horizon
        super().__init__(model, transforms=[*repack_transforms, *transforms], **kwargs)
        self._metadata = {
            **self._metadata,
            "rtc": {"version": 1, "backend": "jax", "mode": "guided", "action_chunk_size": self._action_horizon},
        }
        self._sample_actions_rtc = nnx_utils.module_jit(model.sample_actions_rtc)

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        if "rtc" not in obs:
            return super().infer(obs, noise=noise)
        inputs = jax.tree.map(lambda value: value, obs)
        request = RTCRequest.parse(
            inputs.pop("rtc"), horizon=self._action_horizon, action_dim=self._external_action_dim
        )
        previous = request.prev_action_chunk
        overlap = 0 if previous is None else len(previous)
        inputs = self._repack_transform(inputs)
        # Repack may drop unlisted fields. Inject actions only after it, before
        # data transforms (including any delta rebase), Normalize and model padding.
        aligned = np.zeros((self._action_horizon, self._external_action_dim), dtype=np.float32)
        if overlap:
            aligned[:overlap] = previous
            aligned[overlap:] = previous[-1]
        inputs["actions"] = aligned
        inputs = self._rtc_input_transform(inputs)
        if "actions" not in inputs:
            raise ValueError("RTC input transforms discarded the action prefix.")
        prefix = np.asarray(inputs.pop("actions"), dtype=np.float32)
        expected_shape = (self._action_horizon, self._model.action_dim)
        if prefix.shape != expected_shape or not np.isfinite(prefix).all():
            raise ValueError(f"RTC transformed action prefix must be finite with shape {expected_shape}.")
        # Unknown model padding and the unobserved temporal tail carry no target
        # loss. Full VJP can still propagate a known target through action coupling.
        weights = rtc.get_prefix_weights(
            min(request.inference_delay, overlap), overlap, self._action_horizon, request.prefix_attention_schedule
        )
        dimension_mask = jnp.arange(self._model.action_dim) < self._external_action_dim
        weights = weights[:, None] * dimension_mask[None, :]
        inputs = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], inputs)
        self._rng, sample_rng = jax.random.split(self._rng)
        sample_kwargs = dict(self._sample_kwargs)
        sample_kwargs.update(
            num_steps=jnp.asarray(request.num_flow_steps, dtype=jnp.int32),
            prefix_actions=jnp.asarray(prefix)[None, ...],
            prefix_weights=weights,
            max_guidance_weight=jnp.asarray(request.max_guidance_weight, dtype=jnp.float32),
        )
        if noise is not None:
            noise = jnp.asarray(noise)
            sample_kwargs["noise"] = noise[None, ...] if noise.ndim == 2 else noise
        start = time.monotonic()
        actions = self._sample_actions_rtc(sample_rng, _model.Observation.from_dict(inputs), **sample_kwargs)
        actions = jax.block_until_ready(actions)
        elapsed = time.monotonic() - start
        outputs = self._output_transform({"state": np.asarray(inputs["state"][0]), "actions": np.asarray(actions[0])})
        outputs["policy_timing"] = {"infer_ms": elapsed * 1000}
        outputs["rtc"] = {
            "version": 1,
            "applied": overlap > 0,
            "prefix_attention_horizon": overlap,
            "inference_delay": request.inference_delay,
        }
        return outputs
