# ruff: noqa: SLF001
import asyncio
import copy
import types

import jax.numpy as jnp
import numpy as np
from openpi_client import msgpack_numpy
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
import websockets.exceptions

from openpi import transforms
from openpi.models.pi0 import Pi0
from openpi.policies import b3_eef_policy
from openpi.policies import policy as base_policy
from openpi.policies import policy_rtc
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.shared import nnx_utils


class ToyPi0(Pi0):
    def __init__(self):
        self.action_horizon = 4
        self.action_dim = 32
        self.calls = []

    def sample_actions(self, rng, observation, **kwargs):
        self.calls.append(("ordinary", kwargs))
        return jnp.zeros((1, 4, 32))

    def sample_actions_rtc(self, rng, observation, **kwargs):
        self.calls.append(("rtc", kwargs))
        return kwargs["prefix_actions"]


def envelope(prev=None, **kwargs):
    return dict(
        version=1,
        prev_action_chunk=prev,
        inference_delay=2,
        num_flow_steps=10,
        prefix_attention_schedule="exp",
        max_guidance_weight=5.0,
        **kwargs,
    )


def observation():
    return {
        "state": np.arange(16, dtype=np.float32),
        "images": {
            name: np.zeros((8, 8, 3), np.uint8) for name in ("front_camera", "left_wrist_camera", "right_wrist_camera")
        },
        "prompt": "tea",
    }


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda method: method)
    repack = transforms.RepackTransform(
        {
            "observation.state": "state",
            "observation.images.front_camera": "images/front_camera",
            "observation.images.left_wrist_camera": "images/left_wrist_camera",
            "observation.images.right_wrist_camera": "images/right_wrist_camera",
            "prompt": "prompt",
        }
    )
    stats = transforms.NormStats(mean=np.arange(16), std=np.ones(16) * 2)
    return policy_rtc.RTCPolicy(
        ToyPi0(),
        repack_transforms=[repack],
        action_dim=16,
        transforms=[
            b3_eef_policy.B3EEFInputs(),
            lambda data: {k: v for k, v in data.items() if k != "prompt"},
            transforms.Normalize({"actions": stats}),
            transforms.PadStatesAndActions(32),
        ],
        output_transforms=[transforms.Unnormalize({"actions": stats}), b3_eef_policy.B3EEFOutputs()],
        metadata={"example": "retained"},
    )


def test_repack_normalize_and_pad_prefix_without_mutating_request(policy):
    prev = np.arange(32, dtype=np.float32).reshape(2, 16)
    obs = {**observation(), "rtc": envelope(prev)}
    saved = copy.deepcopy(obs)
    result = policy.infer(obs)
    kind, kwargs = policy._model.calls[-1]
    assert kind == "rtc"
    np.testing.assert_allclose(kwargs["prefix_actions"][0, :2, :16], (prev - np.arange(16)) / (2 + 1e-6))
    assert kwargs["prefix_actions"].shape == (1, 4, 32)
    np.testing.assert_array_equal(kwargs["prefix_weights"][2:], 0)
    np.testing.assert_array_equal(kwargs["prefix_weights"][:, 16:], 0)
    np.testing.assert_allclose(result["actions"][:2], prev, atol=1e-5)
    np.testing.assert_array_equal(obs["rtc"]["prev_action_chunk"], saved["rtc"]["prev_action_chunk"])
    assert result["rtc"] == {"version": 1, "applied": True, "prefix_attention_horizon": 2, "inference_delay": 2}
    assert policy.metadata == {
        "example": "retained",
        "rtc": {"version": 1, "backend": "jax", "mode": "guided", "action_chunk_size": 4},
    }


def test_bootstrap_uses_fixed_shapes_and_ordinary_request_uses_ordinary_sampler(policy):
    for prev in (None,):
        result = policy.infer({**observation(), "rtc": envelope(prev)})
        assert result["rtc"] == {"version": 1, "applied": False, "prefix_attention_horizon": 0, "inference_delay": 2}
        kind, kwargs = policy._model.calls[-1]
        assert kind == "rtc"
        assert kwargs["prefix_actions"].shape == (1, 4, 32)
        np.testing.assert_array_equal(kwargs["prefix_weights"], 0)
    ordinary = policy.infer(observation())
    assert policy._model.calls[-1][0] == "ordinary"
    assert "rtc" not in ordinary


@pytest.mark.parametrize(
    "mutation",
    [
        lambda e: e.pop("inference_delay"),
        lambda e: e.update(version=2),
        lambda e: e.update(inference_delay=-1),
        lambda e: e.update(inference_delay=True),
        lambda e: e.update(num_flow_steps=0),
        lambda e: e.update(num_flow_steps=1.5),
        lambda e: e.update(max_guidance_weight=float("nan")),
        lambda e: e.update(max_guidance_weight=0),
        lambda e: e.update(prefix_attention_schedule="bad"),
        lambda e: e.update(prev_action_chunk=np.empty((0, 16), np.float32)),
        lambda e: e.update(prev_action_chunk=np.zeros((5, 16), np.float32)),
        lambda e: e.update(prev_action_chunk=np.zeros((2, 15), np.float32)),
        lambda e: e.update(prev_action_chunk=np.zeros((2, 16), np.float64)),
        lambda e: e.update(prev_action_chunk=np.full((2, 16), np.nan, np.float32)),
        lambda e: e.update(extra=True),
    ],
)
def test_malformed_envelope_rejected(policy, mutation):
    value = envelope()
    mutation(value)
    with pytest.raises(ValueError, match="RTC"):
        policy.infer({**observation(), "rtc": value})
    assert not policy._model.calls


def test_delay_echo_is_not_clamped(policy):
    value = envelope(np.ones((1, 16), np.float32))
    value["inference_delay"] = 100
    assert policy.infer({**observation(), "rtc": value})["rtc"]["inference_delay"] == 100


def test_delta_prefix_uses_current_state(monkeypatch):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda method: method)
    policy = policy_rtc.RTCPolicy(
        ToyPi0(), action_dim=16, transforms=[transforms.DeltaActions([True] * 16), transforms.PadStatesAndActions(32)]
    )
    obs = {"state": np.arange(16, dtype=np.float32), "image": {}, "image_mask": {}}
    obs["rtc"] = envelope(np.ones((2, 16), np.float32) * 10)
    policy.infer(obs)
    np.testing.assert_array_equal(
        policy._model.calls[-1][1]["prefix_actions"][0, :2, :16], np.tile(10 - np.arange(16), (2, 1))
    )


def test_ordinary_policy_rejects_rtc_before_repack(monkeypatch):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda method: method)
    policy = base_policy.Policy(ToyPi0(), transforms=[lambda _: {}])
    with pytest.raises(ValueError, match="RTC"):
        policy.infer({"rtc": envelope()})


def test_unsupported_model_rejected():
    with pytest.raises(ValueError, match="JAX Pi0"):
        policy_rtc.RTCPolicy(types.SimpleNamespace(), action_dim=16)
    with pytest.raises(ValueError, match="JAX Pi0"):
        policy_rtc.RTCPolicy(ToyPi0(), action_dim=16, is_pytorch=True)


def test_websocket_handshake_and_bootstrap_guidance_roundtrip(policy):

    class Socket:
        remote_address = ("localhost", 1)

        def __init__(self):
            self.sent = []
            self.requests = [
                {**observation(), "rtc": envelope()},
                {**observation(), "rtc": envelope(np.ones((2, 16), np.float32))},
                observation(),
            ]

        async def send(self, message):
            self.sent.append(msgpack_numpy.unpackb(message))

        async def recv(self):
            if self.requests:
                return msgpack_numpy.packb(self.requests.pop(0))
            raise websockets.exceptions.ConnectionClosedOK(None, None)

    socket = Socket()
    asyncio.run(WebsocketPolicyServer(policy, metadata=policy.metadata)._handler(socket))
    assert socket.sent[0]["rtc"] == {"version": 1, "backend": "jax", "mode": "guided", "action_chunk_size": 4}
    assert socket.sent[1]["rtc"]["applied"] is False
    assert socket.sent[2]["rtc"]["applied"] is True
    assert socket.sent[2]["actions"].shape == (4, 16)
    assert "rtc" not in socket.sent[3]


def test_quantile_prefix_matches_training_normalization(monkeypatch):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda method: method)
    stats = transforms.NormStats(mean=np.zeros(16), std=np.ones(16), q01=np.arange(16), q99=np.arange(16) + 4)
    policy = policy_rtc.RTCPolicy(
        ToyPi0(),
        action_dim=16,
        transforms=[transforms.Normalize({"actions": stats}, use_quantiles=True), transforms.PadStatesAndActions(32)],
    )
    previous = np.arange(16, dtype=np.float32)[None, :] + 3
    policy.infer(
        {
            "state": np.zeros(16),
            "image": {"base_0_rgb": np.zeros((8, 8, 3), np.uint8)},
            "image_mask": {"base_0_rgb": True},
            "rtc": envelope(previous),
        }
    )
    np.testing.assert_allclose(policy._model.calls[-1][1]["prefix_actions"][0, 0, :16], 3 / (4 + 1e-6) * 2 - 1)


def test_loopback_websocket_roundtrip(policy):

    async def roundtrip():
        server = WebsocketPolicyServer(policy, metadata=policy.metadata)
        async with serve(server._handler, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as client:
                metadata = msgpack_numpy.unpackb(await client.recv())
                assert metadata["rtc"]["action_chunk_size"] == 4
                for previous in (None, np.ones((2, 16), np.float32)):
                    await client.send(msgpack_numpy.packb({**observation(), "rtc": envelope(previous)}))
                    result = msgpack_numpy.unpackb(await client.recv())
                    assert result["rtc"]["applied"] == (previous is not None)
                    assert result["actions"].shape == (4, 16)

    asyncio.run(roundtrip())
