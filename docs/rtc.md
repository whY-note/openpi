# Inference-time real-time chunking (RTC)

RTC guides a newly sampled action chunk toward the remaining part of a previous
chunk while the robot continues executing. It requires no retraining. Enable it
only for a JAX Pi0 or Pi05 checkpoint; PyTorch and Pi0FAST are rejected.

```bash
uv run scripts/serve_b3_mrui.py --checkpoint-dir /path/to/checkpoint --enable-rtc
# Generic server:
uv run scripts/serve_policy.py --enable-rtc policy:checkpoint --policy.config pi05_b3_pour_tea_v2_eef --policy.dir /path/to/checkpoint
```

The B3 entry point uses `pi05_b3_pour_tea_v2_eef`, its trained 50-step horizon,
16 external EEF values (left/right xyz, xyzw quaternion, gripper), and internal
32-value padded action representation. RTC does not change the model horizon.

The handshake adds:

```python
rtc = {"version": 1, "backend": "jax", "mode": "guided", "action_chunk_size": 50}
```

An RTC request retains the existing `state`, `images`, `prompt` and adds exactly:

```python
rtc = {
    "version": 1,
    "prev_action_chunk": previous_remaining,  # None or np.float32[K, D], 0 < K <= H
    "inference_delay": 3,                    # nonnegative integer, in action steps
    "num_flow_steps": 10,                    # positive integer
    "prefix_attention_schedule": "exp",      # exp | linear | ones | zeros
    "max_guidance_weight": 5.0,              # finite positive float
}
```

`previous_remaining` contains already sliced, unexecuted **external absolute**
actions. Its row zero aligns with row zero of the new chunk. The client owns
alignment and delay estimation. The server is stateless and does not track a
client's prior responses or use wall timestamps. `None` is a bootstrap request with no prefix; zero-row arrays are rejected. Send every envelope field, including defaults.

The response retains `actions` and timing durations, and adds:

```python
rtc = {"version": 1, "applied": True, "prefix_attention_horizon": K, "inference_delay": 3}
```

`applied` is false for bootstrap. The response echoes the requested delay even
when it exceeds K; the attention mask clamps delay to the available prefix.
Incomplete, invalid, or unsupported RTC requests raise errors. A server without
`--enable-rtc` rejects RTC requests. Ordinary requests without an RTC envelope
continue through the original inference path, including on an enabled server.

The adapter removes the envelope before repacking, then injects aligned actions
**after repacking and before data transforms**. These reuse the training rebase,
normalization and model padding. B3 EEF targets remain absolute; configurations
trained with delta actions rebase against the current observation. Only known
time rows and external action dimensions contribute guidance error; padded
model dimensions have no target loss. The full action-input VJP can propagate
known target error through coupled action coordinates.

The sampler prefills vision/language KV once, outside the action VJP. OpenPI's
noise-at-one time and target-to-noise velocity reverse the reference's time and
guidance sign. Prefix tensors and masks always have model H/D shapes; flow
steps and maximum weight are JAX scalar inputs. Bootstrap and guided RTC calls
share a compiled shape. Ordinary sampling is unchanged.

For MRUI, use the same `action_chunk_size` as handshake H (50 for this B3
checkpoint), `scheduling_mode: rtc`, and:

```yaml
action_chunk_size: 50
scheduling_mode: rtc
buffer_wait_timeout_ms: 1000
rtc:
  execute_horizon: 25
  num_flow_steps: 10
  prefix_attention_schedule: exp
  max_guidance_weight: 5.0
```

Warm up both zero-prefix and positive-prefix requests before robot execution.
RTC inference includes action-expert backward passes; choose execution horizon
and delay from measured hardware latency. Tests use analytic toy action experts
and the real transformation/serialization boundaries, without loading production
checkpoint weights or validating robot motion.

## References and licenses

The schedule and guidance equations adapt Physical Intelligence's MIT-licensed
[real-time-chunking-kinetix/src/model.py](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/model.py),
commit `9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b`; its license is retained in
`third_party/rtc/LICENSE` (Copyright 2025 Physical Intelligence).

The sampler structure and transformation approach were reviewed against the
Apache-2.0-licensed [openpi_franka pi0_rtc.py](https://github.com/saifahmadgit/openpi_franka/blob/085ab2ac3b6c1c750274493b5d1ad4cbb332f5ab/src/openpi/models/pi0_rtc.py)
and [policy_rtc.py](https://github.com/saifahmadgit/openpi_franka/blob/085ab2ac3b6c1c750274493b5d1ad4cbb332f5ab/src/openpi/policies/policy_rtc.py),
commit `085ab2ac3b6c1c750274493b5d1ad4cbb332f5ab`. Its license is retained in
`third_party/rtc/OPENPI_FRANKA_LICENSE`. This implementation changes that
adapter's wire contract, makes validation strict, preserves prefixes across
repacking, and masks unknown model padding. It follows Black, Galliker and
Levine, *Real-Time Execution of Action Chunking Flow Policies* (2025).
