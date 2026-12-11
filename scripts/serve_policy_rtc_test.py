from unittest import mock

import pytest

from openpi.policies import policy_config
from scripts import serve_policy


@pytest.mark.parametrize("source", ["checkpoint", "default"])
def test_rtc_flag_reaches_factory(source):
    args = serve_policy.Args(enable_rtc=True)
    if source == "checkpoint":
        args.policy = serve_policy.Checkpoint(config="pi05_b3_pour_tea_v2_eef", dir="/offline/checkpoint")
    with mock.patch.object(policy_config, "create_trained_policy") as create:
        serve_policy.create_policy(args)
    assert create.call_args.kwargs["enable_rtc"] is True
