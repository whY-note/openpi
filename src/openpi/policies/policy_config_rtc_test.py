import types
from unittest import mock

import numpy as np
import pytest

from openpi import transforms
from openpi.models import model as model_lib
from openpi.policies import policy
from openpi.policies import policy_config
from openpi.policies import policy_rtc


def make_config(model_type=model_lib.ModelType.PI05):
    data = types.SimpleNamespace(
        asset_id="b3", use_quantile_norm=False, data_transforms=transforms.Group(), model_transforms=transforms.Group()
    )
    model = types.SimpleNamespace(
        model_type=model_type, load=mock.Mock(return_value=object()), load_pytorch=mock.Mock()
    )
    return types.SimpleNamespace(
        model=model,
        data=types.SimpleNamespace(create=lambda *args: data),
        assets_dirs=(),
        policy_metadata={"retained": True},
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_factory_selects_policy_and_preserves_repack_boundary(monkeypatch, tmp_path, enabled):
    config = make_config()
    monkeypatch.setattr(policy_config.download, "maybe_download", lambda _: tmp_path)
    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: {})

    def repack(data):
        return data

    with mock.patch.object(policy, "Policy") as ordinary, mock.patch.object(policy_rtc, "RTCPolicy") as guided:
        selected = guided if enabled else ordinary
        result = policy_config.create_trained_policy(
            config,
            tmp_path,
            enable_rtc=enabled,
            repack_transforms=transforms.Group(inputs=[repack]),
            norm_stats={"actions": transforms.NormStats(mean=np.zeros(16), std=np.ones(16))},
        )
        assert result is selected.return_value
        kwargs = selected.call_args.kwargs
        if enabled:
            assert kwargs["repack_transforms"] == [repack]
            assert kwargs["action_dim"] == 16
            assert repack not in kwargs["transforms"]
        else:
            assert kwargs["transforms"][0] is repack


def test_factory_rejects_fast_before_loading_checkpoint(tmp_path):
    with pytest.raises(ValueError, match=r"RTC.*Pi0"):
        policy_config.create_trained_policy(make_config(model_lib.ModelType.PI0_FAST), tmp_path, enable_rtc=True)


def test_factory_rejects_pytorch_before_loading_weights(monkeypatch, tmp_path):
    (tmp_path / "model.safetensors").touch()
    config = make_config()
    monkeypatch.setattr(policy_config.download, "maybe_download", lambda _: tmp_path)
    with pytest.raises(ValueError, match=r"RTC.*PyTorch"):
        policy_config.create_trained_policy(config, tmp_path, enable_rtc=True)
    config.model.load_pytorch.assert_not_called()
