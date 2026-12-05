from __future__ import annotations

import copy

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from freuid.checkpoints.interpolation import (
    CheckpointCompatibilityError,
    assert_compatible_state_dicts,
    interpolate_state_dicts,
    normalize_module_prefix,
    recalibrate_batchnorm,
    reset_batchnorm_statistics,
)


def _states() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    first = {
        "weight": torch.tensor([1.0, 3.0]),
        "bn.running_mean": torch.tensor([0.0]),
        "bn.running_var": torch.tensor([1.0]),
        "bn.num_batches_tracked": torch.tensor(7, dtype=torch.long),
    }
    second = {
        "weight": torch.tensor([5.0, 7.0]),
        "bn.running_mean": torch.tensor([4.0]),
        "bn.running_var": torch.tensor([9.0]),
        "bn.num_batches_tracked": torch.tensor(11, dtype=torch.long),
    }
    return first, second


def test_compatible_state_dicts_and_float_midpoint() -> None:
    first, second = _states()
    info = assert_compatible_state_dicts(first, second)
    midpoint = interpolate_state_dicts(first, second, 0.5)

    assert info.key_count == 4
    assert info.floating_tensor_count == 3
    assert info.integer_buffer_count == 1
    torch.testing.assert_close(midpoint["weight"], torch.tensor([3.0, 5.0]))
    torch.testing.assert_close(midpoint["bn.running_mean"], torch.tensor([2.0]))
    torch.testing.assert_close(midpoint["bn.running_var"], torch.tensor([5.0]))
    assert midpoint["bn.num_batches_tracked"].item() == 0


def test_alpha_endpoints_reproduce_floating_tensors() -> None:
    first, second = _states()
    at_zero = interpolate_state_dicts(first, second, 0.0)
    at_one = interpolate_state_dicts(first, second, 1.0)

    for key in ("weight", "bn.running_mean", "bn.running_var"):
        torch.testing.assert_close(at_zero[key], first[key])
        torch.testing.assert_close(at_one[key], second[key])


def test_missing_and_shape_mismatch_fail_closed() -> None:
    first, second = _states()
    missing = dict(second)
    missing.pop("weight")
    with pytest.raises(CheckpointCompatibilityError, match="keys differ"):
        assert_compatible_state_dicts(first, missing)

    mismatch = dict(second)
    mismatch["weight"] = torch.ones(3)
    with pytest.raises(CheckpointCompatibilityError, match="shape mismatch"):
        assert_compatible_state_dicts(first, mismatch)


def test_unknown_nonfloating_buffers_fail_closed() -> None:
    first, second = _states()
    first["unexpected"] = torch.tensor(True)
    second["unexpected"] = torch.tensor(False)
    with pytest.raises(CheckpointCompatibilityError, match="unsupported non-floating"):
        interpolate_state_dicts(first, second, 0.5)


def test_explicit_module_prefix_normalization() -> None:
    first, _second = _states()
    prefixed = {f"module.{key}": value for key, value in first.items()}
    normalized = normalize_module_prefix(prefixed)
    assert set(normalized) == set(first)
    with pytest.raises(CheckpointCompatibilityError, match="mixes module"):
        normalize_module_prefix({"module.weight": torch.ones(1), "bias": torch.ones(1)})


class _BatchDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self) -> None:
        self.images = torch.full((16, 2), 5.0)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"image": self.images[index]}


class _TinyBatchNormNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(2)
        self.head = torch.nn.Linear(2, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.head(self.bn(values))


def test_batchnorm_reset_and_recalibration_change_only_running_statistics() -> None:
    model = _TinyBatchNormNet()
    model.bn.running_mean.fill_(4.0)
    model.bn.running_var.fill_(7.0)
    model.bn.num_batches_tracked.fill_(3)
    reset_count = reset_batchnorm_statistics(model)
    assert reset_count == 1
    torch.testing.assert_close(model.bn.running_mean, torch.zeros(2))
    torch.testing.assert_close(model.bn.running_var, torch.ones(2))
    assert model.bn.num_batches_tracked.item() == 0

    parameters_before = {name: value.detach().clone() for name, value in model.named_parameters()}
    result = recalibrate_batchnorm(model, DataLoader(_BatchDataset(), batch_size=4), torch.device("cpu"))
    assert result.rows == 16 and result.batches == 4
    assert result.changed_running_statistics == 1
    assert model.training is False and model.bn.training is False
    assert model.bn.num_batches_tracked.item() == 4
    assert not torch.equal(model.bn.running_mean, torch.zeros(2))
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, parameters_before[name])


def test_synthetic_midpoint_model_output_is_expected() -> None:
    first = torch.nn.Linear(1, 1)
    second = copy.deepcopy(first)
    with torch.no_grad():
        first.weight.fill_(2.0)
        first.bias.fill_(1.0)
        second.weight.fill_(6.0)
        second.bias.fill_(5.0)
    midpoint = interpolate_state_dicts(first.state_dict(), second.state_dict(), 0.5)
    target = torch.nn.Linear(1, 1)
    target.load_state_dict(midpoint)
    torch.testing.assert_close(target(torch.tensor([[3.0]])).reshape(()), torch.tensor(15.0))
