from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


class CheckpointCompatibilityError(ValueError):
    """Raised when interpolation could silently produce an invalid checkpoint."""


@dataclass(frozen=True)
class StateDictCompatibility:
    key_count: int
    floating_tensor_count: int
    integer_buffer_count: int
    has_module_prefix: bool


@dataclass(frozen=True)
class BatchNormRecalibrationResult:
    rows: int
    batches: int
    batchnorm_modules: int
    changed_running_statistics: int


def normalize_module_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    keys = list(state_dict)
    prefixed = [key.startswith("module.") for key in keys]
    if any(prefixed) and not all(prefixed):
        raise CheckpointCompatibilityError("state_dict mixes module.-prefixed and unprefixed keys")
    if all(prefixed) and keys:
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return dict(state_dict)


def _is_known_integer_buffer(name: str, tensor: torch.Tensor) -> bool:
    return name.endswith("num_batches_tracked") and tensor.dtype in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }


def assert_compatible_state_dicts(
    endpoint_a: Mapping[str, torch.Tensor],
    endpoint_b: Mapping[str, torch.Tensor],
) -> StateDictCompatibility:
    a = normalize_module_prefix(endpoint_a)
    b = normalize_module_prefix(endpoint_b)
    missing_from_a = sorted(set(b) - set(a))
    missing_from_b = sorted(set(a) - set(b))
    if missing_from_a or missing_from_b:
        raise CheckpointCompatibilityError(
            f"state_dict keys differ: missing_from_a={missing_from_a[:5]}, missing_from_b={missing_from_b[:5]}"
        )
    floating = 0
    integer = 0
    for key in sorted(a):
        first, second = a[key], b[key]
        if first.shape != second.shape:
            raise CheckpointCompatibilityError(f"shape mismatch for {key}: {tuple(first.shape)} != {tuple(second.shape)}")
        if first.dtype != second.dtype:
            raise CheckpointCompatibilityError(f"dtype mismatch for {key}: {first.dtype} != {second.dtype}")
        if torch.is_floating_point(first):
            floating += 1
        elif _is_known_integer_buffer(key, first):
            integer += 1
        else:
            raise CheckpointCompatibilityError(f"unsupported non-floating tensor for interpolation: {key} ({first.dtype})")
    return StateDictCompatibility(
        key_count=len(a),
        floating_tensor_count=floating,
        integer_buffer_count=integer,
        has_module_prefix=bool(a and next(iter(endpoint_a)).startswith("module.")),
    )


def interpolate_state_dicts(
    endpoint_a: Mapping[str, torch.Tensor],
    endpoint_b: Mapping[str, torch.Tensor],
    alpha: float,
    *,
    integer_policy: str = "reset_batchnorm_counters",
) -> dict[str, torch.Tensor]:
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    a = normalize_module_prefix(endpoint_a)
    b = normalize_module_prefix(endpoint_b)
    assert_compatible_state_dicts(a, b)
    output: dict[str, torch.Tensor] = {}
    for key, first in a.items():
        second = b[key]
        if torch.is_floating_point(first):
            value = (1.0 - float(alpha)) * first.float() + float(alpha) * second.float()
            output[key] = value.to(dtype=first.dtype)
        elif _is_known_integer_buffer(key, first):
            if integer_policy != "reset_batchnorm_counters":
                raise CheckpointCompatibilityError(f"unsupported integer-buffer policy: {integer_policy}")
            output[key] = torch.zeros_like(first)
        else:
            raise CheckpointCompatibilityError(f"unsupported non-floating tensor: {key} ({first.dtype})")
    return output


def reset_batchnorm_statistics(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            count += 1
    return count


def _batchnorm_stat_snapshot(model: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor]]:
    snapshots = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            snapshots.append((module.running_mean.detach().clone(), module.running_var.detach().clone()))
    return snapshots


@torch.no_grad()
def recalibrate_batchnorm(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    *,
    amp: bool = False,
) -> BatchNormRecalibrationResult:
    before = _batchnorm_stat_snapshot(model)
    model.eval()
    modules = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    if not modules:
        raise CheckpointCompatibilityError("model has no BatchNorm modules to recalibrate")
    for module in modules:
        module.train()
    rows = 0
    batches = 0
    try:
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
                model(images)
            rows += int(images.shape[0])
            batches += 1
    finally:
        model.eval()
    after = _batchnorm_stat_snapshot(model)
    changed = sum(
        not torch.equal(mean_before, mean_after) or not torch.equal(var_before, var_after)
        for (mean_before, var_before), (mean_after, var_after) in zip(before, after)
    )
    return BatchNormRecalibrationResult(
        rows=rows,
        batches=batches,
        batchnorm_modules=len(modules),
        changed_running_statistics=changed,
    )
