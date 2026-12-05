"""Pooling utilities for weak image-level Sunlight/CueNet training."""

from __future__ import annotations

import math

import torch


def ensure_bchw(map_tensor: torch.Tensor) -> torch.Tensor:
    """Return a map tensor as ``B x C x H x W``."""

    if map_tensor.ndim == 2:
        return map_tensor.unsqueeze(0).unsqueeze(0)
    if map_tensor.ndim == 3:
        return map_tensor.unsqueeze(1)
    if map_tensor.ndim == 4:
        return map_tensor
    raise ValueError(f"Expected a 2D, 3D, or 4D map tensor; got shape {tuple(map_tensor.shape)}.")


def top_fraction_mean_pool_logits(
    map_logits: torch.Tensor,
    fraction: float = 0.01,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert dense map logits to one image-level fraud logit.

    CueNet emits one forgery map. For weak image labels, the image logit is the
    mean of the highest ``fraction`` of map logits per image.
    """

    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1]; got {fraction}.")
    logits = ensure_bchw(map_logits)
    batch = logits.shape[0]
    flat = logits.reshape(batch, -1)
    if flat.shape[1] <= 0:
        raise ValueError("Cannot pool an empty logit map.")
    if valid_mask is not None:
        mask = ensure_bchw(valid_mask).to(device=logits.device, dtype=torch.bool)
        if mask.shape[0] != logits.shape[0] or mask.shape[-2:] != logits.shape[-2:]:
            raise ValueError(f"valid_mask shape {tuple(mask.shape)} does not match logits shape {tuple(logits.shape)}.")
        flat_mask = mask.expand(logits.shape[0], logits.shape[1], logits.shape[2], logits.shape[3]).reshape(batch, -1)
        pooled = []
        for values, keep in zip(flat, flat_mask):
            valid_values = values[keep]
            if valid_values.numel() == 0:
                raise ValueError("valid_mask removed every map logit for at least one sample.")
            k = max(1, int(math.ceil(valid_values.numel() * fraction)))
            pooled.append(torch.topk(valid_values, k=k, largest=True, sorted=False).values.mean())
        return torch.stack(pooled)
    k = max(1, int(math.ceil(flat.shape[1] * fraction)))
    top_values = torch.topk(flat, k=k, dim=1, largest=True, sorted=False).values
    return top_values.mean(dim=1)


def logmeanexp_pool_logits(
    map_logits: torch.Tensor,
    *,
    tau: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth max-like pooling over dense map logits."""

    if tau <= 0.0:
        raise ValueError(f"tau must be positive; got {tau}.")
    logits = ensure_bchw(map_logits)
    batch = logits.shape[0]
    flat = logits.reshape(batch, -1)
    scaled = flat / float(tau)
    if valid_mask is None:
        return torch.logsumexp(scaled, dim=1).sub(math.log(flat.shape[1])).mul(float(tau))
    mask = ensure_bchw(valid_mask).to(device=logits.device, dtype=torch.bool)
    if mask.shape[0] != logits.shape[0] or mask.shape[-2:] != logits.shape[-2:]:
        raise ValueError(f"valid_mask shape {tuple(mask.shape)} does not match logits shape {tuple(logits.shape)}.")
    flat_mask = mask.expand(logits.shape[0], logits.shape[1], logits.shape[2], logits.shape[3]).reshape(batch, -1)
    pooled = []
    for values, keep in zip(scaled, flat_mask):
        valid_values = values[keep]
        if valid_values.numel() == 0:
            raise ValueError("valid_mask removed every map logit for at least one sample.")
        pooled.append(torch.logsumexp(valid_values, dim=0).sub(math.log(valid_values.numel())).mul(float(tau)))
    return torch.stack(pooled)


def pool_map_logits(
    map_logits: torch.Tensor,
    *,
    method: str = "top1_mean",
    valid_mask: torch.Tensor | None = None,
    tau: float = 1.0,
) -> torch.Tensor:
    """Pool dense map logits using a named image-level policy."""

    key = str(method).lower()
    if key in {"top1_mean", "top1pct_mean", "top_1pct_mean"}:
        return top_fraction_mean_pool_logits(map_logits, fraction=0.01, valid_mask=valid_mask)
    if key in {"top5_mean", "top5pct_mean", "top_5pct_mean"}:
        return top_fraction_mean_pool_logits(map_logits, fraction=0.05, valid_mask=valid_mask)
    if key in {"top10_mean", "top10pct_mean", "top_10pct_mean"}:
        return top_fraction_mean_pool_logits(map_logits, fraction=0.10, valid_mask=valid_mask)
    if key in {"mean", "map_mean"}:
        return top_fraction_mean_pool_logits(map_logits, fraction=1.0, valid_mask=valid_mask)
    if key in {"logsumexp", "logmeanexp"}:
        return logmeanexp_pool_logits(map_logits, tau=tau, valid_mask=valid_mask)
    raise ValueError(f"Unsupported Sunlight pooling method: {method}.")


def spike_penalty(map_logits: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Penalize isolated hot pixels: max logit minus top-5% mean logit."""

    logits = ensure_bchw(map_logits)
    top5 = top_fraction_mean_pool_logits(logits, fraction=0.05, valid_mask=valid_mask)
    max_values = top_fraction_mean_pool_logits(logits, fraction=1.0 / float(logits.shape[-1] * logits.shape[-2]), valid_mask=valid_mask)
    return torch.relu(max_values - top5)


def masked_probability_area(map_logits: torch.Tensor, valid_mask: torch.Tensor | None = None, threshold: float = 0.5) -> torch.Tensor:
    """Return per-image area fraction whose sigmoid map probability exceeds threshold."""

    probs = torch.sigmoid(ensure_bchw(map_logits))
    batch = probs.shape[0]
    flat = probs.reshape(batch, -1)
    if valid_mask is None:
        return (flat > float(threshold)).float().mean(dim=1)
    mask = ensure_bchw(valid_mask).to(device=probs.device, dtype=torch.bool)
    flat_mask = mask.expand(probs.shape[0], probs.shape[1], probs.shape[2], probs.shape[3]).reshape(batch, -1)
    areas = []
    for values, keep in zip(flat, flat_mask):
        valid_values = values[keep]
        if valid_values.numel() == 0:
            raise ValueError("valid_mask removed every map value for at least one sample.")
        areas.append((valid_values > float(threshold)).float().mean())
    return torch.stack(areas)


def map_quantiles(
    values: torch.Tensor,
    quantiles: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99, 1.0),
    *,
    max_values: int = 1_000_000,
) -> dict[str, float]:
    """Return compact quantiles from a dense map tensor."""

    tensor = ensure_bchw(values).detach().float().cpu().reshape(-1)
    if tensor.numel() == 0:
        raise ValueError("Cannot summarize an empty map tensor.")
    if not torch.isfinite(tensor).all():
        raise ValueError("Cannot summarize non-finite map values.")
    if tensor.numel() > max_values:
        indices = torch.linspace(0, tensor.numel() - 1, steps=max_values, dtype=torch.long)
        tensor = tensor[indices]
    result: dict[str, float] = {}
    for quantile in quantiles:
        key = f"q{str(quantile).replace('.', 'p')}"
        result[key] = float(torch.quantile(tensor, float(quantile)).item())
    return result
