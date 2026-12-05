"""
Generalized PatchCore for FREUID-style document fraud detection.

This file implements two anomaly detectors:
  1. VanillaPatchCore: one global memory bank of genuine patch features.
  2. GeneralizedDocumentPatchCore: category-conditioned, balanced memory banks
     intended to generalize better to unseen document types/layouts.

The neural backbone is frozen. "Training" means fitting memory banks from
bona-fide/genuine training images only. No raw crops, masks, or heatmaps are
exported.

Expected CSV columns:
  id, label, path OR id, label with images at <image_root>/<id>.<ext>
Optional columns:
  fold, type, is_digital

Score convention:
  higher score = more anomalous / more fraudulent.

Example:
  python model.py fit \
    --train-csv data/train_labels.csv \
    --image-root data/train \
    --output-memory outputs/anomaly/patchcore_memory.pt \
    --method generalized \
    --max-memory-patches 100000

  python model.py predict \
    --csv data/train_labels.csv \
    --image-root data/train \
    --memory outputs/anomaly/patchcore_memory.pt \
    --output-csv outputs/anomaly/patchcore_scores.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import torchvision
    from torchvision import transforms
except Exception as exc:  # pragma: no cover
    torchvision = None
    transforms = None
    _TORCHVISION_IMPORT_ERROR = exc
else:
    _TORCHVISION_IMPORT_ERROR = None

try:
    from sklearn.metrics import roc_auc_score
except Exception:  # pragma: no cover
    roc_auc_score = None


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
CATEGORY_NAMES = (
    "text_like",
    "photo_like",
    "border_corner",
    "background_texture",
    "code_like",
    "symbol_like",
    "other",
)


@dataclass
class PatchCoreConfig:
    image_size: int = 384
    backbone: str = "efficientnet_v2_s"
    pretrained: bool = True
    checkpoint_path: Optional[str] = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 16
    num_workers: int = 4
    use_amp: bool = True
    max_patches_per_image: int = 128
    max_memory_patches: int = 100_000
    memory_per_category: int = 30_000
    memory_per_type: int = 20_000
    coreset: str = "random"  # random or greedy_approx
    distance: str = "cosine"  # cosine or euclidean
    method: str = "generalized"  # vanilla or generalized
    seed: int = 42
    border_margin: float = 0.12
    corner_margin: float = 0.22
    text_edge_quantile: float = 0.70
    code_edge_quantile: float = 0.85
    score_pooling: str = "robust"  # max, top1, top5, top10, p99, robust


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FREUIDImageDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        image_root: str | Path,
        image_size: int = 384,
        deterministic: bool = True,
        id_col: str = "id",
        label_col: str = "label",
        path_col: Optional[str] = None,
        allowed_ids: Optional[Sequence[str]] = None,
    ) -> None:
        if transforms is None:
            raise RuntimeError(f"torchvision import failed: {_TORCHVISION_IMPORT_ERROR}")
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root)
        self.id_col = id_col
        self.label_col = label_col
        self.path_col = path_col
        self.df = pd.read_csv(self.csv_path, dtype={id_col: str})
        if allowed_ids is not None:
            allowed = set(map(str, allowed_ids))
            self.df = self.df[self.df[id_col].astype(str).isin(allowed)].reset_index(drop=True)
        if label_col not in self.df.columns:
            self.df[label_col] = -1
        self.transform = build_transforms(image_size=image_size, deterministic=deterministic)

    def __len__(self) -> int:
        return len(self.df)

    def resolve_path(self, row: pd.Series) -> Path:
        if self.path_col and self.path_col in row and isinstance(row[self.path_col], str):
            p = Path(row[self.path_col])
            if p.exists():
                return p
            p2 = self.image_root / p
            if p2.exists():
                return p2
        image_id = str(row[self.id_col])
        for ext in IMAGE_EXTS:
            p = self.image_root / f"{image_id}{ext}"
            if p.exists():
                return p
        # Common Kaggle layout sometimes uses nested train/<id>.jpeg.
        matches = list(self.image_root.rglob(f"{image_id}.*"))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Could not resolve image for id={image_id} under {self.image_root}")

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        p = self.resolve_path(row)
        img = Image.open(p).convert("RGB")
        tensor = self.transform(img)
        label = int(row[self.label_col]) if self.label_col in row and row[self.label_col] != -1 else -1
        item = {
            "image": tensor,
            "id": str(row[self.id_col]),
            "label": label,
            "path": str(p),
        }
        if "type" in row:
            item["type"] = str(row["type"])
        if "fold" in row:
            item["fold"] = int(row["fold"])
        return item


def build_transforms(image_size: int, deterministic: bool = True) -> nn.Module:
    # E005d uses direct square resize and ImageNet normalization. Keep it deterministic.
    base = [
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
    ]
    if not deterministic:
        # Conservative document-safe augmentation. Only used if explicitly requested.
        base += [
            transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.03, hue=0.0),
        ]
    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(base)


class EfficientNetV2SFeatureMap(nn.Module):
    """Frozen EfficientNetV2-S feature-map extractor.

    If checkpoint_path is supplied, the loader tries to accept either a raw
    state_dict or a checkpoint dict with common keys. Missing classifier keys
    are tolerated because only `features` is used.
    """

    def __init__(self, pretrained: bool = True, checkpoint_path: Optional[str] = None) -> None:
        super().__init__()
        if torchvision is None:
            raise RuntimeError(f"torchvision import failed: {_TORCHVISION_IMPORT_ERROR}")
        weights = None
        if pretrained:
            weights = torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        model = torchvision.models.efficientnet_v2_s(weights=weights)
        if checkpoint_path:
            self._load_checkpoint(model, checkpoint_path)
        self.features = model.features
        self.out_channels = 1280
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _load_checkpoint(model: nn.Module, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict):
            for key in ("model", "state_dict", "model_state_dict"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    ckpt = ckpt[key]
                    break
        if not isinstance(ckpt, dict):
            raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
        # Strip common prefixes.
        clean = {}
        for k, v in ckpt.items():
            nk = k
            for prefix in ("module.", "model.", "net."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix):]
            clean[nk] = v
        missing, unexpected = model.load_state_dict(clean, strict=False)
        # Classifier mismatch is expected if binary head differs from ImageNet.
        important_missing = [m for m in missing if not m.startswith("classifier")]
        if important_missing:
            print(f"[warn] missing non-classifier keys from checkpoint: {important_missing[:10]}")
        if unexpected:
            print(f"[warn] unexpected checkpoint keys: {unexpected[:10]}")

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


def batch_to_device(batch: Mapping[str, object], device: torch.device) -> torch.Tensor:
    return batch["image"].to(device, non_blocking=True)  # type: ignore[index]


def feature_map_to_patches(fmap: torch.Tensor) -> torch.Tensor:
    # [B,C,H,W] -> [B,H*W,C]
    return fmap.permute(0, 2, 3, 1).contiguous().view(fmap.size(0), -1, fmap.size(1))


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def compute_patch_categories(images: torch.Tensor, grid_hw: Tuple[int, int], cfg: PatchCoreConfig) -> torch.Tensor:
    """Heuristic document patch categories from resized normalized images.

    This intentionally avoids document-type-specific coordinates. It uses edge,
    color variance, and coarse position only. Output shape: [B, H*W].
    """
    b, _, h, w = images.shape
    gh, gw = grid_hw
    # Undo ImageNet normalization roughly for grayscale/color stats.
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device)[None, :, None, None]
    x = (images * std + mean).clamp(0, 1)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    # Simple edge magnitude.
    gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    edge = (gx.abs() + gy.abs())
    # Pool stats to feature-grid cells.
    edge_pool = F.adaptive_avg_pool2d(edge, (gh, gw)).view(b, -1)
    gray_std = torch.sqrt(F.adaptive_avg_pool2d((gray - F.adaptive_avg_pool2d(gray, (gh, gw)).repeat_interleave(h // gh if h >= gh else 1, -2)[:, :, :h, :w]) ** 2, (gh, gw)).view(b, -1).clamp_min(0)) if False else None
    color_std = F.adaptive_avg_pool2d(x.std(dim=1, keepdim=True), (gh, gw)).view(b, -1)
    # Per-image edge thresholds.
    edge_text_thr = torch.quantile(edge_pool, cfg.text_edge_quantile, dim=1, keepdim=True)
    edge_code_thr = torch.quantile(edge_pool, cfg.code_edge_quantile, dim=1, keepdim=True)

    ys, xs = torch.meshgrid(
        torch.linspace(0, 1, gh, device=images.device),
        torch.linspace(0, 1, gw, device=images.device),
        indexing="ij",
    )
    xs = xs.flatten()[None, :].expand(b, -1)
    ys = ys.flatten()[None, :].expand(b, -1)
    near_border = (xs < cfg.border_margin) | (xs > 1 - cfg.border_margin) | (ys < cfg.border_margin) | (ys > 1 - cfg.border_margin)
    near_corner = ((xs < cfg.corner_margin) | (xs > 1 - cfg.corner_margin)) & ((ys < cfg.corner_margin) | (ys > 1 - cfg.corner_margin))
    bottom = ys > 0.68

    cats = torch.full((b, gh * gw), CATEGORY_NAMES.index("other"), device=images.device, dtype=torch.long)
    # Priority: corner/border, code-like bottom high-edge, text-like, photo-like, background.
    cats[near_border | near_corner] = CATEGORY_NAMES.index("border_corner")
    cats[bottom & (edge_pool >= edge_code_thr)] = CATEGORY_NAMES.index("code_like")
    cats[(edge_pool >= edge_text_thr) & ~(bottom & (edge_pool >= edge_code_thr))] = CATEGORY_NAMES.index("text_like")
    # photo-like: high color variation, moderate edges, usually left/center; weak heuristic.
    photo_like = (color_std > torch.quantile(color_std, 0.60, dim=1, keepdim=True)) & (edge_pool < edge_text_thr) & (ys < 0.75)
    cats[photo_like] = CATEGORY_NAMES.index("photo_like")
    low_edge = edge_pool < torch.quantile(edge_pool, 0.30, dim=1, keepdim=True)
    cats[low_edge & ~near_border] = CATEGORY_NAMES.index("background_texture")
    # symbol_like: high-color high-edge small central-ish patches.
    symbol_like = (color_std > torch.quantile(color_std, 0.75, dim=1, keepdim=True)) & (edge_pool > torch.quantile(edge_pool, 0.50, dim=1, keepdim=True)) & (ys < 0.55)
    cats[symbol_like] = CATEGORY_NAMES.index("symbol_like")
    return cats


def sample_patch_indices(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return rng.choice(n, size=k, replace=False)


class PatchMemoryBank:
    def __init__(self, cfg: PatchCoreConfig) -> None:
        self.cfg = cfg
        self.global_memory: Optional[torch.Tensor] = None
        self.category_memory: Dict[str, torch.Tensor] = {}
        self.meta: Dict[str, object] = {"config": asdict(cfg), "categories": CATEGORY_NAMES}

    def save(self, path: str | Path) -> None:
        payload = {
            "global_memory": self.global_memory.cpu() if self.global_memory is not None else None,
            "category_memory": {k: v.cpu() for k, v in self.category_memory.items()},
            "meta": self.meta,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "PatchMemoryBank":
        payload = torch.load(path, map_location=device)
        cfg = PatchCoreConfig(**payload["meta"]["config"])
        bank = cls(cfg)
        bank.global_memory = payload["global_memory"].to(device) if payload["global_memory"] is not None else None
        bank.category_memory = {k: v.to(device) for k, v in payload["category_memory"].items()}
        bank.meta = payload["meta"]
        return bank

    def fit_from_loader(
        self,
        extractor: EfficientNetV2SFeatureMap,
        loader: DataLoader,
        device: torch.device,
        genuine_label: int = 0,
    ) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        global_chunks: List[torch.Tensor] = []
        category_chunks: Dict[str, List[torch.Tensor]] = {c: [] for c in CATEGORY_NAMES}
        count_images = 0
        count_genuine = 0
        extractor.to(device).eval()
        start = time.time()
        for batch_idx, batch in enumerate(loader):
            labels = torch.as_tensor(batch["label"]).long()
            genuine_mask = labels == genuine_label
            if not genuine_mask.any():
                continue
            imgs = batch_to_device(batch, device)
            imgs_g = imgs[genuine_mask.to(device)]
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=cfg.use_amp and device.type == "cuda"):
                fmap = extractor(imgs_g)
                patches = feature_map_to_patches(fmap).float()
                patches = l2_normalize(patches) if cfg.distance == "cosine" else patches
            cats = compute_patch_categories(imgs_g, (fmap.shape[-2], fmap.shape[-1]), cfg)
            patches_cpu = patches.cpu()
            cats_cpu = cats.cpu()
            for i in range(patches_cpu.shape[0]):
                idx = sample_patch_indices(patches_cpu.shape[1], cfg.max_patches_per_image, rng)
                p = patches_cpu[i, idx]
                c = cats_cpu[i, idx]
                global_chunks.append(p)
                for ci, cname in enumerate(CATEGORY_NAMES):
                    mask = c == ci
                    if mask.any():
                        category_chunks[cname].append(p[mask])
                count_genuine += 1
            count_images += len(labels)
            if (batch_idx + 1) % 25 == 0:
                print(f"[memory] batch={batch_idx+1} images_seen={count_images} genuine_used={count_genuine} elapsed={time.time()-start:.1f}s")
        if not global_chunks:
            raise RuntimeError("No genuine patches collected for memory bank.")
        global_mem = torch.cat(global_chunks, dim=0)
        self.global_memory = self._reduce_memory(global_mem, cfg.max_memory_patches, rng)
        for cname, chunks in category_chunks.items():
            if chunks:
                mem = torch.cat(chunks, dim=0)
                self.category_memory[cname] = self._reduce_memory(mem, cfg.memory_per_category, rng)
        self.meta.update({
            "num_genuine_images": count_genuine,
            "global_memory_patches": int(self.global_memory.shape[0]),
            "category_memory_patches": {k: int(v.shape[0]) for k, v in self.category_memory.items()},
        })

    def _reduce_memory(self, x: torch.Tensor, max_n: int, rng: np.random.Generator) -> torch.Tensor:
        if x.shape[0] <= max_n:
            return x.contiguous()
        if self.cfg.coreset == "greedy_approx":
            return greedy_coreset(x, max_n, seed=self.cfg.seed)
        idx = rng.choice(x.shape[0], size=max_n, replace=False)
        return x[idx].contiguous()


def greedy_coreset(x: torch.Tensor, max_n: int, seed: int = 42, projection_dim: int = 128) -> torch.Tensor:
    """Approximate farthest-first coreset on a random projection.

    This is intentionally simple. For large banks, random sampling is often a
    sufficient baseline; greedy_approx is available when representation coverage
    matters more than speed.
    """
    if x.shape[0] <= max_n:
        return x
    g = torch.Generator().manual_seed(seed)
    d = x.shape[1]
    if d > projection_dim:
        proj = torch.randn(d, projection_dim, generator=g) / math.sqrt(projection_dim)
        xp = x @ proj
    else:
        xp = x
    first = torch.randint(0, xp.shape[0], (1,), generator=g).item()
    selected = [first]
    min_dist = torch.cdist(xp[first:first+1], xp).squeeze(0)
    for _ in range(1, max_n):
        idx = torch.argmax(min_dist).item()
        selected.append(idx)
        dist = torch.cdist(xp[idx:idx+1], xp).squeeze(0)
        min_dist = torch.minimum(min_dist, dist)
    return x[torch.tensor(selected, dtype=torch.long)]


class PatchCoreScorer:
    def __init__(self, bank: PatchMemoryBank, device: str | torch.device = "cpu", chunk_size: int = 8192) -> None:
        self.bank = bank
        self.device = torch.device(device)
        self.chunk_size = chunk_size
        if self.bank.global_memory is not None:
            self.bank.global_memory = self.bank.global_memory.to(self.device)
        self.bank.category_memory = {k: v.to(self.device) for k, v in self.bank.category_memory.items()}

    def score_patches(self, patches: torch.Tensor, cats: Optional[torch.Tensor] = None) -> torch.Tensor:
        cfg = self.bank.cfg
        patches = patches.to(self.device)
        if cfg.distance == "cosine":
            patches = l2_normalize(patches)
        if cfg.method == "generalized" and cats is not None and self.bank.category_memory:
            return self._score_category_conditioned(patches, cats.to(self.device))
        if self.bank.global_memory is None:
            raise RuntimeError("Global memory bank is empty.")
        return self._nearest_distance(patches, self.bank.global_memory)

    def _score_category_conditioned(self, patches: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
        out = torch.empty(patches.shape[0], device=self.device, dtype=torch.float32)
        fallback = self.bank.global_memory
        if fallback is None:
            # If no global memory exists, concatenate category banks as fallback.
            fallback = torch.cat(list(self.bank.category_memory.values()), dim=0)
        for ci, cname in enumerate(CATEGORY_NAMES):
            mask = cats == ci
            if not mask.any():
                continue
            mem = self.bank.category_memory.get(cname, fallback)
            out[mask] = self._nearest_distance(patches[mask], mem)
        return out

    def _nearest_distance(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        dists: List[torch.Tensor] = []
        for start in range(0, x.shape[0], self.chunk_size):
            xb = x[start:start+self.chunk_size]
            if self.bank.cfg.distance == "cosine":
                # With L2-normalized features, cosine distance = 1 - max dot.
                sim = xb @ memory.t()
                dist = 1.0 - sim.max(dim=1).values
            else:
                dist = torch.cdist(xb, memory).min(dim=1).values
            dists.append(dist.detach())
        return torch.cat(dists, dim=0)


def aggregate_distances(dist: torch.Tensor, mode: str = "robust") -> Dict[str, float]:
    d = dist.detach().float().cpu()
    n = d.numel()
    if n == 0:
        return {k: float("nan") for k in ("max", "top1", "top5", "top10", "p99", "mean", "robust")}
    def top_mean(frac: float) -> float:
        k = max(1, int(math.ceil(n * frac)))
        return float(torch.topk(d, k).values.mean())
    vals = {
        "max": float(d.max()),
        "top1": top_mean(0.01),
        "top5": top_mean(0.05),
        "top10": top_mean(0.10),
        "p99": float(torch.quantile(d, 0.99)),
        "mean": float(d.mean()),
    }
    vals["robust"] = 0.45 * vals["top1"] + 0.35 * vals["top5"] + 0.20 * vals["p99"]
    return vals


@torch.no_grad()
def score_loader(
    extractor: EfficientNetV2SFeatureMap,
    bank: PatchMemoryBank,
    loader: DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    cfg = bank.cfg
    extractor.to(device).eval()
    scorer = PatchCoreScorer(bank, device=device)
    rows: List[Dict[str, object]] = []
    start_total = time.time()
    for batch_idx, batch in enumerate(loader):
        t0 = time.time()
        imgs = batch_to_device(batch, device)
        with torch.cuda.amp.autocast(enabled=cfg.use_amp and device.type == "cuda"):
            fmap = extractor(imgs)
            patches_b = feature_map_to_patches(fmap).float()
            if cfg.distance == "cosine":
                patches_b = l2_normalize(patches_b)
        cats_b = compute_patch_categories(imgs, (fmap.shape[-2], fmap.shape[-1]), cfg)
        ids = list(batch["id"])
        labels = torch.as_tensor(batch["label"]).cpu().numpy().tolist()
        for i, image_id in enumerate(ids):
            dist = scorer.score_patches(patches_b[i], cats_b[i] if cfg.method == "generalized" else None)
            agg = aggregate_distances(dist, cfg.score_pooling)
            row = {
                "id": str(image_id),
                "label": int(labels[i]),
                "patchcore_score": agg.get(cfg.score_pooling, agg["robust"]),
                "patchcore_max_distance": agg["max"],
                "patchcore_top1pct_mean_distance": agg["top1"],
                "patchcore_top5pct_mean_distance": agg["top5"],
                "patchcore_top10pct_mean_distance": agg["top10"],
                "patchcore_p99_distance": agg["p99"],
                "patchcore_mean_distance": agg["mean"],
                "patchcore_robust_distance": agg["robust"],
                "runtime_ms": (time.time() - t0) * 1000.0 / max(1, len(ids)),
                "error_flag": 0,
            }
            rows.append(row)
        if (batch_idx + 1) % 25 == 0:
            print(f"[score] batch={batch_idx+1} rows={len(rows)} elapsed={time.time()-start_total:.1f}s")
    return pd.DataFrame(rows)


def build_loader(dataset: Dataset, cfg: PatchCoreConfig, shuffle: bool = False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def compute_basic_metrics(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if len(np.unique(labels)) == 2 and roc_auc_score is not None:
        out["auc"] = float(roc_auc_score(labels, scores))
    else:
        out["auc"] = float("nan")
    # APCER at 1% BPCER and simple FREUID proxy if project metric not available.
    genuine = scores[labels == 0]
    fraud = scores[labels == 1]
    if len(genuine) and len(fraud):
        thr = np.quantile(genuine, 0.99)
        bpcer = float(np.mean(genuine >= thr))
        apcer = float(np.mean(fraud < thr))
        out["threshold_at_1pct_bpcer"] = float(thr)
        out["bpcer"] = bpcer
        out["apcer_at_1pct_bpcer"] = apcer
        # Approximate AuDET using 1-AUC as a fallback; repo should replace with official metric.
        audet = 1.0 - out["auc"] if not math.isnan(out["auc"]) else float("nan")
        g_audet = 1.0 - audet
        g_apcer = 1.0 - apcer
        if g_audet + g_apcer > 0:
            out["freuid_proxy"] = 1.0 - (2.0 * g_audet * g_apcer / (g_audet + g_apcer))
        else:
            out["freuid_proxy"] = 1.0
    return out


def load_allowed_ids_from_split(split_csv: Optional[str], fold: Optional[int], split_name: Optional[str]) -> Optional[List[str]]:
    if not split_csv:
        return None
    df = pd.read_csv(split_csv, dtype={"id": str})
    if fold is not None and "fold" in df.columns:
        df = df[df["fold"] == fold]
    if split_name and "split" in df.columns:
        df = df[df["split"].astype(str).str.lower() == split_name.lower()]
    return df["id"].astype(str).tolist()


def fit_command(args: argparse.Namespace) -> None:
    cfg = PatchCoreConfig(
        image_size=args.image_size,
        checkpoint_path=args.backbone_checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_patches_per_image=args.max_patches_per_image,
        max_memory_patches=args.max_memory_patches,
        memory_per_category=args.memory_per_category,
        method=args.method,
        coreset=args.coreset,
        distance=args.distance,
        seed=args.seed,
        score_pooling=args.score_pooling,
    )
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    allowed = load_allowed_ids_from_split(args.split_csv, args.fold, args.split_name)
    ds = FREUIDImageDataset(args.train_csv, args.image_root, cfg.image_size, deterministic=True, path_col=args.path_col, allowed_ids=allowed)
    loader = build_loader(ds, cfg, shuffle=False)
    extractor = EfficientNetV2SFeatureMap(pretrained=args.pretrained, checkpoint_path=args.backbone_checkpoint)
    bank = PatchMemoryBank(cfg)
    bank.fit_from_loader(extractor, loader, device=device, genuine_label=args.genuine_label)
    bank.save(args.output_memory)
    print(json.dumps(bank.meta, indent=2))
    print(f"Saved memory bank to {args.output_memory}")


def predict_command(args: argparse.Namespace) -> None:
    bank = PatchMemoryBank.load(args.memory, device=args.device)
    cfg = bank.cfg
    cfg.batch_size = args.batch_size or cfg.batch_size
    cfg.num_workers = args.num_workers if args.num_workers is not None else cfg.num_workers
    device = torch.device(args.device or cfg.device)
    allowed = load_allowed_ids_from_split(args.split_csv, args.fold, args.split_name)
    ds = FREUIDImageDataset(args.csv, args.image_root, cfg.image_size, deterministic=True, path_col=args.path_col, allowed_ids=allowed)
    loader = build_loader(ds, cfg, shuffle=False)
    extractor = EfficientNetV2SFeatureMap(pretrained=args.pretrained, checkpoint_path=args.backbone_checkpoint or cfg.checkpoint_path)
    df = score_loader(extractor, bank, loader, device=device)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    metrics = compute_basic_metrics(df["label"].to_numpy(), df["patchcore_score"].to_numpy()) if (df["label"] >= 0).all() else {}
    metrics_path = Path(args.output_csv).with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved scores to {args.output_csv}")
    print(json.dumps(metrics, indent=2))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generalized PatchCore for FREUID")
    sub = p.add_subparsers(dest="cmd", required=True)

    fit = sub.add_parser("fit", help="fit genuine-only memory bank")
    fit.add_argument("--train-csv", required=True)
    fit.add_argument("--image-root", required=True)
    fit.add_argument("--output-memory", required=True)
    fit.add_argument("--split-csv")
    fit.add_argument("--fold", type=int)
    fit.add_argument("--split-name", default="train")
    fit.add_argument("--path-col")
    fit.add_argument("--genuine-label", type=int, default=0)
    fit.add_argument("--method", choices=["vanilla", "generalized"], default="generalized")
    fit.add_argument("--image-size", type=int, default=384)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--num-workers", type=int, default=4)
    fit.add_argument("--max-patches-per-image", type=int, default=128)
    fit.add_argument("--max-memory-patches", type=int, default=100_000)
    fit.add_argument("--memory-per-category", type=int, default=30_000)
    fit.add_argument("--coreset", choices=["random", "greedy_approx"], default="random")
    fit.add_argument("--distance", choices=["cosine", "euclidean"], default="cosine")
    fit.add_argument("--score-pooling", choices=["max", "top1", "top5", "top10", "p99", "mean", "robust"], default="robust")
    fit.add_argument("--backbone-checkpoint")
    fit.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    fit.add_argument("--seed", type=int, default=42)
    fit.set_defaults(func=fit_command)

    pred = sub.add_parser("predict", help="score images with fitted memory bank")
    pred.add_argument("--csv", required=True)
    pred.add_argument("--image-root", required=True)
    pred.add_argument("--memory", required=True)
    pred.add_argument("--output-csv", required=True)
    pred.add_argument("--split-csv")
    pred.add_argument("--fold", type=int)
    pred.add_argument("--split-name", default="valid")
    pred.add_argument("--path-col")
    pred.add_argument("--batch-size", type=int)
    pred.add_argument("--num-workers", type=int)
    pred.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pred.add_argument("--backbone-checkpoint")
    pred.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    pred.set_defaults(func=predict_command)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
