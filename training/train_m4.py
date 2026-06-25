#!/usr/bin/env python3
"""Kaggle Training Pipeline — Model M4: Attention U-Net Multi-Temporal (Proposed)

Full proposed method combining:
  - Multi-temporal input (VV_pre, VH_pre, VV_post, VH_post)  — 4 channels
  - Attention Gate modules on decoder skip connections
  - Dice + Weighted BCE combined loss

This is a fully self-contained script.  Upload it to a Kaggle notebook,
add your flood-patches dataset, and run.  Produces: trained model checkpoint,
test-set metrics, training curves, failure/sample galleries, and attention-
map figures — all saved under /kaggle/working/runs/M4/.

Dataset setup on Kaggle
-----------------------
1. Upload your ``patches/`` folder as a Kaggle dataset.
2. The dataset root should contain:
       manifest.csv, stats_*.json, train/, val/, test/
3. Set KAGGLE_DATASET below to match your dataset name.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION  — Only section that differs between M1–M4 scripts
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_ID = "M4"
MODEL_NAME = "Attention U-Net Multi-Temporal (Proposed)"
IN_CHANNELS = 4          # 4-ch: VV_pre, VH_pre, VV_post, VH_post
USE_ATTENTION = True
LOSS_TYPE = "combined"   # "combined" = Dice + WBCE  |  "bce" = unweighted BCE

# Kaggle dataset name — change to match your upload
KAGGLE_DATASET = "datasets/conevonce/flood-patch"

# Training hyper-parameters (identical across all models per model_pipeline.md)
BATCH_SIZE       = 16
MAX_EPOCHS       = 150
LR               = 1e-3
WEIGHT_DECAY     = 1e-4
PATIENCE         = 15
SEED             = 42
GRAD_CLIP        = 1.0
VIS_INTERVAL     = 10
NUM_WORKERS      = 2
PIN_MEMORY       = False
MEMORY_FLUSH_INTERVAL = 50
WARMUP_EPOCHS    = 5
T_0              = 20
T_MULT           = 2
ETA_MIN          = 1e-6
POS_WEIGHT_CLAMP = (5.0, 50.0)
RESUME           = False  # set True to continue from last_model.pt

# ═══════════════════════════════════════════════════════════════════════════════
# 2. IMPORTS & ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════

import gc
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import torch                             # noqa: E402
import torch.nn as nn                    # noqa: E402
import torch.nn.functional as F          # noqa: E402
from torch.amp import GradScaler, autocast  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

logger = logging.getLogger(__name__)

# Detect Kaggle vs local
ON_KAGGLE = os.path.exists("/kaggle/working")


def resolve_paths() -> Tuple[Path, Path, Path, Path]:
    """Return (patch_dir, manifest, stats_dir, output_dir)."""
    if ON_KAGGLE:
        base = Path(f"/kaggle/input/{KAGGLE_DATASET}")
        if (base / "manifest.csv").exists():
            patch_dir = base
        elif (base / "patches" / "manifest.csv").exists():
            patch_dir = base / "patches"
        else:
            raise FileNotFoundError(
                f"manifest.csv not found in {base} or {base / 'patches'}. "
                "Check your Kaggle dataset structure."
            )
        output_dir = Path(f"/kaggle/working/runs/{MODEL_ID}")
    else:
        patch_dir = Path("patches")
        output_dir = Path(f"runs/{MODEL_ID}")

    manifest = patch_dir / "manifest.csv"
    stats_dir = patch_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return patch_dir, manifest, stats_dir, output_dir


# ═══════════════════════════════════════════════════════════════════════════════
# 3. REPRODUCIBILITY
# ═══════════════════════════════════════════════════════════════════════════════

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

BAND_NAMES = ["VV_pre", "VH_pre", "VV_post", "VH_post"]
M1_CHANNEL_IDX = [2, 3]  # post-event only for M1


def load_event_stats(stats_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    stats: Dict[str, Dict[str, np.ndarray]] = {}
    for fpath in sorted(stats_dir.glob("stats_*.json")):
        with open(fpath) as f:
            raw = json.load(f)
        event = raw["event"]
        stats[event] = {
            "mean": np.array(raw["mean"], dtype=np.float32),
            "std":  np.array(raw["std"],  dtype=np.float32),
        }
    return stats


class FloodAugmentation:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def __call__(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.enabled:
            return x, y
        if torch.rand(1).item() < 0.75:
            k = torch.randint(1, 4, (1,)).item()
            x = torch.rot90(x, k, dims=(-2, -1))
            y = torch.rot90(y, k, dims=(-2, -1))
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=(-1,))
            y = torch.flip(y, dims=(-1,))
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=(-2,))
            y = torch.flip(y, dims=(-2,))
        return x, y


class FloodDataset(Dataset):
    def __init__(
        self,
        patch_dir: Path,
        manifest_path: Path,
        stats_dir: Path,
        split: str,
        model_id: str = MODEL_ID,
        augment: bool = False,
    ):
        self.patch_dir = Path(patch_dir)
        self.split = split
        self.model_id = model_id.upper()
        self.channel_idx = (
            M1_CHANNEL_IDX if self.model_id == "M1" else list(range(4))
        )

        manifest = pd.read_csv(manifest_path)
        split_df = manifest[manifest["split"] == split].reset_index(drop=True)
        self.patch_ids: List[str] = split_df["patch_id"].tolist()
        self.events:    List[str] = split_df["event"].tolist()

        self.event_stats = load_event_stats(stats_dir)
        self.augment = FloodAugmentation(enabled=augment)

    def __len__(self) -> int:
        return len(self.patch_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        patch_id = self.patch_ids[idx]
        event    = self.events[idx]
        npz_path = self.patch_dir / self.split / f"{patch_id}.npz"

        with np.load(npz_path) as data:
            x = data["input"].astype(np.float32)   # (4, 256, 256)
            y = data["label"]                      # (256, 256) uint8

        # Per-event z-score normalisation
        stats = self.event_stats[event]
        mean = stats["mean"][self.channel_idx, None, None]
        std  = stats["std"][self.channel_idx, None, None]
        x = x[self.channel_idx]
        std_safe = np.where(std > 0, std, 1.0)
        x = (x - mean) / std_safe
        x = np.where(np.isfinite(x), x, 0.0)

        x = torch.from_numpy(x)
        y = torch.from_numpy(y.astype(np.int64)).unsqueeze(0)
        x, y = self.augment(x, y)

        return {
            "input": x,
            "label": y.squeeze(0),
            "patch_id": patch_id,
            "event": event,
        }


def get_dataloaders(
    patch_dir: Path,
    manifest_path: Path,
    stats_dir: Path,
    model_id: str = MODEL_ID,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> Dict[str, DataLoader]:
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        ds = FloodDataset(
            patch_dir=patch_dir,
            manifest_path=manifest_path,
            stats_dir=stats_dir,
            split=split,
            model_id=model_id,
            augment=(split == "train"),
        )
        loader_kwargs = dict(
            dataset=ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=PIN_MEMORY,
            drop_last=(split == "train"),
            persistent_workers=False,
        )
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = 1
        loaders[split] = DataLoader(**loader_kwargs)
    return loaders


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════════


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_x: int, F_int: int):
        super().__init__()
        self.W_g = nn.Conv2d(F_g, F_int, 1, bias=True)
        self.W_x = nn.Conv2d(F_x, F_int, 1, bias=True)
        self.psi = nn.Conv2d(F_int, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear",
                           align_corners=False)
        q = self.relu(g1 + x1)
        alpha = self.sigmoid(self.psi(q))
        self._last_alpha = alpha.detach()
        return alpha * x


class Encoder(nn.Module):
    def __init__(self, in_channels: int, features: Optional[List[int]] = None):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]
        self.levels = nn.ModuleList()
        self.pools  = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.levels.append(ConvBlock(ch, f))
            self.pools.append(nn.MaxPool2d(2))
            ch = f

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        skips: List[torch.Tensor] = []
        for level, pool in zip(self.levels, self.pools):
            x = level(x)
            skips.append(x)
            x = pool(x)
        return skips, x


class Bottleneck(nn.Module):
    def __init__(self, in_ch: int = 512, out_ch: int = 1024,
                 dropout: float = 0.2):
        super().__init__()
        self.block   = ConvBlock(in_ch, out_ch)
        self.dropout = nn.Dropout2d(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.block(x))


class DecoderLevel(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear",
                                align_corners=False)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionDecoderLevel(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear",
                                align_corners=False)
        self.attn = AttentionGate(F_g=in_ch, F_x=skip_ch,
                                  F_int=skip_ch // 2)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x)
        skip_att = self.attn(g=x, x=skip)
        x_up = torch.cat([x_up, skip_att], dim=1)
        return self.conv(x_up)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, num_classes: int = 1):
        super().__init__()
        features = [64, 128, 256, 512]
        self.encoder    = Encoder(in_channels, features)
        self.bottleneck = Bottleneck(features[-1], 1024)
        self.decoder    = nn.ModuleList()
        dec_in = [1024, 512, 256, 128]
        for i, feat in enumerate(reversed(features)):
            self.decoder.append(DecoderLevel(dec_in[i], feat, feat))
        self.head = nn.Conv2d(features[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips, x = self.encoder(x)
        x = self.bottleneck(x)
        for level, skip in zip(self.decoder, reversed(skips)):
            x = level(x, skip)
        return self.head(x)


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 4, num_classes: int = 1):
        super().__init__()
        features = [64, 128, 256, 512]
        self.encoder    = Encoder(in_channels, features)
        self.bottleneck = Bottleneck(features[-1], 1024)
        self.decoder    = nn.ModuleList()
        dec_in = [1024, 512, 256, 128]
        for i, feat in enumerate(reversed(features)):
            self.decoder.append(AttentionDecoderLevel(dec_in[i], feat, feat))
        self.head = nn.Conv2d(features[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips, x = self.encoder(x)
        x = self.bottleneck(x)
        for level, skip in zip(self.decoder, reversed(skips)):
            x = level(x, skip)
        return self.head(x)

    def get_attention_maps(self) -> Dict[str, torch.Tensor]:
        maps: Dict[str, torch.Tensor] = {}
        for name, module in self.named_modules():
            if isinstance(module, AttentionGate) and hasattr(
                module, "_last_alpha"
            ):
                maps[name] = module._last_alpha.detach().cpu()
        return maps


def initialize_weights(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                    nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def build_model() -> nn.Module:
    if USE_ATTENTION:
        model = AttentionUNet(in_channels=IN_CHANNELS, num_classes=1)
    else:
        model = UNet(in_channels=IN_CHANNELS, num_classes=1)
    initialize_weights(model)
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# 6. LOSS FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        probs    = torch.sigmoid(logits.squeeze(1))
        targets_f = targets.float()
        probs     = probs * valid_mask
        targets_f = targets_f * valid_mask

        bs = logits.size(0)
        p_flat = probs.view(bs, -1)
        t_flat = targets_f.view(bs, -1)
        intersection = (p_flat * t_flat).sum(dim=1)
        union        = p_flat.sum(dim=1) + t_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class MaskedBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.register_buffer(
            "pos_weight", torch.tensor([pos_weight], dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        logits_sq = logits.squeeze(1)
        loss = F.binary_cross_entropy_with_logits(
            logits_sq, targets.float(),
            pos_weight=self.pos_weight, reduction="none",
        )
        loss = loss * valid_mask
        return loss.sum() / valid_mask.sum().clamp(min=1)


class CombinedLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, beta: float = 1.0,
                 pos_weight: float = 20.0):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.bce   = MaskedBCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice  = DiceLoss(smooth=1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        return (self.alpha * self.bce(logits, targets, valid_mask)
                + self.beta * self.dice(logits, targets, valid_mask))


def build_valid_mask(labels: torch.Tensor) -> torch.Tensor:
    return ((labels != 2) & (labels != 255)).float()


def compute_pos_weight(manifest_path: Path, patch_dir: Path) -> float:
    manifest = pd.read_csv(manifest_path)
    train_ids = manifest[manifest["split"] == "train"]["patch_id"].tolist()
    logger.info(f"Scanning {len(train_ids)} training patches for class balance…")
    n_flood, n_nonflood = 0, 0
    for pid in train_ids:
        lbl = np.load(patch_dir / "train" / f"{pid}.npz")["label"]
        n_flood     += int((lbl == 1).sum())
        n_nonflood  += int((lbl == 0).sum())
    if n_flood == 0:
        return POS_WEIGHT_CLAMP[1]
    ratio = n_nonflood / n_flood
    return float(np.clip(ratio, *POS_WEIGHT_CLAMP))


def build_loss(pos_weight: float) -> nn.Module:
    if LOSS_TYPE == "combined":
        return CombinedLoss(alpha=1.0, beta=1.0, pos_weight=pos_weight)
    return MaskedBCEWithLogitsLoss(pos_weight=1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# 7. METRICS
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class MetricResult:
    iou:       float = 0.0
    f1:        float = 0.0
    precision: float = 0.0
    recall:    float = 0.0

    def as_dict(self, prefix: str = "") -> Dict[str, float]:
        return {
            f"{prefix}IoU":       self.iou,
            f"{prefix}F1":        self.f1,
            f"{prefix}Precision": self.precision,
            f"{prefix}Recall":    self.recall,
        }


def _safe_metrics(tp: float, fp: float, fn: float) -> MetricResult:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1  = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn)         if (tp + fp + fn)     > 0 else 0.0
    return MetricResult(iou=iou, f1=f1, precision=precision, recall=recall)


class FloodMetrics:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._tp = self._fp = self._fn = self._n_patches = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        probs = torch.sigmoid(logits.squeeze(1))
        preds = (probs >= self.threshold).long()
        valid = (labels != 2) & (labels != 255)
        targets = (labels == 1).long()
        for i in range(logits.size(0)):
            v = valid[i]
            p, t = preds[i][v], targets[i][v]
            self._tp += int(((p == 1) & (t == 1)).sum())
            self._fp += int(((p == 1) & (t == 0)).sum())
            self._fn += int(((p == 0) & (t == 1)).sum())
            self._n_patches += 1

    def compute(self) -> MetricResult:
        return _safe_metrics(self._tp, self._fp, self._fn)

    @property
    def num_patches(self) -> int:
        return self._n_patches


# ═══════════════════════════════════════════════════════════════════════════════
# 8. TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class TrainingHistory:
    train_loss:    List[float] = field(default_factory=list)
    val_loss:      List[float] = field(default_factory=list)
    val_iou:       List[float] = field(default_factory=list)
    val_f1:        List[float] = field(default_factory=list)
    val_precision: List[float] = field(default_factory=list)
    val_recall:    List[float] = field(default_factory=list)
    lr:            List[float] = field(default_factory=list)

    def append_epoch(self, train_loss, val_loss, val_metrics, lr_val):
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.val_iou.append(val_metrics.iou)
        self.val_f1.append(val_metrics.f1)
        self.val_precision.append(val_metrics.precision)
        self.val_recall.append(val_metrics.recall)
        self.lr.append(lr_val)


def build_scheduler(optimizer):
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-5 / LR, end_factor=1.0,
        total_iters=WARMUP_EPOCHS,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=T_0, T_mult=T_MULT, eta_min=ETA_MIN,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS],
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    if isinstance(m, nn.DataParallel):
        m = m.module
    if hasattr(m, "_orig_mod"):  # torch.compile wrapper
        m = m._orig_mod
    return m


class Trainer:
    def __init__(self, model, loss_fn, optimizer, scheduler, config,
                 output_dir, device):
        self.model     = model
        self.loss_fn   = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config    = config
        self.output_dir = Path(output_dir)
        self.device    = device
        self.use_amp   = device.type == "cuda"
        self.scaler    = GradScaler("cuda", enabled=self.use_amp)

        self.history          = TrainingHistory()
        self.best_iou         = -float("inf")
        self.epochs_no_improve = 0
        self.start_epoch      = 0

        (self.output_dir / "plots").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "visualizations").mkdir(parents=True, exist_ok=True)
        self._vis_indices: Optional[List[int]] = None

    # ── epoch helpers ────────────────────────────────────────────────────────

    def _train_epoch(self, loader) -> float:
        self.model.train()
        total_loss, n = 0.0, 0
        for step, batch in enumerate(loader, start=1):
            x = batch["input"].to(self.device, non_blocking=PIN_MEMORY)
            y = batch["label"].to(self.device, non_blocking=PIN_MEMORY)
            valid_mask = build_valid_mask(y)

            self.optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=self.use_amp):
                logits = self.model(x)
                loss = self.loss_fn(logits, y, valid_mask)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n += 1
            del x, y, valid_mask, logits, loss
            if step % MEMORY_FLUSH_INTERVAL == 0:
                gc.collect()
        return total_loss / max(n, 1)

    @torch.no_grad()
    def _val_epoch(self, loader, metrics):
        self.model.eval()
        total_loss, n = 0.0, 0
        metrics.reset()
        for step, batch in enumerate(loader, start=1):
            x = batch["input"].to(self.device, non_blocking=PIN_MEMORY)
            y = batch["label"].to(self.device, non_blocking=PIN_MEMORY)
            valid_mask = build_valid_mask(y)
            with autocast("cuda", enabled=self.use_amp):
                logits = self.model(x)
                loss = self.loss_fn(logits, y, valid_mask)
            total_loss += loss.item()
            n += 1
            metrics.update(logits, y)
            del x, y, valid_mask, logits, loss
            if step % MEMORY_FLUSH_INTERVAL == 0:
                gc.collect()
        return total_loss / max(n, 1), metrics.compute()

    # ── checkpointing ────────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        state = {
            "epoch":              epoch,
            "model_state_dict":   unwrap_model(self.model).state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict":  self.scaler.state_dict(),
            "best_iou":           self.best_iou,
            "epochs_no_improve":  self.epochs_no_improve,
            "config":             self.config,
        }
        torch.save(state, self.output_dir / "last_model.pt")
        if is_best:
            torch.save(state, self.output_dir / "best_model.pt")

    def load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        unwrap_model(self.model).load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_iou          = ckpt["best_iou"]
        self.epochs_no_improve = ckpt.get("epochs_no_improve", 0)
        self.start_epoch       = ckpt["epoch"] + 1
        logger.info(
            f"Resumed from epoch {ckpt['epoch']} "
            f"(best IoU={self.best_iou:.4f})"
        )

    # ── inline visualisation ─────────────────────────────────────────────────

    def _select_vis_patches(self, loader) -> None:
        if self._vis_indices is not None:
            return
        ds = loader.dataset
        flood_pcts: List[Tuple[int, float]] = []
        for i in range(len(ds)):
            npz_path = ds.patch_dir / ds.split / f"{ds.patch_ids[i]}.npz"
            with np.load(npz_path) as data:
                lbl = data["label"]
            valid   = (lbl != 2) & (lbl != 255)
            n_flood = int(((lbl == 1) & valid).sum())
            flood_pcts.append((i, n_flood / max(int(valid.sum()), 1)))
        flood_pcts.sort(key=lambda t: t[1], reverse=True)
        heavy = [t[0] for t in flood_pcts[:2]]
        mid   = len(flood_pcts) // 3
        mixed = [t[0] for t in flood_pcts[mid : mid + 2]]
        self._vis_indices = heavy + mixed

    @torch.no_grad()
    def _visualize_predictions(self, loader, epoch: int) -> None:
        if self._vis_indices is None:
            self._select_vis_patches(loader)
        if not self._vis_indices:
            return
        self.model.eval()
        ds = loader.dataset
        n_rows = len(self._vis_indices)
        fig, axes = plt.subplots(n_rows, 3, figsize=(12, 4 * n_rows))
        if n_rows == 1:
            axes = axes[np.newaxis, :]
        for row, idx in enumerate(self._vis_indices):
            sample = ds[idx]
            x = sample["input"].unsqueeze(0).to(self.device)
            y = sample["label"].numpy()
            with autocast("cuda", enabled=self.use_amp):
                logits = self.model(x)
            pred = torch.sigmoid(logits).squeeze().cpu().numpy()
            vh_idx = x.shape[1] - 1
            vh = sample["input"][vh_idx].numpy()
            axes[row, 0].imshow(vh, cmap="gray")
            axes[row, 0].set_title(f"VH-post ({sample['patch_id']})")
            axes[row, 0].axis("off")
            axes[row, 1].imshow(y, cmap="RdYlBu", vmin=0, vmax=2)
            axes[row, 1].set_title("Ground Truth")
            axes[row, 1].axis("off")
            axes[row, 2].imshow(pred, cmap="RdYlBu", vmin=0, vmax=1)
            axes[row, 2].set_title("Prediction (sigmoid)")
            axes[row, 2].axis("off")
            del x, logits, pred
        fig.suptitle(f"Epoch {epoch}", fontsize=14)
        fig.tight_layout()
        fig.savefig(
            self.output_dir / "visualizations"
            / f"predictions_epoch_{epoch:03d}.png",
            dpi=100,
        )
        plt.close(fig)
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ── training-curve plots ─────────────────────────────────────────────────

    def _plot_history(self) -> None:
        epochs = range(1, len(self.history.train_loss) + 1)

        # Loss curves
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.plot(epochs, self.history.train_loss, label="Train Loss")
        ax.plot(epochs, self.history.val_loss,   label="Val Loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
        ax.set_title("Training & Validation Loss")
        fig.tight_layout()
        fig.savefig(self.output_dir / "plots" / "loss_curves.png", dpi=100)
        plt.close(fig)

        # Metric curves
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, name in zip(
            axes.flat,
            ["val_iou", "val_f1", "val_precision", "val_recall"],
        ):
            ax.plot(epochs, getattr(self.history, name))
            ax.set_xlabel("Epoch")
            ax.set_title(name.replace("_", " ").title())
        fig.suptitle("Validation Metrics (Flood Class)")
        fig.tight_layout()
        fig.savefig(self.output_dir / "plots" / "metric_curves.png", dpi=100)
        plt.close(fig)

        # LR schedule
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(epochs, self.history.lr)
        ax.set_xlabel("Epoch"); ax.set_ylabel("LR"); ax.set_yscale("log")
        ax.set_title("Learning Rate Schedule")
        fig.tight_layout()
        fig.savefig(self.output_dir / "plots" / "lr_schedule.png", dpi=100)
        plt.close(fig)

    # ── main fit loop ────────────────────────────────────────────────────────

    def fit(self, train_loader, val_loader) -> TrainingHistory:
        val_metrics = FloodMetrics(threshold=0.5)
        start_time = time.time()
        logger.info(
            f"Training: {MAX_EPOCHS} max epochs, patience={PATIENCE}, "
            f"AMP={'ON' if self.use_amp else 'OFF'}, device={self.device}"
        )

        for epoch in range(self.start_epoch, MAX_EPOCHS):
            t0 = time.time()
            train_loss = self._train_epoch(train_loader)
            val_loss, val_result = self._val_epoch(val_loader, val_metrics)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            self.history.append_epoch(
                train_loss, val_loss, val_result, current_lr
            )

            is_best = val_result.iou > self.best_iou
            if is_best:
                self.best_iou = val_result.iou
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1

            self._save_checkpoint(epoch, is_best)

            logger.info(
                f"Epoch {epoch+1:3d}/{MAX_EPOCHS} "
                f"| train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"| IoU={val_result.iou:.4f} F1={val_result.f1:.4f} "
                f"| P={val_result.precision:.4f} R={val_result.recall:.4f} "
                f"| LR={current_lr:.2e} "
                f"| {'★ BEST' if is_best else ''} "
                f"| {time.time()-t0:.1f}s"
            )

            if (epoch + 1) % VIS_INTERVAL == 0 or epoch == 0:
                self._visualize_predictions(val_loader, epoch + 1)

            gc.collect()
            torch.cuda.empty_cache()

            if self.epochs_no_improve >= PATIENCE:
                logger.info(
                    f"Early stopping at epoch {epoch+1} "
                    f"(best IoU={self.best_iou:.4f})"
                )
                break

        total_time = time.time() - start_time
        logger.info(
            f"Training complete in {total_time/60:.1f} min. "
            f"Best val_IoU={self.best_iou:.4f}"
        )
        self._plot_history()

        with open(self.output_dir / "training_log.json", "w") as f:
            json.dump(
                {
                    "total_time_sec": total_time,
                    "best_val_iou":   self.best_iou,
                    "epochs_completed": len(self.history.train_loss),
                    "config": self.config,
                },
                f,
                indent=2,
            )
        return self.history


# ── Test evaluation ──────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_test(model, test_loader, loss_fn, device, output_dir,
                  use_amp: bool = True) -> Dict[str, Any]:
    model.eval()
    use_amp = use_amp and device.type == "cuda"
    metrics = FloodMetrics(threshold=0.5)
    total_loss, n = 0.0, 0

    for batch in test_loader:
        x = batch["input"].to(device, non_blocking=False)
        y = batch["label"].to(device, non_blocking=False)
        valid_mask = build_valid_mask(y)
        with autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = loss_fn(logits, y, valid_mask)
        total_loss += loss.item()
        n += 1
        metrics.update(logits, y)

    result   = metrics.compute()
    avg_loss = total_loss / max(n, 1)
    results  = {
        "threshold":   0.5,
        "test_loss":   avg_loss,
        **result.as_dict(),
        "num_patches": metrics.num_patches,
    }
    logger.info(
        f"Test: loss={avg_loss:.4f} IoU={result.iou:.4f} "
        f"F1={result.f1:.4f} P={result.precision:.4f} R={result.recall:.4f}"
    )
    with open(Path(output_dir) / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 9. QUALITATIVE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

NODATA_FLOAT = -9999.0


def _normalize_sar(band: np.ndarray, nodata_val: float = NODATA_FLOAT
                   ) -> np.ndarray:
    valid = (band != nodata_val) & np.isfinite(band)
    if not valid.any():
        return np.zeros_like(band)
    lo, hi = np.percentile(band[valid], [2, 98])
    out = np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~valid] = 0
    return out


@torch.no_grad()
def _scan_patch_metrics(
    model: nn.Module, dataset: Dataset, device: torch.device
) -> List[Dict[str, Any]]:
    model.eval()
    results: List[Dict[str, Any]] = []
    for i in range(len(dataset)):
        sample = dataset[i]
        x = sample["input"].unsqueeze(0).to(device)
        y_np = sample["label"].numpy()
        with autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        pred = (
            torch.sigmoid(logits).squeeze().cpu().numpy() >= 0.5
        ).astype(np.uint8)
        del x, logits

        valid = (y_np != 2) & (y_np != 255)
        gt    = (y_np == 1).astype(np.uint8)
        p_v, t_v = pred[valid], gt[valid]
        tp = int(((p_v == 1) & (t_v == 1)).sum())
        fp = int(((p_v == 1) & (t_v == 0)).sum())
        fn = int(((p_v == 0) & (t_v == 1)).sum())
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
        results.append({
            "idx": i, "iou": iou,
            "fp_count": fp, "fn_count": fn, "tp_count": tp,
            "has_flood": int(gt[valid].sum()) > 0,
            "patch_id": sample["patch_id"],
        })
        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()
    return results


def _select_worst(metrics: List[dict], n: int = 2,
                  strategy: str = "fp_heavy") -> List[dict]:
    if not metrics:
        return []
    if strategy == "fp_heavy":
        metrics_sorted = sorted(metrics, key=lambda m: (-m["fp_count"], m["iou"]))
    else:
        metrics_sorted = sorted(metrics, key=lambda m: m["iou"])
    return metrics_sorted[:n]


def _select_samples(metrics: List[dict], n: int = 2) -> List[dict]:
    flood = [m for m in metrics if m["has_flood"] and m["iou"] > 0]
    if not flood:
        return []
    flood.sort(key=lambda m: m["iou"])
    mid = len(flood) // 2
    start = max(0, mid - n // 2)
    return flood[start : start + n]


@torch.no_grad()
def _reload_patches(
    selections: List[dict], model: nn.Module,
    dataset: Dataset, device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    patches: List[Dict[str, Any]] = []
    for sel in selections:
        sample = dataset[sel["idx"]]
        x = sample["input"].unsqueeze(0).to(device)
        with autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        pred = (
            torch.sigmoid(logits).squeeze().cpu().numpy() >= 0.5
        ).astype(np.uint8)
        vh_idx = x.shape[1] - 1
        patches.append({
            "vh_post":  sample["input"][vh_idx].numpy(),
            "pred":     pred,
            "gt":       sample["label"].numpy(),
            "patch_id": sample["patch_id"],
            "iou":      sel["iou"],
        })
    return patches


def _plot_gallery(patches: List[dict], title: str, save_path: Path,
                  dpi: int = 150) -> None:
    n = len(patches)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    for row, p in enumerate(patches):
        vh_norm = _normalize_sar(p["vh_post"])
        axes[row, 0].imshow(vh_norm, cmap="gray")
        axes[row, 0].set_title(f"VH-post ({p['patch_id']})")
        axes[row, 0].axis("off")

        gt = p["gt"]
        pred_rgb = np.zeros((*p["pred"].shape, 3))
        tp_mask = (p["pred"] == 1) & (gt == 1)
        fp_mask = (p["pred"] == 1) & (gt != 1)
        fn_mask = (p["pred"] == 0) & (gt == 1)
        pred_rgb[tp_mask] = [0, 1, 0]   # green = TP
        pred_rgb[fp_mask] = [1, 0, 0]   # red   = FP
        pred_rgb[fn_mask] = [0, 0, 1]   # blue  = FN
        axes[row, 1].imshow(pred_rgb)
        axes[row, 1].set_title(f"Pred (IoU={p['iou']:.3f})")
        axes[row, 1].axis("off")

        gt_vis = np.zeros((*gt.shape, 3))
        gt_vis[gt == 1] = [1, 1, 1]
        gt_vis[(gt != 1) & (gt != 2) & (gt != 255)] = [0.2, 0.2, 0.2]
        gt_vis[gt == 2] = [0, 0.5, 1]
        axes[row, 2].imshow(gt_vis)
        axes[row, 2].set_title("Ground Truth")
        axes[row, 2].axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path}")


@torch.no_grad()
def _plot_attention_figures(
    model: nn.Module, dataset: Dataset, device: torch.device,
    output_dir: Path, n_patches: int = 3,
) -> None:
    base = unwrap_model(model)
    if not isinstance(base, AttentionUNet):
        logger.info("Attention maps only available for AttentionUNet (M3/M4)")
        return
    base.eval()

    # Select patches: 2 flood-heavy, 1 mixed
    flood_pcts: List[Tuple[int, float]] = []
    for i in range(min(len(dataset), 200)):
        lbl = dataset[i]["label"]
        valid   = (lbl != 2) & (lbl != 255)
        n_flood = ((lbl == 1) & valid).sum().item()
        flood_pcts.append((i, n_flood / max(valid.sum().item(), 1)))
    flood_pcts.sort(key=lambda t: t[1], reverse=True)
    indices = [
        flood_pcts[0][0],
        flood_pcts[min(1, len(flood_pcts) - 1)][0],
        flood_pcts[min(len(flood_pcts) // 3, len(flood_pcts) - 1)][0],
    ]

    for patch_num, idx in enumerate(indices[:n_patches]):
        sample = dataset[idx]
        x = sample["input"].unsqueeze(0).to(device)
        with autocast("cuda", enabled=device.type == "cuda"):
            _ = base(x)
        attn_maps = base.get_attention_maps()
        if not attn_maps:
            continue

        n_maps = len(attn_maps)
        fig, axes = plt.subplots(1, n_maps + 2,
                                 figsize=(4 * (n_maps + 2), 4))

        vh_idx = x.shape[1] - 1
        vh = sample["input"][vh_idx].numpy()
        axes[0].imshow(_normalize_sar(vh), cmap="gray")
        axes[0].set_title("VH-post")
        axes[0].axis("off")

        gt = sample["label"].numpy()
        gt_vis = np.zeros((*gt.shape, 3))
        gt_vis[gt == 1] = [1, 0, 0]
        axes[1].imshow(gt_vis, alpha=0.7)
        axes[1].set_title("GT flood")
        axes[1].axis("off")

        for j, (name, alpha) in enumerate(attn_maps.items()):
            a = alpha.squeeze().numpy()
            a_up = F.interpolate(
                torch.from_numpy(a).unsqueeze(0).unsqueeze(0).float(),
                size=(256, 256), mode="bilinear", align_corners=False,
            ).squeeze().numpy()
            axes[j + 2].imshow(a_up, cmap="hot", vmin=0, vmax=1)
            level = name.split(".")[-2] if "." in name else name
            axes[j + 2].set_title(f"Attn {level}")
            axes[j + 2].axis("off")

        fig.suptitle(
            f"{MODEL_ID} attention — {sample['patch_id']}", fontsize=12
        )
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{MODEL_ID}_attention_patch{patch_num}.png",
            dpi=150,
        )
        plt.close(fig)
    logger.info(f"Attention figures saved to {output_dir}")


def run_qualitative_analysis(
    model: nn.Module, test_dataset: Dataset,
    device: torch.device, output_dir: Path,
) -> None:
    logger.info("=" * 60)
    logger.info("QUALITATIVE ANALYSIS")
    logger.info("=" * 60)
    output_dir = Path(output_dir)

    try:
        logger.info("Scanning test patches…")
        metrics = _scan_patch_metrics(model, test_dataset, device)
    except Exception:
        logger.exception("Failed to scan patch metrics — skipping analysis")
        return

    # Failure gallery
    try:
        worst = _select_worst(metrics, n=2, strategy="fp_heavy")
        if worst:
            patches = _reload_patches(worst, model, test_dataset, device)
            _plot_gallery(
                patches, f"{MODEL_ID} — Failure cases (FP-heavy)",
                output_dir / f"{MODEL_ID}_failure_gallery.png",
            )
    except Exception:
        logger.exception("Failure gallery generation failed")

    # Sample gallery
    try:
        samples = _select_samples(metrics, n=2)
        if samples:
            patches = _reload_patches(samples, model, test_dataset, device)
            _plot_gallery(
                patches, f"{MODEL_ID} — Sample predictions",
                output_dir / f"{MODEL_ID}_sample_gallery.png",
            )
    except Exception:
        logger.exception("Sample gallery generation failed")

    # Attention maps (M3/M4 only)
    if USE_ATTENTION:
        try:
            _plot_attention_figures(model, test_dataset, device, output_dir)
        except Exception:
            logger.exception("Attention figure generation failed")

    logger.info("Qualitative analysis complete")


# ═══════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ═══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    # ── Logging ──────────────────────────────────────────────────────────────
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.info("=" * 60)
    logger.info(f"  {MODEL_ID}: {MODEL_NAME}")
    logger.info(f"  Kaggle: {ON_KAGGLE}")
    logger.info("=" * 60)

    # ── Seed ─────────────────────────────────────────────────────────────────
    seed_everything(SEED)

    # ── Paths ────────────────────────────────────────────────────────────────
    patch_dir, manifest, stats_dir, output_dir = resolve_paths()
    logger.info(f"Patches: {patch_dir}")
    logger.info(f"Output:  {output_dir}")

    fh = logging.FileHandler(output_dir / "train.log")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # ── Device ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    if device.type == "cuda":
        for i in range(n_gpus):
            props = torch.cuda.get_device_properties(i)
            logger.info(
                f"GPU {i}: {props.name} "
                f"({props.total_memory / 1e9:.1f} GB)"
            )
    else:
        logger.info("Running on CPU — training will be slow")

    # ── Class balance (pos_weight) ───────────────────────────────────────────
    logger.info("Computing pos_weight from training patches…")
    pos_weight = compute_pos_weight(manifest, patch_dir)
    logger.info(f"pos_weight = {pos_weight:.2f}")

    # ── DataLoaders ──────────────────────────────────────────────────────────
    logger.info("Building DataLoaders…")
    loaders = get_dataloaders(patch_dir, manifest, stats_dir)
    for split, dl in loaders.items():
        logger.info(
            f"  {split}: {len(dl.dataset)} patches, {len(dl)} batches"
        )

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model {MODEL_ID}: {n_params:,} parameters")
    model = model.to(device)
    if n_gpus > 1:
        logger.info(f"Using {n_gpus} GPUs via DataParallel")
        model = nn.DataParallel(model)
    elif hasattr(torch, "compile"):
        logger.info("Compiling model with torch.compile (reduce-overhead)…")
        model = torch.compile(model, mode="reduce-overhead")

    # ── Loss ─────────────────────────────────────────────────────────────────
    loss_fn = build_loss(pos_weight).to(device)
    logger.info(f"Loss: {loss_fn.__class__.__name__}")

    # ── Optimizer & Scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )
    scheduler = build_scheduler(optimizer)

    # ── Config serialisation ─────────────────────────────────────────────────
    event_stats_raw = load_event_stats(stats_dir)
    event_stats_ser = {
        k: {"mean": v["mean"].tolist(), "std": v["std"].tolist()}
        for k, v in event_stats_raw.items()
    }
    config = {
        "model_id":      MODEL_ID,
        "model_name":    MODEL_NAME,
        "n_params":      n_params,
        "in_channels":   IN_CHANNELS,
        "use_attention":  USE_ATTENTION,
        "loss_type":     LOSS_TYPE,
        "batch_size":    BATCH_SIZE,
        "lr":            LR,
        "weight_decay":  WEIGHT_DECAY,
        "max_epochs":    MAX_EPOCHS,
        "patience":      PATIENCE,
        "pos_weight":    pos_weight,
        "seed":          SEED,
        "use_amp":       True,
        "grad_clip":     GRAD_CLIP,
        "n_gpus":        n_gpus,
        "on_kaggle":     ON_KAGGLE,
        "scheduler": (
            f"SequentialLR(LinearLR({WARMUP_EPOCHS}) + "
            f"CosineAnnealingWarmRestarts(T0={T_0}, Tmult={T_MULT}))"
        ),
        "event_stats":   event_stats_ser,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model, loss_fn, optimizer, scheduler, config, output_dir, device,
    )

    if RESUME:
        resume_path = output_dir / "last_model.pt"
        if resume_path.exists():
            trainer.load_checkpoint(resume_path)
        else:
            logger.warning(
                f"RESUME=True but {resume_path} not found — starting fresh"
            )

    # ══════════════════════════════════════════════════════════════════════════
    # TRAINING
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("TRAINING START")
    logger.info("=" * 60)
    trainer.fit(loaders["train"], loaders["val"])

    # ── Free training memory before evaluation ───────────────────────────────
    test_dataset = loaders["test"].dataset
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False,
    )
    del loaders, trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("Training objects freed — memory reclaimed for evaluation")

    # ══════════════════════════════════════════════════════════════════════════
    # TEST EVALUATION (best model)
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("TEST EVALUATION (best model)")
    logger.info("=" * 60)
    best_ckpt = torch.load(
        output_dir / "best_model.pt", map_location=device, weights_only=False,
    )
    base_model = build_model().to(device)
    base_model.load_state_dict(best_ckpt["model_state_dict"])
    if n_gpus > 1:
        eval_model = nn.DataParallel(base_model)
    else:
        eval_model = base_model
    test_results = evaluate_test(
        eval_model, test_loader, loss_fn, device, output_dir,
    )
    del test_loader
    gc.collect()
    torch.cuda.empty_cache()

    # ══════════════════════════════════════════════════════════════════════════
    # QUALITATIVE ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    run_qualitative_analysis(
        eval_model, test_dataset, device, output_dir,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Model:     {MODEL_ID} ({MODEL_NAME})")
    logger.info(f"Test IoU:  {test_results.get('IoU', 0):.4f}")
    logger.info(f"Test F1:   {test_results.get('F1', 0):.4f}")
    logger.info(f"Test P:    {test_results.get('Precision', 0):.4f}")
    logger.info(f"Test R:    {test_results.get('Recall', 0):.4f}")
    logger.info(f"Artifacts: {output_dir}")

    # List all generated files
    logger.info("Generated artifacts:")
    for f in sorted(output_dir.rglob("*")):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            logger.info(f"  {f.relative_to(output_dir)} ({size_kb:.1f} KB)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
