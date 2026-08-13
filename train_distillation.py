from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import cast

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure
from tqdm.auto import tqdm

from data_utils import DistillationDataset, load_split_paths
from models import DistilledE2fNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG2fMRI with TRIBE auxiliary distillation")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--teacher-weight", type=float, default=0.15)
    parser.add_argument("--teacher-cosine-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains NaN/Inf")


def scan_ranges(paths: list[Path]) -> tuple[float, float, np.ndarray, np.ndarray]:
    eeg_min, eeg_max = math.inf, -math.inf
    teacher_sum: np.ndarray | None = None
    teacher_sq_sum: np.ndarray | None = None
    teacher_count = 0
    for path in tqdm(paths, desc="Fitting train-only normalization"):
        with h5py.File(path, "r") as h5:
            if "teacher" not in h5:
                raise KeyError(f"Missing teacher dataset: {path}")
            for start in range(0, len(h5["eeg"]), 16):
                eeg = np.asarray(h5["eeg"][start : start + 16], dtype=np.float32)
                teacher = np.asarray(h5["teacher"][start : start + 16], dtype=np.float64)
                if not np.isfinite(eeg).all() or not np.isfinite(teacher).all():
                    raise ValueError(f"NaN/Inf in {path}")
                eeg_min = min(eeg_min, float(eeg.min()))
                eeg_max = max(eeg_max, float(eeg.max()))
                batch_sum = teacher.sum(axis=0)
                batch_sq_sum = np.square(teacher).sum(axis=0)
                teacher_sum = batch_sum if teacher_sum is None else teacher_sum + batch_sum
                teacher_sq_sum = batch_sq_sum if teacher_sq_sum is None else teacher_sq_sum + batch_sq_sum
                teacher_count += len(teacher)
    if teacher_sum is None or teacher_sq_sum is None or teacher_count == 0:
        raise RuntimeError("No training samples")
    mean = teacher_sum / teacher_count
    variance = np.maximum(teacher_sq_sum / teacher_count - np.square(mean), 1e-8)
    return eeg_min, eeg_max, mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


def fmri_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ssim = cast(
        torch.Tensor,
        structural_similarity_index_measure(prediction, target, data_range=1.0),
    )
    return 0.5 * F.mse_loss(prediction, target) + 0.5 * (1.0 - ssim)


def auxiliary_loss(prediction: torch.Tensor, target: torch.Tensor, cosine_weight: float) -> torch.Tensor:
    regression = F.smooth_l1_loss(prediction, target)
    cosine = 1.0 - F.cosine_similarity(prediction, target, dim=1).mean()
    return regression + cosine_weight * cosine


def spatial_correlation(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction.flatten(1)
    target = target.flatten(1)
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    numerator = (prediction * target).sum(dim=1)
    denominator = torch.sqrt(
        prediction.square().sum(dim=1) * target.square().sum(dim=1)
    ).clamp_min(1e-8)
    return numerator / denominator


@torch.no_grad()
def evaluate(
    model: DistilledE2fNet, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    totals = {"ssim": 0.0, "rmse": 0.0, "spatial_correlation": 0.0, "teacher_loss": 0.0}
    sample_count = 0
    for eeg, fmri, teacher in loader:
        eeg, fmri, teacher = eeg.to(device), fmri.to(device), teacher.to(device)
        prediction, teacher_prediction = model(eeg, return_teacher=True)
        prediction = prediction.float()
        fmri = fmri.float()
        finite("validation prediction", prediction)
        batch_size = len(eeg)
        totals["ssim"] += float(
            structural_similarity_index_measure(prediction, fmri, data_range=1.0).item()
        ) * batch_size
        totals["rmse"] += float(torch.sqrt(F.mse_loss(prediction, fmri)).item()) * batch_size
        totals["spatial_correlation"] += float(spatial_correlation(prediction, fmri).sum().item())
        totals["teacher_loss"] += float(
            F.smooth_l1_loss(teacher_prediction.float(), teacher.float()).item()
        ) * batch_size
        sample_count += batch_size
    if sample_count == 0:
        raise RuntimeError("Validation set is empty")
    return {name: value / sample_count for name, value in totals.items()}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    split_paths, split_subjects = load_split_paths(args.data_dir, args.split_json)
    train_paths = split_paths["train"]
    validation_paths = split_paths["validation"]
    eeg_min, eeg_max, teacher_mean, teacher_std = scan_ranges(train_paths)
    with h5py.File(train_paths[0], "r") as h5:
        teacher_dim = int(h5["teacher"].shape[1])
        eeg_intervals = int(h5["eeg"].shape[1])
        fmri_channels = int(h5["fmri"].shape[1])
    train_set = DistillationDataset(train_paths, eeg_min, eeg_max, teacher_mean, teacher_std)
    validation_set = DistillationDataset(
        validation_paths, eeg_min, eeg_max, teacher_mean, teacher_std
    )
    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DistilledE2fNet(teacher_dim, fmri_channels, eeg_intervals).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(50, len(train_loader)),
        num_training_steps=len(train_loader) * args.epochs,
    )
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    run_dir = args.output_root / f"E2fNet_TRIBE_distill_{time.strftime('%y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "data_dir": str(args.data_dir.resolve()),
        "split_json": str(args.split_json.resolve()),
        "train_subjects": split_subjects["train"],
        "validation_subjects": split_subjects["validation"],
        "test_subjects": split_subjects["test"],
        "train_files": [path.name for path in train_paths],
        "validation_files": [path.name for path in validation_paths],
        "test_files": [path.name for path in split_paths["test"]],
        "eeg_min": eeg_min,
        "eeg_max": eeg_max,
        "teacher_mean": teacher_mean.tolist(),
        "teacher_std": teacher_std.tolist(),
        "teacher_dim": teacher_dim,
        "eeg_intervals": eeg_intervals,
        "fmri_channels": fmri_channels,
        "teacher_weight": args.teacher_weight,
        "teacher_cosine_weight": args.teacher_cosine_weight,
        "seed": args.seed,
        "device": str(device),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best_ssim = -math.inf
    history_path = run_dir / "history.jsonl"
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for eeg, fmri, teacher in progress:
            eeg, fmri, teacher = (
                eeg.to(device, non_blocking=True),
                fmri.to(device, non_blocking=True),
                teacher.to(device, non_blocking=True),
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                prediction, teacher_prediction = model(eeg, return_teacher=True)
            with torch.autocast(device_type=device.type, enabled=False):
                primary = fmri_loss(prediction.float(), fmri.float())
                auxiliary = auxiliary_loss(
                    teacher_prediction.float(), teacher.float(), args.teacher_cosine_weight
                )
                loss = primary + args.teacher_weight * auxiliary
            finite("loss", loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.5f}")
        validation = evaluate(model, validation_loader, device)
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(len(train_loader), 1),
            **{f"validation_{key}": value for key, value in validation.items()},
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record) + "\n")
        checkpoint = {
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch + 1,
            "validation_metrics": validation,
        }
        torch.save(checkpoint, run_dir / "latest.pth")
        if validation["ssim"] > best_ssim:
            best_ssim = validation["ssim"]
            torch.save(checkpoint, run_dir / "best.pth")
        print(json.dumps(epoch_record))
    print(f"Training complete: {run_dir}; best validation SSIM={best_ssim:.6f}")


if __name__ == "__main__":
    main()
