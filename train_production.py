from __future__ import annotations

import argparse
import hashlib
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

from data_utils import DistillationDataset, subject_from_h5
from models import DistilledE2fNet
from train_distillation import auxiliary_loss, finite, scan_ranges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the final DistilledE2fNet on all development data"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--teacher-weight", type=float, default=0.15)
    parser.add_argument("--teacher-cosine-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default="natview-distilled-e2fnet-prod-v1")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def fmri_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ssim = cast(
        torch.Tensor,
        structural_similarity_index_measure(prediction, target, data_range=1.0),
    )
    return 0.5 * F.mse_loss(prediction, target) + 0.5 * (1.0 - ssim)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = sorted(args.data_dir.resolve().glob("*.h5"))
    if not paths:
        raise FileNotFoundError(f"No H5 files in {args.data_dir}")
    subjects = sorted({subject_from_h5(path) for path in paths})
    eeg_min, eeg_max, teacher_mean, teacher_std = scan_ranges(paths)
    with h5py.File(paths[0], "r") as h5:
        teacher_dim = int(h5["teacher"].shape[1])
        eeg_shape = list(h5["eeg"].shape[1:])
        fmri_shape = list(h5["fmri"].shape[1:])
    for path in paths:
        with h5py.File(path, "r") as h5:
            if list(h5["eeg"].shape[1:]) != eeg_shape:
                raise ValueError(f"Inconsistent EEG shape in {path}")
            if list(h5["fmri"].shape[1:]) != fmri_shape:
                raise ValueError(f"Inconsistent fMRI shape in {path}")
            if int(h5["teacher"].shape[1]) != teacher_dim:
                raise ValueError(f"Inconsistent teacher dimension in {path}")

    dataset = DistillationDataset(paths, eeg_min, eeg_max, teacher_mean, teacher_std)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DistilledE2fNet(teacher_dim, fmri_shape[0], eeg_shape[0]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(50, len(loader)),
        num_training_steps=len(loader) * args.epochs,
    )
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_dir = args.output_root / f"{args.model_id}_{time.strftime('%y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "model_id": args.model_id,
        "training_mode": "all_development_data_fixed_epochs",
        "epoch_selection": "median best epoch from five-fold CV: 9",
        "data_dir": str(args.data_dir.resolve()),
        "subjects": subjects,
        "subject_count": len(subjects),
        "files": [path.name for path in paths],
        "file_count": len(paths),
        "sample_count": len(dataset),
        "eeg_min": eeg_min,
        "eeg_max": eeg_max,
        "teacher_mean": teacher_mean.tolist(),
        "teacher_std": teacher_std.tolist(),
        "teacher_dim": teacher_dim,
        "eeg_intervals": eeg_shape[0],
        "eeg_channels": eeg_shape[1],
        "eeg_frequency_bins": eeg_shape[2],
        "fmri_channels": fmri_shape[0],
        "fmri_height": fmri_shape[1],
        "fmri_width": fmri_shape[2],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "teacher_weight": args.teacher_weight,
        "teacher_cosine_weight": args.teacher_cosine_weight,
        "seed": args.seed,
        "device": str(device),
        "teacher_used_at_inference": False,
        "space": "MNI152NLin2009cAsym",
        "default_tr_seconds": 2.1,
    }
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    history_path = run_dir / "history.jsonl"
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_primary = 0.0
        total_auxiliary = 0.0
        progress = tqdm(loader, desc=f"Production epoch {epoch + 1}/{args.epochs}")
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
            total_primary += float(primary.item())
            total_auxiliary += float(auxiliary.item())
            progress.set_postfix(loss=f"{loss.item():.5f}")

        record = {
            "epoch": epoch + 1,
            "train_loss": total_loss / len(loader),
            "primary_loss": total_primary / len(loader),
            "auxiliary_loss": total_auxiliary / len(loader),
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        checkpoint = {
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch + 1,
            "training_metrics": record,
        }
        torch.save(checkpoint, run_dir / "latest.pth")
        print(json.dumps(record), flush=True)

    final_path = run_dir / "final.pth"
    (run_dir / "latest.pth").replace(final_path)
    release = {
        "model_id": args.model_id,
        "checkpoint": final_path.name,
        "checkpoint_sha256": sha256(final_path),
        "config_sha256": sha256(config_path),
        "epoch": args.epochs,
        "input_shape_icf": eeg_shape,
        "output_shape_dhw": fmri_shape,
        "subjects": len(subjects),
        "samples": len(dataset),
        "teacher_used_at_inference": False,
    }
    (run_dir / "release_manifest.json").write_text(
        json.dumps(release, indent=2), encoding="utf-8"
    )
    print(json.dumps({"run_dir": str(run_dir), **release}, indent=2), flush=True)


if __name__ == "__main__":
    main()
