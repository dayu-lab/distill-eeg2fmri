from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import torch
from torchmetrics.functional.image import structural_similarity_index_measure

from data_utils import decode_attr, load_split_paths, subject_from_h5
from models import DistilledE2fNet


METRIC_NAMES = ("ssim", "rmse", "spatial_correlation", "temporal_correlation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate distilled E2fNet on a locked test split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save-nifti", action="store_true")
    return parser.parse_args()


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(value)


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64, copy=False)
    right = right.astype(np.float64, copy=False)
    left -= left.mean()
    right -= right.mean()
    denominator = math.sqrt(float(np.dot(left, left) * np.dot(right, right)))
    return float(np.dot(left, right) / denominator) if denominator > 1e-12 else float("nan")


def finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def finite_std(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def mask_bounds(mask: np.ndarray) -> tuple[slice, slice]:
    projection = mask.any(axis=0)
    rows, columns = np.where(projection)
    if rows.size == 0:
        return slice(0, mask.shape[1]), slice(0, mask.shape[2])
    return slice(int(rows.min()), int(rows.max()) + 1), slice(int(columns.min()), int(columns.max()) + 1)


def sample_ssim(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    row_slice, column_slice = mask_bounds(mask)
    masked_prediction = prediction * mask
    masked_target = target * mask
    left = torch.from_numpy(masked_prediction[:, row_slice, column_slice]).unsqueeze(0)
    right = torch.from_numpy(masked_target[:, row_slice, column_slice]).unsqueeze(0)
    return float(structural_similarity_index_measure(left, right, data_range=1.0).item())


def temporal_correlation(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    predicted_values = prediction[:, mask].astype(np.float64)
    target_values = target[:, mask].astype(np.float64)
    predicted_values -= predicted_values.mean(axis=0, keepdims=True)
    target_values -= target_values.mean(axis=0, keepdims=True)
    numerator = np.sum(predicted_values * target_values, axis=0)
    denominator = np.sqrt(
        np.sum(predicted_values**2, axis=0) * np.sum(target_values**2, axis=0)
    )
    valid = denominator > 1e-12
    if not np.any(valid):
        return float("nan")
    correlations = np.clip(numerator[valid] / denominator[valid], -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(correlations))))


def evaluate_file(
    path: Path,
    model: DistilledE2fNet,
    config: dict,
    device: torch.device,
    batch_size: int,
    output_dir: Path,
    save_nifti: bool,
) -> dict[str, str | int | float]:
    with h5py.File(path, "r") as h5:
        eeg = np.asarray(h5["eeg"][:], dtype=np.float32)
        target = np.asarray(h5["fmri"][:], dtype=np.float32)
        mask = (
            np.asarray(h5["brain_mask"][:], dtype=bool)
            if "brain_mask" in h5
            else np.ones(target.shape[1:], dtype=bool)
        )
        affine = np.asarray(h5["affine"][:], dtype=np.float64) if "affine" in h5 else np.eye(4)
        task = decode_attr(h5.attrs.get("task", ""))
        run = decode_attr(h5.attrs.get("run", ""))
        session = decode_attr(h5.attrs.get("session", ""))
    scale = max(float(config["eeg_max"]) - float(config["eeg_min"]), 1e-10)
    eeg = (eeg - float(config["eeg_min"])) / scale
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(eeg), batch_size):
            tensor = torch.from_numpy(eeg[start : start + batch_size]).to(device)
            predictions.append(model(tensor).float().cpu().numpy())
    prediction = np.concatenate(predictions).astype(np.float32)
    sample_ssims = []
    sample_rmses = []
    sample_correlations = []
    for predicted_volume, target_volume in zip(prediction, target):
        difference = predicted_volume[mask] - target_volume[mask]
        sample_rmses.append(float(np.sqrt(np.mean(difference**2))))
        sample_correlations.append(
            safe_correlation(predicted_volume[mask], target_volume[mask])
        )
        sample_ssims.append(sample_ssim(predicted_volume, target_volume, mask))
    subject = subject_from_h5(path)
    result: dict[str, str | int | float] = {
        "file": path.name,
        "subject": subject,
        "session": session,
        "task": task,
        "run": run,
        "samples": len(target),
        "ssim": finite_mean(sample_ssims),
        "rmse": finite_mean(sample_rmses),
        "spatial_correlation": finite_mean(sample_correlations),
        "temporal_correlation": temporal_correlation(prediction, target, mask),
    }
    if save_nifti:
        prediction_dir = output_dir / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        volume = prediction.transpose(2, 3, 1, 0)
        nib.save(nib.Nifti1Image(volume, affine), prediction_dir / f"{path.stem}_prediction.nii.gz")
    return result


def aggregate(rows: list[dict[str, str | int | float]], group: str) -> list[dict[str, str | int | float]]:
    grouped: dict[str, list[dict[str, str | int | float]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group])].append(row)
    output = []
    for key, values in sorted(grouped.items()):
        record: dict[str, str | int | float] = {group: key, "runs": len(values)}
        for metric in METRIC_NAMES:
            record[metric] = finite_mean([float(value[metric]) for value in values])
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    data_dir = (args.data_dir or Path(config["data_dir"])).resolve()
    split_json = (args.split_json or Path(config["split_json"])).resolve()
    split_paths, split_subjects = load_split_paths(data_dir, split_json)
    expected = set(config["test_subjects"])
    if set(split_subjects["test"]) != expected:
        raise ValueError("Test subjects differ from the subjects locked in the checkpoint")
    model = DistilledE2fNet(
        teacher_dim=int(config["teacher_dim"]),
        fmri_channels=int(config["fmri_channels"]),
        eeg_intervals=int(config["eeg_intervals"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows = [
        evaluate_file(
            path, model, config, device, args.batch_size, args.output_dir, args.save_nifti
        )
        for path in split_paths["test"]
    ]
    subject_rows = aggregate(run_rows, "subject")
    task_rows = aggregate(run_rows, "task")
    write_csv(args.output_dir / "metrics_per_run.csv", run_rows)
    write_csv(args.output_dir / "metrics_per_subject.csv", subject_rows)
    write_csv(args.output_dir / "metrics_per_task.csv", task_rows)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "test_subjects": split_subjects["test"],
        "teacher_used_at_inference": False,
        "subject_count": len(subject_rows),
        "run_count": len(run_rows),
        "metrics": {
            metric: {
                "mean": finite_mean([float(row[metric]) for row in subject_rows]),
                "std": finite_std([float(row[metric]) for row in subject_rows]),
            }
            for metric in METRIC_NAMES
        },
    }
    safe_summary = json_safe(summary)
    (args.output_dir / "metrics_summary.json").write_text(
        json.dumps(safe_summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(safe_summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
