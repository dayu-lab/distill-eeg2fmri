from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align TRIBE predictions to existing EEG-fMRI H5 samples."
    )
    parser.add_argument("--source-h5-dir", type=Path, required=True)
    parser.add_argument("--teacher-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-dim", type=int, default=256)
    parser.add_argument("--projection-seed", type=int, default=42)
    parser.add_argument("--tr-seconds", type=float, default=None)
    parser.add_argument("--first-sample-seconds", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(value: str, manifest_path: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest_path.parent / path).resolve()


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Teacher manifest must be a non-empty JSON object")
    return {str(key): value for key, value in raw.items()}


def sample_times(
    h5: h5py.File,
    count: int,
    tr_seconds: float | None,
    first_sample_seconds: float | None,
) -> np.ndarray:
    if "sample_time_seconds" in h5:
        times = np.asarray(h5["sample_time_seconds"][:], dtype=np.float64)
        if times.shape != (count,):
            raise ValueError(f"sample_time_seconds must have shape ({count},)")
        return times
    if tr_seconds is None or first_sample_seconds is None:
        raise ValueError(
            "H5 has no sample_time_seconds; provide --tr-seconds and "
            "--first-sample-seconds from the acquisition protocol"
        )
    return first_sample_seconds + np.arange(count, dtype=np.float64) * tr_seconds


def interpolate_teacher(
    predictions: np.ndarray,
    timestamps: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    if predictions.ndim != 2:
        raise ValueError(f"Teacher predictions must be [T,V], got {predictions.shape}")
    if timestamps.ndim != 1 or len(timestamps) != len(predictions):
        raise ValueError("Teacher timestamps must be [T] and match predictions")
    if len(timestamps) < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Teacher timestamps must be strictly increasing")
    tolerance = max(float(np.median(np.diff(timestamps))), 1e-6)
    if targets[0] < timestamps[0] - tolerance or targets[-1] > timestamps[-1] + tolerance:
        raise ValueError(
            f"EEG-fMRI times [{targets[0]:.3f}, {targets[-1]:.3f}] exceed teacher "
            f"coverage [{timestamps[0]:.3f}, {timestamps[-1]:.3f}]"
        )
    right = np.searchsorted(timestamps, targets, side="left")
    right = np.clip(right, 1, len(timestamps) - 1)
    left = right - 1
    fraction = ((targets - timestamps[left]) / (timestamps[right] - timestamps[left]))[:, None]
    return (
        predictions[left] * (1.0 - fraction) + predictions[right] * fraction
    ).astype(np.float32)


def make_projection(vertices: int, teacher_dim: int, seed: int) -> np.ndarray:
    if teacher_dim <= 0:
        raise ValueError("teacher_dim must be positive")
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((vertices, teacher_dim), dtype=np.float32)
    matrix /= np.sqrt(float(teacher_dim))
    return matrix


def copy_h5_with_teacher(
    source: Path,
    destination: Path,
    aligned_teacher: np.ndarray,
    projected_teacher: np.ndarray,
    target_times: np.ndarray,
    manifest_entry: dict[str, Any],
) -> None:
    temp = destination.with_suffix(".tmp.h5")
    with h5py.File(source, "r") as src, h5py.File(temp, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for name in src.keys():
            src.copy(name, dst)
        dst.create_dataset(
            "teacher",
            data=projected_teacher,
            compression="gzip",
            compression_opts=1,
        )
        if "sample_time_seconds" not in dst:
            dst.create_dataset("sample_time_seconds", data=target_times)
        dst.attrs["teacher_original_vertices"] = aligned_teacher.shape[1]
        dst.attrs["teacher_projected_dim"] = projected_teacher.shape[1]
        dst.attrs["teacher_source"] = str(manifest_entry["predictions"])
        dst.attrs["teacher_alignment"] = "linear_interpolation"
    temp.replace(destination)


def main() -> None:
    args = parse_args()
    manifest_path = args.teacher_manifest.resolve()
    manifest = load_manifest(manifest_path)
    sources = sorted(args.source_h5_dir.resolve().glob("*.h5"))
    if not sources:
        raise FileNotFoundError(f"No H5 files in {args.source_h5_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    projection: np.ndarray | None = None
    projection_vertices: int | None = None
    for source in tqdm(sources, desc="Building distillation H5"):
        subject = source.stem
        if subject not in manifest:
            raise KeyError(f"No teacher manifest entry for subject/session {subject}")
        entry = manifest[subject]
        predictions_path = resolve_path(entry["predictions"], manifest_path)
        timestamps_path = resolve_path(entry["timestamps"], manifest_path)
        predictions = np.load(predictions_path, allow_pickle=False).astype(np.float32)
        timestamps = np.load(timestamps_path, allow_pickle=False).astype(np.float64)
        if not np.isfinite(predictions).all() or not np.isfinite(timestamps).all():
            raise ValueError(f"Non-finite teacher data for {subject}")

        with h5py.File(source, "r") as h5:
            count = len(h5["eeg"])
            if count != len(h5["fmri"]):
                raise ValueError(f"EEG/fMRI length mismatch in {source}")
            targets = sample_times(
                h5, count, args.tr_seconds, args.first_sample_seconds
            )
        aligned = interpolate_teacher(predictions, timestamps, targets)
        if projection is None:
            projection_vertices = aligned.shape[1]
            projection = make_projection(
                projection_vertices, args.teacher_dim, args.projection_seed
            )
            np.save(args.output_dir / "teacher_projection.npy", projection)
        if aligned.shape[1] != projection_vertices:
            raise ValueError(
                f"Teacher vertex count changed: {aligned.shape[1]} != {projection_vertices}"
            )
        projected = aligned @ projection
        destination = args.output_dir / source.name
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists: {destination}; use --overwrite")
        copy_h5_with_teacher(source, destination, aligned, projected, targets, entry)
        print(
            f"{subject}: EEG/fMRI={count}, teacher={predictions.shape} -> {projected.shape}"
        )


if __name__ == "__main__":
    main()
