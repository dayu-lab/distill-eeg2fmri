from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a validated NATVIEW TRIBE manifest")
    parser.add_argument("--h5-dir", type=Path, required=True)
    parser.add_argument("--prediction-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def validate_prediction(
    task: str, entry: dict, config_path: Path, cache: dict[str, dict]
) -> dict:
    key = json.dumps(entry, sort_keys=True)
    if key in cache:
        return cache[key]
    predictions_path = resolve_path(entry["predictions"], config_path)
    timestamps_path = resolve_path(entry["timestamps"], config_path)
    if not predictions_path.is_file() or not timestamps_path.is_file():
        raise FileNotFoundError(
            f"Missing TRIBE arrays for {task}: {predictions_path}, {timestamps_path}"
        )
    predictions = np.load(predictions_path, mmap_mode="r", allow_pickle=False)
    timestamps = np.load(timestamps_path, mmap_mode="r", allow_pickle=False)
    if predictions.ndim != 2 or timestamps.shape != (len(predictions),):
        raise ValueError(f"Invalid TRIBE shapes for {task}: {predictions.shape}, {timestamps.shape}")
    if len(timestamps) < 2 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"TRIBE timestamps must be finite and increasing for {task}")
    if not np.isfinite(predictions).all():
        raise ValueError(f"TRIBE predictions contain NaN/Inf for {task}")
    result = {
        "predictions": str(predictions_path),
        "timestamps": str(timestamps_path),
        "time_start": float(timestamps[0]),
        "time_stop": float(timestamps[-1]),
        "frames": len(timestamps),
        "vertices": int(predictions.shape[1]),
    }
    cache[key] = result
    return result


def main() -> None:
    args = parse_args()
    mapping = json.loads(args.prediction_map.read_text(encoding="utf-8"))
    task_mapping = mapping.get("tasks", mapping)
    if not isinstance(task_mapping, dict) or not task_mapping:
        raise ValueError("Prediction map must contain task entries")
    cache: dict[str, dict] = {}
    manifest = {}
    coverage = []
    for path in tqdm(sorted(args.h5_dir.glob("*.h5")), desc="Validating TRIBE coverage"):
        with h5py.File(path, "r") as h5:
            task = str(h5.attrs["task"])
            if task not in task_mapping:
                raise KeyError(f"No TRIBE prediction map entry for task {task}")
            validated = validate_prediction(
                task, task_mapping[task], args.prediction_map, cache
            )
            sample_times = np.asarray(h5["sample_time_seconds"][:], dtype=np.float64)
            tolerance = max(
                float(np.median(np.diff(np.load(validated["timestamps"], mmap_mode="r")))),
                1e-6,
            )
            if sample_times[0] < validated["time_start"] - tolerance or sample_times[-1] > validated["time_stop"] + tolerance:
                raise ValueError(
                    f"TRIBE coverage {validated['time_start']:.3f}-{validated['time_stop']:.3f}s "
                    f"does not cover {path.name} samples {sample_times[0]:.3f}-{sample_times[-1]:.3f}s"
                )
            manifest[path.stem] = {
                "predictions": validated["predictions"],
                "timestamps": validated["timestamps"],
            }
            coverage.append(
                {
                    "file": path.name,
                    "task": task,
                    "sample_start": float(sample_times[0]),
                    "sample_stop": float(sample_times[-1]),
                }
            )
    if not manifest:
        raise RuntimeError(f"No H5 files found in {args.h5_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {
        "manifest": str(args.output.resolve()),
        "runs": len(manifest),
        "tasks": sorted({entry["task"] for entry in coverage}),
        "prediction_assets": list(cache.values()),
        "coverage": coverage,
    }
    args.output.with_name(f"{args.output.stem}_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in ("manifest", "runs", "tasks", "prediction_assets")}, indent=2))


if __name__ == "__main__":
    main()
