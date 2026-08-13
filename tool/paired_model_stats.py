from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


DEFAULT_METRICS = (
    "ssim",
    "rmse",
    "spatial_correlation",
    "temporal_correlation",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired subject-level model comparison")
    parser.add_argument("--baseline", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_subject_metrics(paths: list[Path], metrics: list[str]) -> dict[str, dict]:
    values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            subject = row.get("subject")
            if not subject:
                raise ValueError(f"Missing subject column in {path}")
            for metric in metrics:
                if metric not in row:
                    raise KeyError(f"Missing metric {metric} in {path}")
                value = float(row[metric])
                if math.isfinite(value):
                    values[subject][metric].append(value)
    output = {}
    for subject, subject_values in values.items():
        output[subject] = {
            metric: float(np.mean(subject_values[metric]))
            for metric in metrics
            if subject_values[metric]
        }
        output[subject]["repetitions"] = max(
            (len(subject_values[metric]) for metric in metrics), default=0
        )
    return output


def bootstrap_interval(values: np.ndarray, iterations: int, rng: np.random.Generator) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(iterations, len(values)))
    estimates = values[indices].mean(axis=1)
    low, high = np.percentile(estimates, (2.5, 97.5))
    return float(low), float(high)


def permutation_pvalue(values: np.ndarray, iterations: int, rng: np.random.Generator) -> float:
    observed = abs(float(values.mean()))
    exact = len(values) <= 20 and 2 ** len(values) <= iterations
    if exact:
        combinations = np.arange(2 ** len(values), dtype=np.uint64)[:, None]
        bits = (combinations >> np.arange(len(values), dtype=np.uint64)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
    else:
        signs = rng.choice((-1.0, 1.0), size=(iterations, len(values)))
    permuted = np.abs((signs * values).mean(axis=1))
    extreme = np.count_nonzero(permuted >= observed)
    return float(extreme / len(permuted)) if exact else float((extreme + 1) / (len(permuted) + 1))


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    running = 1.0
    for rank_index in range(len(pvalues) - 1, -1, -1):
        original_index = int(order[rank_index])
        rank = rank_index + 1
        running = min(running, pvalues[original_index] * len(pvalues) / rank)
        adjusted[original_index] = running
    return adjusted.tolist()


def main() -> None:
    args = parse_args()
    baseline = read_subject_metrics(args.baseline, args.metrics)
    candidate = read_subject_metrics(args.candidate, args.metrics)
    baseline_subjects = set(baseline)
    candidate_subjects = set(candidate)
    if baseline_subjects != candidate_subjects:
        raise ValueError(
            f"Subject mismatch: baseline-only={sorted(baseline_subjects - candidate_subjects)}, "
            f"candidate-only={sorted(candidate_subjects - baseline_subjects)}"
        )
    subjects = sorted(baseline_subjects)
    if len(subjects) < 3:
        raise RuntimeError("At least three paired subjects are required")
    rng = np.random.default_rng(args.seed)
    results = []
    paired_rows = []
    for subject in subjects:
        row = {"subject": subject}
        for metric in args.metrics:
            row[f"baseline_{metric}"] = baseline[subject][metric]
            row[f"candidate_{metric}"] = candidate[subject][metric]
            direction = -1.0 if metric.lower() in {"rmse", "mae", "mse"} else 1.0
            row[f"improvement_{metric}"] = direction * (
                candidate[subject][metric] - baseline[subject][metric]
            )
        paired_rows.append(row)
    pvalues = []
    for metric in args.metrics:
        baseline_values = np.asarray(
            [baseline[subject][metric] for subject in subjects], dtype=np.float64
        )
        candidate_values = np.asarray(
            [candidate[subject][metric] for subject in subjects], dtype=np.float64
        )
        direction = -1.0 if metric.lower() in {"rmse", "mae", "mse"} else 1.0
        improvements = direction * (candidate_values - baseline_values)
        confidence_low, confidence_high = bootstrap_interval(
            improvements, args.bootstrap, rng
        )
        pvalue = permutation_pvalue(improvements, args.permutations, rng)
        pvalues.append(pvalue)
        standard_deviation = float(improvements.std(ddof=1))
        results.append(
            {
                "metric": metric,
                "direction": "lower_is_better" if direction < 0 else "higher_is_better",
                "subjects": len(subjects),
                "baseline_mean": float(baseline_values.mean()),
                "candidate_mean": float(candidate_values.mean()),
                "mean_improvement": float(improvements.mean()),
                "improvement_ci95_low": confidence_low,
                "improvement_ci95_high": confidence_high,
                "cohen_dz": float(improvements.mean() / standard_deviation)
                if standard_deviation > 1e-12
                else None,
                "permutation_p": pvalue,
            }
        )
    adjusted = benjamini_hochberg(pvalues)
    for result, qvalue in zip(results, adjusted):
        result["fdr_q"] = qvalue
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "paired_subject_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    with (args.output_dir / "paired_statistics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "baseline_files": [str(path.resolve()) for path in args.baseline],
        "candidate_files": [str(path.resolve()) for path in args.candidate],
        "subjects": subjects,
        "bootstrap_iterations": args.bootstrap,
        "permutation_iterations": args.permutations,
        "seed": args.seed,
        "results": results,
    }
    (args.output_dir / "paired_statistics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
