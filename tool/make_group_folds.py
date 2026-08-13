from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create balanced outer subject folds")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--required-tasks",
        nargs="+",
        default=["tp", "monkey1", "monkey2", "monkey5"],
    )
    return parser.parse_args()


def decode(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def scan_subjects(data_dir: Path) -> dict[str, dict]:
    subjects: dict[str, dict] = defaultdict(
        lambda: {"samples": 0, "runs": 0, "tasks": set(), "files": []}
    )
    for path in sorted(data_dir.glob("*.h5")):
        with h5py.File(path, "r") as h5:
            subject = decode(h5.attrs["subject"])
            task = decode(h5.attrs["task"])
            subjects[subject]["samples"] += len(h5["eeg"])
            subjects[subject]["runs"] += 1
            subjects[subject]["tasks"].add(task)
            subjects[subject]["files"].append(path.name)
    return subjects


def assign_folds(
    subjects: dict[str, dict], eligible: list[str], fold_count: int, seed: int
) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    random_order = {subject: float(rng.random()) for subject in eligible}
    ordered = sorted(
        eligible,
        key=lambda subject: (-subjects[subject]["samples"], random_order[subject]),
    )
    folds = [[] for _ in range(fold_count)]
    fold_samples = [0 for _ in range(fold_count)]
    for subject in ordered:
        fold_index = min(
            range(fold_count),
            key=lambda index: (len(folds[index]), fold_samples[index], index),
        )
        folds[fold_index].append(subject)
        fold_samples[fold_index] += subjects[subject]["samples"]
    return [sorted(fold) for fold in folds]


def main() -> None:
    args = parse_args()
    if args.folds < 3:
        raise ValueError("At least three folds are required for train/validation/test")
    subjects = scan_subjects(args.data_dir.resolve())
    required = set(args.required_tasks)
    eligible = sorted(
        subject
        for subject, values in subjects.items()
        if required.issubset(values["tasks"])
    )
    if len(eligible) < args.folds:
        raise RuntimeError(f"Only {len(eligible)} eligible subjects for {args.folds} folds")
    folds = assign_folds(subjects, eligible, args.folds, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_subjects = set(eligible)
    split_files = []
    for index in range(args.folds):
        test = folds[index]
        validation = folds[(index + 1) % args.folds]
        train = sorted(all_subjects - set(test) - set(validation))
        split = {
            "fold": index + 1,
            "seed": args.seed,
            "required_tasks": args.required_tasks,
            "train": train,
            "validation": validation,
            "test": test,
        }
        output = args.output_dir / f"fold_{index + 1:02d}.json"
        output.write_text(json.dumps(split, indent=2), encoding="utf-8")
        split_files.append(str(output.resolve()))
    test_occurrences = defaultdict(int)
    for fold in folds:
        for subject in fold:
            test_occurrences[subject] += 1
    if set(test_occurrences) != all_subjects or set(test_occurrences.values()) != {1}:
        raise AssertionError("Every eligible subject must occur in exactly one test fold")
    summary = {
        "data_dir": str(args.data_dir.resolve()),
        "seed": args.seed,
        "required_tasks": args.required_tasks,
        "eligible_subjects": eligible,
        "folds": [
            {
                "fold": index + 1,
                "subjects": fold,
                "samples": sum(subjects[subject]["samples"] for subject in fold),
                "runs": sum(subjects[subject]["runs"] for subject in fold),
            }
            for index, fold in enumerate(folds)
        ],
        "subject_details": {
            subject: {
                "samples": subjects[subject]["samples"],
                "runs": subjects[subject]["runs"],
                "tasks": sorted(subjects[subject]["tasks"]),
            }
            for subject in eligible
        },
        "split_files": split_files,
    }
    (args.output_dir / "folds_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"eligible_subjects": len(eligible), "folds": summary["folds"]}, indent=2))


if __name__ == "__main__":
    main()
