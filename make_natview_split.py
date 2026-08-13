from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from data_utils import decode_attr, subject_from_h5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a leakage-free NATVIEW subject split")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-subjects", type=int, default=3)
    parser.add_argument("--test-subjects", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--required-tasks", nargs="+", default=["tp", "monkey1", "monkey2", "monkey5"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in sorted(args.data_dir.resolve().glob("*.h5")):
        with h5py.File(path, "r") as h5:
            subject = subject_from_h5(path)
            task = decode_attr(h5.attrs.get("task", ""))
            runs[subject].append({"file": path.name, "task": task})
    required = set(args.required_tasks)
    eligible = sorted(
        subject
        for subject, subject_runs in runs.items()
        if required.issubset({run["task"] for run in subject_runs})
    )
    needed = args.validation_subjects + args.test_subjects + 1
    if len(eligible) < needed:
        raise RuntimeError(f"Need at least {needed} complete subjects, found {len(eligible)}")
    rng = np.random.default_rng(args.seed)
    shuffled = list(rng.permutation(eligible))
    test = sorted(shuffled[: args.test_subjects])
    validation = sorted(
        shuffled[args.test_subjects : args.test_subjects + args.validation_subjects]
    )
    train = sorted(shuffled[args.test_subjects + args.validation_subjects :])
    split = {
        "seed": args.seed,
        "required_tasks": args.required_tasks,
        "train": train,
        "validation": validation,
        "test": test,
        "eligible_subjects": eligible,
        "files_per_subject": {subject: runs[subject] for subject in eligible},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(json.dumps({key: split[key] for key in ("train", "validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
