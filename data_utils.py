from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def decode_attr(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def subject_from_h5(path: Path) -> str:
    with h5py.File(path, "r") as h5:
        if "subject" in h5.attrs:
            value = decode_attr(h5.attrs["subject"])
            return value if value.startswith("sub-") else f"sub-{value}"
    first = path.stem.split("_")[0]
    return first if first.startswith("sub-") else f"sub-{first}"


def load_split_paths(
    data_dir: Path, split_json: Path
) -> tuple[dict[str, list[Path]], dict[str, list[str]]]:
    split = json.loads(split_json.read_text(encoding="utf-8"))
    required = {"train", "validation", "test"}
    if not required.issubset(split):
        raise ValueError(f"Split JSON must contain {sorted(required)}")
    subjects = {
        name: [value if str(value).startswith("sub-") else f"sub-{value}" for value in split[name]]
        for name in required
    }
    membership: dict[str, str] = {}
    for name, values in subjects.items():
        for subject in values:
            if subject in membership:
                raise ValueError(f"Subject {subject} occurs in multiple splits")
            membership[subject] = name
    paths = {name: [] for name in required}
    for path in sorted(data_dir.resolve().glob("*.h5")):
        subject = subject_from_h5(path)
        if subject in membership:
            paths[membership[subject]].append(path)
    for name in required:
        present = {subject_from_h5(path) for path in paths[name]}
        missing = set(subjects[name]) - present
        if missing:
            raise FileNotFoundError(f"No H5 files for {name} subjects: {sorted(missing)}")
    return paths, subjects


class DistillationDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        eeg_min: float,
        eeg_max: float,
        teacher_mean: np.ndarray,
        teacher_std: np.ndarray,
    ) -> None:
        self.paths = paths
        self.eeg_min = eeg_min
        self.eeg_scale = max(eeg_max - eeg_min, 1e-10)
        self.teacher_mean = teacher_mean
        self.teacher_std = teacher_std
        self.ends: list[int] = []
        self._handles: dict[str, h5py.File] = {}
        total = 0
        for path in paths:
            with h5py.File(path, "r") as h5:
                lengths = [len(h5[name]) for name in ("eeg", "fmri", "teacher")]
                if len(set(lengths)) != 1:
                    raise ValueError(f"Length mismatch in {path}: {lengths}")
                total += lengths[0]
                self.ends.append(total)

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        file_index = bisect_right(self.ends, index)
        start = 0 if file_index == 0 else self.ends[file_index - 1]
        path = self.paths[file_index]
        key = str(path)
        if key not in self._handles:
            self._handles[key] = h5py.File(path, "r")
        h5 = self._handles[key]
        local = index - start
        eeg = np.asarray(h5["eeg"][local], dtype=np.float32)
        fmri = np.asarray(h5["fmri"][local], dtype=np.float32)
        teacher = np.asarray(h5["teacher"][local], dtype=np.float32)
        eeg = (eeg - self.eeg_min) / self.eeg_scale
        teacher = (teacher - self.teacher_mean) / self.teacher_std
        return torch.from_numpy(eeg), torch.from_numpy(fmri), torch.from_numpy(teacher)
