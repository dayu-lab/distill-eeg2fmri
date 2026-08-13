from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import imageio.v2 as imageio
import nibabel as nib
import numpy as np
import torch
from PIL import Image

from models import DistilledE2fNet


@dataclass(frozen=True)
class ServiceConfig:
    checkpoint: Path
    reference_nifti: Path
    output_root: Path
    device: str = "auto"
    batch_size: int = 8
    max_sequence_samples: int = 1000
    retention_hours: int = 24

    @classmethod
    def from_json(cls, path: Path) -> "ServiceConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent.resolve()

        def resolve(value: str) -> Path:
            candidate = Path(value)
            return candidate if candidate.is_absolute() else base / candidate

        return cls(
            checkpoint=resolve(raw["checkpoint"]),
            reference_nifti=resolve(raw["reference_nifti"]),
            output_root=resolve(raw["output_root"]),
            device=str(raw.get("device", "auto")),
            batch_size=int(raw.get("batch_size", 8)),
            max_sequence_samples=int(raw.get("max_sequence_samples", 1000)),
            retention_hours=int(raw.get("retention_hours", 24)),
        )


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(value)


def load_array(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    suffix = path.suffix.lower()
    times = None
    if suffix == ".npy":
        data = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "eeg" in archive.files:
                data = archive["eeg"]
                times = archive["sample_time_seconds"] if "sample_time_seconds" in archive.files else None
            elif len(archive.files) == 1:
                data = archive[archive.files[0]]
            else:
                raise ValueError("NPZ must contain 'eeg' or exactly one array")
    elif suffix in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as h5:
            if "eeg" not in h5:
                raise ValueError("H5 input does not contain an 'eeg' dataset")
            data = np.asarray(h5["eeg"], dtype=np.float32)
            if "sample_time_seconds" in h5:
                times = np.asarray(h5["sample_time_seconds"], dtype=np.float64)
    else:
        raise ValueError("Supported inputs are .npy, .npz, .h5 and .hdf5")
    return np.asarray(data, dtype=np.float32), times


def validate_times(times: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(times, dtype=np.float64)
    if values.shape != (count,):
        raise ValueError(f"sample_time_seconds must have shape [{count}], got {values.shape}")
    if not np.isfinite(values).all() or (np.diff(values) <= 0).any():
        raise ValueError("sample_time_seconds must be finite and strictly increasing")
    return values


def mosaic(volume: np.ndarray, columns: int = 6) -> np.ndarray:
    depth, height, width = volume.shape
    rows = math.ceil(depth / columns)
    canvas = Image.new("L", (columns * width, rows * height))
    for index, values in enumerate(volume):
        tile = Image.fromarray(np.clip(values * 255, 0, 255).astype(np.uint8))
        canvas.paste(tile, ((index % columns) * width, (index // columns) * height))
    return np.asarray(canvas)


class ProductionPredictor:
    def __init__(self, service: ServiceConfig):
        self.service = service
        if not service.checkpoint.is_file():
            raise FileNotFoundError(service.checkpoint)
        if not service.reference_nifti.is_file():
            raise FileNotFoundError(service.reference_nifti)
        self.device = select_device(service.device)
        checkpoint = torch.load(service.checkpoint, map_location=self.device, weights_only=False)
        self.config = checkpoint["config"]
        self.model_id = str(self.config["model_id"])
        self.expected = (
            int(self.config["eeg_intervals"]),
            int(self.config["eeg_channels"]),
            int(self.config["eeg_frequency_bins"]),
        )
        self.output_shape = (
            int(self.config["fmri_channels"]),
            int(self.config["fmri_height"]),
            int(self.config["fmri_width"]),
        )
        self.eeg_min = float(self.config["eeg_min"])
        self.eeg_scale = max(float(self.config["eeg_max"]) - self.eeg_min, 1e-10)
        self.model = DistilledE2fNet(
            teacher_dim=int(self.config["teacher_dim"]),
            fmri_channels=self.output_shape[0],
            eeg_intervals=self.expected[0],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval()
        self.reference = nib.load(service.reference_nifti)
        if self.reference.shape[:3] != (64, 64, 30):
            raise ValueError(f"Reference NIfTI must be [64,64,30], got {self.reference.shape[:3]}")
        service.output_root.mkdir(parents=True, exist_ok=True)

    def validate_eeg(self, eeg: np.ndarray) -> np.ndarray:
        values = np.asarray(eeg, dtype=np.float32)
        if values.ndim == 3:
            values = values[None]
        expected = (None, *self.expected)
        if values.ndim != 4 or tuple(values.shape[1:]) != self.expected:
            raise ValueError(f"Expected EEG {expected}, got {tuple(values.shape)}")
        if len(values) == 0 or len(values) > self.service.max_sequence_samples:
            raise ValueError(
                f"Sequence length must be 1..{self.service.max_sequence_samples}, got {len(values)}"
            )
        if not np.isfinite(values).all():
            raise ValueError("EEG contains NaN/Inf")
        return values

    def predict(self, eeg: np.ndarray) -> np.ndarray:
        values = self.validate_eeg(eeg)
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(values), self.service.batch_size):
                batch = (values[start : start + self.service.batch_size] - self.eeg_min) / self.eeg_scale
                tensor = torch.from_numpy(batch).to(self.device)
                outputs.append(self.model(tensor).float().cpu().numpy())
        result = np.concatenate(outputs).astype(np.float32)
        if tuple(result.shape[1:]) != self.output_shape or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid prediction shape or values: {result.shape}")
        return result

    def save_sequence(
        self,
        output: Path,
        prediction: np.ndarray,
        times: np.ndarray,
        movie_format: str,
    ) -> dict[str, str]:
        output.mkdir(parents=True, exist_ok=False)
        np.save(output / "fmri_prediction_tdhw.npy", prediction, allow_pickle=False)
        np.save(output / "sample_time_seconds.npy", times, allow_pickle=False)
        volume_xyzt = prediction.transpose(2, 3, 1, 0)
        nib.save(
            nib.Nifti1Image(volume_xyzt, self.reference.affine, self.reference.header.copy()),
            output / "fmri_prediction_4d.nii.gz",
        )
        frames = [mosaic(volume) for volume in prediction]
        artifacts = {
            "volume_npy": "fmri_prediction_tdhw.npy",
            "volume_4d_nifti": "fmri_prediction_4d.nii.gz",
            "sample_times": "sample_time_seconds.npy",
        }
        duration = float(np.median(np.diff(times))) if len(times) > 1 else 2.1
        if movie_format in {"gif", "both"}:
            imageio.mimsave(output / "fmri_slices.gif", frames, duration=duration)
            artifacts["slice_movie_gif"] = "fmri_slices.gif"
        if movie_format in {"mp4", "both"}:
            fps = max(1.0, min(30.0, 1.0 / max(duration, 1e-3)))
            imageio.mimsave(output / "fmri_slices.mp4", frames, fps=fps, codec="libx264")
            artifacts["slice_movie_mp4"] = "fmri_slices.mp4"
        return artifacts
