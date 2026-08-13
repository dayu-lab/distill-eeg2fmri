from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import torch
from PIL import Image

from models import DistilledE2fNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EEG-only inference for distilled E2fNet")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-h5", type=Path)
    source.add_argument("--input-npy", type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-nifti", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(value)


def load_eeg(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray | None, str | None]:
    if args.input_npy:
        data = np.load(args.input_npy, allow_pickle=False)
        if data.ndim == 4:
            data = data[args.sample_index]
        return np.asarray(data, dtype=np.float32), None, None
    with h5py.File(args.input_h5, "r") as h5:
        eeg = np.asarray(h5["eeg"][args.sample_index], dtype=np.float32)
        affine = np.asarray(h5["affine"][:], dtype=np.float64) if "affine" in h5 else None
        reference = h5.attrs.get("reference_nifti")
        if isinstance(reference, bytes):
            reference = reference.decode("utf-8")
        return eeg, affine, str(reference) if reference else None


def save_mosaic(volume: np.ndarray, path: Path, columns: int = 6) -> None:
    depth, height, width = volume.shape
    rows = math.ceil(depth / columns)
    canvas = Image.new("L", (columns * width, rows * height))
    for index, values in enumerate(volume):
        tile = Image.fromarray(np.clip(values * 255, 0, 255).astype(np.uint8))
        canvas.paste(tile, ((index % columns) * width, (index // columns) * height))
    canvas.save(path)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = DistilledE2fNet(
        teacher_dim=int(config["teacher_dim"]),
        fmri_channels=int(config["fmri_channels"]),
        eeg_intervals=int(config["eeg_intervals"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    eeg, affine, reference_path = load_eeg(args)
    expected_intervals = int(config["eeg_intervals"])
    if eeg.ndim != 3 or eeg.shape[0] != expected_intervals:
        raise ValueError(f"Expected EEG [{expected_intervals},C,F], got {eeg.shape}")
    if not np.isfinite(eeg).all():
        raise ValueError("EEG contains NaN/Inf")
    scale = max(float(config["eeg_max"]) - float(config["eeg_min"]), 1e-10)
    eeg = (eeg - float(config["eeg_min"])) / scale
    tensor = torch.from_numpy(eeg).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model(tensor).float()[0].cpu().numpy().astype(np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "fmri_prediction_dhw.npy", prediction)
    save_mosaic(prediction, args.output_dir / "fmri_all_slices.png")

    reference_override = args.reference_nifti
    header = None
    if reference_override is not None:
        reference = nib.load(reference_override)
        affine, header = np.asarray(reference.affine), reference.header.copy()
    elif affine is None and reference_path and Path(reference_path).is_file():
        reference = nib.load(reference_path)
        affine, header = np.asarray(reference.affine), reference.header.copy()
    if affine is not None:
        nib.save(
            nib.Nifti1Image(prediction.transpose(1, 2, 0), affine, header=header),
            args.output_dir / "fmri_prediction.nii.gz",
        )

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "sample_index": args.sample_index,
        "device": str(device),
        "prediction_shape_dhw": list(prediction.shape),
        "teacher_used_at_inference": False,
        "artifacts": [path.name for path in sorted(args.output_dir.iterdir())],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
