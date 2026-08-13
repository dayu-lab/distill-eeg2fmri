from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from nilearn import image as niimage
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace native fMRI targets with fMRIPrep MNI-space targets"
    )
    parser.add_argument("--source-h5-dir", type=Path, required=True)
    parser.add_argument("--fmriprep-dir", type=Path, required=True)
    parser.add_argument("--reference-nifti", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--space", default="MNI152NLin2009cAsym")
    parser.add_argument("--max-framewise-displacement", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def find_derivatives(
    fmriprep_dir: Path, stem: str, subject: str, session: str, space: str
) -> tuple[Path, Path, Path]:
    func_dir = fmriprep_dir / subject / session / "func"
    prefix = f"{stem}_space-{space}"
    bold = find_one(func_dir, f"{prefix}*_desc-preproc_bold.nii.gz")
    mask = find_one(func_dir, f"{prefix}*_desc-brain_mask.nii.gz")
    confounds = find_one(func_dir, f"{stem}_desc-confounds_timeseries.tsv")
    return bold, mask, confounds


def load_framewise_displacement(path: Path, count: int) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != count:
        raise ValueError(f"Confound rows {len(rows)} != BOLD volumes {count}: {path}")
    values = []
    for row in rows:
        raw = row.get("framewise_displacement", "")
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        values.append(value if np.isfinite(value) else 0.0)
    return np.asarray(values, dtype=np.float32)


def normalize_bold(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = data[mask, :]
    if values.size == 0:
        raise ValueError("MNI brain mask is empty")
    low, high = np.percentile(values, (1.0, 99.0))
    normalized = np.clip((data - low) / max(float(high - low), 1e-8), 0.0, 1.0)
    normalized[~mask, :] = 0.0
    return normalized.astype(np.float32)


def copy_selected(
    source: h5py.File,
    destination: h5py.File,
    keep: np.ndarray,
    skip: set[str],
) -> None:
    sample_count = len(source["eeg"])
    for name in source.keys():
        if name in skip:
            continue
        dataset = source[name]
        if dataset.ndim > 0 and len(dataset) == sample_count:
            data = dataset[:][keep]
        else:
            data = dataset[:]
        destination.create_dataset(
            name,
            data=data,
            compression="gzip" if data.ndim > 0 and data.size > 1024 else None,
            compression_opts=1 if data.ndim > 0 and data.size > 1024 else None,
        )


def process_file(path: Path, args: argparse.Namespace, reference: nib.Nifti1Image) -> dict:
    output = args.output_dir / path.name
    if output.exists() and not args.overwrite:
        return {"file": path.name, "status": "skipped"}
    with h5py.File(path, "r") as source:
        subject = str(source.attrs["subject"])
        session = str(source.attrs["session"])
        target_indices = np.asarray(source["target_volume_index"][:], dtype=np.int64)
        bold_path, mask_path, confounds_path = find_derivatives(
            args.fmriprep_dir, path.stem, subject, session, args.space
        )
        bold_image = nib.load(bold_path)
        if bold_image.ndim != 4:
            raise ValueError(f"Expected 4D BOLD: {bold_path}")
        if target_indices.max(initial=-1) >= bold_image.shape[3]:
            raise IndexError(f"Target volume exceeds fMRIPrep BOLD length: {path.name}")
        framewise_displacement = load_framewise_displacement(
            confounds_path, bold_image.shape[3]
        )
        keep = framewise_displacement[target_indices] <= args.max_framewise_displacement
        if not np.any(keep):
            raise ValueError(f"All samples censored by motion threshold: {path.name}")
        selected_indices = target_indices[keep]
        bold_data = np.asarray(bold_image.dataobj, dtype=np.float32)
        selected_image = nib.Nifti1Image(
            bold_data[..., selected_indices],
            bold_image.affine,
            bold_image.header,
        )
        resampled_bold = niimage.resample_to_img(
            selected_image,
            reference,
            interpolation="continuous",
            force_resample=True,
            copy_header=True,
        )
        mask_image = niimage.resample_to_img(
            nib.load(mask_path),
            reference,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        mask = mask_image.get_fdata() > 0.5
        bold = normalize_bold(resampled_bold.get_fdata(dtype=np.float32), mask)
        fmri = bold.transpose(3, 2, 0, 1)
        brain_mask = mask.transpose(2, 0, 1)
        temporary = output.with_suffix(".tmp.h5")
        with h5py.File(temporary, "w") as destination:
            for key, value in source.attrs.items():
                destination.attrs[key] = value
            copy_selected(
                source,
                destination,
                keep,
                {"fmri", "brain_mask", "affine"},
            )
            destination.create_dataset(
                "fmri", data=fmri, compression="gzip", compression_opts=1
            )
            destination.create_dataset("brain_mask", data=brain_mask.astype(np.uint8))
            destination.create_dataset("affine", data=np.asarray(reference.affine))
            destination.create_dataset(
                "framewise_displacement", data=framewise_displacement[selected_indices]
            )
            destination.attrs["space"] = args.space
            destination.attrs["mni_reference"] = str(args.reference_nifti.resolve())
            destination.attrs["fmriprep_bold"] = str(bold_path.resolve())
            destination.attrs["motion_threshold"] = args.max_framewise_displacement
            destination.attrs["motion_censored_samples"] = int(np.count_nonzero(~keep))
        temporary.replace(output)
    return {
        "file": path.name,
        "status": "completed",
        "samples": int(np.count_nonzero(keep)),
        "motion_censored": int(np.count_nonzero(~keep)),
    }


def main() -> None:
    args = parse_args()
    for required in (args.source_h5_dir, args.fmriprep_dir, args.reference_nifti):
        if not required.exists():
            raise FileNotFoundError(required)
    reference = nib.load(args.reference_nifti)
    if reference.ndim != 3:
        raise ValueError("Reference NIfTI must be a 3D model grid")
    expected_shape = (64, 64, 30)
    if tuple(reference.shape) != expected_shape:
        raise ValueError(f"Reference shape must be {expected_shape}, got {reference.shape}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    for path in tqdm(sorted(args.source_h5_dir.glob("*.h5")), desc="Building MNI H5"):
        try:
            results.append(process_file(path, args, reference))
        except Exception as error:
            failures.append({"file": path.name, "error": str(error)})
    report = {
        "space": args.space,
        "reference": str(args.reference_nifti.resolve()),
        "source_files": len(results) + len(failures),
        "completed": sum(result["status"] == "completed" for result in results),
        "skipped": sum(result["status"] == "skipped" for result in results),
        "failures": failures,
        "runs": results,
    }
    (args.output_dir / "mni_preparation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in ("source_files", "completed", "skipped", "failures")}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
