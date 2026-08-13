from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

try:
    from scipy import ndimage as scipy_ndimage
except Exception:  # pragma: no cover - scipy optional
    scipy_ndimage = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="User-space ANTs native->MNI registration for NATVIEW H5 targets."
    )
    parser.add_argument("--source-h5-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--reference-nifti", type=Path, required=True)
    parser.add_argument("--mni-template", type=Path, required=True)
    parser.add_argument("--mni-mask", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reg-root", type=Path, default=None)
    parser.add_argument("--ants-bin", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--space", default="MNI152NLin2009cAsym")
    parser.add_argument("--discard-first-volumes", type=int, default=5)
    return parser.parse_args()


def run(command: list[str], log: Path | None = None) -> None:
    flat: list[str] = []
    for item in command:
        if isinstance(item, (list, tuple)):
            flat.append("[" + ",".join(str(x) for x in item) + "]")
        else:
            flat.append(str(item))
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as handle:
            handle.write(("RUN: " + " ".join(flat) + "\n").encode())
    result = subprocess.run(flat, capture_output=True, text=True)
    if result.returncode != 0:
        if log is not None:
            with log.open("ab") as handle:
                handle.write(result.stdout.encode())
                handle.write(result.stderr.encode())
        raise RuntimeError(
            "Command failed with %s: %s\n%s"
            % (result.returncode, " ".join(flat), result.stderr[-2000:])
        )


def ants_tool(args: argparse.Namespace, name: str) -> str:
    if args.ants_bin is not None:
        candidate = args.ants_bin / name
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"ANTs tool not found: {name}")


def prepare_t1w(args: argparse.Namespace, reg_dir: Path, subj: str, ses: str, t1w: Path) -> Path:
    n4_path = reg_dir / f"{subj}_{ses}_T1w_N4.nii.gz"
    if n4_path.exists():
        return n4_path
    n4_tool = ants_tool(args, "N4BiasFieldCorrection")
    run([n4_tool, "-d", "3", "-i", str(t1w), "-o", str(n4_path)], reg_dir / "registration.log")
    return n4_path


def registration_command(
    ants: str, prefix: str, warped: str, fixed: str, moving: str, stages: list[tuple]
) -> list[str]:
    command: list[str] = [ants, "-d", "3", "--float", "1", "-o", [prefix, warped]]
    command += ["-r", [fixed, moving, "1"]]
    for transform, targs, metric, mvals, convergence, smoothing, shrink in stages:
        command += ["-t", f"{transform}[{targs}]"]
        command += ["-m", f"{metric}[{fixed},{moving},{','.join(mvals)}]"]
        command += ["-c", f"[{convergence}]"]
        command += ["-s", f"{smoothing}"]
        command += ["-f", f"{shrink}"]
    command += ["-n", "Linear", "-v", "1"]
    return command


def estimate_t1w_to_mni(args: argparse.Namespace, reg_dir: Path, subj: str, ses: str, t1w_n4: Path) -> list[str]:
    prefix = reg_dir / f"{subj}_{ses}_T1w2MNI_"
    done = reg_dir / f"{subj}_{ses}_T1w2MNI.done"
    transforms = [str(prefix) + "1Warp.nii.gz", str(prefix) + "0GenericAffine.mat"]
    if done.exists() and all(Path(p).is_file() for p in transforms):
        return transforms
    ants = ants_tool(args, "antsRegistration")
    template = str(args.mni_template.resolve())
    fixed = str(t1w_n4.resolve())
    warped = str(reg_dir / f"{subj}_{ses}_T1w2MNI_Warped.nii.gz")
    stages = [
        ("Rigid", "0.1", "MI", ["1", "32"], "100x100x70,1e-6,10", "4x2x1vox", "4x2x1"),
        ("Affine", "0.1", "MI", ["1", "32"], "100x100x70,1e-6,10", "4x2x1vox", "4x2x1"),
        ("SyN", "0.1,3,0", "CC", ["1", "4"], "100x100x70,1e-8,10", "4x2x1vox", "4x2x1"),
    ]
    run(registration_command(ants, str(prefix), warped, template, fixed, stages), reg_dir / "registration.log")
    done.write_text("ok\n")
    return transforms


def estimate_bold_to_t1w(args: argparse.Namespace, reg_dir: Path, run_stem: str, t1w_n4: Path, mean_bold: Path) -> str:
    prefix = reg_dir / f"{run_stem}_BOLD2T1w_"
    transform = str(prefix) + "0GenericAffine.mat"
    if Path(transform).is_file():
        return transform
    ants = ants_tool(args, "antsRegistration")
    fixed = str(t1w_n4.resolve())
    moving = str(mean_bold.resolve())
    warped = str(reg_dir / f"{run_stem}_BOLD2T1w_Warped.nii.gz")
    stages = [
        ("Rigid", "0.1", "MI", ["1", "32"], "100x100x70,1e-6,10", "4x2x1vox", "4x2x1"),
        ("Affine", "0.1", "MI", ["1", "32"], "100x100x70,1e-6,10", "4x2x1vox", "4x2x1"),
    ]
    run(registration_command(ants, str(prefix), warped, fixed, moving, stages), reg_dir / "registration.log")
    return transform


def build_reference_mask(args: argparse.Namespace, reg_dir: Path, reference: nib.Nifti1Image) -> np.ndarray:
    mask_path = reg_dir / "mni_brain_mask_64x64x30.nii.gz"
    if not mask_path.exists():
        if args.mni_mask is not None and args.mni_mask.is_file():
            mask_source = nib.load(args.mni_mask)
        else:
            template = nib.load(args.mni_template)
            data = template.get_fdata()
            threshold = float(np.percentile(data[data > 0], 98)) * 0.5
            binary = data > max(threshold, 1e-6)
            if scipy_ndimage is not None:
                labels, count = scipy_ndimage.label(binary)
                if count > 0:
                    sizes = scipy_ndimage.sum(binary, labels, range(1, count + 1))
                    binary = labels == (int(np.argmax(sizes)) + 1)
            mask_source = nib.Nifti1Image(binary.astype(np.uint8), template.affine)
        from nilearn import image as niimage
        resampled = niimage.resample_to_img(
            mask_source, reference, interpolation="nearest", force_resample=True, copy_header=True
        )
        nib.save(resampled, mask_path)
    return nib.load(mask_path).get_fdata() > 0.5


def process_run(path: Path, args: argparse.Namespace, reg_root: Path) -> dict:
    output = args.output_dir / path.name
    if output.exists() and not args.overwrite:
        return {"file": path.name, "status": "skipped"}
    with h5py.File(path, "r") as source:
        subj = str(source.attrs["subject"])
        ses = str(source.attrs["session"])
        target_indices = np.asarray(source["target_volume_index"][:], dtype=np.int64)
        bold_path = Path(str(source.attrs["reference_nifti"])).resolve()
        if not bold_path.is_file():
            raise FileNotFoundError(f"Reference BOLD missing: {bold_path}")

    run_stem = path.stem
    reg_dir = reg_root / f"{subj}_{ses}"
    reg_dir.mkdir(parents=True, exist_ok=True)

    t1w = args.raw_dir / subj / ses / "anat" / f"{subj}_{ses}_T1w.nii.gz"
    if t1w.is_file():
        t1w_n4 = prepare_t1w(args, reg_dir, subj, ses, t1w)
        mni_transforms = estimate_t1w_to_mni(args, reg_dir, subj, ses, t1w_n4)
    else:
        raise FileNotFoundError(f"T1w missing for {subj} {ses}: {t1w}")

    mean_path = reg_dir / f"{run_stem}_mean_bold.nii.gz"
    if not mean_path.exists():
        bold_image = nib.load(bold_path)
        if bold_image.ndim != 4:
            raise ValueError(f"Expected 4D BOLD: {bold_path}")
        data = np.asarray(bold_image.dataobj, dtype=np.float32)
        start = min(args.discard_first_volumes, data.shape[3])
        mean = data[..., start:].mean(axis=3)
        nib.save(nib.Nifti1Image(mean, bold_image.affine), mean_path)

    bold2t1w = estimate_bold_to_t1w(args, reg_dir, run_stem, t1w_n4, mean_path)

    resampled_path = reg_dir / f"{run_stem}_mni_4d.nii.gz"
    if not resampled_path.exists():
        apply = ants_tool(args, "antsApplyTransforms")
        reference_path = args.reference_nifti.resolve()
        command = [
            apply, "-d", "3", "-e", "3", "--float", "1", "-n", "Linear",
            "-i", str(bold_path),
            "-r", str(reference_path),
            "-o", str(resampled_path),
        ]
        for transform in mni_transforms + [bold2t1w]:
            command += ["-t", transform]
        run(command, reg_dir / "registration.log")

    reference = nib.load(args.reference_nifti)
    mask = build_reference_mask(args, reg_dir, reference)

    resampled = nib.load(resampled_path)
    if resampled.ndim != 4:
        raise ValueError(f"Resampled BOLD is not 4D: {resampled_path}")
    volume_count = resampled.shape[3]
    if target_indices.max(initial=-1) >= volume_count:
        raise IndexError(f"Target volume {target_indices.max()} exceeds {volume_count}: {path.name}")
    bold_data = np.asarray(resampled.dataobj, dtype=np.float32)
    selected = bold_data[..., target_indices]
    values = selected[mask, :]
    if values.size == 0:
        raise ValueError(f"Empty masked MNI values: {path.name}")
    low, high = np.percentile(values, (1.0, 99.0))
    normalized = np.clip((selected - low) / max(float(high - low), 1e-8), 0.0, 1.0)
    normalized[~mask, :] = 0.0
    fmri = normalized.transpose(3, 2, 0, 1).astype(np.float32)
    brain_mask = mask.transpose(2, 0, 1).astype(np.uint8)

    temporary = output.with_suffix(".tmp.h5")
    with h5py.File(temporary, "w") as destination:
        with h5py.File(path, "r") as source:
            for key, value in source.attrs.items():
                destination.attrs[key] = value
            for name in source.keys():
                if name in ("fmri", "brain_mask", "affine"):
                    continue
                dataset = source[name]
                data = dataset[:] if dataset.ndim > 0 and len(dataset) == len(source["eeg"]) else dataset[:]
                destination.create_dataset(
                    name,
                    data=data,
                    compression="gzip" if data.ndim > 0 and data.size > 1024 else None,
                    compression_opts=1 if data.ndim > 0 and data.size > 1024 else None,
                )
        destination.create_dataset("fmri", data=fmri, compression="gzip", compression_opts=1)
        destination.create_dataset("brain_mask", data=brain_mask)
        destination.create_dataset("affine", data=np.asarray(reference.affine))
        destination.attrs["space"] = args.space
        destination.attrs["mni_reference"] = str(args.reference_nifti.resolve())
        destination.attrs["mni_template"] = str(args.mni_template.resolve())
        destination.attrs["bold_source"] = str(bold_path)
        destination.attrs["t1w_source"] = str(t1w)
        destination.attrs["transforms"] = json.dumps(
            {"bold_to_t1w": bold2t1w, "t1w_to_mni": mni_transforms}
        )
        destination.attrs["reg_root"] = str(reg_dir)
    temporary.replace(output)
    return {
        "file": path.name,
        "status": "completed",
        "samples": int(selected.shape[3]),
        "fmri_shape": list(fmri.shape),
    }


def main() -> None:
    args = parse_args()
    for required in (args.source_h5_dir, args.raw_dir, args.reference_nifti, args.mni_template):
        if not required.exists():
            raise FileNotFoundError(required)
    reference = nib.load(args.reference_nifti)
    if tuple(reference.shape) != (64, 64, 30):
        raise ValueError(f"Reference shape must be 64x64x30, got {reference.shape}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reg_root = args.reg_root if args.reg_root is not None else args.output_dir.with_name(args.output_dir.name + "_reg")
    reg_root.mkdir(parents=True, exist_ok=True)

    runs = sorted(args.source_h5_dir.glob("*.h5"))
    results = []
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(process_run, path, args, reg_root): path for path in runs}
        for future in as_completed(futures):
            path = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"file": path.name, "error": str(error)})
    report = {
        "space": args.space,
        "reference": str(args.reference_nifti.resolve()),
        "template": str(args.mni_template.resolve()),
        "reg_root": str(reg_root),
        "source_files": len(runs),
        "completed": sum(r["status"] == "completed" for r in results),
        "skipped": sum(r["status"] == "skipped" for r in results),
        "failures": failures,
        "runs": results,
    }
    (args.output_dir / "mni_preparation_ants_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("source_files", "completed", "skipped", "failures")}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
