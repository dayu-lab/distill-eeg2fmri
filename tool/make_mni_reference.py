from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from nilearn import image as niimage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the fixed 64x64x30 MNI model grid")
    parser.add_argument("--mni-template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", nargs=3, type=int, default=(64, 64, 30))
    parser.add_argument("--voxel-size", nargs=3, type=float, default=(3.5, 3.5, 3.5))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    template = nib.load(args.mni_template)
    data = template.get_fdata()
    coordinates = np.argwhere(data > 0)
    if coordinates.size == 0:
        raise ValueError("MNI template has no positive brain voxels")
    world_coordinates = apply_affine(template.affine, coordinates)
    center = np.median(world_coordinates, axis=0)
    shape = np.asarray(args.shape, dtype=np.int64)
    voxel_size = np.asarray(args.voxel_size, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag(voxel_size)
    affine[:3, 3] = center - voxel_size * (shape - 1) / 2.0
    reference = nib.Nifti1Image(np.ones(tuple(shape), dtype=np.uint8), affine)
    resampled = niimage.resample_to_img(
        template,
        reference,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    output_data = (resampled.get_fdata() > 0).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(output_data, affine), args.output)
    report = {
        "template": str(args.mni_template.resolve()),
        "output": str(args.output.resolve()),
        "shape": shape.tolist(),
        "voxel_size": voxel_size.tolist(),
        "world_center": center.tolist(),
        "brain_voxels": int(output_data.sum()),
        "warning": "The 30-slice depth is an E2fNet architecture constraint and does not cover full MNI brain depth.",
    }
    report_name = args.output.name.removesuffix(".nii.gz").removesuffix(".nii")
    args.output.with_name(f"{report_name}_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
