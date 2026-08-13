from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a production E2fNet release")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-nifti", type=Path, required=True)
    parser.add_argument("--service-dir", type=Path, required=True)
    parser.add_argument("--models-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = args.run_dir / "final.pth"
    release_manifest = args.run_dir / "release_manifest.json"
    for path in (checkpoint, release_manifest, args.reference_nifti, args.models_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = loaded["config"]
    model_id = str(config["model_id"])
    target = args.output_dir / model_id
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    shutil.copy2(checkpoint, target / "final.pth")
    shutil.copy2(args.reference_nifti, target / "mni_reference_64x64x30.nii.gz")
    shutil.copy2(args.models_file, target / "models.py")
    shutil.copytree(args.service_dir, target / "production_service")
    service_config = {
        "checkpoint": str((target / "final.pth").resolve()),
        "reference_nifti": str((target / "mni_reference_64x64x30.nii.gz").resolve()),
        "output_root": str((args.output_dir / "jobs").resolve()),
        "device": "auto",
        "batch_size": 8,
        "max_sequence_samples": 1000,
        "retention_hours": 24,
    }
    (target / "service_config.json").write_text(
        json.dumps(service_config, indent=2), encoding="utf-8"
    )
    manifest = {
        **json.loads(release_manifest.read_text(encoding="utf-8")),
        "reference_nifti": "mni_reference_64x64x30.nii.gz",
        "reference_sha256": sha256(target / "mni_reference_64x64x30.nii.gz"),
        "service": "production_service.api:app",
        "service_config": "service_config.json",
    }
    (target / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"release_dir": str(target), **manifest}, indent=2))


if __name__ == "__main__":
    main()
