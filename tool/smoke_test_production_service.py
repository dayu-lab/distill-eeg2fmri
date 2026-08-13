from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from production_service.inference import ProductionPredictor, ServiceConfig, load_array


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the production predictor")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-h5", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    predictor = ProductionPredictor(ServiceConfig.from_json(args.config.resolve()))
    eeg, times = load_array(args.input_h5)
    count = min(args.samples, len(eeg))
    prediction = predictor.predict(eeg[:count])
    expected = (count, 30, 64, 64)
    if prediction.shape != expected or not np.isfinite(prediction).all():
        raise RuntimeError(f"Invalid prediction: {prediction.shape}")
    if times is None:
        times = np.arange(count, dtype=np.float64) * 2.1
    with tempfile.TemporaryDirectory(prefix="e2fmri_smoke_") as directory:
        output = Path(directory) / "result"
        artifacts = predictor.save_sequence(output, prediction, times[:count], "gif")
        required = {
            "fmri_prediction_tdhw.npy",
            "fmri_prediction_4d.nii.gz",
            "sample_time_seconds.npy",
            "fmri_slices.gif",
        }
        if not required.issubset(path.name for path in output.iterdir()):
            raise RuntimeError(f"Missing artifacts: {artifacts}")
    with h5py.File(args.input_h5, "r") as h5:
        input_shape = list(h5["eeg"].shape)
    print(
        json.dumps(
            {
                "status": "passed",
                "model_id": predictor.model_id,
                "source_shape": input_shape,
                "tested_samples": count,
                "prediction_shape": list(prediction.shape),
                "min": float(prediction.min()),
                "max": float(prediction.max()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
