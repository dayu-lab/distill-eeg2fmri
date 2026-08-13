from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .inference import ProductionPredictor, ServiceConfig, load_array, validate_times


app = FastAPI(title="NATVIEW DistilledE2fNet API", version="1.0.0")
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


@lru_cache(maxsize=1)
def predictor() -> ProductionPredictor:
    config_path = Path(os.environ.get("E2FMRI_CONFIG", "production_service_config.json"))
    return ProductionPredictor(ServiceConfig.from_json(config_path.resolve()))


def error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def save_upload(upload: UploadFile, job_id: str) -> Path:
    suffix = Path(upload.filename or "input.bin").suffix.lower()
    if suffix not in {".npy", ".npz", ".h5", ".hdf5"}:
        raise error(415, "UNSUPPORTED_FILE_TYPE", f"Unsupported file type: {suffix}")
    path = predictor().service.output_root / f".upload_{job_id}{suffix}"
    with path.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)
    return path


def artifact_url(job_id: str, path: str) -> str:
    return f"/v1/jobs/{job_id}/files/{path}"


@app.get("/health")
def health() -> dict:
    model = predictor()
    return {
        "status": "ok",
        "device": str(model.device),
        "model_loaded": True,
        "model_id": model.model_id,
        "api_version": "v1",
    }


@app.get("/v1/model-info")
def model_info() -> dict:
    model = predictor()
    return {
        "model_id": model.model_id,
        "model_family": "DistilledE2fNet",
        "teacher_used_at_inference": False,
        "input": {
            "single_shape": list(model.expected),
            "sequence_shape": [None, *model.expected],
            "dtype": "float32",
            "supported_files": [".npy", ".npz", ".h5", ".hdf5"],
        },
        "output": {
            "single_shape_dhw": list(model.output_shape),
            "sequence_shape_tdhw": [None, *model.output_shape],
            "dtype": "float32",
            "space": str(model.config["space"]),
        },
        "default_tr_seconds": float(model.config["default_tr_seconds"]),
    }


@app.post("/v1/predictions/window")
def predict_window(eeg: UploadFile = File(...), sample_index: int = Form(0)) -> dict:
    job_id = uuid.uuid4().hex
    upload = save_upload(eeg, job_id)
    try:
        values, times = load_array(upload)
        if values.ndim == 4:
            if not 0 <= sample_index < len(values):
                raise error(400, "INVALID_ARGUMENT", "sample_index is out of range")
            values = values[sample_index]
        prediction = predictor().predict(values)[0]
        output = predictor().service.output_root / job_id
        sample_time = (
            float(validate_times(times, len(times))[sample_index]) if times is not None else None
        )
        artifacts = predictor().save_sequence(
            output, prediction[None], np.asarray([sample_time or 0.0]), "gif"
        )
        response_artifacts = {name: artifact_url(job_id, path) for name, path in artifacts.items()}
        return {
            "request_id": job_id,
            "status": "completed",
            "model_id": predictor().model_id,
            "input": {"sample_index": sample_index, "feature_shape": list(values.shape)},
            "prediction_shape_dhw": list(prediction.shape),
            "sample_time_seconds": sample_time,
            "artifacts": response_artifacts,
            "teacher_used_at_inference": False,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise error(422, "INVALID_EEG", str(exc)) from exc
    finally:
        upload.unlink(missing_ok=True)


def run_sequence(
    job_id: str,
    upload: Path,
    start_index: int,
    end_index: int | None,
    stride: int,
    tr_seconds: float | None,
    first_sample_seconds: float,
    movie_format: str,
) -> None:
    try:
        with jobs_lock:
            if jobs[job_id].get("cancel_requested"):
                jobs[job_id].update(status="cancelled")
                return
            jobs[job_id].update(status="validating", progress={"stage": "validating", "percent": 0})
        values, times = load_array(upload)
        values = predictor().validate_eeg(values)
        stop = len(values) if end_index is None else min(end_index, len(values))
        if start_index < 0 or stride <= 0 or stop <= start_index:
            raise ValueError("Invalid start_index, end_index or stride")
        indices = np.arange(start_index, stop, stride)
        selected = values[indices]
        if times is not None:
            selected_times = validate_times(times, len(values))[indices]
        else:
            interval = tr_seconds or float(predictor().config["default_tr_seconds"])
            if interval <= 0:
                raise ValueError("tr_seconds must be positive")
            selected_times = first_sample_seconds + indices * interval
        with jobs_lock:
            if jobs[job_id].get("cancel_requested"):
                jobs[job_id].update(status="cancelled")
                return
            jobs[job_id].update(
                status="running",
                progress={"stage": "inference", "completed_samples": 0, "total_samples": len(selected), "percent": 5},
            )
        prediction = predictor().predict(selected)
        with jobs_lock:
            jobs[job_id].update(status="rendering", progress={"stage": "rendering", "percent": 80})
        output = predictor().service.output_root / job_id
        artifacts = predictor().save_sequence(output, prediction, selected_times, movie_format)
        manifest = {
            "job_id": job_id,
            "status": "completed",
            "model_id": predictor().model_id,
            "input_shape_ticf": list(selected.shape),
            "prediction_shape_tdhw": list(prediction.shape),
            "sample_time_seconds": {
                "file": artifacts["sample_times"],
                "count": len(selected_times),
                "first": float(selected_times[0]),
                "last": float(selected_times[-1]),
            },
            "space": predictor().config["space"],
            "artifacts": artifacts,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest["artifacts"] = {
            name: artifact_url(job_id, path) for name, path in artifacts.items()
        }
        with jobs_lock:
            jobs[job_id] = {**manifest, "progress": {"stage": "completed", "percent": 100}}
    except Exception as exc:
        with jobs_lock:
            jobs[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "error": {"code": "INFERENCE_FAILED", "message": str(exc)},
            }
    finally:
        upload.unlink(missing_ok=True)


@app.post("/v1/predictions/sequence", status_code=202)
def predict_sequence(
    eeg: UploadFile = File(...),
    start_index: int = Form(0),
    end_index: int | None = Form(None),
    stride: int = Form(1),
    tr_seconds: float | None = Form(None),
    first_sample_seconds: float = Form(0.0),
    movie_format: str = Form("mp4"),
) -> dict:
    if movie_format not in {"mp4", "gif", "both"}:
        raise error(400, "INVALID_ARGUMENT", "movie_format must be mp4, gif or both")
    job_id = uuid.uuid4().hex
    upload = save_upload(eeg, job_id)
    with jobs_lock:
        jobs[job_id] = {"job_id": job_id, "status": "queued", "model_id": predictor().model_id}
    executor.submit(
        run_sequence,
        job_id,
        upload,
        start_index,
        end_index,
        stride,
        tr_seconds,
        first_sample_seconds,
        movie_format,
    )
    return {
        "request_id": job_id,
        "job_id": job_id,
        "status": "queued",
        "model_id": predictor().model_id,
        "status_url": f"/v1/jobs/{job_id}",
    }


@app.get("/v1/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        manifest = predictor().service.output_root / job_id / "manifest.json"
        if not manifest.is_file():
            raise error(404, "JOB_NOT_FOUND", "Job not found")
        return json.loads(manifest.read_text(encoding="utf-8"))
    return job


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise error(404, "JOB_NOT_FOUND", "Job not found")
        if job["status"] in {"completed", "failed", "cancelled"}:
            return {"job_id": job_id, "status": job["status"], "cancelled": False}
        job["cancel_requested"] = True
        if job["status"] == "queued":
            job["status"] = "cancelled"
        return {"job_id": job_id, "status": job["status"], "cancelled": True}


@app.get("/v1/jobs/{job_id}/files/{file_path:path}")
def job_file(job_id: str, file_path: str) -> FileResponse:
    root = (predictor().service.output_root / job_id).resolve()
    target = (root / file_path).resolve()
    if root not in target.parents or not target.is_file():
        raise error(404, "FILE_NOT_FOUND", "Artifact not found")
    return FileResponse(target)
