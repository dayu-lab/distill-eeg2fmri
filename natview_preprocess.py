"""Convert NATVIEW BIDS runs into trigger-aligned E2fNet H5 files."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import mne
import numpy as np
from nilearn import image as niimage
from tqdm.auto import tqdm


DEFAULT_ROOT = Path("data/raw/natview")
DEFAULT_OUTPUT = Path("data/processed/natview_h5")
DEFAULT_TASKS = ("tp", "monkey1", "monkey2", "monkey5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trigger-aligned NATVIEW BIDS to E2fNet H5 preprocessing"
    )
    parser.add_argument("--bids-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--eeg-intervals", type=int, default=20)
    parser.add_argument("--hemodynamic-lag-tr", type=int, default=2)
    parser.add_argument("--discard-initial-volumes", type=int, default=5)
    parser.add_argument("--frequency-bins", type=int, default=249)
    parser.add_argument("--high-frequency", type=float, default=70.0)
    parser.add_argument("--reference-nifti", type=Path, default=None)
    parser.add_argument("--fmri-slices", type=int, default=30)
    parser.add_argument("--skip-eeg-cleaning", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_subject(value: str) -> str:
    return value if value.startswith("sub-") else f"sub-{value}"


def parse_entities(path: Path) -> dict[str, str]:
    stem = path.name.removesuffix("_bold.nii.gz")
    entities: dict[str, str] = {}
    for part in stem.split("_"):
        key, separator, value = part.partition("-")
        if separator:
            entities[key] = value
    return entities


def find_runs(args: argparse.Namespace) -> list[dict[str, str | Path]]:
    subjects = (
        {normalize_subject(value).removeprefix("sub-") for value in args.subjects}
        if args.subjects
        else None
    )
    tasks = set(args.tasks)
    runs: list[dict[str, str | Path]] = []
    for bold_path in sorted(args.bids_root.glob("sub-*/ses-*/func/*_bold.nii.gz")):
        entities = parse_entities(bold_path)
        subject = entities.get("sub")
        session = entities.get("ses")
        task = entities.get("task")
        if not subject or not session or not task:
            continue
        if subjects is not None and subject not in subjects:
            continue
        if tasks and task not in tasks:
            continue
        run = entities.get("run", "")
        base = f"sub-{subject}_ses-{session}_task-{task}"
        if run:
            base += f"_run-{run}"
        eeg_dir = bold_path.parent.parent / "eeg"
        runs.append(
            {
                "subject": f"sub-{subject}",
                "session": f"ses-{session}",
                "task": task,
                "run": run,
                "base": base,
                "bold": bold_path,
                "bold_json": bold_path.with_name(f"{base}_bold.json"),
                "eeg": eeg_dir / f"{base}_eeg.vhdr",
                "events": eeg_dir / f"{base}_events.tsv",
                "channels": eeg_dir / f"{base}_channels.tsv",
            }
        )
    return runs


def prepare_brainvision_files(vhdr_path: Path, scratch_root: Path) -> Path:
    vmrk_path = vhdr_path.with_suffix(".vmrk")
    data_path = next(
        (
            path
            for path in (
                vhdr_path.with_suffix(".eeg"),
                vhdr_path.with_suffix(".dat"),
                vhdr_path.with_suffix(".set"),
            )
            if path.is_file()
        ),
        None,
    )
    if data_path is None or not vmrk_path.is_file():
        raise FileNotFoundError(f"Missing BrainVision companions for {vhdr_path}")
    scratch_dir = scratch_root / vhdr_path.stem
    scratch_dir.mkdir(parents=True, exist_ok=True)
    copied_header = scratch_dir / vhdr_path.name
    copied_marker = scratch_dir / vmrk_path.name
    data_link = scratch_dir / vhdr_path.with_suffix(".eeg").name
    if not data_link.exists():
        data_link.symlink_to(data_path.resolve())
    replacements = {"DataFile": data_link.name, "MarkerFile": copied_marker.name}
    lines = vhdr_path.read_text(encoding="utf-8").splitlines(keepends=True)
    for index, line in enumerate(lines):
        for key, filename in replacements.items():
            if line.startswith(f"{key}=") and line.strip() != f"{key}={filename}":
                lines[index] = f"{key}={filename}\n"
    copied_header.write_text("".join(lines), encoding="utf-8")
    marker_lines = vmrk_path.read_text(encoding="utf-8").splitlines(keepends=True)
    for index, line in enumerate(marker_lines):
        if line.startswith("DataFile="):
            marker_lines[index] = f"DataFile={data_link.name}\n"
    copied_marker.write_text("".join(marker_lines), encoding="utf-8")
    return copied_header


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_channel_names(path: Path) -> tuple[list[str], list[str], list[str]]:
    rows = read_tsv(path)
    eeg = [row["name"] for row in rows if row.get("type", "").upper() == "EEG"]
    ecg = [row["name"] for row in rows if row.get("type", "").upper() == "ECG"]
    eog = [row["name"] for row in rows if row.get("type", "").upper() == "EOG"]
    if not eeg:
        raise ValueError(f"No EEG channels listed in {path}")
    return eeg, ecg, eog


def load_events(
    path: Path, sampling_frequency: float
) -> tuple[np.ndarray, float | None, int]:
    rows = read_tsv(path)
    trigger_samples = [
        int(row["sample"])
        for row in rows
        if row.get("marker_code", "").strip() == "R128"
    ]
    if len(trigger_samples) < 2:
        raise ValueError(f"Fewer than two R128 volume triggers in {path}")
    trigger_samples = np.asarray(trigger_samples, dtype=np.int64)
    unique_samples = np.unique(trigger_samples)
    duplicate_count = len(trigger_samples) - len(unique_samples)
    trigger_samples = unique_samples
    stimulus_onset = next(
        (
            float(row["onset"])
            for row in rows
            if row.get("marker_code", "").strip() == "S  1"
        ),
        None,
    )
    trigger_samples -= trigger_samples[0]
    spacing = np.diff(trigger_samples) / sampling_frequency
    if np.max(np.abs(spacing - np.median(spacing))) > 0.002:
        raise ValueError(f"Irregular R128 trigger spacing in {path}")
    return trigger_samples, stimulus_onset, duplicate_count


def average_artifact_subtraction(
    data: np.ndarray, trigger_samples: np.ndarray, window_samples: int
) -> np.ndarray:
    valid_starts = [
        int(start)
        for start in trigger_samples
        if start >= 0 and start + window_samples <= data.shape[1]
    ]
    if len(valid_starts) < 10:
        raise ValueError("Not enough complete trigger epochs for gradient correction")
    template = np.empty((data.shape[0], window_samples), dtype=data.dtype)
    for channel in range(data.shape[0]):
        epochs = np.stack(
            [data[channel, start : start + window_samples] for start in valid_starts]
        )
        template[channel] = np.median(epochs, axis=0)
    corrected = data.copy()
    for start in trigger_samples:
        if start >= 0 and start + window_samples <= corrected.shape[1]:
            corrected[:, start : start + window_samples] -= template
    return corrected


def clean_raw(
    raw: mne.io.BaseRaw,
    trigger_samples: np.ndarray,
    tr_seconds: float,
    ecg_names: list[str],
    eog_names: list[str],
) -> mne.io.BaseRaw:
    sampling_frequency = float(raw.info["sfreq"])
    window_samples = int(round(tr_seconds * sampling_frequency))
    corrected = average_artifact_subtraction(
        raw.get_data(), trigger_samples, window_samples
    )
    cleaned = mne.io.RawArray(corrected, raw.info.copy(), verbose=0)
    cleaned.set_annotations(raw.annotations.copy())
    if ecg_names:
        cleaned.set_channel_types({name: "ecg" for name in ecg_names if name in cleaned.ch_names})
    if eog_names:
        cleaned.set_channel_types({name: "eog" for name in eog_names if name in cleaned.ch_names})
    if ecg_names:
        projections, _ = mne.preprocessing.compute_proj_ecg(
            cleaned,
            ch_name=ecg_names[0],
            n_grad=0,
            n_mag=0,
            n_eeg=2,
            reject=None,
            no_proj=True,
            verbose=0,
        )
        if projections:
            cleaned.add_proj(projections).apply_proj(verbose=0)
    cleaned.notch_filter(freqs=[60.0], picks="eeg", verbose=0)
    cleaned.filter(0.5, 70.0, picks="eeg", verbose=0)
    cleaned.set_eeg_reference("average", projection=False, verbose=0)
    return cleaned


def spectral_features(
    raw: mne.io.BaseRaw,
    eeg_names: list[str],
    trigger_samples: np.ndarray,
    tr_seconds: float,
    frequency_bins: int,
    high_frequency: float,
) -> np.ndarray:
    sampling_frequency = float(raw.info["sfreq"])
    window_samples = int(round(tr_seconds * sampling_frequency))
    signal = raw.get_data(picks=eeg_names)
    source_frequencies = np.fft.rfftfreq(window_samples, 1.0 / sampling_frequency)
    target_frequencies = np.linspace(0.5, high_frequency, frequency_bins)
    windows = []
    for start in trigger_samples:
        stop = start + window_samples
        if start < 0 or stop > signal.shape[1]:
            break
        spectrum = np.log1p(np.abs(np.fft.rfft(signal[:, start:stop], axis=1)))
        interpolated = np.asarray(
            [np.interp(target_frequencies, source_frequencies, row) for row in spectrum],
            dtype=np.float32,
        )
        windows.append(interpolated)
    if not windows:
        raise ValueError("No complete trigger-aligned EEG windows")
    return np.stack(windows)


def center_slices(data: np.ndarray, count: int) -> tuple[np.ndarray, int]:
    if data.shape[2] < count:
        raise ValueError(f"Requested {count} slices from depth {data.shape[2]}")
    start = (data.shape[2] - count) // 2
    return data[:, :, start : start + count], start


def load_fmri(
    path: Path, reference_nifti: Path | None, fmri_slices: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    image = niimage.load_img(path)
    if reference_nifti is not None:
        reference = niimage.load_img(reference_nifti)
        image = niimage.resample_to_img(image, reference, interpolation="continuous")
    data = image.get_fdata(dtype=np.float32)
    data, slice_start = center_slices(data, fmri_slices)
    temporal_mean = np.mean(data, axis=3)
    positive = temporal_mean[temporal_mean > 0]
    threshold = np.percentile(positive, 20.0) if positive.size else 0.0
    mask = temporal_mean > threshold
    values = data[mask]
    low, high = np.percentile(values, (1.0, 99.0)) if values.size else (0.0, 1.0)
    data = np.clip((data - low) / max(float(high - low), 1e-8), 0.0, 1.0)
    data[~mask, :] = 0.0
    affine = np.asarray(image.affine, dtype=np.float64).copy()
    affine[:3, 3] += affine[:3, :3] @ np.asarray([0.0, 0.0, float(slice_start)])
    return (
        data.transpose(3, 2, 0, 1).astype(np.float32),
        mask.transpose(2, 0, 1),
        affine,
        slice_start,
    )


def create_pairs(
    eeg: np.ndarray,
    fmri: np.ndarray,
    trigger_samples: np.ndarray,
    sampling_frequency: float,
    intervals: int,
    lag_tr: int,
    discard: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    available = min(len(eeg), len(fmri), len(trigger_samples))
    first_target = max(discard, intervals - 1 + lag_tr)
    target_indices = np.arange(first_target, available, dtype=np.int64)
    if target_indices.size == 0:
        raise ValueError(f"Not enough aligned volumes: {available}")
    eeg_pairs = np.stack(
        [eeg[target - lag_tr - intervals + 1 : target - lag_tr + 1] for target in target_indices]
    )
    fmri_pairs = fmri[target_indices]
    sample_times = trigger_samples[target_indices] / sampling_frequency
    return eeg_pairs, fmri_pairs, sample_times, target_indices


def process_run(run: dict[str, str | Path], args: argparse.Namespace) -> None:
    output_path = args.output_dir / f"{run['base']}.h5"
    if output_path.exists() and not args.overwrite:
        print(f"Skip existing: {output_path.name}")
        return
    required = [run["bold"], run["bold_json"], run["eeg"], run["events"], run["channels"]]
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing run files: {missing}")
    metadata = json.loads(Path(run["bold_json"]).read_text(encoding="utf-8"))
    tr_seconds = float(metadata["RepetitionTime"])
    prepared_header = prepare_brainvision_files(
        Path(run["eeg"]), args.output_dir / ".brainvision_headers"
    )
    raw = mne.io.read_raw_brainvision(prepared_header, preload=True, verbose=0)
    eeg_names, ecg_names, eog_names = load_channel_names(Path(run["channels"]))
    trigger_samples, stimulus_onset, duplicate_trigger_count = load_events(
        Path(run["events"]), float(raw.info["sfreq"])
    )
    expected_samples = int(round(tr_seconds * float(raw.info["sfreq"])))
    if abs(int(np.median(np.diff(trigger_samples))) - expected_samples) > 2:
        raise ValueError("R128 trigger spacing does not match BOLD RepetitionTime")
    trigger_samples += int(
        next(
            row["sample"]
            for row in read_tsv(Path(run["events"]))
            if row.get("marker_code", "").strip() == "R128"
        )
    )
    if not args.skip_eeg_cleaning:
        raw = clean_raw(raw, trigger_samples, tr_seconds, ecg_names, eog_names)
    eeg = spectral_features(
        raw,
        eeg_names,
        trigger_samples,
        tr_seconds,
        args.frequency_bins,
        args.high_frequency,
    )
    fmri, brain_mask, affine, slice_start = load_fmri(
        Path(run["bold"]), args.reference_nifti, args.fmri_slices
    )
    eeg_pairs, fmri_pairs, sample_times, target_indices = create_pairs(
        eeg,
        fmri,
        trigger_samples[: len(eeg)],
        float(raw.info["sfreq"]),
        args.eeg_intervals,
        args.hemodynamic_lag_tr,
        args.discard_initial_volumes,
    )
    first_trigger_seconds = float(trigger_samples[0]) / float(raw.info["sfreq"])
    sample_times -= first_trigger_seconds + (stimulus_onset or 0.0)
    for name, values in (("eeg", eeg_pairs), ("fmri", fmri_pairs)):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN/Inf")
    with h5py.File(output_path, "w") as h5:
        h5.create_dataset("eeg", data=eeg_pairs, compression="gzip", compression_opts=1)
        h5.create_dataset("fmri", data=fmri_pairs, compression="gzip", compression_opts=1)
        h5.create_dataset("brain_mask", data=brain_mask.astype(np.uint8))
        h5.create_dataset("affine", data=affine)
        h5.create_dataset("sample_time_seconds", data=sample_times)
        h5.create_dataset("target_volume_index", data=target_indices)
        h5.attrs["subject"] = run["subject"]
        h5.attrs["session"] = run["session"]
        h5.attrs["task"] = run["task"]
        h5.attrs["run"] = run["run"]
        h5.attrs["tr_seconds"] = tr_seconds
        h5.attrs["stimulus_onset_seconds"] = stimulus_onset if stimulus_onset is not None else np.nan
        h5.attrs["first_volume_trigger_sample"] = int(trigger_samples[0])
        h5.attrs["duplicate_volume_triggers_removed"] = duplicate_trigger_count
        h5.attrs["hemodynamic_lag_tr"] = args.hemodynamic_lag_tr
        h5.attrs["discard_initial_volumes"] = args.discard_initial_volumes
        h5.attrs["eeg_channels"] = len(eeg_names)
        h5.attrs["eeg_cleaning"] = "none" if args.skip_eeg_cleaning else "AAS+ECG_SSP+filter+average_reference"
        h5.attrs["reference_nifti"] = str(args.reference_nifti or run["bold"])
        h5.attrs["slice_start"] = slice_start
        h5.attrs["spatial_layout"] = "DHW"
    print(f"Saved {output_path.name}: EEG {eeg_pairs.shape}, fMRI {fmri_pairs.shape}")


def process_run_safe(
    payload: tuple[dict[str, str | Path], argparse.Namespace]
) -> dict[str, str] | None:
    run, args = payload
    try:
        process_run(run, args)
        return None
    except Exception as error:
        print(f"FAILED {run['base']}: {error}")
        return {"run": str(run["base"]), "error": str(error)}


def main() -> None:
    args = parse_args()
    if args.hemodynamic_lag_tr < 0 or args.discard_initial_volumes < 0:
        raise ValueError("Lag and discarded volume counts must be non-negative")
    if args.reference_nifti is None:
        print("WARNING: no common-space reference; native-space output is for pipeline QC only")
    runs = find_runs(args)
    if args.max_runs is not None:
        runs = runs[: args.max_runs]
    if not runs:
        raise RuntimeError(f"No matching BOLD runs under {args.bids_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    payloads = [(run, args) for run in runs]
    if args.workers == 1:
        results = [process_run_safe(payload) for payload in tqdm(payloads, desc="Preprocessing NATVIEW")]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(
                tqdm(
                    executor.map(process_run_safe, payloads),
                    total=len(payloads),
                    desc="Preprocessing NATVIEW",
                )
            )
    failures = [result for result in results if result is not None]
    report = {"runs_found": len(runs), "completed": len(runs) - len(failures), "failures": failures}
    (args.output_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
