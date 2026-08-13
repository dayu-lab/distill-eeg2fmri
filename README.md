# Distill EEG2fMRI

Distill EEG2fMRI is a research implementation for reconstructing dynamic fMRI-like volumes from EEG. During training, an optional TRIBE-derived representation acts as an auxiliary teacher; deployed inference uses EEG only.

> This repository is intended for research and demonstration. It is not a medical device and must not be used for diagnosis or treatment.

## Highlights

- Subject-disjoint NATVIEW preprocessing and train/validation/test splits
- EEG-to-fMRI baseline and teacher-assisted distillation training
- Evaluation with SSIM, RMSE, and spatial Pearson correlation
- Five-fold subject-level cross-validation and paired model statistics
- MNI reference-space preparation utilities
- FastAPI reference service for window and sequence inference

## Repository layout

```text
.
├── natview_preprocess.py          # Raw NATVIEW EEG/fMRI to aligned HDF5
├── make_natview_split.py          # Leakage-free subject split
├── preprocess_distillation.py     # Attach teacher representations
├── train_distillation.py          # Baseline or teacher-assisted training
├── evaluate_distillation.py       # Locked-test evaluation
├── train_production.py            # Final all-development-data checkpoint
├── production_service/            # FastAPI inference service
├── tool/                          # MNI, folds, manifests, and statistics
├── docs/API.md                    # Complete HTTP API contract
└── MODEL_CARD.md                  # Scope, limitations, and intended use
```

Data, checkpoints, generated reports, private deployment configuration, and third-party TRIBE source code are intentionally excluded.

## Installation

Python 3.10 or 3.11 is recommended. A CUDA-capable PyTorch installation is recommended for training.

### pip

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[service]"
```

### Conda

```bash
conda env create -f environment.yml
conda activate distill-eeg2fmri
```

## Data preparation

Obtain NATVIEW from its official distributor and follow its data-use terms. Place the BIDS dataset under `data/raw/natview/`; do not commit it to Git.

```bash
python natview_preprocess.py \
  --bids-root data/raw/natview \
  --output-dir data/processed/natview_h5 \
  --tasks tp monkey1 monkey2 monkey5 \
  --reference-nifti data/reference/MNI152_T1_2mm_brain.nii.gz
```

The default model contract is:

- EEG input: `[N, 20, 61, 249]`
- fMRI target/output: `[N, 30, 64, 64]`
- values: finite `float32`; fMRI is normalized to `[0, 1]`

See [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) for the HDF5 and manifest schemas.

## Teacher-assisted data

TRIBE is not bundled. Obtain it separately and comply with its upstream license. This project only consumes time-aligned teacher predictions through a JSON manifest.

```bash
python tool/build_tribe_manifest.py \
  --h5-dir data/processed/natview_h5 \
  --prediction-map tool/tribe_prediction_map.json \
  --output data/processed/tribe_manifest.json

python preprocess_distillation.py \
  --source-h5-dir data/processed/natview_h5 \
  --teacher-manifest data/processed/tribe_manifest.json \
  --output-dir data/processed/natview_distill_h5
```

## Train and evaluate

Create a subject-disjoint split:

```bash
python make_natview_split.py \
  --data-dir data/processed/natview_distill_h5 \
  --output artifacts/splits/natview_split.json \
  --validation-subjects 3 \
  --test-subjects 3
```

Train the distilled model:

```bash
python train_distillation.py \
  --data-dir data/processed/natview_distill_h5 \
  --split-json artifacts/splits/natview_split.json \
  --output-root artifacts/runs/distilled \
  --teacher-weight 0.15
```

Train the EEG-only baseline by setting `--teacher-weight 0 --teacher-cosine-weight 0`. Evaluate each checkpoint against the same locked test subjects:

```bash
python evaluate_distillation.py \
  --checkpoint artifacts/runs/distilled/RUN/best.pth \
  --data-dir data/processed/natview_distill_h5 \
  --split-json artifacts/splits/natview_split.json \
  --output-dir artifacts/evaluation/distilled \
  --save-nifti
```

For five-fold validation, use `tool/make_group_folds.py`, run both conditions on every fold, then compare matched subject results with `tool/paired_model_stats.py`. Report subject-level mean and confidence intervals in addition to sample-level metrics.

## Production checkpoint

After model selection is frozen, train once on all development subjects. Do not use this checkpoint to report cross-validation performance.

```bash
python train_production.py \
  --data-dir data/processed/natview_distill_h5 \
  --output-root artifacts/production
```

## Inference API

Copy and edit the example configuration, then start the service on any available internal port:

```bash
cp production_service/config.example.json production_service_config.json
export E2FMRI_CONFIG="$PWD/production_service_config.json"
uvicorn production_service.api:app --host 0.0.0.0 --port 8000
```

The service exposes health/model metadata, synchronous single-window prediction, asynchronous sequence prediction, job status/cancellation, and result download. See [`docs/API.md`](docs/API.md) for request schemas and integration details. Port `8000` is only an example and is not a fixed public endpoint.

## Reproducibility notes

- Split by subject, never by time window.
- Fit normalization statistics on training subjects only.
- Keep the test split locked until model selection is complete.
- Compare baseline and distilled checkpoints on identical subjects and windows.
- Record code revision, split JSON, preprocessing parameters, random seed, and checkpoint hash.

## License and citation

Code in this repository is released under the [MIT License](LICENSE). Dataset, pretrained weights, anatomical templates, and third-party software retain their own terms and are not relicensed here.

If this repository supports your work, cite the metadata in [`CITATION.cff`](CITATION.cff).
