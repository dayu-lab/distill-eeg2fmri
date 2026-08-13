# Data formats

## Preprocessed run HDF5

Each output file represents one subject/task run. Required datasets are:

| Key | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `eeg` | `[N, I, 61, 249]` | `float32` | EEG time-frequency windows; `I=20` by default |
| `fmri` | `[N, C, 64, 64]` | `float32` | Aligned fMRI slices; `C=30` by default |
| `teacher` | `[N, D]` | `float32` | Optional aligned teacher representation |

The first dimension must match across all present datasets. Files should include `subject` and `task` attributes. The preprocessing script also records alignment and normalization metadata.

## Subject split JSON

```json
{
  "train": ["sub-01", "sub-02"],
  "validation": ["sub-03"],
  "test": ["sub-04"]
}
```

A subject may occur in exactly one partition. All runs belonging to that subject follow it into the same partition.

## Teacher prediction map

Start from `tool/tribe_prediction_map.example.json`. Each source HDF5 filename maps to the external prediction file containing its time-aligned teacher outputs. Run `tool/build_tribe_manifest.py` to validate paths and produce the normalized manifest consumed by `preprocess_distillation.py`.

## Service input

The API accepts `.npy` or `.npz` data. A single window is `[20, 61, 249]`; a sequence is `[T, 20, 61, 249]`. Exact dimensions are returned by `GET /v1/model-info` and must match the loaded checkpoint.

Never upload directly identifying participant metadata to a public deployment. Apply the consent, retention, and access-control requirements of the source dataset and your institution.
