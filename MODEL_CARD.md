# Model Card: DistilledE2fNet

## Summary

DistilledE2fNet predicts an fMRI-like volume from preprocessed EEG. A frozen
stimulus-to-cortex teacher supplies an auxiliary training signal, but inference
uses only EEG and the student network.

## Intended use

- Research on EEG-to-fMRI cross-modal reconstruction.
- Reproducible subject-level validation on synchronized naturalistic datasets.
- Non-clinical demonstrations of predicted BOLD response dynamics.

## Inputs and outputs

- NATVIEW input sample: `float32 [20, 61, 249]`.
- Dynamic input: `float32 [T, 20, 61, 249]`.
- Output sample: `float32 [30, 64, 64]`, layout `DHW`.
- Dynamic output: `float32 [T, 30, 64, 64]`.

Channel order and preprocessing must match the training pipeline. Normalization
uses training-set parameters stored in each checkpoint.

## Limitations

- Predicted maps are not measured fMRI.
- Output intensity is not a direct measure of excitement, preference or intent.
- The model is not validated for diagnosis or clinical decision-making.
- Generalization depends on acquisition hardware, montage, preprocessing,
  timing alignment and population similarity.
- Production checkpoints trained on all development data require evaluation on
  a new external test cohort for an unbiased generalization estimate.

## Evaluation

Use subject-disjoint folds and report masked SSIM, masked RMSE, spatial Pearson
correlation, temporal Pearson correlation and paired subject-level statistics.

## Data and weights

This repository contains code only. Dataset access and checkpoint distribution
must follow their respective licenses, consent terms and data-use agreements.
