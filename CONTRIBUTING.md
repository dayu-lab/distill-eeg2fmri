# Contributing

Contributions are welcome through GitHub issues and pull requests.

## Development setup

```bash
conda env create -f environment.yml
conda activate distill-eeg2fmri
python -m compileall .
```

## Pull requests

- Keep changes focused and document behavioral changes.
- Add or update tests when changing data validation or inference behavior.
- Never commit EEG/fMRI recordings, participant identifiers, credentials,
  checkpoints without redistribution rights, or machine-specific paths.
- Run `python -m compileall .` before opening a pull request.

## Research integrity

Report subject-level splits, preprocessing, model-selection procedure and all
evaluation metrics needed to reproduce a claim. Do not evaluate a production
model on data used to train it and present that result as generalization.
