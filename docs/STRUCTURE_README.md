# Project1 - NF-UNSW-NB15

## Updated source layout

- `src/preprocessing/`: raw-to-processed dataset preparation.
- `src/data_analysis/`: label, feature, and conflict analysis.
- `src/data_validation/`: dataset quality and duplicate checks.
- `experiments/`: baseline, focal loss, resampling, and cost-sensitive experiments.
- `evaluation/`: held-out test evaluation.
- `explainability/`: SHAP analysis.
- `project_config.py`: central paths for data, split, artifacts, and results.

## Applying this archive

Extract the archive into the project root and allow the included files to merge with the existing folders. Keep the existing `data/`, `artifacts/`, and `results/` contents. Do not replace or delete those directories.

All relocated scripts locate the project root by searching parent directories for `project_config.py`, so they can be run directly from their new folders. Use `py -3 path\to\script.py` from PowerShell.

The archive does not include datasets, trained checkpoints, result files, or the previous backup config.
