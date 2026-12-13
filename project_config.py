from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "NF-UNSW-NB15.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "NF-UNSW-NB15_deduplicated.csv"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SPLIT_PATH = ARTIFACTS_DIR / "split_indices.npz"
MODELS_DIR = ARTIFACTS_DIR / "models"

RESULTS_DIR = ROOT_DIR / "results"
BASELINE_RESULTS_DIR = RESULTS_DIR / "baseline_classweight"
RESAMPLING_RESULTS_DIR = RESULTS_DIR / "resampling"
RESAMPLING_CLASSICAL_RESULTS_DIR = RESULTS_DIR / "resampling_classical"
COST_SENSITIVE_RESULTS_DIR = RESULTS_DIR / "cost_sensitive"
FOCAL_ALPHA_075_DIR = RESULTS_DIR / "focal_alpha_075"
FOCAL_ALPHA_090_DIR = RESULTS_DIR / "focal_alpha_090"
FOCAL_LOSS_DIR = RESULTS_DIR / "focal_loss"
FOCAL_LOSS_40_EPOCHS_DIR = RESULTS_DIR / "focal_loss_40_epochs"
SHAP_ALL_MODELS_DIR = RESULTS_DIR / "shap_all_models"
SHAP_OVERSAMPLING_DIR = RESULTS_DIR / "shap_oversampling"
TEST_EVALUATION_DIR = RESULTS_DIR / "test_evaluation"

SRC_DIR = ROOT_DIR / "src"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"
EVALUATION_DIR = ROOT_DIR / "evaluation"
EXPLAINABILITY_DIR = ROOT_DIR / "explainability"
DOCS_DIR = ROOT_DIR / "docs"
