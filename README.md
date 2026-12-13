# Rare Network Attack Detection with Imbalanced Learning

A comparative study of class imbalance handling strategies for rare network attack detection using the NF-UNSW-NB15 dataset.

## 1. Project Overview

This project investigates different strategies for handling class imbalance in binary network attack detection.

The main objective is to compare the performance of several learning strategies when benign traffic significantly outnumbers attack traffic.

The project also uses SHAP (SHapley Additive exPlanations) to interpret model predictions and identify influential network traffic features.

## 2. Dataset

**Dataset:** NF-UNSW-NB15
**Task:** Binary classification

| Class | Label | Samples | Percentage |
|---|---:|---:|---:|
| Benign | 0 | 1,531,166 | 95.4963% |
| Attack | 1 | 72,212 | 4.5037% |
| Total | | 1,603,378 | 100% |

The dataset was cleaned and deduplicated before model training.

### Input Features

The experiments use 10 numerical features:

- L4_SRC_PORT
- L4_DST_PORT
- PROTOCOL
- L7_PROTO
- IN_BYTES
- OUT_BYTES
- IN_PKTS
- OUT_PKTS
- TCP_FLAGS
- FLOW_DURATION_MILLISECONDS

IP address fields and target-related columns are excluded from model inputs.

### Data Splitting

The dataset uses a stratified split:

- Training: 70%
- Validation: 15%
- Testing: 15%

StandardScaler is fitted on the training set only. Resampling is applied exclusively to training data.

The original dataset and generated split artifacts are not included in this repository.

## 3. Imbalance Handling Strategies

Six configurations are evaluated:

1. **Baseline BCE:** Binary Cross-Entropy without class reweighting.
2. **Class Weight:** Weighted loss to account for class imbalance.
3. **Under-sampling:** Reduces majority-class samples.
4. **Over-sampling:** Increases minority-class representation.
5. **Focal Loss:** Focuses training on difficult examples.
6. **Cost-Sensitive Learning:** Applies asymmetric misclassification costs.

## 4. Evaluation Metrics

The models are evaluated using:

- Precision
- Recall
- F1-score
- Average Precision (AP / PR-AUC)
- ROC-AUC
- Confusion Matrix

Average Precision is particularly important for imbalanced classification.

Model checkpoints are selected using validation Average Precision. Classification thresholds are selected on the validation set and kept fixed during test evaluation.

## 5. Test Results

Results obtained on the held-out test set:

| Method | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline BCE | 0.3984 | 0.2841 | 0.3316 | 0.3119 | 0.7746 |
| Class Weight | 0.4094 | 0.2804 | 0.3328 | 0.3263 | 0.8387 |
| Under-sampling | 0.4063 | 0.3013 | 0.3460 | 0.2810 | 0.7262 |
| Over-sampling | 0.4062 | 0.3512 | 0.3767 | 0.3635 | 0.8610 |
| Focal Loss | 0.4160 | 0.3251 | 0.3650 | 0.3517 | 0.8523 |
| Cost-Sensitive FN=10 | 0.4191 | 0.2851 | 0.3393 | 0.3340 | 0.8464 |

Over-sampling achieves the highest Recall, F1-score, PR-AUC, and ROC-AUC among the evaluated methods. Cost-Sensitive Learning achieves the highest Precision.

## 6. Explainability

SHAP is used to:

- Identify influential input features.
- Compare feature importance across imbalance handling strategies.
- Improve the interpretability of network attack detection models.

The explainability scripts generate SHAP values, summary plots, bar plots, and feature importance reports.

## 7. Repository Structure

```text
Project1-NF-UNSW-NB15-V1/
â”œâ”€â”€ .github/
â”œâ”€â”€ artifacts/
â”‚   â””â”€â”€ models/
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â””â”€â”€ processed/
â”œâ”€â”€ docs/
â”œâ”€â”€ evaluation/
â”‚   â””â”€â”€ evaluate_test.py
â”œâ”€â”€ experiments/
â”‚   â”œâ”€â”€ baseline/
â”‚   â”‚   â””â”€â”€ baseline_classweight_pytorch.py
â”‚   â”œâ”€â”€ class_weight/
â”‚   â”œâ”€â”€ cost_sensitive/
â”‚   â”‚   â””â”€â”€ cost_sensitive_experiment.py
â”‚   â”œâ”€â”€ focal_loss/
â”‚   â”‚   â””â”€â”€ focal_loss_experiment.py
â”‚   â””â”€â”€ resampling/
â”‚       â””â”€â”€ resampling_pytorch.py
â”œâ”€â”€ explainability/
â”‚   â”œâ”€â”€ shap_all_models.py
â”‚   â””â”€â”€ shap_oversampling.py
â”œâ”€â”€ results/
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ data_analysis/
â”‚   â”œâ”€â”€ data_validation/
â”‚   â””â”€â”€ preprocessing/
â”œâ”€â”€ project_config.py
â”œâ”€â”€ README.md
â””â”€â”€ requirements.txt
```

## 8. Installation

Python 3.10 or later is recommended.

Clone the repository:

```bash
git clone https://github.com/NamDx27/Project1-NF-UNSW-NB15-V1.git
cd Project1-NF-UNSW-NB15-V1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 9. Data Preparation

Obtain the NF-UNSW-NB15 dataset separately.

Place the original dataset at:

```text
data/raw/NF-UNSW-NB15.csv
```

Place the deduplicated dataset at:

```text
data/processed/NF-UNSW-NB15_deduplicated.csv
```

The split file is expected at:

```text
artifacts/split_indices.npz
```

Project paths are centralized in `project_config.py`.

## 10. Running the Project

Run commands from the project root directory.

### Data Analysis

```bash
python -m src.data_analysis.analyze_labels
python -m src.data_analysis.analyze_numeric_features
python -m src.data_analysis.analyze_conflicting_labels
```

### Data Validation

```bash
python -m src.data_validation.check_data_quality
python -m src.data_validation.check_duplicates
python -m src.data_validation.check_cleaned_data
```

### Preprocessing

```bash
python -m src.preprocessing.duplicate_removal
```

### Model Experiments

```bash
python experiments/baseline/baseline_classweight_pytorch.py
python experiments/cost_sensitive/cost_sensitive_experiment.py
python experiments/focal_loss/focal_loss_experiment.py
python experiments/resampling/resampling_pytorch.py
```

### Test Evaluation

```bash
python evaluation/evaluate_test.py
```

### SHAP Analysis

```bash
python explainability/shap_oversampling.py
python explainability/shap_all_models.py
```

Training and explainability scripts require their corresponding input data, split files, and model checkpoints.

## 11. Reproducibility

For fair comparison:

- Use the same train/validation/test split.
- Fit preprocessing transformations on training data only.
- Apply resampling only to training data.
- Select checkpoints using validation performance.
- Select classification thresholds using validation data.
- Evaluate all final models on the same held-out test set.

## 12. Limitations

- The dataset is imbalanced, and minority attack categories have different sample sizes.
- Binary classification may hide differences between individual attack categories.
- Results may depend on threshold selection and model configuration.
- Dataset files and large experiment artifacts are excluded from this repository.

## 13. Authors

Project 1 â€“ Network Attack Detection Research

## 14. License

No license has been specified yet.

