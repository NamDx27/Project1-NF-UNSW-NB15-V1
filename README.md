
# Rare Network Attack Detection with Imbalanced Learning

A comparative study of class imbalance handling strategies for rare network attack detection using the NF-UNSW-NB15 dataset.

## 1. Project Overview

This project investigates the impact of different class imbalance handling strategies on binary network attack detection.

The main objective is to compare classification performance under an imbalanced dataset, where benign traffic significantly outnumbers attack traffic.

The project also applies SHAP (SHapley Additive exPlanations) to interpret model predictions and identify influential features.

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

The dataset is divided using stratified sampling:

- Training: 70%
- Validation: 15%
- Testing: 15%

The split is stratified by the binary target label.

StandardScaler is fitted on the training set only. Resampling methods are applied only to the training data.

**Note:** The original dataset is not included in this repository.

## 3. Imbalance Handling Strategies

Six experimental configurations are compared:

1. **Baseline BCE** – Binary Cross-Entropy without class reweighting.
2. **Class Weight** – Weighted loss to account for class imbalance.
3. **Under-sampling** – Reduces the number of majority-class samples.
4. **Over-sampling** – Increases the representation of minority-class samples.
5. **Focal Loss** – Focuses training on difficult classification examples.
6. **Cost-Sensitive Learning** – Uses asymmetric misclassification costs.

## 4. Evaluation Metrics

The models are evaluated using:

- Precision
- Recall
- F1-score
- Average Precision (AP / PR-AUC)
- ROC-AUC
- Confusion Matrix

Average Precision is particularly important because the dataset is highly imbalanced.

Model checkpoints are selected using validation Average Precision. The classification threshold is selected on the validation set and then kept fixed for test evaluation.

## 5. Explainability

SHAP is used to analyze model predictions and feature contributions.

The explainability experiments aim to:

- Identify influential input features.
- Compare feature importance across imbalance handling strategies.
- Improve the interpretability of network attack detection models.

## 6. Repository Structure

```text
Project1-NF-UNSW-NB15-V1/
├── .gitignore
├── README.md
├── requirements.txt
│
├── analyze_conflicting_labels.py
├── analyze_labels.py
├── analyze_numeric_features.py
├── baseline_classweight_pytorch.py
├── check_cleaned_data.py
├── check_data_quality.py
├── check_duplicates.py
├── check_label_conflicts.py
├── cost_sensitive_experiment.py
├── duplicate_removal.py
├── evaluate_test.py
├── focal_loss_experiment.py
├── inspect_data.py
├── resampling_experiment.py
├── resampling_pytorch.py
├── shap_all_models.py
└── shap_oversampling.py
```

## 7. Installation

Python 3.10 or later is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Running Experiments

1. Obtain the NF-UNSW-NB15 dataset separately.
2. Place the cleaned dataset in the expected location.
3. Check the dataset paths and experiment configurations in each script.
4. Run the preprocessing scripts if necessary.
5. Run the model training and evaluation scripts.
6. Run SHAP analysis after model training.

Example:

```bash
python analyze_labels.py
python baseline_classweight_pytorch.py
python focal_loss_experiment.py
python resampling_pytorch.py
python cost_sensitive_experiment.py
python evaluate_test.py
python shap_all_models.py
```

The commands above are examples. Check each script's configuration and dependencies before execution.

## 9. Reproducibility

For fair comparison:

- Use the same train/validation/test split.
- Fit preprocessing transformations on training data only.
- Apply resampling only to training data.
- Select checkpoints using validation performance.
- Select classification thresholds using validation data.
- Evaluate all final models on the same held-out test set.

## 10. Limitations

- The dataset is imbalanced, and minority attack categories have different sample sizes.
- Binary classification may hide differences between individual attack categories.
- Results may depend on threshold selection and model configuration.
- Dataset files and large experiment artifacts are excluded from this repository.

## 11. Authors

Project 1 – Network Attack Detection Research

## 12. License

No license has been specified yet.
