

\# Project 1 - Rare Attack Detection on NF-UNSW-NB15



\## 1. Overview



This project compares different strategies for handling class imbalance in rare network attack detection using the NF-UNSW-NB15 dataset.



The main objective is to evaluate how different imbalance-handling methods affect binary classification performance.



\## 2. Dataset



\- Dataset: NF-UNSW-NB15

\- Task: Binary classification

\- Classes:

&#x20; - 0: Benign

&#x20; - 1: Attack

\- Train/Validation/Test split: 70% / 15% / 15%

\- Stratified splitting based on Label.



The dataset is not included in this repository.



\## 3. Methods



The following methods are compared:



1\. Baseline Logistic Regression

2\. Class Weight

3\. Under-sampling

4\. Over-sampling

5\. Focal Loss

6\. Cost-Sensitive Learning



\## 4. Evaluation



Metrics:



\- Precision

\- Recall

\- F1-score

\- Average Precision (AP / PR-AUC)

\- ROC-AUC



SHAP is used for model explainability.



\## 5. Repository Structure



```text

Project-1/

├── .gitignore

├── README.md

├── requirements.txt

├── analyze\_conflicting\_labels.py

├── analyze\_labels.py

├── analyze\_numeric\_features.py

├── baseline\_classweight\_pytorch.py

├── check\_cleaned\_data.py

├── check\_data\_quality.py

├── check\_duplicates.py

├── check\_label\_conflicts.py

├── cost\_sensitive\_experiment.py

├── duplicate\_removal.py

├── evaluate\_test.py

├── focal\_loss\_experiment.py

├── inspect\_data.py

├── resampling\_experiment.py

├── resampling\_pytorch.py

├── shap\_all\_models.py

└── shap\_oversampling.py

```



\## 6. Installation



```bash

pip install -r requirements.txt

```



\## 7. Usage



Place the NF-UNSW-NB15 dataset in the project directory, then run the corresponding Python scripts.



Check the dataset path and experiment configuration before execution.



\## 8. Notes



\- Dataset files are excluded from Git.

\- Model checkpoints and experiment outputs are excluded.

\- Results should be reproduced using the scripts and configuration.



