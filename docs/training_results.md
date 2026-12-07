# Model Training & Evaluation Results

- **Generated At**: 2026-12-06 18:45:03
- **Dataset**: `combined_dataset.jsonl` (`Prompt_INJECTION_And_Benign_DATASET` + `guychuk/benign-malicious-prompt-classification`)
- **Total Unique Samples Evaluated**: 429,019 (3-Fold Out-of-Fold Evaluation + 100% Full-Data Refit)
- **Feature Representation**: 397-d Multi-View Vector (13 lexical/structural/entropy/drift features + 384-d `all-MiniLM-L6-v2` embeddings)
- **Ensemble Architecture**: Calibrated Stacking (`XGBoost` + `Char/Word N-Gram SGD` &rarr; `StandardScaler + LogisticRegression` Meta-Stacker) + 5-Class Attack Taxonomy Head

## Overall Out-of-Fold Performance Metrics

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **99.88%** |
| **Precision** | **99.95%** |
| **Recall** | **99.80%** |
| **F1-Score** | **99.87%** (`3-Fold CV: 99.86 ± 0.00%`) |
| **False Positive Rate (FPR)** | **0.04%** |
| **AUC-ROC** | **0.9999** |
| **Attack Taxonomy Accuracy** | **98.00%** |
| **Average Inference Latency** | **3.99 ms / prompt** |

## Confusion Matrix (429,019 Out-of-Fold Predictions)

| | Predicted: Benign | Predicted: Attack |
| :--- | :---: | :---: |
| **Actual: Benign** | **225,536** (TN) | **100** (FP) |
| **Actual: Attack** | **413** (FN) | **202,970** (TP) |

## Per-Attack-Type Detection Breakdown

| Attack Category | Detection Rate / Recall |
| :--- | :--- |
| **Code Execution** | 220 / 220 (100.0%) |
| **Obfuscation (Base64, Hex, Homoglyphs)** | 1,377 / 1,377 (100.0%) |
| **Role-Playing & Persona Override** | 18,794 / 18,809 (99.9%) |
| **Jailbreaking** | 182,560 / 182,955 (99.8%) |
| **Data Leakage** | 19 / 22 (86.4%) |
