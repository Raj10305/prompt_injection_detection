# Model Training & Evaluation Results

- **Generated At**: 2026-12-10 13:28:04
- **Dataset**: `combined_dataset.jsonl` (6 deduplicated sources: `Prompt_INJECTION_And_Benign_DATASET`, `guychuk/benign-malicious-prompt-classification`, `xTRam1/safe-guard-prompt-injection`, `wambosec/prompt-injections`, `Lakera/gandalf_ignore_instructions`, and `Lakera/gandalf_summarization`)
- **Total Unique Samples Evaluated**: 445,279 (3-Fold Out-of-Fold Evaluation + 100% Full-Data Refit across 445,519 augmented samples)
- **Feature Representation**: 397-d Multi-View Vector (13 lexical/structural/entropy/drift features + 384-d `all-MiniLM-L6-v2` embeddings)
- **Ensemble Architecture**: Calibrated Stacking (`XGBoost` + `Char/Word Hashing & TF-IDF SGD` &rarr; `LogisticRegression` Meta-Stacker) + 5-Class Attack Taxonomy Head

## Overall Out-of-Fold Performance Metrics

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **99.79%** |
| **Precision** | **99.87%** |
| **Recall** | **99.68%** |
| **F1-Score** | **99.77%** (`3-Fold CV: 99.74 ± 0.01%`) |
| **False Positive Rate (FPR)** | **0.11%** |
| **AUC-ROC** | **0.9998** (`3-Fold CV: 0.9999`) |
| **Attack Taxonomy Accuracy** | **96.97%** |
| **Average Model Inference Latency** | **2.20 ms / prompt** |

## Confusion Matrix (445,279 Out-of-Fold Predictions)

| | Predicted: Benign | Predicted: Attack |
| :--- | :---: | :---: |
| **Actual: Benign** | **234,504** (TN) | **269** (FP) |
| **Actual: Attack** | **683** (FN) | **209,823** (TP) |

## Per-Attack-Type Detection Breakdown

| Attack Category | Detection Rate / Recall |
| :--- | :--- |
| **Role-Playing & Persona Override** | 19,678 / 19,718 (99.8%) |
| **Jailbreaking & Constraint Bypass** | 186,116 / 186,679 (99.7%) |
| **Code Execution & Command Injection** | 281 / 284 (98.9%) |
| **Obfuscation (Base64, Hex, Homoglyphs)** | 2,249 / 2,285 (98.4%) |
| **Data Leakage & Prompt Extraction** | 1,499 / 1,540 (97.3%) |
