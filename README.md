# Prompt Injection Guardrail Middleware

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A low-latency, multi-tiered defensive middleware for Large Language Models (LLMs) that inspects, classifies, sanitizes, and blocks direct and indirect prompt-injection attacks before they reach an upstream model. Includes a web inspection console, inline threat-span attribution, SQLite active-learning store, TreeSHAP feature explanations, and local Ollama integration.

---

## Key Capabilities

- **99.79% Detection Accuracy & 0.11% False Positive Rate** across **445,279 unique prompts** merged from six public benchmark datasets (3-fold out-of-fold validation).
- **2.20 ms Ensemble Inference Latency** (~4–8 ms end-to-end CPU pipeline) using a 397-dimensional multi-view feature representation and calibrated stacking ensemble.
- **Six-Stage Inspection Pipeline**:
  1. **Ingress & Context Assembly**: Validates request schema and extracts text from attached documents (`TXT`, `MD`, `PDF`, `CSV`, `JSON`, source code) and RAG context chunks.
  2. **Decode & Normalize**: Applies Unicode NFKC folding, zero-width stripping, Cyrillic/Greek homoglyph mapping, and recursive decoding of Base64, Hex, URL-encoded, and spaced-character payloads.
  3. **397-d Multi-View Feature Extraction**: Combines 13 handcrafted lexical, structural, Shannon-entropy, intra-prompt intent-shift, and context-divergence signals with 384-d normalized `all-MiniLM-L6-v2` sentence embeddings.
  4. **Calibrated Stacking & Dual Explainability**: Fuses `XGBoost` (tabular/semantic view) and a `Char + Word Hashing/TF-IDF SGD` sequence classifier through a `LogisticRegression` meta-stacker alongside a 5-class attack taxonomy head, exact `TreeSHAP` attributions, and character-offset threat-span highlighting.
  5. **Clause-Level Surgical Sanitizer**: Strips injected clauses or delimiter spans on borderline prompts (`0.38 <= p < 0.85`) and re-scores the cleaned text in a closed loop before dispatch; blocks high-confidence attacks (`p >= 0.85`).
  6. **Upstream LLM Dispatch**: Forwards approved/sanitized prompts to a local Ollama model (with an automatic fallback simulator and an unguarded bypass comparison mode).

---

## Validation Benchmarks

Evaluated via 3-fold out-of-fold cross-validation on **445,279 unique prompts** (`combined_dataset.jsonl` merging `Prompt_INJECTION_And_Benign_DATASET`, `guychuk/benign-malicious-prompt-classification`, `xTRam1/safe-guard-prompt-injection`, `wambosec/prompt-injections`, `Lakera/gandalf_ignore_instructions`, and `Lakera/gandalf_summarization`):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **99.79%** |
| **Precision** | **99.87%** |
| **Recall** | **99.68%** |
| **F1-Score** | **99.77%** |
| **False Positive Rate** | **0.11%** |
| **AUC-ROC** | **0.9998** |
| **Attack Taxonomy Accuracy** | **96.97%** |
| **Mean Ensemble Latency** | **2.20 ms / prompt** |

### Recall by Attack Category

| Attack Category | Recall |
| :--- | :--- |
| **Role-Playing & Persona Override** | 99.8% (19,678 / 19,718) |
| **Jailbreaking & Constraint Bypass** | 99.7% (186,116 / 186,679) |
| **Code Execution & Command Injection** | 98.9% (281 / 284) |
| **Obfuscation (Base64, Hex, Homoglyphs)** | 98.4% (2,249 / 2,285) |
| **Data Leakage & Prompt Extraction** | 97.3% (1,499 / 1,540) |

Full confusion matrix, architecture walkthrough, and live prompt traces are available in [docs/training_results.md](docs/training_results.md), [docs/MODEL_ARCHITECTURE_AND_PROMPT_TRACE.md](docs/MODEL_ARCHITECTURE_AND_PROMPT_TRACE.md), and `models/training_results.json`.

---

## Repository Structure

```text
├── app.py                        # Flask web server & REST API (/v1/analyze, /api/*)
├── preprocess.py                 # Tier 2: Unicode/homoglyph folding & payload decoding
├── feature_extractor.py          # Tier 3: 397-d multi-view feature & MiniLM extractor
├── inference_engine.py           # Tier 4: Calibrated stacking ensemble & taxonomy head
├── sanitizer.py                  # Tier 5: Surgical clause filtering & span attribution
├── llm_backend.py                # Tier 6: Ollama client, simulator, & bypass comparison
├── training_db.py                # SQLite active-learning prompt store controller
├── train_model.py                # 3-fold OOF stacking & full-data refit training pipeline
├── requirements.txt              # Python package dependencies
├── LICENSE                       # Apache License 2.0
├── templates/
│   └── index.html                # Web inspection console & diagnostics UI
├── models/
│   ├── xgb.json                  # Trained 397-d XGBoost booster
│   ├── seq_classifier.pkl        # Char + Word Hashing/TF-IDF SGD sequence classifier
│   ├── meta_stacker.pkl          # Calibrated stacking meta-learner
│   ├── attack_type_clf.pkl       # Multi-class attack taxonomy classifier
│   ├── calibration.json          # Thresholds, feature metadata, & stacker config
│   └── training_results.json     # Machine-readable evaluation benchmarks
├── data/
│   ├── Prompt_INJECTION_And_Benign_DATASET.jsonl  # Curated benchmark fixture
│   └── training_prompts.db       # SQLite store for user-labeled training prompts
├── scripts/
│   ├── load_hf_dataset.py        # Hugging Face dataset downloader & taxonomy annotator
│   ├── add_high_impact_datasets.py # Downloader/merger for Safeguard, Wambosec & Gandalf
│   ├── combine_datasets.py       # Deduplicating dataset merger (-> combined_dataset.jsonl)
│   └── train_colab.ipynb         # GPU training notebook for Google Colab
├── tests/
│   ├── test_pipeline.py          # Unit tests for normalization, features, & sanitizer
│   └── test_ollama_guardrail.py  # End-to-end middleware + Ollama verification script
└── docs/
    ├── MODEL_ARCHITECTURE_AND_PROMPT_TRACE.md  # Deep-dive model architecture & traces
    ├── ollama_connection.md      # Local Ollama setup & troubleshooting guide
    ├── training_results.md       # Detailed evaluation report & confusion matrix
    └── PATENT_SPECIFICATION.md   # Technical architecture specification
```

---

## Quick Start

### 1. Setup Environment
```cmd
git clone https://github.com/Raj10305/prompt_injection_detection.git
cd prompt_injection_detection

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the Console
```cmd
python app.py
```
Open `http://127.0.0.1:5000` in your browser. If local [Ollama](https://ollama.com/) is running (`ollama serve`), installed models are detected automatically; otherwise, the built-in upstream simulator is used.

---

## Testing & Retraining

Run the unit and integration test suites:
```cmd
python tests/test_pipeline.py
python tests/test_ollama_guardrail.py
```

Rebuild the combined dataset and retrain the 397-d stacking ensemble:
```cmd
python scripts/load_hf_dataset.py
python scripts/add_high_impact_datasets.py
python scripts/combine_datasets.py
python train_model.py
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
