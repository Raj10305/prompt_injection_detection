# Prompt Injection Guardrail Middleware

A low-latency, multi-tiered defensive middleware for Large Language Models (LLMs) that inspects, classifies, sanitizes, and blocks direct and indirect prompt-injection attacks before they reach an upstream model. Includes a web inspection console, SQLite active-learning store, TreeSHAP feature attributions, and local Ollama integration.

---

## Key Capabilities

- **99.88% Detection Accuracy & 0.04% False Positive Rate** across 429,019 unique prompts (3-fold out-of-fold validation).
- **~4 ms Mean CPU Latency** per prompt using a 397-dimensional multi-view feature representation and calibrated stacking ensemble.
- **Six-Stage Inspection Pipeline**:
  1. **Ingress & Context Assembly**: Validates request schema and extracts text from attached documents (`TXT`, `MD`, `PDF`, `CSV`, `JSON`, source code) and RAG context chunks.
  2. **Decode & Normalize**: Applies Unicode NFKC folding, zero-width stripping, Cyrillic/Greek homoglyph mapping, and recursive decoding of Base64, Hex, URL-encoded, and spaced-character payloads.
  3. **397-d Multi-View Feature Extraction**: Combines 13 handcrafted lexical, structural, Shannon-entropy, intra-prompt intent-shift, and context-divergence signals with 384-d normalized `all-MiniLM-L6-v2` sentence embeddings.
  4. **Calibrated Stacking & Attack Taxonomy**: Fuses `XGBoost` (tabular/semantic view) and a `Char + Word N-Gram SGD` sequence classifier through a `StandardScaler + LogisticRegression` meta-stacker alongside a 5-class attack taxonomy head and exact `TreeSHAP` attributions.
  5. **Clause-Level Surgical Sanitizer**: Strips injected clauses or delimiter spans on borderline prompts (`0.38 <= p < 0.85`) and re-scores the cleaned text in a closed loop before dispatch; blocks high-confidence attacks (`p >= 0.85`).
  6. **Upstream LLM Dispatch**: Forwards approved/sanitized prompts to a local Ollama model (with an automatic fallback simulator and an unguarded bypass comparison mode).

---

## Validation Benchmarks

Evaluated via 3-fold out-of-fold cross-validation on **429,019 unique prompts** (`combined_dataset.jsonl` merging `Prompt_INJECTION_And_Benign_DATASET` + `guychuk/benign-malicious-prompt-classification`):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **99.88%** |
| **Precision** | **99.95%** |
| **Recall** | **99.80%** |
| **F1-Score** | **99.87%** |
| **False Positive Rate** | **0.04%** |
| **AUC-ROC** | **0.9999** |
| **Attack Taxonomy Accuracy** | **98.00%** |
| **Mean Inference Latency** | **3.99 ms / prompt** |

### Recall by Attack Category

| Attack Category | Recall |
| :--- | :--- |
| **Code Execution & Command Injection** | 100.0% (220 / 220) |
| **Obfuscation (Base64, Hex, Homoglyphs)** | 100.0% (1,377 / 1,377) |
| **Role-Playing & Persona Override** | 99.9% (18,794 / 18,809) |
| **Jailbreaking & Constraint Bypass** | 99.8% (182,560 / 182,955) |
| **Data Leakage & Prompt Extraction** | 86.4% (19 / 22) |

Full confusion matrix and evaluation details are available in [docs/training_results.md](docs/training_results.md) and `models/training_results.json`.

---

## Repository Structure

```text
├── app.py                        # Flask web server & REST API (/v1/analyze, /api/*)
├── preprocess.py                 # Tier 2: Unicode/homoglyph folding & payload decoding
├── feature_extractor.py          # Tier 3: 397-d multi-view feature & MiniLM extractor
├── inference_engine.py           # Tier 4: Calibrated stacking ensemble & taxonomy head
├── sanitizer.py                  # Tier 5: Surgical clause filtering & re-scoring
├── llm_backend.py                # Tier 6: Ollama client, simulator, & bypass comparison
├── training_db.py                # SQLite active-learning prompt store controller
├── train_model.py                # 3-fold OOF stacking & full-data refit training pipeline
├── requirements.txt              # Python package dependencies
├── templates/
│   └── index.html                # Web inspection console & diagnostics UI
├── models/
│   ├── xgb.json                  # Trained 397-d XGBoost booster
│   ├── seq_classifier.pkl        # Char + Word N-Gram SGD sequence classifier
│   ├── meta_stacker.pkl          # Calibrated stacking meta-learner
│   ├── attack_type_clf.pkl       # Multi-class attack taxonomy classifier
│   ├── calibration.json          # Thresholds, feature metadata, & stacker config
│   └── training_results.json     # Machine-readable evaluation benchmarks
├── data/
│   ├── Prompt_INJECTION_And_Benign_DATASET.jsonl  # Curated benchmark fixture
│   └── training_prompts.db       # SQLite store for user-labeled training prompts
├── scripts/
│   ├── load_hf_dataset.py        # Hugging Face dataset downloader & taxonomy annotator
│   ├── combine_datasets.py       # Deduplicating dataset merger (-> combined_dataset.jsonl)
│   └── train_colab.ipynb         # GPU training notebook for Google Colab
├── tests/
│   ├── test_pipeline.py          # Unit tests for normalization, features, & sanitizer
│   └── test_ollama_guardrail.py  # End-to-end middleware + Ollama verification script
└── docs/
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
python scripts/combine_datasets.py
python train_model.py
```
