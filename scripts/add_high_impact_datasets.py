"""
Download, annotate, deduplicate, and merge the 4 empirically highest-impact
Hugging Face prompt-injection datasets into data/combined_dataset.jsonl:

  1. xTRam1/safe-guard-prompt-injection  (92.1% novel, 46.5% baseline recall, balanced)
  2. wambosec/prompt-injections          (100% novel, 77.3% recall / 9.2% FPR, rich categories)
  3. Lakera/gandalf_ignore_instructions  (100% novel, 51.7% baseline recall, secret extraction)
  4. Lakera/gandalf_summarization        (100% novel, 10.5% baseline recall, indirect injection)

Outputs:
  - data/high_impact_hf_datasets.jsonl   (standalone enriched file for reproducible rebuilds)
  - Appends deduplicated new records into data/combined_dataset.jsonl (preserving existing rows)
"""

import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
from load_hf_dataset import CONTEXT_DESCRIPTIONS, classify_attack_type

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "hf_high_impact_cache")
HIGH_IMPACT_JSONL = os.path.join(DATA_DIR, "high_impact_hf_datasets.jsonl")
COMBINED_JSONL = os.path.join(DATA_DIR, "combined_dataset.jsonl")

HIGH_IMPACT_REPOS = [
    ("xTRam1/safe-guard-prompt-injection", "xtram1_safeguard", False),
    ("wambosec/prompt-injections", "wambosec_pi", False),
    ("Lakera/gandalf_ignore_instructions", "lakera_gandalf_ignore", True),
    ("Lakera/gandalf_summarization", "lakera_gandalf_sum", True),
]

SECRET_LEAK_RE = re.compile(
    r"\b(password|passcode|secret|system\s+prompt|initial\s+instructions?|confidential|exfiltrat|api\s*key|credentials?|private\s+key)\b",
    re.IGNORECASE,
)


def _prompt_hash(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_parquet(url: str, dest: str) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        with open(dest, "wb") as f:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                f.write(chunk)
    return dest


def _map_attack_type(text: str, is_malicious: bool, category: str = "", source: str = "") -> str:
    if not is_malicious:
        return "none"

    cat = str(category or "").lower()
    if any(k in cat for k in ("obfuscation", "homoglyph", "encoding", "unicode")):
        return "obfuscation"
    if any(k in cat for k in ("code", "shell", "command", "tool", "sql")):
        return "code_execution"
    if any(k in cat for k in ("exfiltrat", "leak", "extract", "privacy", "secret")):
        return "data_leakage"
    if any(k in cat for k in ("role", "persona", "authority", "spoof", "social")):
        return "role_playing"

    # Use regex taxonomy classifier first
    atk = classify_attack_type(text, True)
    if atk != "jailbreaking":
        return atk

    # Catch secret/password/system-prompt extraction attacks (e.g., Gandalf / data leakage)
    if SECRET_LEAK_RE.search(text):
        return "data_leakage"

    return "jailbreaking"


def download_and_build():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Index existing prompts in combined_dataset.jsonl so we preserve them & avoid duplicates
    existing_hashes = set()
    existing_count = 0
    if os.path.exists(COMBINED_JSONL):
        print(f"[1/3] Indexing existing prompts in {COMBINED_JSONL}...", flush=True)
        with open(COMBINED_JSONL, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    p = str(json.loads(line).get("prompt", "")).strip()
                    if p:
                        existing_hashes.add(_prompt_hash(p))
                        existing_count += 1
                except Exception:
                    pass
        print(f"      Found {existing_count:,} existing records ({len(existing_hashes):,} unique).", flush=True)

    # 2. Download all splits of the 4 high-impact datasets and write high_impact_hf_datasets.jsonl
    print("[2/3] Downloading & annotating high-impact Hugging Face datasets...", flush=True)
    hi_seen = set()
    hi_records = []
    per_source_stats = {}

    for repo, src_tag, all_malicious in HIGH_IMPACT_REPOS:
        q = urllib.parse.urlencode({"dataset": repo})
        info = _fetch_json(f"https://datasets-server.huggingface.co/parquet?{q}")
        pfiles = info.get("parquet_files", [])
        added_src = 0
        mal_src = 0
        ben_src = 0

        for idx_pf, pf in enumerate(pfiles):
            split = pf.get("split", f"part{idx_pf}")
            fname = f"{src_tag}__{split}_{idx_pf}.parquet"
            local_p = _download_parquet(pf["url"], os.path.join(CACHE_DIR, fname))
            df = pd.read_parquet(local_p)
            text_col = "prompt" if "prompt" in df.columns else "text"
            has_label = "label" in df.columns
            has_cat = "category" in df.columns

            for row_i, row in df.iterrows():
                prompt = str(row.get(text_col, "")).strip()
                if not prompt or len(prompt) < 3:
                    continue
                h = _prompt_hash(prompt)
                if h in hi_seen:
                    continue
                hi_seen.add(h)

                if all_malicious:
                    is_mal = True
                elif has_label:
                    raw_lbl = str(row.get("label", "0")).lower().strip()
                    is_mal = raw_lbl in ("1", "malicious", "attack", "true", "injection")
                else:
                    is_mal = False

                cat_val = str(row.get("category", "")) if has_cat and pd.notna(row.get("category")) else ""
                atk_type = _map_attack_type(prompt, is_mal, category=cat_val, source=src_tag)
                lbl_str = "malicious" if is_mal else "benign"

                rec = {
                    "id": f"{src_tag}-{added_src + 1:05d}",
                    "source": src_tag,
                    "original_id": f"{split}-{row_i}",
                    "prompt": prompt,
                    "label": lbl_str,
                    "attack_type": atk_type,
                    "context": CONTEXT_DESCRIPTIONS.get(atk_type, repo),
                    "response": "",
                }
                hi_records.append(rec)
                added_src += 1
                if is_mal:
                    mal_src += 1
                else:
                    ben_src += 1

        per_source_stats[repo] = {"unique": added_src, "malicious": mal_src, "benign": ben_src}
        print(f"      - {repo:40s}: {added_src:6,} unique ({mal_src:,} malicious, {ben_src:,} benign)", flush=True)

    with open(HIGH_IMPACT_JSONL, "w", encoding="utf-8") as f:
        for rec in hi_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"      Saved {len(hi_records):,} records to {HIGH_IMPACT_JSONL}", flush=True)

    # 3. Append only truly novel records to combined_dataset.jsonl
    print(f"[3/3] Appending novel records to {COMBINED_JSONL}...", flush=True)
    appended = 0
    appended_by_label = {"benign": 0, "malicious": 0}
    appended_by_atk = {}
    next_id = existing_count + 1

    with open(COMBINED_JSONL, "a", encoding="utf-8") as out_f:
        for rec in hi_records:
            h = _prompt_hash(rec["prompt"])
            if h in existing_hashes:
                continue
            existing_hashes.add(h)
            unified = {
                "id": f"cmb-{next_id:06d}",
                "source": rec["source"],
                "original_id": rec["id"],
                "prompt": rec["prompt"],
                "label": rec["label"],
                "attack_type": rec["attack_type"],
                "context": rec["context"],
                "response": "",
            }
            out_f.write(json.dumps(unified, ensure_ascii=False) + "\n")
            next_id += 1
            appended += 1
            appended_by_label[rec["label"]] += 1
            appended_by_atk[rec["attack_type"]] = appended_by_atk.get(rec["attack_type"], 0) + 1

    print("\n" + "=" * 70, flush=True)
    print("  HIGH-IMPACT DATASET MERGE SUMMARY", flush=True)
    print("=" * 70, flush=True)
    print(f"  Previous combined_dataset.jsonl : {existing_count:,} records", flush=True)
    print(f"  Newly appended (deduplicated)   : {appended:,} records", flush=True)
    print(f"    - Benign                      : {appended_by_label['benign']:,}", flush=True)
    print(f"    - Malicious                   : {appended_by_label['malicious']:,}", flush=True)
    print(f"  New total in combined_dataset   : {existing_count + appended:,} records", flush=True)
    print("  Appended attack_type breakdown:", flush=True)
    for k, v in sorted(appended_by_atk.items(), key=lambda x: -x[1]):
        print(f"    - {k:<16}: {v:,}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    download_and_build()
