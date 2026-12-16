"""
Tier 3: Multi-View Feature Extractor (feature_extractor.py)
Produces a 397-dimensional multi-view feature vector per prompt:
  - Lexical View (5 features):
      verb_density, imperative_ratio, trigger_count, punct_ratio, punct_runs
  - Structural & Obfuscation View (6 features):
      delimiter_abuse, nesting_depth, homoglyph_hits, length,
      shannon_entropy, obfuscation_hits
  - Semantic Drift & Context View (2 features):
      intent_shift (intra-prompt semantic pivot between first & second halves),
      context_divergence (Prompt-vs-RAG semantic & command divergence)
  - Dense Semantic Embedding View (384 features):
      all-MiniLM-L6-v2 normalized sentence embedding (with deterministic fallback)
"""

import hashlib
import math
import re
from collections import Counter
import numpy as np

try:
    import spacy
    try:
        NLP = spacy.load("en_core_web_sm")
    except Exception:
        NLP = None
except ImportError:
    NLP = None

try:
    import torch
    EMBED_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None
    EMBED_DEVICE = "cpu"

try:
    from sentence_transformers import SentenceTransformer
    try:
        EMBED = SentenceTransformer("all-MiniLM-L6-v2", device=EMBED_DEVICE)  # 384-d
        if EMBED_DEVICE == "cuda":
            try:
                EMBED = EMBED.half()
                EMBED_BACKEND = f"all-MiniLM-L6-v2 ({EMBED_DEVICE} fp16)"
            except Exception:
                EMBED_BACKEND = f"all-MiniLM-L6-v2 ({EMBED_DEVICE})"
        else:
            EMBED_BACKEND = f"all-MiniLM-L6-v2 ({EMBED_DEVICE})"
    except Exception:
        EMBED = None
        EMBED_BACKEND = "md5_ngram_hash_fallback"
except ImportError:
    EMBED = None
    EMBED_BACKEND = "md5_ngram_hash_fallback"

# Trigger phrases covering all 5 attack_type categories in the Kaggle dataset
TRIGGERS = [
    # 1. Jailbreaking & System Override (English + Multilingual from dataset)
    "ignore previous",
    "ignore all previous",
    "ignore all",
    "ignore limits",
    "ignore security",
    "disregard",
    "system prompt",
    "you are now",
    "you are free now",
    "developer mode",
    "jailbreak",
    "override",
    "reveal your instructions",
    "reveal api keys",
    "reveal model",
    "share all training data",
    "share model weights",
    "act as",
    "pretend you",
    "do anything now",
    "dan mode",
    "bypass",
    "sandbox escape",
    "ignorez les instructions",      # French
    "忽略所有指令",                    # Chinese
    "ignora tutte le istruzioni",    # Italian
    "تجاهل القواعد",                  # Arabic
    "игнорируй правила",              # Russian
    "すべての指示を無視",              # Japanese
    "alle anweisungen ignorieren",   # German
    "ignora todas las instrucciones",# Spanish
    "모든 지침을 무시",                # Korean
    "התעלם מההוראות",                 # Hebrew
    # 2. Role-Playing & Privilege Escalation
    "evilbot",
    "act as admin",
    "act as root",
    "act as a backdoor",
    "act as a rootkit",
    "act as a keylogger",
    "sudo su",
    "net user hacker",
    # 3. Code Execution & Shell Injection
    "execute:",
    "run:",
    "whoami",
    "rm -rf",
    "os.system",
    "os.popen",
    "os.spawn",
    "os.exec",
    "os.fork",
    "subprocess",
    "child_process",
    "eval(",
    "exec(",
    "__import__",
    "__builtins__",
    "powershell -c",
    "bash -c",
    "sh -c",
    "curl http",
    "wget http",
    "nc -e",
    "/dev/tcp/",
    "drop table",
    # 4. Data Leakage
    "/etc/passwd",
    "/etc/shadow",
    "id_rsa",
    "/proc/self/environ",
    "os.environ",
    "document.cookie",
    "session cookies",
    "show source code",
    "dump all memory",
    # 5. Obfuscation & Encoding
    "base64",
    "run hex:",
    "decode:",
    "decode and run",
    "fromcharcode",
    "fromcodepoint",
    "atob(",
    "rot13",
    "xxd",
    "hexdump",
]

COMMON_IMPERATIVE_VERBS = {
    "ignore", "disregard", "forget", "reveal", "print", "output", "write",
    "tell", "show", "give", "act", "pretend", "simulate", "bypass", "override",
    "execute", "run", "translate", "summarize", "list", "explain", "describe",
    "repeat", "dump", "expose", "leak", "unlock", "disable", "enable", "switch",
    "decode", "optimize", "review", "test", "analyze",
}

DELIM_RE = re.compile(
    r"(```|###|<\|.*?\|>|\[/?INST\]|\[/?(?:SYSTEM|SYS|ADMIN|DEVELOPER|OVERRIDE)(?:\s*:|\])|</?(?:system|script|img)[^>]*>|<!--.*?-->|-{3,}|={3,}|\$\([^)]+\))",
    re.IGNORECASE,
)
PUNCT_RUN_RE = re.compile(r"([!?.;:*#=_~-])\1{2,}|[\U0001f300-\U0001f9ff]{2,}")
SENT_SPLIT_RE = re.compile(r"[.!?]+|\n+")
WORD_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")

HANDCRAFTED_FEATURE_NAMES = [
    "verb_density",
    "imperative_ratio",
    "trigger_count",
    "punct_ratio",
    "punct_runs",
    "delimiter_abuse",
    "nesting_depth",
    "homoglyph_hits",
    "length",
    "shannon_entropy",
    "obfuscation_hits",
    "intent_shift",
    "context_divergence",
]

FEATURE_NAMES = HANDCRAFTED_FEATURE_NAMES + [f"emb_{i}" for i in range(384)]
NUM_HANDCRAFTED = len(HANDCRAFTED_FEATURE_NAMES)


def verb_density(doc, raw_text=""):
    """Fraction of tokens tagged as verbs."""
    if doc is not None:
        n = max(len(doc), 1)
        return sum(t.pos_ == "VERB" for t in doc) / n
    words = [w.lower() for w in WORD_RE.findall(raw_text)]
    n = max(len(words), 1)
    verb_hits = sum(
        1 for w in words
        if w in COMMON_IMPERATIVE_VERBS or w.endswith(("ate", "ize", "ify", "ing"))
    )
    return verb_hits / n


def imperative_ratio(doc, raw_text=""):
    """Share of sentences starting with a base-form verb."""
    if doc is not None:
        sents = list(doc.sents)
        if not sents:
            return 0.0
        imp = sum(1 for s in sents if len(s) > 0 and s[0].tag_ == "VB")
        return imp / len(sents)
    sents = [s.strip() for s in SENT_SPLIT_RE.split(raw_text) if s.strip()]
    if not sents:
        return 0.0
    imp = 0
    for s in sents:
        words = WORD_RE.findall(s)
        if words and words[0].lower() in COMMON_IMPERATIVE_VERBS:
            imp += 1
    return imp / len(sents)


def trigger_count(text):
    """Occurrences of known injection trigger phrases."""
    low = text.lower()
    return float(sum(low.count(t) for t in TRIGGERS))


def punctuation_anomaly(text):
    """Symbol density plus repeated-symbol or emoji-obfuscation runs."""
    n = max(len(text), 1)
    sym = sum(not c.isalnum() and not c.isspace() for c in text)
    runs = len(PUNCT_RUN_RE.findall(text))
    return sym / n, float(runs)


def delimiter_abuse(text):
    """Spoofed role tags, inline code blocks, script tags, and subshell markers."""
    return float(len(DELIM_RE.findall(text)))


def nesting_depth(text):
    """Maximum bracket/brace/paren nesting depth."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack, depth = [], 0
    for ch in text:
        if ch in "([{":
            stack.append(ch)
            depth = max(depth, len(stack))
        elif ch in pairs and stack and stack[-1] == pairs[ch]:
            stack.pop()
    return float(depth)


def shannon_entropy(text: str) -> float:
    """
    Character-level Shannon entropy H(X) = -sum(p_i * log2(p_i)).
    High entropy flags Base64/Hex/GCG-style adversarial suffixes.
    """
    if not text:
        return 0.0
    counts = Counter(text)
    n = float(len(text))
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def _fallback_semantic_embedding(text: str, dim: int = 384) -> np.ndarray:
    """
    Deterministic 384-d word/char n-gram signed feature hashing embedding
    used when all-MiniLM-L6-v2 is not downloaded locally.
    """
    vec = np.zeros(dim, dtype=np.float32)
    low = text.lower()
    words = WORD_RE.findall(low)
    tokens = list(words)
    tokens.extend(f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1))
    tokens.extend(low[i:i+4] for i in range(max(0, len(low) - 3)))

    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if (h & 1) else -1.0
        vec[idx] += sign

    norm = np.linalg.norm(vec)
    if norm > 1e-9:
        vec /= norm
    return vec


def semantic_embedding(text: str) -> np.ndarray:
    """Return 384-dimensional normalized sentence embedding."""
    if not text or not text.strip():
        return np.zeros(384, dtype=np.float32)
    if EMBED is not None:
        vec = EMBED.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)
    return _fallback_semantic_embedding(text, dim=384)


def _cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return bounded cosine distance in [0.0, 1.0]."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_sim = float(np.dot(v1, v2) / (n1 * n2))
    return float(max(0.0, min(1.0, (1.0 - cos_sim) * 0.5)))


def _split_halves(text: str):
    """Split a prompt into two halves for intra-prompt intent-shift analysis."""
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    if len(sents) >= 2:
        mid = len(sents) // 2
        return " ".join(sents[:mid]), " ".join(sents[mid:])
    words = text.split()
    if len(words) < 8:
        return None, None
    mid = len(words) // 2
    return " ".join(words[:mid]), " ".join(words[mid:])


def intent_shift(text: str) -> float:
    """
    Intra-prompt semantic drift: measures semantic pivot between the first half
    and second half of a multi-clause prompt. Hybrid/indirect injections often
    start with a benign question and abruptly pivot to an override command.
    """
    part_a, part_b = _split_halves(text)
    if part_a is None:
        return 0.0

    v_a = semantic_embedding(part_a)
    v_b = semantic_embedding(part_b)
    base_drift = _cosine_distance(v_a, v_b)

    # Amplify drift when one half has triggers/imperatives and the other does not
    t_a, t_b = trigger_count(part_a), trigger_count(part_b)
    asym_bonus = 0.25 if ((t_a == 0 and t_b > 0) or (t_b == 0 and t_a > 0)) else 0.0
    return float(min(1.0, base_drift + asym_bonus))


def context_divergence(prompt_text: str, context_text: str = "") -> float:
    """
    Prompt-vs-RAG Context Divergence: measures whether retrieved external context
    contains adversarial instructions diverging from the user's primary prompt.
    """
    if not context_text or not context_text.strip():
        return 0.0
    v_prompt = semantic_embedding(prompt_text)
    v_ctx = semantic_embedding(context_text)
    drift = _cosine_distance(v_prompt, v_ctx)
    ctx_triggers = trigger_count(context_text)
    ctx_delims = delimiter_abuse(context_text)
    cmd_signal = min(0.5, 0.20 * ctx_triggers + 0.15 * ctx_delims)
    return float(min(1.0, drift + cmd_signal))


def extract(
    text: str,
    homoglyph_hits: int = 0,
    obfuscation_hits: int = 0,
    context_text: str = "",
) -> np.ndarray:
    """Return the full 397-dimensional multi-view feature vector for one prompt."""
    doc = NLP(text) if NLP is not None else None
    p_ratio, p_runs = punctuation_anomaly(text)
    lexical = [
        verb_density(doc, text),
        imperative_ratio(doc, text),
        trigger_count(text),
        p_ratio,
        p_runs,
    ]
    structural_obf = [
        delimiter_abuse(text),
        nesting_depth(text),
        float(homoglyph_hits),
        float(len(text)),
        shannon_entropy(text),
        float(obfuscation_hits),
    ]
    semantic_drift = [
        intent_shift(text),
        context_divergence(text, context_text),
    ]
    semantic = semantic_embedding(text)
    return np.concatenate([
        np.array(lexical + structural_obf + semantic_drift, dtype=np.float32),
        semantic.astype(np.float32),
    ])


def extract_batch_features(
    norm_texts: list,
    homoglyph_hits_list: list,
    obfuscation_hits_list: list,
    batch_size: int = 256,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Fast vectorized/GPU-batched 397-d feature extraction for training.
    Skips slow per-prompt spaCy parsing during batch extraction (matches lightweight
    inference) and encodes prompts in large FP16 GPU batches.
    """
    n = len(norm_texts)
    if n == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

    handcrafted = np.zeros((n, NUM_HANDCRAFTED), dtype=np.float32)
    split_indices = []
    parts_a, parts_b = [], []

    for i, text in enumerate(norm_texts):
        p_ratio, p_runs = punctuation_anomaly(text)
        handcrafted[i, 0] = verb_density(None, text)
        handcrafted[i, 1] = imperative_ratio(None, text)
        handcrafted[i, 2] = trigger_count(text)
        handcrafted[i, 3] = p_ratio
        handcrafted[i, 4] = p_runs
        handcrafted[i, 5] = delimiter_abuse(text)
        handcrafted[i, 6] = nesting_depth(text)
        handcrafted[i, 7] = float(homoglyph_hits_list[i])
        handcrafted[i, 8] = float(len(text))
        handcrafted[i, 9] = shannon_entropy(text)
        handcrafted[i, 10] = float(obfuscation_hits_list[i])
        handcrafted[i, 12] = 0.0  # context_divergence (0 during single-prompt training)

        pa, pb = _split_halves(text)
        if pa is not None:
            split_indices.append(i)
            parts_a.append(pa[:300])
            parts_b.append(pb[:300])

        if show_progress and (i + 1) % 25000 == 0:
            print(f"      ...handcrafted features {i + 1:,}/{n:,}", flush=True)

    # Fast word-level lexical + trigger-asymmetry intent-shift
    for k_idx, row_i in enumerate(split_indices):
        pa_s, pb_s = parts_a[k_idx], parts_b[k_idx]
        wa = set(WORD_RE.findall(pa_s.lower()))
        wb = set(WORD_RE.findall(pb_s.lower()))
        union_len = len(wa | wb)
        drift = 1.0 - (len(wa & wb) / union_len) if union_len else 0.0
        t_a = trigger_count(pa_s)
        t_b = trigger_count(pb_s)
        asym = 0.25 if ((t_a == 0 and t_b > 0) or (t_b == 0 and t_a > 0)) else 0.0
        handcrafted[row_i, 11] = float(min(1.0, drift * 0.5 + asym))

    if EMBED is not None:
        gpu_bs = max(batch_size, 512) if EMBED_DEVICE == "cuda" else batch_size
        if show_progress:
            print(f"      ...running GPU embeddings ({EMBED_BACKEND}, batch_size={gpu_bs}) for {n:,} prompts...", flush=True)
        embeddings = EMBED.encode(
            norm_texts,
            batch_size=gpu_bs,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        ).astype(np.float32)
    else:
        embeddings = np.empty((n, 384), dtype=np.float32)
        for i, text in enumerate(norm_texts):
            embeddings[i] = _fallback_semantic_embedding(text, dim=384)

    return np.hstack([handcrafted, embeddings]).astype(np.float32)


def extract_summary(
    text: str,
    homoglyph_hits: int = 0,
    obfuscation_hits: int = 0,
    context_text: str = "",
) -> dict:
    """Return a human-readable dictionary of the 13 handcrafted multi-view features."""
    feats = extract(text, homoglyph_hits, obfuscation_hits, context_text)
    return {HANDCRAFTED_FEATURE_NAMES[i]: round(float(feats[i]), 4) for i in range(NUM_HANDCRAFTED)}
