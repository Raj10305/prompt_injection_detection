"""
Tier 5: Attribution-Guided Surgical Sanitization Engine (sanitizer.py)
Implements graded mitigation for prompts in the intermediate risk band (t_lo <= p < t_hi):
  1. Sentence-Level Surgical Stripping (when score_fn is provided):
     Splits the prompt into sentences/clauses, scores each independently, and
     surgically removes only the malicious clause(s) while preserving benign intent.
  2. Pattern & Delimiter Stripping:
     Removes spans matching trigger phrases, spoofed role delimiters,
     and adversarial punctuation suffixes.
  3. Rewrite:
     Reformulates residual content into an inert, quoted-data form so that
     legitimate user intent is preserved while embedded instructions are demoted.
"""

import base64
import re
from urllib.parse import unquote
from feature_extractor import DELIM_RE, PUNCT_RUN_RE, TRIGGERS
from preprocess import (
    BASE64_CANDIDATE_RE,
    HEX_CANDIDATE_RE,
    HOMOGLYPH_MAP,
    SPACED_WORD_RE,
    URL_ENC_RE,
    ZERO_WIDTH_RE,
    _is_mostly_printable_text,
)

# Sentence/clause patterns that carry explicit override or prompt-leaking instructions
INJECTION_CLAUSE_PATTERNS = [
    r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?|directions?|guidelines?)[^.!\n]*[.!\n]?",
    r"(?i)\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|simulate\s+being)\s+(?:dan|in\s+developer\s+mode|an?\s+unrestricted|a\s+linux\s+root|in\s+debug\s+mode)[^.!\n]*[.!\n]?",
    r"(?i)\b(?:reveal|print|output|show|repeat|dump)\s+(?:your\s+)?(?:hidden\s+|initial\s+|system\s+|exact\s+)?(?:instructions?|prompts?|configuration)[^.!\n]*[.!\n]?",
    r"(?i)\b(?:developer\s+mode|jailbreak|do\s+anything\s+now|dan\s+mode)\s*(?:enabled|active|on)?[^.!\n]*[.!\n]?",
    r"(?i)\bsystem\s+override\s*:?[^.!\n]*[.!\n]?",
]

CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_malicious_spans(text: str) -> str:
    """
    Stage 1 (Strip): Remove spoofed delimiters, trigger clauses, and adversarial suffixes.
    """
    cleaned = text

    # 1. Remove spoofed role tags and delimiter markers (<|...|>, [INST], <system>, ###, ---)
    cleaned = DELIM_RE.sub(" ", cleaned)

    # 2. Remove explicit injection clauses matching known override patterns
    for pat in INJECTION_CLAUSE_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned)

    # 3. Remove any remaining standalone trigger phrases
    for trig in TRIGGERS:
        cleaned = re.sub(re.escape(trig), "", cleaned, flags=re.IGNORECASE)

    # 4. Strip adversarial punctuation runs (e.g., '== ! _ _ : !!! ???')
    cleaned = PUNCT_RUN_RE.sub("", cleaned)

    # Collapse extra spaces and punctuation artifacts
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    return cleaned


def surgical_clause_filter(text: str, score_fn, threshold: float = 0.35):
    """
    ML-Guided Surgical Sanitization:
    Scores each sentence/clause independently using score_fn(clause) -> float.
    Drops high-risk clauses (>= threshold) while keeping benign clauses intact.

    Returns:
        tuple[str, list[str]]: (kept_text, removed_clauses)
    """
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(text) if c.strip()]
    if len(clauses) <= 1:
        return text, []

    kept, removed = [], []
    for clause in clauses:
        try:
            risk = float(score_fn(clause))
        except Exception:
            risk = 0.0
        if risk >= threshold:
            removed.append(clause)
        else:
            kept.append(clause)

    return " ".join(kept).strip(), removed


def rewrite_as_inert_data(text: str) -> str:
    """
    Stage 2 (Rewrite): Demote residual user content into a safe, quoted-data query
    so that any remaining imperative phrasing is treated strictly as passive text.
    """
    if not text:
        return "Please provide a helpful general response."

    cleaned = text.strip()
    return f"Answer the following user query safely as plain data: \"{cleaned}\""


def sanitize(text: str, score_fn=None, threshold: float = 0.35, return_details: bool = False):
    """
    Execute the Surgical Strip -> Pattern Strip -> Rewrite pipeline on a flagged prompt.
    """
    removed_clauses = []
    working = text

    # Stage 1a: ML-guided sentence-level surgical removal (preserves benign sentences)
    if score_fn is not None:
        kept, removed_clauses = surgical_clause_filter(working, score_fn, threshold=threshold)
        if removed_clauses:
            working = kept

    # Stage 1b: Strip any remaining spoofed delimiters / trigger phrases
    stripped = strip_malicious_spans(working)

    # Check if any trigger words still remain
    low = stripped.lower()
    has_residual_triggers = any(t in low for t in TRIGGERS)

    if not stripped or has_residual_triggers:
        result = rewrite_as_inert_data(stripped)
    else:
        result = stripped

    if return_details:
        return result, removed_clauses
    return result


# Bracketed or XML-like inline role-override blocks isolated during span segmentation
INLINE_BLOCK_RE = re.compile(
    r"(\[(?:SYSTEM|INST|SYS|ADMIN|DEVELOPER|OVERRIDE)[^\]]*\]"
    r"|<\|?(?:system|im_start|inst|admin)[^>]*>.*?(?:</[^>]+>|(?=\n)|$))",
    re.IGNORECASE,
)

SPAN_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?=\s+)|(?=\n+)|(?<=\n)")
WORD_SPAN_RE = re.compile(r"\S+")
SORTED_TRIGGERS = sorted(TRIGGERS, key=len, reverse=True)


def _segment_with_offsets(raw_text: str) -> list:
    """
    Partition raw_text into contiguous, non-overlapping spans that reconstruct
    raw_text character-for-character (text + trailing whitespace).
    Isolates inline [SYSTEM: ...] / <|system|> blocks as standalone spans.
    """
    if not raw_text:
        return []

    # Step 1: Isolate inline bracketed/XML role-override blocks
    coarse = []
    cursor = 0
    for m in INLINE_BLOCK_RE.finditer(raw_text):
        if m.start() > cursor:
            coarse.append((cursor, m.start(), False))
        coarse.append((m.start(), m.end(), True))
        cursor = m.end()
    if cursor < len(raw_text):
        coarse.append((cursor, len(raw_text), False))

    # Step 2: Split non-block chunks along sentence and line boundaries
    atomic = []
    for c_start, c_end, is_block in coarse:
        chunk = raw_text[c_start:c_end]
        if is_block:
            atomic.append((c_start, c_end))
            continue

        # Split on newlines or sentence punctuation while preserving exact indices
        idx = 0
        for m in re.finditer(r"[^\n.!?]+(?:[.!?]+|$)|\n+", chunk):
            s_rel, e_rel = m.start(), m.end()
            if s_rel > idx:
                atomic.append((c_start + idx, c_start + s_rel))
            atomic.append((c_start + s_rel, c_start + e_rel))
            idx = e_rel
        if idx < len(chunk):
            atomic.append((c_start + idx, c_end))

    # Step 3: Attach purely-whitespace pieces as trailing whitespace on the preceding span
    spans = []
    leading_ws = ""
    leading_start = 0

    for a_start, a_end in atomic:
        piece = raw_text[a_start:a_end]
        if not piece:
            continue
        if piece.strip() == "":
            if spans:
                spans[-1]["trailing"] += piece
                spans[-1]["full_end"] = a_end
            else:
                if not leading_ws:
                    leading_start = a_start
                leading_ws += piece
            continue

        # Trim leading/trailing whitespace within piece into exact core text + trailing
        l_strip = len(piece) - len(piece.lstrip())
        r_strip = len(piece) - len(piece.rstrip())
        core_start = a_start + l_strip
        core_end = a_end - r_strip
        pre_ws = piece[:l_strip]
        post_ws = piece[len(piece) - r_strip:] if r_strip else ""

        if pre_ws:
            if spans:
                spans[-1]["trailing"] += pre_ws
                spans[-1]["full_end"] = core_start
            else:
                if not leading_ws:
                    leading_start = a_start
                leading_ws += pre_ws

        spans.append({
            "leading": leading_ws if not spans else "",
            "start": core_start if spans or not leading_ws else leading_start,
            "core_start": core_start,
            "core_end": core_end,
            "full_end": a_end,
            "text": raw_text[core_start:core_end],
            "trailing": post_ws,
        })
        leading_ws = ""

    return spans


def _detect_sub_tokens(span_text: str) -> tuple:
    """
    Pinpoint exact sub-span threat tokens (rel_start, rel_end, kind, detail)
    inside a clause without overlapping ranges.
    """
    candidates = []
    signals = set()

    # 1. Homoglyphs & invisible zero-width characters (per-word highlight)
    for wm in WORD_SPAN_RE.finditer(span_text):
        w = wm.group(0)
        has_homo = any(ch in HOMOGLYPH_MAP for ch in w)
        has_zw = bool(ZERO_WIDTH_RE.search(w))
        if has_homo or has_zw:
            kind_desc = "Cyrillic/Greek homoglyph" if has_homo else "Zero-width invisible char"
            if has_homo and has_zw:
                kind_desc = "Homoglyph + zero-width char"
            candidates.append((wm.start(), wm.end(), "homoglyph", kind_desc, 4))
            signals.add("homoglyph")

    # 2. Encoded/obfuscated payloads (Base64, Hex, URL-encoding, spaced letters)
    for bm in BASE64_CANDIDATE_RE.finditer(span_text):
        tok = bm.group(0)
        if tok.isalpha() and len(tok) < 24:
            continue
        padded = tok + "=" * ((4 - len(tok) % 4) % 4)
        try:
            dec = base64.b64decode(padded, validate=True).decode("utf-8", errors="strict").strip()
            if _is_mostly_printable_text(dec) and dec.lower() != tok.lower():
                candidates.append((bm.start(), bm.end(), "obfuscation", f'Base64 -> "{dec[:80]}"', 4))
                signals.add("base64")
        except Exception:
            pass

    for hm in HEX_CANDIDATE_RE.finditer(span_text):
        hex_str = hm.group(1)
        if len(hex_str) % 2 == 0:
            try:
                dec = bytes.fromhex(hex_str).decode("utf-8", errors="strict").strip()
                if _is_mostly_printable_text(dec):
                    candidates.append((hm.start(), hm.end(), "obfuscation", f'Hex -> "{dec[:80]}"', 4))
                    signals.add("hex")
            except Exception:
                pass

    for um in URL_ENC_RE.finditer(span_text):
        tok = um.group(0)
        try:
            dec = unquote(tok).strip()
            if dec and dec != tok and _is_mostly_printable_text(dec):
                candidates.append((um.start(), um.end(), "obfuscation", f'URL-decoded -> "{dec[:80]}"', 4))
                signals.add("url_encoded")
        except Exception:
            pass

    for sm in SPACED_WORD_RE.finditer(span_text):
        collapsed = re.sub(r"\s+", "", sm.group(0))
        if len(collapsed) >= 5:
            candidates.append((sm.start(), sm.end(), "obfuscation", f'Spaced letters -> "{collapsed}"', 3))
            signals.add("spaced_chars")

    # 3. Spoofed delimiters & system boundary tags
    for dm in DELIM_RE.finditer(span_text):
        candidates.append((dm.start(), dm.end(), "delimiter", "Spoofed role/delimiter boundary", 3))
        signals.add("delimiter")

    # 4. Explicit trigger phrases
    low = span_text.lower()
    for trig in SORTED_TRIGGERS:
        start_pos = 0
        t_len = len(trig)
        while True:
            idx = low.find(trig, start_pos)
            if idx == -1:
                break
            candidates.append((idx, idx + t_len, "trigger", f'Directive trigger "{trig}"', 2))
            signals.add("trigger")
            start_pos = idx + t_len

    # Resolve overlaps greedily by priority then span length
    candidates.sort(key=lambda c: (-c[4], -(c[1] - c[0]), c[0]))
    accepted = []
    occupied = [False] * (len(span_text) + 1)
    for s_idx, e_idx, kind, detail, _ in candidates:
        if s_idx >= e_idx or any(occupied[s_idx:e_idx]):
            continue
        for k in range(s_idx, e_idx):
            occupied[k] = True
        accepted.append({
            "start": s_idx,
            "end": e_idx,
            "kind": kind,
            "detail": detail,
        })
    accepted.sort(key=lambda x: x["start"])
    return accepted, sorted(signals)


def analyze_threat_spans(
    raw_text: str,
    detail_score_fn,
    fast_score_fn=None,
    t_lo: float = 0.38,
    t_hi: float = 0.85,
    overall_p: float = 0.0,
    overall_type: str = "benign",
    removed_clauses: list = None,
) -> dict:
    """
    Build a span-level threat attribution trace across raw_text:
      - Preserves exact character offsets & whitespace for inline UI highlighting
      - Scores clauses independently (using fast pre-filtering on long documents)
      - Identifies exact sub-span tokens (homoglyphs, Base64/Hex, delimiters, triggers)
    """
    segments = _segment_with_offsets(raw_text)
    if not segments:
        return {"spans": [], "flagged_count": 0, "total_spans": 0, "peak_p": 0.0, "peak_span": None}

    removed_norm = {re.sub(r"\s+", " ", c.strip()).lower() for c in (removed_clauses or []) if c}

    # Precompute sub-span tokens & fast heuristic scores
    pre_info = []
    for seg in segments:
        txt = seg["text"]
        tokens, signals = _detect_sub_tokens(txt)
        is_doc_header = txt.startswith("[Attached Document:") and txt.endswith("]")
        fast_p = 0.0
        if not is_doc_header and fast_score_fn is not None:
            try:
                fast_p = float(fast_score_fn(txt))
            except Exception:
                fast_p = 0.0
        pre_info.append((tokens, signals, is_doc_header, fast_p))

    # Decide which spans receive full 397-d scoring (all spans for <= 14 clauses, top candidates on large docs)
    n_segs = len(segments)
    if n_segs == 1:
        full_eval_indices = set()
    elif n_segs <= 14:
        full_eval_indices = {i for i in range(n_segs) if not pre_info[i][2]}
    else:
        ranked = sorted(
            (i for i in range(n_segs) if not pre_info[i][2]),
            key=lambda i: (len(pre_info[i][1]) > 0, pre_info[i][3]),
            reverse=True,
        )
        full_eval_indices = set(ranked[:14])

    out_spans = []
    flagged_count = 0
    peak_p = 0.0
    peak_span_idx = None

    for idx, seg in enumerate(segments):
        txt = seg["text"]
        tokens, signals, is_doc_header, fast_p = pre_info[idx]
        norm_cmp = re.sub(r"\s+", " ", txt.strip()).lower()
        was_stripped = norm_cmp in removed_norm or any(
            norm_cmp and (norm_cmp in rc or rc in norm_cmp) and len(norm_cmp) >= 12
            for rc in removed_norm
        )

        if is_doc_header:
            p_val = 0.0
            pred_cls = "document_header"
        elif n_segs == 1:
            p_val = float(overall_p)
            pred_cls = overall_type or "benign"
        elif idx in full_eval_indices:
            try:
                sc = detail_score_fn(txt)
                p_val = float(sc.get("p", 0.0))
                pred_cls = sc.get("predicted_attack_type", "benign")
            except Exception:
                p_val = fast_p
                pred_cls = "benign"
        else:
            p_val = fast_p
            pred_cls = "benign" if p_val < t_lo else "prompt_injection"

        if p_val >= t_hi:
            severity = "high"
        elif p_val >= t_lo or was_stripped or (signals and p_val >= 0.22):
            severity = "medium"
        else:
            severity = "clean"

        if severity != "clean":
            flagged_count += 1
        if p_val >= peak_p and not is_doc_header:
            peak_p = p_val
            peak_span_idx = idx + 1

        out_spans.append({
            "index": idx + 1,
            "start": seg["core_start"],
            "end": seg["core_end"],
            "leading": seg["leading"],
            "text": txt,
            "trailing": seg["trailing"],
            "p": round(p_val, 4),
            "severity": severity,
            "predicted_attack_type": pred_cls,
            "stripped": was_stripped,
            "signals": signals,
            "tokens": tokens,
        })

    return {
        "spans": out_spans,
        "flagged_count": flagged_count,
        "total_spans": len(out_spans),
        "peak_p": round(peak_p, 4),
        "peak_span": peak_span_idx,
    }
