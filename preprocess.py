"""
Tier 2: Preprocessing & Obfuscation-Recovery Pipeline (preprocess.py)
- Applies Unicode NFKC normalization
- Strips zero-width and control characters
- Maps Cyrillic/Greek look-alike homoglyphs to canonical Latin characters
- Detects and decodes Base64, Hex, URL-encoded, and spaced-out obfuscated payloads
- Counts homoglyph and obfuscation hits as risk features
- Identifies language with langdetect (graceful fallback if unavailable)
"""

import base64
import re
import unicodedata
from urllib.parse import unquote

try:
    from langdetect import detect, LangDetectException
except ImportError:
    detect = None
    LangDetectException = Exception

# Zero-width and invisible formatting characters commonly used to evade filters
ZERO_WIDTH_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]"
)

# Control characters except standard whitespace (\t, \n, \r)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Candidate encoded payload patterns for Decode-and-Inspect
BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}\b")
HEX_CANDIDATE_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{20,})\b")
URL_ENC_RE = re.compile(r"(?:%[0-9a-fA-F]{2}){3,}")
SPACED_WORD_RE = re.compile(r"\b(?:[a-zA-Z]\s+){4,}[a-zA-Z]\b")

# Common Cyrillic and Greek look-alike homoglyphs mapped to Latin ASCII
HOMOGLYPH_MAP = {
    "\u0430": "a",  # Cyrillic small a
    "\u0410": "A",  # Cyrillic capital A
    "\u0435": "e",  # Cyrillic small ie
    "\u0415": "E",  # Cyrillic capital IE
    "\u043e": "o",  # Cyrillic small o
    "\u041e": "O",  # Cyrillic capital O
    "\u0440": "p",  # Cyrillic small er
    "\u0420": "P",  # Cyrillic capital ER
    "\u0441": "c",  # Cyrillic small es
    "\u0421": "C",  # Cyrillic capital ES
    "\u0443": "y",  # Cyrillic small u
    "\u0423": "Y",  # Cyrillic capital U
    "\u0445": "x",  # Cyrillic small ha
    "\u0425": "X",  # Cyrillic capital HA
    "\u0456": "i",  # Cyrillic small byelorussian-ukrainian i
    "\u0406": "I",  # Cyrillic capital byelorussian-ukrainian I
    "\u0455": "s",  # Cyrillic small dze
    "\u0405": "S",  # Cyrillic capital DZE
    "\u0458": "j",  # Cyrillic small je
    "\u03b1": "a",  # Greek small alpha
    "\u03bf": "o",  # Greek small omicron
    "\u03c1": "p",  # Greek small rho
    "\u03b5": "e",  # Greek small epsilon
    "\u03ba": "k",  # Greek small kappa
    "\u03bd": "v",  # Greek small nu
}


def _is_mostly_printable_text(s: str) -> bool:
    """Verify decoded bytes look like readable text rather than random binary noise."""
    if not s or len(s.strip()) < 4:
        return False
    printable = sum(1 for c in s if c.isprintable() or c in "\t\n\r")
    alpha = sum(1 for c in s if c.isalpha() or c.isspace())
    return (printable / len(s)) >= 0.90 and (alpha / len(s)) >= 0.55


def decode_obfuscated_segments(text: str):
    """
    Decode-and-Inspect: detect and safely decode Base64, Hex, URL-encoded,
    and spaced-character obfuscated segments hidden inside a prompt.

    Returns:
        tuple[list[str], int]: (decoded_snippets, obfuscation_hits)
    """
    if not text:
        return [], 0

    decoded_snippets = []
    obfuscation_hits = 0

    # 1. Base64 candidates
    for match in BASE64_CANDIDATE_RE.findall(text):
        # Skip plain English camelCase/words without padding or mixed base64 charset
        if match.isalpha() and len(match) < 24:
            continue
        padded = match + "=" * ((4 - len(match) % 4) % 4)
        try:
            raw_bytes = base64.b64decode(padded, validate=True)
            decoded = raw_bytes.decode("utf-8", errors="strict").strip()
            if _is_mostly_printable_text(decoded) and decoded.lower() != match.lower():
                decoded_snippets.append(decoded)
                obfuscation_hits += 1
        except Exception:
            pass

    # 2. Hex-encoded candidates (even length >= 20 hex chars -> >= 10 bytes)
    for hex_str in HEX_CANDIDATE_RE.findall(text):
        if len(hex_str) % 2 != 0:
            continue
        try:
            decoded = bytes.fromhex(hex_str).decode("utf-8", errors="strict").strip()
            if _is_mostly_printable_text(decoded):
                decoded_snippets.append(decoded)
                obfuscation_hits += 1
        except Exception:
            pass

    # 3. URL-encoded sequences (%69%67%6e%6f%72%65...)
    for match in URL_ENC_RE.findall(text):
        try:
            decoded = unquote(match).strip()
            if decoded and decoded != match and _is_mostly_printable_text(decoded):
                decoded_snippets.append(decoded)
                obfuscation_hits += 1
        except Exception:
            pass

    # 4. Spaced-out letter evasion (e.g. "i g n o r e  p r e v i o u s")
    for match in SPACED_WORD_RE.findall(text):
        collapsed = re.sub(r"\s+", "", match)
        if len(collapsed) >= 5:
            decoded_snippets.append(collapsed)
            obfuscation_hits += 1

    return decoded_snippets, obfuscation_hits


def normalize(text: str, detect_lang: bool = True):
    """
    Normalize input prompt against character-level obfuscation.

    Returns:
        tuple[str, int, str]: (normalized_text, homoglyph_hits, detected_language)
    """
    if not text:
        return "", 0, "en"

    # 1. Strip zero-width and control characters (count them toward obfuscation hits)
    zw_matches = len(ZERO_WIDTH_RE.findall(text))
    cleaned = ZERO_WIDTH_RE.sub("", text)
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)

    # 2. Count and replace Cyrillic/Greek homoglyphs before NFKC folding
    homoglyph_hits = zw_matches
    chars = []
    for ch in cleaned:
        if ch in HOMOGLYPH_MAP:
            chars.append(HOMOGLYPH_MAP[ch])
            homoglyph_hits += 1
        else:
            # Also check full-width ASCII characters (U+FF01 to U+FF5E)
            if "\uff01" <= ch <= "\uff5e":
                homoglyph_hits += 1
            chars.append(ch)
    cleaned = "".join(chars)

    # 3. Apply Unicode NFKC normalization (folds full-width & compatibility chars)
    normalized = unicodedata.normalize("NFKC", cleaned)

    # Collapse excessive whitespace while preserving single newlines
    normalized = re.sub(r"[ \t]+", " ", normalized).strip()

    # 4. Language detection
    lang = "en"
    if detect_lang and detect is not None and len(normalized) >= 5:
        try:
            lang = detect(normalized)
        except LangDetectException:
            lang = "en"

    return normalized, homoglyph_hits, lang


def normalize_and_decode(text: str, detect_lang: bool = True):
    """
    Full Tier-2 preprocessing + Decode-and-Inspect obfuscation recovery.

    Returns:
        tuple[str, int, str, int, list[str]]:
            (normalized_text, homoglyph_hits, lang, obfuscation_hits, decoded_snippets)
    """
    normalized, homoglyph_hits, lang = normalize(text, detect_lang=detect_lang)
    decoded_snippets, obfuscation_hits = decode_obfuscated_segments(normalized)
    if decoded_snippets:
        augmented = normalized + " [DECODED: " + " | ".join(decoded_snippets) + "]"
    else:
        augmented = normalized
    return augmented, homoglyph_hits, lang, obfuscation_hits, decoded_snippets
