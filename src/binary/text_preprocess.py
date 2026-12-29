"""Label-independent canonicalization and passage-level forensic indicators."""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from src.counterfactual.aligner import segment_sentences
from src.counterfactual.text_sanitize import (
    detect_corrupt_record_reason,
    normalize_surface_typography,
    strip_markdown_artifacts,
)

MAX_WORDS = 208
CONTROL = re.compile(r"[\r\n\t\u00a0\u200b\ufeff\u23ce]+")
PREFIX = re.compile(
    r"^(?:sure,\s*)?(?:here is|dưới đây là (?:đoạn văn|phiên bản))\b"
    r"(?:[^.:!?]{0,100}:)?\s*|^sure,\s*",
    re.IGNORECASE,
)
LINK = re.compile(r"(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.\w+", re.IGNORECASE)
CITATION = re.compile(r"\[\s*\d+(?:\s*[-,;]\s*(?:tr\.|p\.)?\s*\d+)*\s*\]", re.IGNORECASE)
PROMPT_DOMAIN_LEADIN = re.compile(
    r"^(?:trong\s+(?:(?:lĩnh vực|chuyên ngành|ngành|bối cảnh|khuôn khổ|phạm vi)\s+)?"
    r"(?:[^,.:;]{0,45}?\s+)?)?"
    r"khoa học máy tính và công nghệ thông tin"
    r"(?:\s+hiện nay|\s+ngày nay)?\s*[,;:]\s*",
    re.IGNORECASE,
)
BEFORE = re.compile(r"\s+([,.;:!?])")
AFTER = re.compile(r"([,;!?])(?=[^\W\d_])")
DOT = re.compile(r"(?:(?i:\b(v\.v))|\b(\w+)|(?<!\w))\.(?=[^\W\d_])")
ABBREVIATIONS = {"tp", "ts", "pgs", "ths", "ks", "cn", "vd", "v.v", "stt"}
ARTIFACTS = {
    "curly_quotes": re.compile("[“”‘’]"),
    "em_or_en_dash": re.compile("[—–]"),
    "has_newline": re.compile(r"[\r\n]"),
    "ellipsis": re.compile(r"…|\.{3,}"),
    "bracket_citation": CITATION,
    "url_or_email": LINK,
    "space_before_punct": BEFORE,
    "prompt_domain_leadin": PROMPT_DOMAIN_LEADIN,
}


def _needs_space(match):
    token = match[1] or match[2] or ""
    return (
        match.string[match.end()].isupper()
        and token.lower() not in ABBREVIATIONS
        and not (len(token) == 1 and token.isupper())
    )


def _remove_link(match):
    # A greedy URL match can absorb a closing parenthesis and a sentence boundary.
    value = match[0]
    core = value.rstrip('.,;:!?)"')
    return " " + value[len(core) :]


def indicators(text):
    flags = {k: int(bool(regex.search(text))) for k, regex in ARTIFACTS.items()}
    flags["missing_space_after_punct"] = int(
        bool(AFTER.search(text)) or any(map(_needs_space, DOT.finditer(text)))
    )
    flags["non_NFC_unicode"] = int(not unicodedata.is_normalized("NFC", text))
    flags["gt_208_words"] = int(len(text.split()) > MAX_WORDS)
    return flags


@lru_cache(maxsize=4096)
def word_segment(text):
    try:
        from pyvi import ViTokenizer
    except ImportError as exc:
        raise RuntimeError("text_wseg requires PyVi. Run python -m pip install pyvi") from exc
    return ViTokenizer.tokenize(text)


@dataclass(frozen=True)
class Passage:
    text: str
    text_wseg: str
    sentence_count: int
    events: tuple[str, ...]


def preprocess(text: str) -> Passage:
    """Empty output denotes a drop. The last event then identifies its reason."""
    events = []
    text = CONTROL.sub(" ", unicodedata.normalize("NFC", text or ""))
    text = strip_markdown_artifacts(text.replace("```", " "))
    text, removed = PREFIX.subn("", text)
    if removed:
        events.append("meta_prefix")
    reason = detect_corrupt_record_reason(text)
    if reason == "bot_prefix":
        # The legacy detector also flags valid academic openings. Check the rest.
        reason = detect_corrupt_record_reason("X " + text)
    if reason:
        return Passage("", "", 0, (*events, reason))
    text = normalize_surface_typography(text)
    leadin_match = PROMPT_DOMAIN_LEADIN.match(text)
    if leadin_match:
        rest = text[leadin_match.end() :].lstrip()
        if rest:
            first_word = rest.split(None, 1)[0]
            if rest[0].islower() and not any(ch.isupper() for ch in first_word[1:]):
                rest = rest[0].upper() + rest[1:]
            text = rest
            events.append("prompt_domain_leadin")
    text = CITATION.sub(" ", LINK.sub(_remove_link, text)).replace("_", " ")
    text = re.sub(r"\(\s*\)", " ", text)
    text = text.replace("…", "...")
    text = re.sub(r",\s*\.{3,}$", ".", text.rstrip())
    text = re.sub(r",\s*\.{3,}", ", ", text)
    text = BEFORE.sub(r"\1", text)
    text = re.sub(
        r"\.{2,}\s*",
        lambda m: ". " if m.end() == len(text) or text[m.end()].isupper() else " ",
        text,
    )
    text = re.sub(r"[,;:]\.", ".", BEFORE.sub(r"\1", text))
    text = AFTER.sub(r"\1 ", text)
    text = DOT.sub(lambda m: m[0] + (" " if _needs_space(m) else ""), text)
    text = " ".join(text.split())
    if not any(ch.isalnum() for ch in text):
        return Passage("", "", 0, (*events, "empty_text"))
    if text[-1].isalnum() or text.endswith(")"):
        text += "."
        events.append("terminal_period")
    elif text.endswith((":", ";", ",")):
        events.append("terminal_exception")

    sentences = segment_sentences(text)
    if len(text.split()) > MAX_WORDS:
        kept, count = [], 0
        for sentence in sentences:
            count += len(sentence.split())
            if count > MAX_WORDS:
                break
            kept.append(sentence)
        if len(kept) < 2:
            return Passage("", "", 0, (*events, "fewer_than_two_fit"))
        sentences = kept
        text = " ".join(kept)
        events.append("length_trim")
    elif len(sentences) < 2:
        events.append("short_sentence_exception")
    segmented = word_segment(text)
    if not segmented.strip():
        return Passage("", "", 0, (*events, "empty_segmentation"))
    return Passage(text, segmented, len(sentences), tuple(events))
