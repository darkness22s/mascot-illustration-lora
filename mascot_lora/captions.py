"""Caption generation. Captions start with a rare trigger token used at inference."""

from __future__ import annotations

import re

TRIGGER_TOKEN = "mascotillu"

_EXT_RE = re.compile(r"\.(jpe?g|png|svg|gif|webp|tiff?)$", re.IGNORECASE)
_PAREN_NUM_RE = re.compile(r"\(\s*\d+\s*\)")
_LONG_NUM_RE = re.compile(r"\b\d{3,}\b")
_NON_WORD_RE = re.compile(r"[^a-z' -]+")
_FILLER = frozenset({"file", "image", "commons", "wikimedia", "svg", "png", "jpg", "jpeg", "a", "an", "the"})


def subject_from_title(title: str) -> str:
    text = re.sub(r"^File:", "", title, flags=re.IGNORECASE).strip()
    text = _EXT_RE.sub("", text)
    text = text.replace("_", " ")
    text = _PAREN_NUM_RE.sub(" ", text)
    text = _LONG_NUM_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text.lower())
    words = [w for w in text.split() if w not in _FILLER and len(w) > 1]
    return " ".join(words[:12])


def build_caption(title: str) -> str:
    subject = subject_from_title(title)
    if not subject:
        subject = "a mascot character"
    return f"{TRIGGER_TOKEN} illustration of {subject}"
