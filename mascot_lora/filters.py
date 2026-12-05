"""Content filters applied to Commons candidates before download.

These are deliberately conservative: it is better to collect fewer, cleaner,
clearly-illustrative images than to train on political caricatures, historic
propaganda, sports-team logos/mascots (trademark-heavy) or photographs.
"""

from __future__ import annotations

import re

from .commons import Candidate

# Must be a vector drawing, or a bitmap whose title/description explicitly
# says it is an illustration/artwork. Plain "cartoon" bitmaps are excluded
# because historic political cartoons use that word heavily.
_BITMAP_ILLUSTRATION = re.compile(
    r"illustrat|digital art|artwork|chibi|anime|vector|drawing|painting",
    re.IGNORECASE,
)

EXCLUDE_PATTERN = re.compile(
    r"caricature|propaganda|politic|election|newspaper|magazine|published|satir|"
    r"racis|negro|slur|nazi|soviet|war\b|president|minister|\bparty\b|"
    r"\bmap\b|\bflag\b|coat of arms|\blogo|emblem|\bseal\b|\bicon\b|diagram|\bchart\b|"
    r"\bteam\b|\bclub\b|\bfc\b|football|soccer|hockey|basketball|baseball|cricket|"
    r"olympic|world cup|\bwwc\b|league|trademark|\bsign\b|\bstamp\b|\bcoin\b|banknote",
    re.IGNORECASE,
)


def is_illustration(candidate: Candidate) -> bool:
    if candidate.mediatype == "DRAWING":
        return True
    return bool(_BITMAP_ILLUSTRATION.search(f"{candidate.title} {candidate.description}"))


def is_excluded_subject(candidate: Candidate) -> bool:
    return bool(EXCLUDE_PATTERN.search(f"{candidate.title} {candidate.description}"))
