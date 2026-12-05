"""Minimal Wikimedia Commons API client (standard library only)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html import unescape

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "mascot-illustration-lora/0.1 (open-data dataset collector)"
IIPROPS = "url|size|mime|mediatype|extmetadata"
THUMB_WIDTH = 768
REQUEST_DELAY_S = 0.5
DOWNLOAD_DELAY_S = 2.0  # pause after each thumbnail download; keeps aggregate load modest
MAX_RETRIES = 7

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def strip_html(value: str | None) -> str:
    text = _TAG_RE.sub(" ", value or "")
    return _SPACE_RE.sub(" ", unescape(text)).strip()


@dataclass(frozen=True)
class Candidate:
    pageid: int
    title: str
    thumb_url: str
    orig_width: int
    orig_height: int
    mime: str
    mediatype: str
    license: str
    restrictions: str
    artist: str
    description: str
    source_url: str


def parse_page(page: dict) -> Candidate | None:
    """Turn one API page (formatversion=2) into a Candidate, or None if unusable."""
    if "missing" in page or "pageid" not in page:
        return None
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    meta = info.get("extmetadata") or {}

    def field(key: str) -> str:
        return strip_html((meta.get(key) or {}).get("value", ""))

    thumb = info.get("thumburl") or info.get("url")
    if not thumb:
        return None
    pageid = int(page["pageid"])
    return Candidate(
        pageid=pageid,
        title=page.get("title", ""),
        thumb_url=thumb,
        orig_width=int(info.get("width") or 0),
        orig_height=int(info.get("height") or 0),
        mime=info.get("mime", ""),
        mediatype=info.get("mediatype", ""),
        license=field("License"),
        restrictions=field("Restrictions"),
        artist=field("Artist"),
        description=field("ImageDescription"),
        source_url=info.get("descriptionurl") or f"https://commons.wikimedia.org/?curid={pageid}",
    )


def _get_json(params: dict) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2", "maxlag": "5"})
    request = urllib.request.Request(f"{API_URL}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                raise
        except urllib.error.URLError:
            if attempt == MAX_RETRIES - 1:
                raise
        time.sleep(min(60, 2 ** (attempt + 2)))
    raise RuntimeError("unreachable")


def search_pages(search_text: str, max_results: int) -> list[dict]:
    """Return up to max_results file pages (with imageinfo) matching a Commons search."""
    base = {
        "action": "query",
        "generator": "search",
        "gsrsearch": search_text,
        "gsrnamespace": "6",
        "gsrlimit": "50",
        "prop": "imageinfo",
        "iiprop": IIPROPS,
        "iiurlwidth": str(THUMB_WIDTH),
    }
    pages: list[dict] = []
    cont: dict = {}
    while len(pages) < max_results:
        data = _get_json({**base, **cont})
        pages.extend(data.get("query", {}).get("pages", []))
        if "continue" not in data:
            break
        cont = data["continue"]
        time.sleep(REQUEST_DELAY_S)
    return pages[:max_results]


def category_pages(category: str, max_results: int) -> list[dict]:
    """Return up to max_results file pages (with imageinfo) directly in a Commons category."""
    base = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": "50",
        "prop": "imageinfo",
        "iiprop": IIPROPS,
        "iiurlwidth": str(THUMB_WIDTH),
    }
    pages: list[dict] = []
    cont: dict = {}
    while len(pages) < max_results:
        data = _get_json({**base, **cont})
        pages.extend(data.get("query", {}).get("pages", []))
        if "continue" not in data:
            break
        cont = data["continue"]
        time.sleep(REQUEST_DELAY_S)
    return pages[:max_results]


def download_bytes(url: str, max_bytes: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=120) as resp:
                data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError("file-too-large")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                raise
        time.sleep(min(60, 2 ** (attempt + 2)))
    raise RuntimeError("unreachable")
