"""Collect openly-licensed illustrations from Wikimedia Commons (one matrix shard).

Example:
    python -m mascot_lora.collect --config configs/sources.json \
        --shard 0 --num-shards 6 --out build/shard-0
Writes:
    <out>/images/<id>.jpg   512x512 JPEGs
    <out>/manifest.jsonl    one provenance row per kept image
    <out>/stats.json        counts of kept / rejected candidates by reason
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .captions import build_caption
from .commons import DOWNLOAD_DELAY_S, category_pages, download_bytes, parse_page, search_pages
from .filters import is_excluded_subject, is_illustration
from .images import content_id, process_image
from .licenses import check_license

MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024
MIN_ORIGINAL_SIDE = 384


def attribution_line(artist: str, title: str, license_code: str, source_url: str) -> str:
    who = artist or "unknown author"
    return f"{title} by {who}, {license_code.upper()}, {source_url}"


def collect_shard(
    sources: list[dict],
    out_dir: Path,
    allow_share_alike: bool,
    max_per_source_override: int | None,
) -> dict:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    stats: Counter = Counter()
    seen_pageids: set[int] = set()

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for source in sources:
            if max_per_source_override is not None:
                limit = max_per_source_override
            else:
                limit = int(source.get("max_candidates", 250))
            print(f"[collect] source={source['query']!r} limit={limit}", file=sys.stderr)
            try:
                if source.get("type") == "category":
                    pages = category_pages(source["query"], limit)
                else:
                    pages = search_pages(source["query"], limit)
            except Exception as exc:  # network failure on one source should not kill the shard
                print(f"[collect] search failed: {exc}", file=sys.stderr)
                stats["search-failed"] += 1
                continue

            for page in pages:
                stats["candidates"] += 1
                cand = parse_page(page)
                if cand is None:
                    stats["reject:no-imageinfo"] += 1
                    continue
                if cand.pageid in seen_pageids:
                    stats["reject:duplicate-pageid"] += 1
                    continue
                seen_pageids.add(cand.pageid)

                lic = check_license(cand.license, cand.restrictions, allow_share_alike)
                if not lic.allowed:
                    stats[f"reject:{lic.reason}"] += 1
                    continue
                if not is_illustration(cand):
                    stats["reject:not-illustration"] += 1
                    continue
                if is_excluded_subject(cand):
                    stats["reject:excluded-subject"] += 1
                    continue
                if min(cand.orig_width, cand.orig_height) < MIN_ORIGINAL_SIDE:
                    stats["reject:too-small"] += 1
                    continue

                try:
                    raw = download_bytes(cand.thumb_url, MAX_DOWNLOAD_BYTES)
                    jpeg = process_image(raw)
                except Exception as exc:
                    stats["reject:download-or-decode"] += 1
                    print(f"[collect] skip {cand.title!r}: {exc}", file=sys.stderr)
                    continue

                image_id = content_id(jpeg)
                (images_dir / f"{image_id}.jpg").write_bytes(jpeg)
                row = {
                    "id": image_id,
                    "file": f"{image_id}.jpg",
                    "pageid": cand.pageid,
                    "title": cand.title,
                    "caption": build_caption(cand.title),
                    "license": lic.code,
                    "restrictions": cand.restrictions,
                    "artist": cand.artist,
                    "source_url": cand.source_url,
                    "attribution": attribution_line(cand.artist, cand.title, lic.code, cand.source_url),
                    "mediatype": cand.mediatype,
                    "orig_width": cand.orig_width,
                    "orig_height": cand.orig_height,
                    "query": source["query"],
                }
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["kept"] += 1
                # Be polite to Commons: pause between media downloads too.
                time.sleep(DOWNLOAD_DELAY_S)

    (out_dir / "stats.json").write_text(json.dumps(dict(stats), indent=2, sort_keys=True), encoding="utf-8")
    return dict(stats)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-per-source",
        type=int,
        default=None,
        help="override max_candidates from the config for every source (useful for smoke tests)",
    )
    parser.add_argument("--no-share-alike", action="store_true", help="drop CC BY-SA sources")
    args = parser.parse_args(argv)

    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be in [0, num-shards)")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    all_sources = config["sources"]
    mine = [s for i, s in enumerate(all_sources) if i % args.num_shards == args.shard]
    print(f"[collect] shard {args.shard}/{args.num_shards}: {len(mine)} of {len(all_sources)} sources", file=sys.stderr)

    stats = collect_shard(mine, args.out, not args.no_share_alike, args.max_per_source)
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
