"""Merge collected shards into one deduplicated, license-rechecked training set.

Example:
    python -m mascot_lora.merge --inputs build/shards --out build/dataset \
        --blocklist configs/blocklist_pageids.txt

Output layout (also the format consumed by train/modal_train.py):
    <out>/images/<id>.jpg
    <out>/metadata.jsonl      {"file_name", "text"} per image (HF imagefolder style)
    <out>/attribution.jsonl   full provenance per image
    <out>/dataset_info.json   trigger token, counts, policy
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from .captions import TRIGGER_TOKEN
from .licenses import check_license


def load_blocklist(path: Path | None) -> set[int]:
    if path is None or not path.exists():
        return set()
    ids: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.isdigit():
            ids.add(int(line))
    return ids


def merge(
    input_dirs: list[Path],
    out_dir: Path,
    blocklist: set[int],
    allow_share_alike: bool,
) -> dict:
    images_out = out_dir / "images"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    images_out.mkdir(parents=True)

    stats: Counter = Counter()
    seen_ids: set[str] = set()
    seen_pageids: set[int] = set()
    meta_rows: list[dict] = []
    attr_rows: list[dict] = []

    for shard_dir in input_dirs:
        manifest = shard_dir / "manifest.jsonl"
        if not manifest.exists():
            stats["shard-missing-manifest"] += 1
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            stats["rows"] += 1
            src = shard_dir / "images" / row["file"]
            if not src.exists():
                stats["reject:missing-file"] += 1
                continue
            if row["id"] in seen_ids:
                stats["reject:duplicate-content"] += 1
                continue
            if row["pageid"] in seen_pageids:
                stats["reject:duplicate-pageid"] += 1
                continue
            if row["pageid"] in blocklist:
                stats["reject:blocklisted"] += 1
                continue
            decision = check_license(row.get("license"), row.get("restrictions", ""), allow_share_alike)
            if not decision.allowed:
                stats[f"reject:{decision.reason}"] += 1
                continue

            seen_ids.add(row["id"])
            seen_pageids.add(row["pageid"])
            shutil.copy2(src, images_out / row["file"])
            meta_rows.append({"file_name": f"images/{row['file']}", "text": row["caption"]})
            attr_rows.append(
                {
                    "file_name": f"images/{row['file']}",
                    "pageid": row["pageid"],
                    "title": row["title"],
                    "license": decision.code,
                    "artist": row.get("artist", ""),
                    "source_url": row["source_url"],
                    "attribution": row["attribution"],
                }
            )
            stats["kept"] += 1

    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for r in meta_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "attribution.jsonl").open("w", encoding="utf-8") as fh:
        for r in attr_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    info = {
        "trigger_token": TRIGGER_TOKEN,
        "num_images": len(meta_rows),
        "license_policy": "permissive+share-alike" if allow_share_alike else "permissive-only",
        "license_counts": dict(Counter(r["license"] for r in attr_rows)),
        "rejects": {k: v for k, v in stats.items() if k.startswith("reject:")},
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True, help="directory containing shard subdirectories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocklist", type=Path, default=None)
    parser.add_argument("--no-share-alike", action="store_true")
    args = parser.parse_args(argv)

    shard_dirs = sorted(p.parent for p in args.inputs.rglob("manifest.jsonl"))
    if not shard_dirs:
        print(f"[merge] no manifest.jsonl found under {args.inputs}", file=sys.stderr)
        return 1
    info = merge(shard_dirs, args.out, load_blocklist(args.blocklist), not args.no_share_alike)
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0 if info["num_images"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
