"""CLIP zero-shot quality filter: keep images that look like mascot/character art.

Rule-based title filters cannot separate mascots from diagrams, heraldry, maps
and worksheets that Commons also labels as SVG drawings. This module scores
each image against a set of positive ("mascot/character illustration") and
negative ("diagram, heraldry, map, photo, ...") text prompts with CLIP
(openai/clip-vit-base-patch32, MIT). It runs on CPU.

Two steps so thresholds can be tuned without re-scoring:
    python -m mascot_lora.clip_filter score  --dataset build/dataset --scores build/clip_scores.jsonl
    python -m mascot_lora.clip_filter filter --dataset build/dataset --scores build/clip_scores.jsonl \
        --out build/dataset_filtered --threshold 0.6
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CLIP_MODEL = "openai/clip-vit-base-patch32"

POSITIVE_PROMPTS = [
    "a cartoon mascot character",
    "a cute animal character illustration",
    "a friendly mascot illustration",
    "a colorful cartoon creature with a face",
    "a chibi character drawing",
]
NEGATIVE_PROMPTS = [
    "a diagram or chart",
    "a map",
    "a coat of arms or heraldic shield",
    "a text worksheet or table",
    "a photograph of a real object",
    "a logo or emblem",
    "a technical drawing or schematic",
    "a military uniform or camouflage pattern",
    "a bar graph or infographic",
    "a scientific illustration of an anatomy or skeleton",
]


def score_images(paths: list[Path], batch_size: int = 32) -> list[float]:
    """Return P(mascot/character) per image, using softmax over positive+negative prompts."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_MODEL).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    prompts = POSITIVE_PROMPTS + NEGATIVE_PROMPTS
    with torch.no_grad():
        text = processor(text=prompts, return_tensors="pt", padding=True)
        text_emb = model.get_text_features(**text)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            images = [Image.open(p).convert("RGB") for p in chunk]
            inputs = processor(images=images, return_tensors="pt")
            img_emb = model.get_image_features(**inputs)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            logits = 100.0 * img_emb @ text_emb.T
            probs = logits.softmax(dim=-1)
            pos_mass = probs[:, : len(POSITIVE_PROMPTS)].sum(dim=-1)
            scores.extend(float(x) for x in pos_mass)
            print(f"[clip] scored {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    return scores


def cmd_score(dataset: Path, scores_path: Path, batch_size: int) -> None:
    rows = [json.loads(l) for l in (dataset / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    paths = [dataset / r["file_name"] for r in rows]
    scores = score_images(paths, batch_size)
    with scores_path.open("w", encoding="utf-8") as fh:
        for r, s in zip(rows, scores):
            fh.write(json.dumps({"file_name": r["file_name"], "p_character": round(s, 6)}) + "\n")
    print(f"[clip] wrote {len(scores)} scores to {scores_path}")


def cmd_filter(dataset: Path, scores_path: Path, out: Path, threshold: float) -> None:
    scores = {
        json.loads(l)["file_name"]: json.loads(l)["p_character"]
        for l in scores_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    keep = {f for f, s in scores.items() if s >= threshold}
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    for f in keep:
        shutil.copy2(dataset / f, out / f)

    def filter_jsonl(name: str) -> list[dict]:
        rows = [json.loads(l) for l in (dataset / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = [r for r in rows if r["file_name"] in keep]
        with (out / name).open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return kept

    meta = filter_jsonl("metadata.jsonl")
    filter_jsonl("attribution.jsonl")
    info = json.loads((dataset / "dataset_info.json").read_text(encoding="utf-8"))
    info["num_images"] = len(meta)
    info["clip_threshold"] = threshold
    info["clip_rejected"] = len(scores) - len(keep)
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[clip] threshold {threshold}: kept {len(keep)} / {len(scores)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--dataset", type=Path, required=True)
    s.add_argument("--scores", type=Path, required=True)
    s.add_argument("--batch-size", type=int, default=32)
    f = sub.add_parser("filter")
    f.add_argument("--dataset", type=Path, required=True)
    f.add_argument("--scores", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args(argv)
    if args.cmd == "score":
        cmd_score(args.dataset, args.scores, args.batch_size)
    else:
        cmd_filter(args.dataset, args.scores, args.out, args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
