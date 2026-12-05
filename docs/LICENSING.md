# Licensing and provenance

This project has three separate licensing layers. Read all three before reusing anything.

| Layer | What it covers | License |
|---|---|---|
| Code | Everything in `mascot_lora/`, `train/`, `tests/`, `.github/`, `configs/` | MIT (see `LICENSE`) |
| Training data | Images downloaded by `mascot_lora/collect.py` from Wikimedia Commons | Per image, see `attribution.jsonl` in each dataset build. Only CC0, public domain, CC BY and (by default) CC BY-SA. |
| Base model | `stable-diffusion-v1-5/stable-diffusion-v1-5` (or `segmind/tiny-sd` if selected) | CreativeML OpenRAIL-M |

## 1. Training data

**Source:** Wikimedia Commons, via the public MediaWiki API.

**Allowlist** (`mascot_lora/licenses.py`), matched against Commons' machine-readable `License` field:

- Always allowed: `cc0`, `pd`, `pd-old*`, `pd-art`, `pd-self`, `pd-user`, `pd-us`, `cc-by-{1.0,2.0,2.5,3.0,4.0}`
- Allowed by default, disabled with `--no-share-alike` / workflow input `allow_share_alike=false`: `cc-by-sa-{1.0,2.0,2.5,3.0,4.0}`
- Rejected: any NC, ND, GFDL-only, fair-use, unknown or missing license code, and any file with a non-empty `Restrictions` field (such as "trademarked").

**Subject filters** (`mascot_lora/filters.py`) reject political caricatures, historical propaganda, sports-team marks, logos, flags, emblems, maps, diagrams, and photographs. A bitmap is kept only if its title or description says it is an illustration, artwork, digital art, chibi, anime, vector, drawing or painting. Vector drawings (`mediatype=DRAWING`) are kept without that check.

**Manual review:** `configs/blocklist_pageids.txt` lists Commons page IDs removed after review. It starts with one known sports-team mascot that the keyword filter missed. Add to it when you find problems.

**Attribution:** every kept image has a row in `attribution.jsonl` with the Commons title, artist (HTML stripped), license code, and source URL. Each image's attribution line is `title by artist, LICENSE, source_url`.

**Limits, stated plainly:**

- Commons license metadata is supplied by uploaders and is not verified by us. A file can be mislabelled. The blocklist and the `Restrictions` check are the only guards.
- Trademark is not copyright. A CC-licensed picture of a real company's mascot is still trademarked. The filters reduce this risk but do not remove it. Do not use the model to generate marks you do not have rights to.
- Images are not checked for people, likeness, or hateful content beyond the keyword filters.

## 2. Model weights

- The LoRA is a derivative of the base model. The **CreativeML OpenRAIL-M** use restrictions of the base model carry over to the LoRA weights. Read the license text before distributing or using the weights.
- If the dataset includes CC BY-SA images, the share-alike obligation may apply to the derived LoRA. This is a legal question we have not resolved. For a clean permissive-only build, run with `allow_share_alike=false` (or `--no-share-alike`).
- CC BY images require attribution. Distribute `attribution.jsonl` (or `ATTRIBUTION.md` generated from it) with any model release.

This document is engineering provenance, not legal advice.
