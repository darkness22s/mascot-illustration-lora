# mascot-illustration-lora

A small, reproducible pipeline for training a **LoRA** that makes mascot and character illustrations on top of an open Stable Diffusion 1.5 base model. The training data is openly licensed images from Wikimedia Commons. Collection runs in parallel on GitHub Actions. Training runs on a single GPU through [Modal](https://modal.com).

This is a small project. Read the limitations below before you expect much from it.

## How it works

```
GitHub Actions (manual dispatch)
  plan ──► collect × 6 matrix shards  (Commons search → license + subject filters → 512×512 JPEG)
             │
             ▼
           merge  (dedupe by content hash and page ID, blocklist, license re-check, captions)
             │
             ▼
           train  (checks for Modal secrets; skips with a warning if absent)
             │
             ▼
           modal run train/modal_train.py   → T4 GPU: precompute latents, LoRA training, 4 samples
             │
             ▼
           artifact: lora-model (pytorch_lora_weights.safetensors, samples, run.json)
```

Captions are generated from Commons titles, prefixed with the trigger token `mascotillu`. Use that token in prompts.

## Repository layout

| Path | Purpose |
|---|---|
| `mascot_lora/collect.py` | Collects one shard of Commons results. Stdlib HTTP, Pillow processing. |
| `mascot_lora/merge.py` | Merges shards, dedupes, applies the blocklist, writes `metadata.jsonl` and `attribution.jsonl`. |
| `mascot_lora/licenses.py`, `filters.py` | Strict license allowlist and subject filters. |
| `mascot_lora/captions.py` | Trigger token and caption construction. |
| `mascot_lora/generate.py` | Local inference with the trained LoRA (CUDA). |
| `train/modal_train.py` | Modal app: precompute, LoRA training with a time budget, samples. |
| `configs/sources.json` | Commons search queries; distributed round-robin across shards. |
| `configs/blocklist_pageids.txt` | Reviewed exclusions. |
| `.github/workflows/collect-and-train.yml` | The pipeline above. |
| `docs/LICENSING.md` | Provenance and license details. Read before distributing anything. |
| `tests/` | Offline unit tests (`pytest`). |

## Quick start

### Run the tests (no network or GPU needed)

```bash
pip install -r requirements-dev.txt
pytest
```

### Collect and merge locally

```bash
pip install -r requirements-collect.txt
python -m mascot_lora.collect --config configs/sources.json --shard 0 --num-shards 6 --out build/shard-0 --max-per-source 30
python -m mascot_lora.merge --inputs build/shards --out build/dataset --blocklist configs/blocklist_pageids.txt
```

### Train on Modal (costs Modal credit)

```bash
pip install "modal>=1.0,<2"
modal token new            # one-time, opens a browser, or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
modal run train/modal_train.py --dataset-dir build/dataset --out-dir build/model
```

### Generate (local NVIDIA GPU)

```bash
pip install torch diffusers transformers accelerate peft
python -m mascot_lora.generate --lora build/model --prompt "mascotillu illustration of a happy fox mascot" --out fox.png
```

## Running it on GitHub Actions

1. Create the repository (or push this one) to GitHub.
2. Optional, for GPU training: in **Settings → Secrets and variables → Actions**, add repository secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. Create the token with `modal token new` or in the Modal dashboard.
3. Go to **Actions → collect-and-train → Run workflow**. Adjust the inputs if needed:
   - `shards` (default 6): parallel collection jobs.
   - `allow_share_alike` (default true): set false for a permissive-only build.
   - `run_training` (default true): set false to collect and merge only.
   - `max_steps` (default 1500) and `time_budget_min` (default 18): training limits.

If the Modal secrets are missing, the `train` job logs a warning and skips training. The collect and merge jobs still produce the dataset artifact.

## Budget and cost

- Modal bills per second of GPU time. This project's defaults are chosen for about **$0.20 to $0.30 per run** on a T4, including the sample generation. Check Modal's current price list before you rely on the figure.
- The training loop stops on the wall-clock `time_budget_min` (default 18 min), and the Modal function has a hard 40 min timeout.
- GitHub-hosted Actions runners are CPU-only and free for public repositories. The GPU work happens on Modal, not on Actions.
- Each run uses a few hundred Commons requests. Be polite: keep the `REQUEST_DELAY_S` pause, and do not dispatch the workflow in a loop.

## Model and training choices

- **Base:** `stable-diffusion-v1-5/stable-diffusion-v1-5` (CreativeML OpenRAIL-M). It is a reasonable default for LoRA on a T4 at 512 px. `segmind/tiny-sd` is a smaller alternative: pass `--base-model segmind/tiny-sd` to `modal_train.py` and `generate.py`.
- **LoRA:** rank 16, on the UNet attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`). The text encoder and VAE are frozen.
- **Precision:** fp16 base weights with fp32 LoRA parameters and autocast on the T4.
- **Augmentation:** horizontal flip, precomputed. 10% of steps train on the empty caption, which keeps classifier-free guidance usable.

## Limitations (please read)

- **Dataset size and quality are the main constraint.** Commons has a fair number of openly licensed illustrations, but clean mascot or character art is a small slice of it. Expect a few hundred images, not thousands. A model trained on that will drift toward whatever styles are in the set.
- **No automated captioning.** Captions come from file titles. Good titles give good captions. Poor titles give poor captions. A captioner model would help but costs more GPU time.
- **Center crop to 512×512** loses the edges of wide images. There is no aspect bucketing.
- **Single-GPU, single-run training.** There is no hyperparameter search and no validation set. The sample images are a sanity check, not a benchmark.
- **Licenses come from Commons metadata**, and we cannot verify them independently. See `docs/LICENSING.md`.
- **Trademarks and likeness** are not fully filtered. Review the data before you release a model.
- **Base-model license**, CreativeML OpenRAIL-M, carries use restrictions into the LoRA.

## Contributing

Issues and pull requests are welcome. Keep the license allowlist strict. Add blocklist entries with the page ID and a reason.

## License

Code: MIT (see `LICENSE`). Data and weights have their own terms. See `docs/LICENSING.md`.
