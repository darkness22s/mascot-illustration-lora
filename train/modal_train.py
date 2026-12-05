"""LoRA fine-tuning + sample generation on a single Modal GPU (T4 by default).

Local entrypoint (needs Modal credentials: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET):

    modal run train/modal_train.py --dataset-dir build/dataset --out-dir build/model

Cost guards (all deliberate; the budget here is $1 of Modal credit):
  * --time-budget-min stops the training loop on wall-clock time (default 18 min,
    roughly $0.18 of a T4 at Modal's list price).
  * The Modal function itself has a hard 40 minute timeout.
  * Sampling is 4 images x 30 steps, a few seconds of GPU time.
  * Only a small LoRA is trained; the base UNet/VAE/text encoder stay frozen.

Training recipe: precompute VAE latents (with horizontal-flip augmentation) and
CLIP text embeddings once, free the encoders, then train rank-r LoRA adapters on
the UNet attention projections with epsilon/v-prediction MSE loss and fp16
autocast. 10% of steps use the empty caption so classifier-free guidance works.
"""

from __future__ import annotations

import json
import pathlib
import time

import modal

APP_NAME = "mascot-illustration-lora"
VOLUME_NAME = "mascot-illustration-lora-data"
REMOTE_ROOT = "/vol"
GPU = "T4"
DEFAULT_BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # CreativeML OpenRAIL-M
DEFAULT_PROMPTS = [
    "{t} illustration of a friendly mascot character waving, flat colors, white background",
    "{t} illustration of a cute animal mascot, full body, simple shapes",
    "{t} illustration of a robot mascot holding a sign, clean lines",
    "{t} illustration of a cheerful chibi character, bright palette",
]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1",
    "diffusers==0.31.0",
    "transformers==4.46.3",
    "accelerate==1.1.1",
    "peft==0.13.2",
    "safetensors==0.4.5",
    "Pillow==10.4.0",
    "numpy<2",
)


@app.function(image=image, gpu=GPU, volumes={REMOTE_ROOT: volume}, timeout=40 * 60)
def train_and_sample(
    run_name: str,
    dataset_remote: str,
    base_model: str,
    max_steps: int,
    time_budget_s: float,
    rank: int,
    lr: float,
    batch_size: int,
    resolution: int,
    seed: int,
    trigger: str,
    prompts: list[str],
) -> dict:
    import io
    import random

    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from PIL import Image
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer

    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda"
    dtype = torch.float16
    ds_root = pathlib.Path(REMOTE_ROOT) / dataset_remote.lstrip("/")
    run_dir = pathlib.Path(REMOTE_ROOT) / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.append(msg)

    rows = [json.loads(line) for line in (ds_root / "metadata.jsonl").read_text().splitlines() if line.strip()]
    say(f"[train] {len(rows)} images from {ds_root}")

    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", torch_dtype=dtype).to(device)
    scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    @torch.no_grad()
    def encode_text(captions: list[str]) -> torch.Tensor:
        ids = tokenizer(
            captions,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        return text_encoder(ids)[0].to("cpu", dtype)

    @torch.no_grad()
    def encode_pixels(pil: Image.Image) -> torch.Tensor:
        arr = torch.from_numpy(np.asarray(pil, dtype="float32") / 127.5 - 1.0)
        x = arr.permute(2, 0, 1).unsqueeze(0).to(device, dtype)
        return (vae.encode(x).latent_dist.mean * vae.config.scaling_factor)[0].to("cpu", dtype)

    # Precompute latents (original + horizontal flip) and caption embeddings once.
    empty_embed = encode_text([""])[0]
    latents: list[torch.Tensor] = []
    embeds: list[torch.Tensor] = []
    for row in rows:
        pil = Image.open(ds_root / row["file_name"]).convert("RGB")
        if pil.size != (resolution, resolution):
            pil = pil.resize((resolution, resolution), Image.LANCZOS)
        flipped = pil.transpose(Image.FLIP_LEFT_RIGHT)
        text_embed = encode_text([row["text"]])[0]
        for variant in (pil, flipped):
            latents.append(encode_pixels(variant))
            embeds.append(text_embed)
    say(f"[train] precomputed {len(latents)} latent/text pairs")

    del vae, text_encoder
    torch.cuda.empty_cache()

    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", torch_dtype=dtype).to(device)
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # LoRA weights in fp32, base stays fp16
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")
    unet.train()

    n = len(latents)
    start = time.time()
    step = 0
    running = 0.0
    while step < max_steps and (time.time() - start) < time_budget_s:
        idx = random.choices(range(n), k=batch_size)
        lat = torch.stack([latents[i] for i in idx]).to(device, dtype)
        emb = torch.stack(
            [empty_embed if random.random() < 0.1 else embeds[i] for i in idx]
        ).to(device, dtype)
        noise = torch.randn_like(lat)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
        noisy = scheduler.add_noise(lat, noise, t)
        target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(lat, noise, t)

        for g in optimizer.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 50)  # short warmup
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, emb).sample
        loss = F.mse_loss(pred.float(), target.float())

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        running += loss.item()
        if step % 50 == 0:
            say(f"[train] step {step} loss {running / 50:.4f} elapsed {time.time() - start:.0f}s")
            running = 0.0

    elapsed = time.time() - start
    say(f"[train] finished {step} steps in {elapsed:.0f}s (budget {time_budget_s:.0f}s, max_steps {max_steps})")

    unet_lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(run_dir), unet_lora_layers=unet_lora, safe_serialization=True
    )
    lora_path = run_dir / "pytorch_lora_weights.safetensors"
    lora_bytes = lora_path.read_bytes()
    volume.commit()

    del unet, optimizer, latents, embeds
    torch.cuda.empty_cache()

    pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=dtype).to(device)
    pipe.load_lora_weights(str(run_dir))
    pipe.set_progress_bar_config(disable=True)
    samples = []
    for i, prompt in enumerate(prompts):
        gen = torch.Generator(device=device).manual_seed(seed + i)
        img = pipe(
            prompt,
            num_inference_steps=30,
            guidance_scale=7.0,
            height=resolution,
            width=resolution,
            generator=gen,
        ).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        samples.append({"prompt": prompt, "png": buf.getvalue()})
    say(f"[sample] generated {len(samples)} samples")

    return {
        "lora": lora_bytes,
        "samples": samples,
        "steps": step,
        "train_seconds": elapsed,
        "log": log,
        "num_images": len(rows),
        "base_model": base_model,
        "rank": rank,
        "lr": lr,
        "batch_size": batch_size,
        "resolution": resolution,
        "seed": seed,
        "trigger": trigger,
    }


@app.local_entrypoint()
def main(
    dataset_dir: str = "build/dataset",
    out_dir: str = "build/model",
    run_name: str = "",
    base_model: str = DEFAULT_BASE_MODEL,
    max_steps: int = 1500,
    time_budget_min: float = 18.0,
    rank: int = 16,
    lr: float = 1e-4,
    batch_size: int = 2,
    resolution: int = 512,
    seed: int = 42,
    min_images: int = 60,
):
    local_ds = pathlib.Path(dataset_dir)
    meta = local_ds / "metadata.jsonl"
    if not meta.exists():
        raise SystemExit(f"missing {meta}; run `python -m mascot_lora.merge` first")
    n_rows = sum(1 for line in meta.read_text().splitlines() if line.strip())
    if n_rows < min_images:
        raise SystemExit(f"only {n_rows} images (< {min_images}); refusing to spend GPU time")

    info_path = local_ds / "dataset_info.json"
    trigger = json.loads(info_path.read_text())["trigger_token"] if info_path.exists() else "mascotillu"
    run_name = run_name or time.strftime("run-%Y%m%d-%H%M%S")
    dataset_remote = f"/datasets/{run_name}"

    print(f"[local] uploading {n_rows} images to volume {VOLUME_NAME} at {dataset_remote}")
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(local_ds), dataset_remote)

    prompts = [p.format(t=trigger) for p in DEFAULT_PROMPTS]
    result = train_and_sample.remote(
        run_name=run_name,
        dataset_remote=dataset_remote,
        base_model=base_model,
        max_steps=max_steps,
        time_budget_s=time_budget_min * 60.0,
        rank=rank,
        lr=lr,
        batch_size=batch_size,
        resolution=resolution,
        seed=seed,
        trigger=trigger,
        prompts=prompts,
    )

    out = pathlib.Path(out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "pytorch_lora_weights.safetensors").write_bytes(result["lora"])
    for i, sample in enumerate(result["samples"]):
        (out / "samples" / f"sample_{i:02d}.png").write_bytes(sample["png"])
    summary = {k: v for k, v in result.items() if k not in ("lora", "samples")}
    summary["prompts"] = [s["prompt"] for s in result["samples"]]
    summary["run_name"] = run_name
    (out / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[local] wrote LoRA ({len(result['lora'])} bytes) and {len(result['samples'])} samples to {out}")
