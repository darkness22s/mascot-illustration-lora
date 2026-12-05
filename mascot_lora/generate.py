"""Generate an illustration with the trained LoRA on a local CUDA GPU.

Example:
    python -m mascot_lora.generate --lora build/model \
        --prompt "mascotillu illustration of a happy fox mascot" --out fox.png

Requires: torch (CUDA), diffusers, transformers, accelerate, peft.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .captions import TRIGGER_TOKEN

DEFAULT_BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def generate(lora_dir: Path, prompt: str, out: Path, base_model: str, steps: int, guidance: float, seed: int) -> None:
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=torch.float16).to("cuda")
    pipe.load_lora_weights(str(lora_dir))
    pipe.set_progress_bar_config(disable=True)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    image = pipe(prompt, num_inference_steps=steps, guidance_scale=guidance, generator=gen).images[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lora", type=Path, required=True, help="directory containing pytorch_lora_weights.safetensors")
    parser.add_argument("--prompt", default=f"{TRIGGER_TOKEN} illustration of a friendly mascot character")
    parser.add_argument("--out", type=Path, default=Path("sample.png"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    generate(args.lora, args.prompt, args.out, args.base_model, args.steps, args.guidance, args.seed)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
