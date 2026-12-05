"""Image normalisation: flatten transparency, resize shortest side, center-crop."""

from __future__ import annotations

import hashlib
import io

from PIL import Image

TARGET_SIZE = 512


def process_image(data: bytes, size: int = TARGET_SIZE) -> bytes:
    """Decode arbitrary image bytes and return a square JPEG of `size` px."""
    with Image.open(io.BytesIO(data)) as raw:
        raw.load()
        if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
            rgba = raw.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.split()[-1])
            img = canvas
        else:
            img = raw.convert("RGB")

    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=95)
    return out.getvalue()


def content_id(jpeg_bytes: bytes) -> str:
    return hashlib.sha256(jpeg_bytes).hexdigest()[:32]
