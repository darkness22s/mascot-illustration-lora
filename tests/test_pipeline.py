"""Offline unit tests: no network, no GPU. Run with `pytest`."""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from mascot_lora.captions import TRIGGER_TOKEN, build_caption, subject_from_title
from mascot_lora.commons import parse_page
from mascot_lora.filters import is_excluded_subject, is_illustration
from mascot_lora.images import content_id, process_image
from mascot_lora.licenses import check_license
from mascot_lora.merge import load_blocklist, merge


# ---------- licenses ----------

@pytest.mark.parametrize("code", ["cc0", "pd", "pd-art", "cc-by-4.0", "CC-BY-3.0", "cc-by-sa-4.0"])
def test_allowed_licenses(code):
    assert check_license(code, "").allowed


@pytest.mark.parametrize(
    "code",
    ["cc-by-nc-4.0", "cc-by-nd-4.0", "cc-by-sa-nc-3.0", "gfdl", "fair-use", "", None, "unknown"],
)
def test_rejected_licenses(code):
    assert not check_license(code, "").allowed


def test_restrictions_reject_even_free_license():
    decision = check_license("cc-by-sa-4.0", "trademarked")
    assert not decision.allowed and decision.reason == "has-restrictions"


def test_no_share_alike_policy():
    assert check_license("cc-by-sa-4.0", "", allow_share_alike=True).allowed
    decision = check_license("cc-by-sa-4.0", "", allow_share_alike=False)
    assert not decision.allowed and decision.reason == "license-not-allowlisted"
    assert check_license("cc-by-4.0", "", allow_share_alike=False).allowed


# ---------- Commons parsing ----------

def _page(**overrides):
    base = {
        "pageid": 123,
        "title": "File:Happy Fox Mascot.svg",
        "imageinfo": [
            {
                "thumburl": "https://upload.example/thumb.png",
                "width": 1000,
                "height": 800,
                "mime": "image/svg+xml",
                "mediatype": "DRAWING",
                "descriptionurl": "https://commons.example/wiki/File:Happy_Fox_Mascot.svg",
                "extmetadata": {
                    "License": {"value": "cc-by-sa-4.0"},
                    "LicenseShortName": {"value": "CC BY-SA 4.0"},
                    "Restrictions": {"value": ""},
                    "Artist": {"value": '<a href="x">Jane Artist</a>'},
                    "ImageDescription": {"value": "<p>A fox <b>mascot</b></p>"},
                },
            }
        ],
    }
    base.update(overrides)
    return base


def test_parse_page_extracts_fields_and_strips_html():
    cand = parse_page(_page())
    assert cand is not None
    assert cand.artist == "Jane Artist"
    assert cand.description == "A fox mascot"
    assert cand.license == "cc-by-sa-4.0"
    assert cand.orig_width == 1000 and cand.mediatype == "DRAWING"


def test_parse_page_rejects_missing_imageinfo():
    assert parse_page({"pageid": 5, "title": "File:x.jpg"}) is None
    assert parse_page({"missing": True, "title": "File:x.jpg"}) is None


def test_subject_filters():
    cand = parse_page(_page())
    assert is_illustration(cand)
    assert not is_excluded_subject(cand)

    political = parse_page(_page(title="File:Anti-Italian cartoon published in The Mascot.jpg"))
    assert is_excluded_subject(political)

    team = parse_page(_page(title="File:Football club mascot.svg"))
    assert is_excluded_subject(team)


def test_bitmap_needs_illustration_keyword():
    bitmap_photo = parse_page(
        _page(
            title="File:Mascot at the game.jpg",
            imageinfo=[{**_page()["imageinfo"][0], "mediatype": "BITMAP"}],
        )
    )
    assert not is_illustration(bitmap_photo)
    bitmap_art = parse_page(
        _page(
            title="File:Mascot digital illustration.jpg",
            imageinfo=[{**_page()["imageinfo"][0], "mediatype": "BITMAP"}],
        )
    )
    assert is_illustration(bitmap_art)


# ---------- captions ----------

def test_caption_has_trigger_and_clean_subject():
    caption = build_caption("File:Happy_Fox_Mascot_2019 (2).svg")
    assert caption.startswith(TRIGGER_TOKEN + " illustration of ")
    assert "2019" not in caption and "svg" not in caption
    assert "happy fox mascot" in caption


def test_caption_fallback_when_title_empty():
    assert build_caption("File:.png") == f"{TRIGGER_TOKEN} illustration of a mascot character"
    assert subject_from_title("File:A.jpg") == ""


# ---------- images ----------

def _png_bytes(size, mode="RGBA", color=(200, 30, 30, 0)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_process_image_is_square_512_rgb_jpeg():
    out = process_image(_png_bytes((800, 400)))
    img = Image.open(io.BytesIO(out))
    assert img.format == "JPEG"
    assert img.size == (512, 512)
    assert img.mode == "RGB"


def test_transparent_background_flattened_to_white():
    out = process_image(_png_bytes((64, 64), color=(0, 0, 0, 0)))
    px = Image.open(io.BytesIO(out)).convert("RGB").getpixel((256, 256))
    assert all(c > 240 for c in px)


def test_content_id_is_stable():
    data = process_image(_png_bytes((100, 100), mode="RGB", color=(1, 2, 3)))
    assert content_id(data) == content_id(data)
    assert len(content_id(data)) == 32


# ---------- merge ----------

def _write_shard(root, name, rows):
    shard = root / name
    (shard / "images").mkdir(parents=True)
    with (shard / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            (shard / "images" / row["file"]).write_bytes(b"jpegbytes-" + row["file"].encode())
            fh.write(json.dumps(row) + "\n")
    return shard


def _row(pageid, image_id, license_code="cc0"):
    return {
        "id": image_id,
        "file": f"{image_id}.jpg",
        "pageid": pageid,
        "title": f"File:t{pageid}.jpg",
        "caption": f"{TRIGGER_TOKEN} illustration of t{pageid}",
        "license": license_code,
        "restrictions": "",
        "artist": "A",
        "source_url": "https://commons.example/?curid=%d" % pageid,
        "attribution": "line",
    }


def test_merge_dedupes_blocklists_and_rechecks_licenses(tmp_path):
    inputs = tmp_path / "shards"
    _write_shard(inputs, "shard-0", [_row(1, "aaa"), _row(2, "bbb"), _row(3, "ccc", "cc-by-nc-4.0")])
    _write_shard(inputs, "shard-1", [_row(1, "ddd"), _row(4, "aaa"), _row(5, "eee")])

    out = tmp_path / "dataset"
    info = merge(sorted(p.parent for p in inputs.rglob("manifest.jsonl")), out, {5}, allow_share_alike=True)

    assert info["num_images"] == 2  # pageids 1 and 2 only
    meta = [json.loads(l) for l in (out / "metadata.jsonl").read_text().splitlines()]
    assert {m["file_name"] for m in meta} == {"images/aaa.jpg", "images/bbb.jpg"}
    assert all(m["text"].startswith(TRIGGER_TOKEN) for m in meta)
    assert (out / "attribution.jsonl").read_text().count("\n") == 2
    assert info["rejects"]["reject:duplicate-pageid"] == 1
    assert info["rejects"]["reject:duplicate-content"] == 1
    assert info["rejects"]["reject:blocklisted"] == 1
    assert info["rejects"]["reject:license-not-allowlisted"] == 1


def test_load_blocklist_ignores_comments(tmp_path):
    path = tmp_path / "block.txt"
    path.write_text("# header\n42\n  7  # trailing\n\nnotanumber\n", encoding="utf-8")
    assert load_blocklist(path) == {42, 7}
    assert load_blocklist(tmp_path / "missing.txt") == set()
