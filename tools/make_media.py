"""Build the sample page and the README / social images from it.

    python tools/make_media.py

Makes a fake scanned page (a printer setup guide), runs the real editor on it
(automatic learning + three edits) and writes:
  edit_text_keep_font/samples/sample.png   the "Try a sample" page
  docs/before-after.png                    README image
  docs/demo.gif                            README animation
  docs/social-preview.png                  1280x640 GitHub social preview
Needs Tesseract for automatic learning.
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from edit_text_keep_font import core as se  # noqa: E402

SERIF = os.path.join(ROOT, "edit_text_keep_font", "fonts", "LiberationSerif-Regular.ttf")
SANS = os.path.join(ROOT, "edit_text_keep_font", "fonts", "LiberationSans-Regular.ttf")

LINES = [
    ("PRINTER SETUP GUIDE", 46),
    ("1. Open the front cover and remove the orange tape.", 32),
    ("2. Insert the toner cartridge untill it clicks into place.", 32),
    ("3. Close the cover and press the green button once.", 32),
    ("4. The light will blink for about 30 seconds, then stay on.", 32),
    ("For help, call the office on extension 214 (Model 2650).", 32),
]
EDITS = [  # (line index, old word, new text)
    (2, "untill", "until"),
    (3, "green", "blue"),
    (5, "214", "312"),
]


def make_scan(path):
    W, H = 1240, 560
    img = Image.new("L", (W, H), 243)
    d = ImageDraw.Draw(img)
    y = 46
    for text, size in LINES:
        f = ImageFont.truetype(SERIF, size)
        d.text((70, y), text, font=f, fill=28)
        y += 96 if size > 40 else 78
    img = img.rotate(0.35, resample=Image.BICUBIC, fillcolor=243).filter(ImageFilter.GaussianBlur(0.9))
    a = np.asarray(img).astype(np.float32)
    a += np.random.default_rng(7).normal(0, 6, a.shape)
    a += np.linspace(-5, 5, W)[None, :]  # uneven scanner lighting
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)


def word_box(page, line_idx, word):
    lines = se.ocr_lines(page, with_words=True)
    lines.sort(key=lambda t: t[0][1])
    (x, y, w, h), text, conf, words = lines[line_idx]
    for (wx, wy, ww, wh), wt, wc in words:
        if wt.strip(".,()").startswith(word):
            return wx - 4, y - 6, ww + 8, h + 12
    raise SystemExit(f"word not found: {word} in {text!r}")


def label(im, text, w=None):
    w = w or im.width
    bar = Image.new("RGB", (w, 52), (255, 255, 255))
    ImageDraw.Draw(bar).text((14, 13), text, font=ImageFont.truetype(SANS, 24), fill=(70, 70, 70))
    out = Image.new("RGB", (w, im.height + 52), (255, 255, 255))
    out.paste(bar, (0, 0))
    out.paste(im, (0, 52))
    return out


def main():
    if not se.tesseract_exe():
        sys.exit("Tesseract is needed to build the media.")
    tmp = tempfile.mkdtemp()
    try:
        sample = os.path.join(ROOT, "edit_text_keep_font", "samples", "sample.png")
        os.makedirs(os.path.dirname(sample), exist_ok=True)
        make_scan(sample)
        page = se.load(sample)
        lib = os.path.join(tmp, "lib")
        se.auto_learn(page, lib, source="sample.png")
        print("learned:", se.letters_in(lib))

        cur = sample
        boxes = []
        for i, (li, old, new) in enumerate(EDITS):
            box = word_box(page, li, old)
            out = os.path.join(tmp, f"step{i}.png")
            ns = type("A", (), dict(image=cur, box=",".join(map(str, box)), text=new, out=out, lib=lib,
                                    baseline=None, start_x=None, letter_gap=None, word_gap=None, keep=False,
                                    seed=3, source="sample.png"))()
            nx0, nx1 = se.cmd_replace(ns)
            boxes.append((nx0 - 2, box[1], nx1 - nx0 + 4, box[3]))
            cur = out

        before = Image.open(sample).convert("RGB")
        after = Image.open(cur).convert("RGB")
        hl = after.copy()
        dr = ImageDraw.Draw(hl)
        for (x, y, w, h) in boxes:
            dr.rectangle([x - 6, y - 2, x + w + 6, y + h + 2], outline=(37, 99, 235), width=3)

        docs = os.path.join(ROOT, "docs")
        os.makedirs(docs, exist_ok=True)
        # side by side
        gap = 24
        L = label(before, "Before: the scan")
        R = label(hl, "After: 3 edits, same font (boxes added to show where)")
        sbs = Image.new("RGB", (L.width + R.width + gap, L.height), (255, 255, 255))
        sbs.paste(L, (0, 0))
        sbs.paste(R, (L.width + gap, 0))
        sbs.save(os.path.join(docs, "before-after.png"), optimize=True)

        # animation: before -> after, zoomed on the edited area
        x0, y0 = 40, 150
        x1, y1 = 1000, 540
        crop_b, crop_a, crop_h = (im.crop((x0, y0, x1, y1)) for im in (before, after, hl))
        frames, durs = [], []

        def add(im, text, ms):
            frames.append(label(im, text).convert("P", palette=Image.ADAPTIVE, colors=128))
            durs.append(ms)
        add(crop_b, "Before: a scanned page", 1600)
        for t in (0.25, 0.5, 0.75):
            add(Image.blend(crop_b, crop_a, t), "Before: a scanned page", 90)
        add(crop_a, "After: edited, same font", 1400)
        add(crop_h, "After: edited, same font  (where it changed)", 1800)
        frames[0].save(os.path.join(docs, "demo.gif"), save_all=True, append_images=frames[1:],
                       duration=durs, loop=0, optimize=True)

        # social preview 1280x640
        sp = Image.new("RGB", (1280, 640), (246, 245, 241))
        d = ImageDraw.Draw(sp)
        d.text((64, 40), "edit-text-keep-font", font=ImageFont.truetype(SANS, 56), fill=(29, 29, 27))
        d.text((64, 116), "Edit text in scans and images. Keep the exact font.", font=ImageFont.truetype(SANS, 32),
               fill=(80, 80, 76))
        d.text((64, 162), "Reuses the real letters from your scan. Free, open source, runs offline.",
               font=ImageFont.truetype(SANS, 24), fill=(110, 110, 104))
        small = ImageFont.truetype(SANS, 24)
        lb = word_box(page, 2, "untill")  # the typo line
        top, bottom = lb[1] - 14, lb[1] + lb[3] + 14
        y = 300
        for name, im in (("Before", before), ("After", hl)):
            tile = im.crop((50, top, 790, bottom))
            tile = tile.resize((1060, int(tile.height * 1060 / tile.width)))
            d.text((64, y + tile.height // 2 - 14), name, font=small, fill=(110, 110, 104))
            sp.paste(tile, (170, y))
            y += tile.height + 28
        sp.save(os.path.join(docs, "social-preview.png"), optimize=True)
        for f in ("before-after.png", "demo.gif", "social-preview.png"):
            print(f"docs/{f}: {os.path.getsize(os.path.join(docs, f)) // 1024} KB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
