"""Self-test on a generated fake scan (no real documents needed).

    python tests/test_basic.py

Checks that letters are cut out correctly from known text, and that a
replace and a PDF round trip run. Needs a serif font (Times New Roman on
Windows, or DejaVu Serif / Liberation Serif elsewhere).
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import scanedit as se  # noqa: E402

LINES = [
    "INVOICE No. 4471",
    "Customer: Robert Klein",
    "Total amount due: 3,895.20",
    "Please pay within 30 days.",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789",
    "the quick brown fox jumps over a lazy dog",
]


def find_font():
    for f in ("times.ttf", "C:/Windows/Fonts/times.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
              "/Library/Fonts/Times New Roman.ttf", "/System/Library/Fonts/Supplemental/Times New Roman.ttf"):
        try:
            return ImageFont.truetype(f, 34)
        except OSError:
            continue
    sys.exit("No serif font found for the test.")


def main():
    font = find_font()
    tmp = tempfile.mkdtemp()
    try:
        W, H = 1200, 60 + 66 * len(LINES)
        img = Image.new("L", (W, H), 236)
        d = ImageDraw.Draw(img)
        boxes = []
        for i, t in enumerate(LINES):
            y = 30 + i * 66
            d.text((60, y), t, font=font, fill=40)
            l, tp, r, b = d.textbbox((60, y), t, font=font)
            boxes.append((l - 6, tp - 8, r - l + 12, b - tp + 16))
        img = img.filter(ImageFilter.GaussianBlur(0.8))
        a = np.asarray(img).astype(np.float32) + np.random.default_rng(0).normal(0, 6, (H, W))
        path = os.path.join(tmp, "scan.png")
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB").save(path)
        page = se.load(path)

        # 1. letters are cut where the font put them
        total = wrong = 0
        for (x, y, w, h), text in zip(boxes, LINES):
            g, _ = se.split_glyphs(se.cv2.cvtColor(page[y:y + h, x:x + w], se.cv2.COLOR_BGR2GRAY), text)
            truth = []
            for i, c in enumerate(text):
                if c.isspace():
                    continue
                x0 = 60 + font.getlength(text[:i])
                bb = font.getbbox(c)
                truth.append((x0 + bb[0], x0 + bb[2]))
            for (a0, a1), gb in zip(truth, g):
                total += 1
                if not (a0 - 2 <= x + gb[0] + gb[2] / 2 <= a1 + 2):
                    wrong += 1
        print(f"letter cuts: {total - wrong}/{total} correct")
        assert wrong <= total * 0.02, "too many letters cut wrongly"

        # 2. learn by hand + replace
        lib = os.path.join(tmp, "glyphs")
        for b, t in zip(boxes, LINES):
            se.learn_line(page, b, t, lib, check=False)
        x, y, w, h = boxes[2]
        ns = type("A", (), dict(image=path, box=f"{x + 250},{y},{w - 250},{h}", text="12,640.75",
                                out=os.path.join(tmp, "out.png"), lib=lib, baseline=None, start_x=None,
                                letter_gap=None, word_gap=None, keep=False, seed=1, old_text="3,895.20"))()
        se.cmd_replace(ns)
        assert os.path.exists(ns.out)
        print("replace: ok")

        # 3. PDF round trip
        import fitz
        pdf = os.path.join(tmp, "scan.pdf")
        doc = fitz.open()
        p = doc.new_page(width=W / 2, height=H / 2)
        p.insert_image(p.rect, filename=path)
        doc.save(pdf)
        pages = os.path.join(tmp, "pages")
        se.cmd_pdf_pages(type("A", (), dict(pdf=pdf, out=pages, dpi=300))())
        se.save(os.path.join(pages, "page_001.png"), se.load(ns.out))
        se.cmd_pdf_build(type("A", (), dict(pdf=pdf, pages=pages, out=os.path.join(tmp, "out.pdf"),
                                            keep_text=False))())
        assert os.path.exists(os.path.join(tmp, "out.pdf"))
        print("pdf round trip: ok")

        # 4. automatic learning (only if Tesseract is installed)
        if se.tesseract_exe():
            lib2 = os.path.join(tmp, "auto")
            _, n = se.auto_learn(page, lib2)
            print(f"autolearn: {n} letter samples, {len(se.letters_in(lib2))} different characters")
            assert n > 50
        else:
            print("autolearn: skipped (Tesseract not installed)")
        print("all tests passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
