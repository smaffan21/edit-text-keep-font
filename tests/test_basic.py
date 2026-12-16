"""Self-test on generated fake scans (no real documents needed).

    python tests/test_basic.py

1. letters are cut where the font put them
2. learning by hand + replace (and the rest of the line moves)
3. PDF round trip: same resolution, edit kept, hidden OCR text removed
4. automatic learning (if Tesseract is installed)
5. the web app: sample, replace, export through its API
"""
import ctypes
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from edit_text_keep_font import core as se  # noqa: E402

FONT = ImageFont.truetype(se.REF_SERIF, 34)
LINES = [
    "PRINTER SETUP GUIDE (Model 2650)",
    "Open the front cover and remove the tape.",
    "Insert the toner cartridge untill it clicks.",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789",
    "the quick brown fox jumps over a lazy dog",
]


def make_scan(path):
    W, H = 1200, 60 + 66 * len(LINES)
    img = Image.new("L", (W, H), 236)
    d = ImageDraw.Draw(img)
    boxes = []
    for i, t in enumerate(LINES):
        y = 30 + i * 66
        d.text((60, y), t, font=FONT, fill=40)
        l, tp, r, b = d.textbbox((60, y), t, font=FONT)
        boxes.append((l - 6, tp - 8, r - l + 12, b - tp + 16))
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    a = np.asarray(img).astype(np.float32) + np.random.default_rng(0).normal(0, 6, (H, W))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB").save(path)
    return boxes


def make_pdf(path, image_path):
    """A scanned-style PDF: one JPEG image per page plus an invisible OCR text layer."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pr
    img = Image.open(image_path).convert("L")
    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(img.width / 2, img.height / 2)
    obj = pdfium.PdfImage.new(pdf)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    buf.seek(0)
    obj.load_jpeg(buf, inline=False)
    obj.set_matrix(pdfium.PdfMatrix().scale(img.width / 2, img.height / 2))
    page.insert_obj(obj)
    t = pr.FPDFPageObj_NewTextObj(pdf, b"Helvetica", 12.0)
    enc = ("untill it clicks\0").encode("utf-16-le")
    pr.FPDFText_SetText(t, (ctypes.c_ushort * (len(enc) // 2)).from_buffer_copy(enc))
    pr.FPDFTextObj_SetTextRenderMode(t, pr.FPDF_TEXTRENDERMODE_INVISIBLE)
    pr.FPDFPage_InsertObject(page, t)
    page.gen_content()
    pdf.save(path)


def main():
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "scan.png")
        boxes = make_scan(path)
        page = se.load(path)

        # 1. letters are cut where the font put them
        total = wrong = 0
        for (x, y, w, h), text in zip(boxes, LINES):
            g, _ = se.split_glyphs(se.cv2.cvtColor(page[y:y + h, x:x + w], se.cv2.COLOR_BGR2GRAY), text)
            truth = []
            for i, c in enumerate(text):
                if c.isspace():
                    continue
                x0 = 60 + FONT.getlength(text[:i])
                bb = FONT.getbbox(c)
                truth.append((x0 + bb[0], x0 + bb[2]))
            for (a0, a1), gb in zip(truth, g):
                total += 1
                if not (a0 - 2 <= x + gb[0] + gb[2] / 2 <= a1 + 2):
                    wrong += 1
        print(f"letter cuts: {total - wrong}/{total} correct")
        assert wrong <= total * 0.02, "too many letters cut wrongly"

        # 2. learn by hand + replace "untill" -> "until"; the rest of the line moves left
        lib = os.path.join(tmp, "glyphs")
        for b, t in zip(boxes, LINES):
            se.learn_line(page, b, t, lib, check=False, source="scan.png")
        x, y, w, h = boxes[2]
        x_word = 60 + int(FONT.getlength("Insert the toner cartridge ")) - 3
        w_word = int(FONT.getlength("untill")) + 6
        out = os.path.join(tmp, "out.png")
        ns = type("A", (), dict(image=path, box=f"{x_word},{y},{w_word},{h}", text="until", out=out, lib=lib,
                                baseline=None, start_x=None, letter_gap=None, word_gap=None, keep=False,
                                seed=1, old_text="untill", source="scan.png"))()
        nx0, nx1 = se.cmd_replace(ns)
        edited = se.load(out)
        ink_after = (se.cv2.cvtColor(edited[y:y + h], se.cv2.COLOR_BGR2GRAY) < 120).any(axis=0)
        ink_before = (se.cv2.cvtColor(page[y:y + h], se.cv2.COLOR_BGR2GRAY) < 120).any(axis=0)
        shrink = np.nonzero(ink_before)[0].max() - np.nonzero(ink_after)[0].max()
        print(f"replace: ok (new word at {nx0}-{nx1}, line end moved left {shrink}px)")
        assert shrink > 3, "the rest of the line should move left after a shorter word"

        # 3. PDF round trip
        import pypdfium2 as pdfium
        pdf = os.path.join(tmp, "scan.pdf")
        make_pdf(pdf, path)
        pages = os.path.join(tmp, "pages")
        se.cmd_pdf_pages(type("A", (), dict(pdf=pdf, out=pages, dpi=300))())
        man = json.load(open(os.path.join(pages, "manifest.json")))
        assert man["pages"][0]["mode"] == "image" and man["pages"][0]["text_layer"]
        se.save(os.path.join(pages, "page_001.png"), edited)
        outpdf = os.path.join(tmp, "out.pdf")
        se.cmd_pdf_build(type("A", (), dict(pdf=pdf, pages=pages, out=outpdf, keep_text=False))())
        doc = pdfium.PdfDocument(outpdf)
        p0 = doc[0]
        imgs = [o for o in p0.get_objects(max_depth=1) if o.type == 3]  # FPDF_PAGEOBJ_IMAGE
        assert tuple(imgs[0].get_px_size()) == Image.open(path).size, "resolution changed"
        assert "untill" not in p0.get_textpage().get_text_range(), "old hidden text still there"
        doc.close()
        print("pdf round trip: ok (same resolution, hidden text removed)")

        # 4. automatic learning (only if Tesseract is installed)
        if se.tesseract_exe():
            lib2 = os.path.join(tmp, "auto")
            _, n = se.auto_learn(page, lib2)
            print(f"autolearn: {n} letter samples, {len(se.letters_in(lib2))} different characters")
            assert n > 50
        else:
            print("autolearn: skipped (Tesseract not installed)")

        # 5. web app
        app_smoke_test()
        print("all tests passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def app_smoke_test():
    from http.server import ThreadingHTTPServer

    from edit_text_keep_font import app
    os.makedirs(app.WORK_ROOT, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())

    def call(path, body=None):
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        r = opener.open(urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET"))
        raw = r.read()
        return json.loads(raw) if r.headers.get("Content-Type", "").startswith("application/json") else raw

    try:
        assert b"Edit Text Keep Font" in call("/")
        cfg = call("/api/config")
        assert cfg["sample"], "sample page missing from the package"
        info = call("/api/sample", b"")
        assert info["pages"], "sample didn't open"
        if cfg["ocr"]:
            for _ in range(120):
                info = call("/api/info")
                if not info["learn"]["running"]:
                    break
                time.sleep(0.5)
            assert len(info["letters"]) > 20, f"too few letters learned: {info['letters']!r}"
        out = call("/api/export")
        assert out[:8] == b"\x89PNG\r\n\x1a\n", "export should return the image"
        print(f"web app: ok ({len(info['letters'])} characters learned from the sample)")
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
