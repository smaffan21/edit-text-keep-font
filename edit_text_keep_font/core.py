"""Edit text in a scanned page or image by reusing letters that are already in it.

Steps:
  1. autolearn - read the page with OCR and save every letter it can cut out cleanly.
     (or: learn - give one line's box and its exact text yourself)
  2. replace   - erase a box and write new text in it, built from the saved letters.
  For PDFs: pdf-pages first (page images out), pdf-build last (edited pages back in).

Example:
  scanedit autolearn scan.png
  scanedit replace scan.png --box 300,420,160,40 --text "Room 21" --out edited.png

  scanedit lines scan.png      # numbered line boxes, to find coordinates
  scanedit learn scan.png --box 100,200,900,40 --text "The quick brown fox"
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

DESCENDERS = set("gjpqyQ,;/\\()[]{}|@_")


def load(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    return img


def save(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        sys.exit(f"Cannot write image: {path}")
    buf.tofile(path)


def parse_box(s):
    x, y, w, h = (int(v) for v in s.split(","))
    return x, y, w, h


def ink_mask(gray):
    """Dark ink = 255, paper = 0 (Otsu threshold)."""
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return m


# ---------------------------------------------------------------- lines
def find_lines(img):
    """Boxes (x, y, w, h) of text lines, top to bottom."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = ink_mask(gray)
    # smear horizontally so the letters of a line join into one blob
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, img.shape[1] // 60), 3))
    blobs = cv2.dilate(m, k)
    n, _, stats, _ = cv2.connectedComponentsWithStats(blobs)
    boxes = [tuple(int(v) for v in stats[i][:4]) for i in range(1, n)
             if stats[i][3] > 6 and stats[i][2] > 10 and stats[i][3] < img.shape[0] * 0.3]
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def cmd_lines(a):
    img = load(a.image)
    boxes = find_lines(img)
    over = img.copy()
    for i, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(over, (x - 2, y - 2), (x + w + 2, y + h + 2), (0, 0, 255), 1)
        cv2.putText(over, str(i), (max(0, x - 30), y + h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        print(f"{i:3d}: {x},{y},{w},{h}")
    out = a.out or os.path.splitext(a.image)[0] + "_lines.png"
    save(out, over)
    print(f"Overlay saved to {out}")


# ---------------------------------------------------------------- learn
def _union(p, c):
    x0, y0 = min(p[0], c[0]), min(p[1], c[1])
    x1, y1 = max(p[0] + p[2], c[0] + c[2]), max(p[1] + p[3], c[1] + c[3])
    return [x0, y0, x1 - x0, y1 - y0]


def _tighten(seg, box):
    """Shrink a box to the ink inside it."""
    x, y, w, h = box
    ys, xs = np.nonzero(seg[y:y + h, x:x + w])
    if len(xs) == 0:
        return box
    return [x + xs.min(), y + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]


def split_glyphs(gray_region, text=None, want_cost=False, extra_widths=None):
    """Return letter boxes (x, y, w, h) left to right, joining dots of i/j etc.

    With text given, touching letters are split and broken letters joined so the
    count per word matches the text. With want_cost, also returns how badly the
    shapes fit the text (lower is better).
    """
    res = _split_glyphs(gray_region, text, extra_widths or [])
    return res if want_cost else res[:2]


def _split_glyphs(gray_region, text, extra_widths=()):
    m = ink_mask(gray_region)
    t, _ = cv2.threshold(gray_region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    paper = float(np.median(gray_region))
    # darker cutoff for splitting: faint blur bridges between letters drop out
    seg = (gray_region < t - 0.25 * (paper - t)).astype(np.uint8) * 255
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = [list(stats[i][:4]) for i in range(1, n) if stats[i][4] >= 3]
    comps.sort(key=lambda c: c[0])
    merged = []
    for c in comps:
        if merged:
            p = merged[-1]
            ov = min(p[0] + p[2], c[0] + c[2]) - max(p[0], c[0])
            # join stacked pieces (dot of i, colon) but not side-by-side
            # letters that merely overlap, like a slanted '/' next to a digit
            if ov > 0.5 * min(p[2], c[2]) and min(p[3], c[3]) < 0.6 * max(p[3], c[3]):
                merged[-1] = _union(p, c)
                continue
        merged.append(c)
    if not text:
        return merged, m, 0.0

    words = text.split()
    if len(merged) < len(words):
        return merged, m, float("inf")
    # word breaks = the (len(words)-1) widest gaps
    gaps = [merged[i + 1][0] - (merged[i][0] + merged[i][2]) for i in range(len(merged) - 1)]
    breaks = sorted(sorted(range(len(gaps)), key=lambda i: -gaps[i])[:len(words) - 1])
    groups, start = [], 0
    for b in breaks + [len(merged) - 1]:
        groups.append(merged[start:b + 1])
        start = b + 1

    # Match shapes to letters using typical letter widths. Try a serif and a
    # sans font and keep whichever explains the shapes better.
    best = None
    for widths in list(_width_tables()) + list(extra_widths):
        ink = sum(c[2] for c in merged)
        exp = sum(widths(ch) for ch in text if not ch.isspace())
        scale = ink / max(exp, 1e-6)
        total, plan = 0.0, []
        for word, g in zip(words, groups):
            cost, steps = _align(g, word, lambda ch: widths(ch) * scale)
            total += cost
            plan.append(steps)
        if best is None or total < best[0]:
            best = (total, plan, widths, scale)
    total_cost, plan, widths, scale = best

    result = []
    for word, g, steps in zip(words, groups, plan):
        for ci, cn, li, ln in steps:
            box = g[ci] if cn == 1 else _union_all(g[ci:ci + cn])
            if ln == 1:
                result.append(box)
            else:
                result.extend(_cut(m, seg, box, [widths(ch) * scale for ch in word[li:li + ln]]))
    return result, m, total_cost


_TABLES = None
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
# Liberation Serif / Sans have the same letter widths as Times / Arial and are
# bundled (SIL OFL), so results are the same on every system.
REF_SERIF = os.path.join(FONT_DIR, "LiberationSerif-Regular.ttf")
REF_SANS = os.path.join(FONT_DIR, "LiberationSans-Regular.ttf")


def _ref_font(size=100):
    from PIL import ImageFont
    for f in (REF_SERIF, "times.ttf", "DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return None


def _width_tables():
    """Ink widths of letters in a serif and a sans font, in pixels at size 100."""
    global _TABLES
    if _TABLES is None:
        from PIL import ImageFont
        _TABLES = []
        for f in (REF_SERIF, REF_SANS):
            try:
                font = ImageFont.truetype(f, 100)
            except OSError:
                continue
            cache = {}

            def w(ch, font=font, cache=cache):
                if ch not in cache:
                    # width of the ink itself (getbbox gives the advance
                    # width, which makes every digit look equally wide)
                    bb = font.getmask(ch).getbbox()
                    cache[ch] = max((bb[2] - bb[0]) if bb else 0, 8)
                return cache[ch]
            _TABLES.append(w)
        if not _TABLES:
            _TABLES.append(lambda ch: 30.0 if ch in ".,:;'!|il" else 60.0)
    return _TABLES


def _align(g, word, ew):
    """Best monotone match of shapes g to letters of word.

    A step is one shape = several letters (touching) or several shapes = one
    letter (broken). Returns (cost, [(shape_idx, n_shapes, letter_idx, n_letters)]).
    """
    n, k = len(g), len(word)
    INF = float("inf")
    D = [[INF] * (k + 1) for _ in range(n + 1)]
    back = {}
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(k + 1):
            if D[i][j] == INF:
                continue
            for cn, ln in [(1, l) for l in range(1, 5)] + [(c, 1) for c in range(2, 4)]:
                if i + cn > n or j + ln > k:
                    continue
                box = _union_all(g[i:i + cn])
                expect = sum(ew(ch) for ch in word[j:j + ln])
                c = abs(box[2] - expect) / max(expect, 1.0) + 0.15 * (cn + ln - 2)
                if D[i][j] + c < D[i + cn][j + ln]:
                    D[i + cn][j + ln] = D[i][j] + c
                    back[(i + cn, j + ln)] = (i, j, cn, ln)
    if D[n][k] == INF:
        return INF, [(i, 1, min(i, k - 1), 1) for i in range(n)]
    steps, ij = [], (n, k)
    while ij != (0, 0):
        i, j, cn, ln = back[ij]
        steps.append((i, cn, j, ln))
        ij = (i, j)
    return D[n][k], steps[::-1]


def _union_all(boxes):
    b = list(boxes[0])
    for c in boxes[1:]:
        b = _union(b, c)
    return b


def _cut(m, seg, box, expect):
    """Cut a shape holding several touching letters, near the expected boundaries."""
    x, y, w, h = box
    cols = (seg[y:y + h, x:x + w] > 0).sum(axis=0).astype(float)
    total = sum(expect)
    cuts, acc = [], 0.0
    for e in expect[:-1]:
        acc += e
        guess = int(round(acc / total * w))
        r = max(1, int(0.25 * e / total * w))
        lo, hi = max(1, guess - r), min(w - 1, guess + r + 1)
        cuts.append(lo + int(np.argmin(cols[lo:hi])) if hi > lo else guess)
    edges = [0] + cuts + [w]
    return [_tighten(m, [x + a, y, b - a, h]) for a, b in zip(edges, edges[1:]) if b > a]


def fit_baseline(xs, ys, tol):
    """Robust straight line y = k*x + b through glyph bottoms; drops outliers."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) == 0:
        return 0.0, 0.0
    if len(xs) < 3 or np.ptp(xs) < 1:
        return 0.0, float(np.median(ys))
    keep = np.abs(ys - np.median(ys)) <= tol
    if keep.sum() < 2:
        keep[:] = True
    for _ in range(2):
        k, b = np.polyfit(xs[keep], ys[keep], 1)
        res = ys - (k * xs + b)
        new = np.abs(res) <= max(tol * 0.5, 1.5)
        if new.sum() < 2:
            break
        keep = new
    k, b = np.polyfit(xs[keep], ys[keep], 1)
    if abs(k) > 0.05:  # more than ~3 degrees: not a real baseline, use flat
        return 0.0, float(np.median(ys[keep]))
    return float(k), float(b)


def own_ink(mask, glyphs):
    """Per glyph, a full-size mask with only that glyph's own ink.

    A connected piece of ink goes wholly to the glyph whose columns hold most
    of it (so a slanted '/' never leaks into the digits beside it). Only pieces
    shared by several glyphs (touching letters) are cut at column borders.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    owns = [np.zeros(mask.shape, np.uint8) for _ in glyphs]
    owner = {}  # component -> glyph it was given to whole

    def by_columns(L):
        """Split a piece shared by touching letters along the thinnest path
        between them (a seam that can bend, e.g. along a slanted '/')."""
        cx, cy, cw, ch, _ = stats[L]
        piece = (labels[cy:cy + ch, cx:cx + cw] == L)
        for o in owns:
            o[cy:cy + ch, cx:cx + cw][piece] = 0
        idx_ = sorted([i for i, (gx, gy, gw, gh) in enumerate(glyphs)
                       if min(cx + cw, gx + gw) - max(cx, gx) > 0], key=lambda i: glyphs[i][0])
        if not idx_:
            return
        parts = _split_by_cores(piece, [glyphs[i] for i in idx_], cx) if USE_CORES else None
        if parts is not None:
            for i, part in zip(idx_, parts):
                owns[i][cy:cy + ch, cx:cx + cw][part] = 255
            return
        # seam between each neighbouring pair, as an x position per row
        seams = []
        for a, b in zip(idx_, idx_[1:]):
            ga, gb = glyphs[a], glyphs[b]
            guess = ((ga[0] + ga[2]) + gb[0]) / 2.0 - cx
            r = max(2, int(0.35 * min(ga[2], gb[2])))
            seams.append(_seam(piece, guess, r))
        cols = np.arange(cw)[None, :]
        left = np.full((ch, 1), -1)
        for k, i in enumerate(idx_):
            right = seams[k][:, None] if k < len(seams) else np.full((ch, 1), cw + 1)
            part = piece & (cols > left) & (cols <= right)
            owns[i][cy:cy + ch, cx:cx + cw][part] = 255
            left = right

    for L in range(1, n):
        cx, cy, cw, ch, area = stats[L]
        if area < 3:
            continue
        ov = [max(0, min(cx + cw, gx + gw) - max(cx, gx)) for gx, gy, gw, gh in glyphs]
        best = int(np.argmax(ov))
        if ov[best] == 0:
            continue
        if ov[best] >= 0.6 * cw:
            owns[best][cy:cy + ch, cx:cx + cw][labels[cy:cy + ch, cx:cx + cw] == L] = 255
            owner[L] = best
        else:
            by_columns(L)

    # A letter left without ink is touching a neighbour: split the shared piece.
    for i, (gx, gy, gw, gh) in enumerate(glyphs):
        if int((owns[i] > 0).sum()) >= 4:
            continue
        for L, j in list(owner.items()):
            cx, cy, cw, ch, _ = stats[L]
            if j != i and min(cx + cw, gx + gw) - max(cx, gx) >= 0.5 * gw:
                by_columns(L)
                del owner[L]
    return owns


USE_CORES = os.environ.get("SCANEDIT_CORES", "0") == "1"  # off: loses too many letters in tests


def _split_by_cores(piece, gl, x_off):
    """Separate touching letters: thin the shape until the bridges break,
    find one core per letter, then grow the cores back inside the shape.

    gl: the letters' boxes (left to right), x relative to the page region;
    x_off: the piece's left edge in the same coordinates. Returns one mask per
    letter, or None when the letters can't be separated this way.
    """
    k3 = np.ones((3, 3), np.uint8)
    src = piece.astype(np.uint8)
    centres = [g[0] + g[2] / 2.0 - x_off for g in gl]
    bounds = [(g[0] - x_off, g[0] + g[2] - x_off) for g in gl]
    for it in range(1, 6):
        er = cv2.erode(src, k3, iterations=it)
        n, lab, st, cen = cv2.connectedComponentsWithStats(er, connectivity=8)
        if n - 1 < len(gl):
            if n <= 1:
                return None
            continue
        markers = np.zeros(piece.shape, np.int32)
        got = set()
        for L in range(1, n):
            if st[L, 4] < 2:
                continue
            x = cen[L][0]
            inside = [j for j, (a, b) in enumerate(bounds) if a <= x <= b]
            j = inside[0] if len(inside) == 1 else int(np.argmin([abs(x - c) for c in centres]))
            markers[lab == L] = j + 1
            got.add(j)
        if len(got) < len(gl):
            continue
        # grow cores back inside the shape, one pixel ring at a time
        region = markers.copy()
        todo = piece & (region == 0)
        while todo.any():
            grew = False
            for j in range(1, len(gl) + 1):
                ring = cv2.dilate((region == j).astype(np.uint8), k3).astype(bool) & todo
                if ring.any():
                    region[ring] = j
                    todo &= ~ring
                    grew = True
            if not grew:
                break
        # leftovers not reached: nearest letter centre
        if todo.any():
            ys, xs = np.nonzero(todo)
            for yy, xx in zip(ys, xs):
                region[yy, xx] = 1 + int(np.argmin([abs(xx - c) for c in centres]))
        return [(region == j + 1) & piece for j in range(len(gl))]
    return None


def _seam(piece, guess, r):
    """Path from top to bottom crossing the least ink, near column `guess`.

    Moves at most one column per row, so it can follow a slanted gap.
    Returns the seam's column for each row (pixels at or left of it go left).
    """
    h, w = piece.shape
    lo, hi = max(0, int(guess) - r), min(w - 1, int(guess) + r)
    if hi <= lo:
        return np.full(h, int(guess))
    cost = piece[:, lo:hi + 1].astype(np.float32)
    cost += 0.02 * np.abs(np.arange(lo, hi + 1) - guess)[None, :]  # prefer near the guess
    n = hi - lo + 1
    acc = cost.copy()
    back = np.zeros((h, n), np.int32)
    for yy in range(1, h):
        prev = acc[yy - 1]
        cand = np.stack([np.r_[np.inf, prev[:-1]], prev, np.r_[prev[1:], np.inf]])
        k = np.argmin(cand, axis=0)
        acc[yy] += cand[k, np.arange(n)]
        back[yy] = np.arange(n) + k - 1
    path = np.zeros(h, np.int32)
    path[-1] = int(np.argmin(acc[-1]))
    for yy in range(h - 1, 0, -1):
        path[yy - 1] = back[yy, path[yy]]
    return path + lo


MULTIPART = set("ij:;!?\"%=÷≈…¡¿") | set("'")


def _drop_fragments(own, ch=None):
    """Remove small loose bits (pieces of a neighbouring letter).

    Keeps the main body and anything big. Small separate parts above or below
    the body are kept only for characters that really have them (dot of i/j,
    colon, accents); for a digit or most letters they are a neighbour's ink.
    """
    multipart = ch is None or ch in MULTIPART or ord(ch) > 127
    if not own.any():
        return own
    n, labels, stats, _ = cv2.connectedComponentsWithStats(own, connectivity=8)
    if n <= 2:
        return own
    main = 1 + int(np.argmax(stats[1:, 4]))
    mx, my, mw, mh, ma = stats[main]
    out = own.copy()
    for L in range(1, n):
        if L == main:
            continue
        x, y, w, h, a = stats[L]
        if a >= 0.25 * ma:
            continue
        centre = x + w / 2.0
        if multipart and mx - 1 <= centre <= mx + mw + 1:  # dot / accent: keep
            continue
        out[labels == L] = 0
    return out


_REF = {}


def ref_height(ch):
    """Height of a character in a reference font, for comparing text sizes."""
    if ch not in _REF:
        try:
            bb = _ref_font().getbbox(ch)
            _REF[ch] = max(bb[3] - bb[1], 5)
        except Exception:
            _REF[ch] = 70
    return _REF[ch]


_REF_AREA = {}


def ref_area(ch):
    """Ink area of a character in a regular reference font at size 100."""
    if ch not in _REF_AREA:
        try:
            m = np.asarray(_ref_font().getmask(ch), np.float32)
            _REF_AREA[ch] = float(m.sum() / 255.0)
        except Exception:
            _REF_AREA[ch] = 0.0
    return _REF_AREA[ch]


def stroke_weight(gray, masks, chars, size):
    """How heavy the text is (bold vs regular), independent of size and blur.

    Total darkness of the letters (blur spreads ink but doesn't add any),
    divided by how much ink the same characters have in a regular font.
    About 1 for regular text, clearly higher for bold.
    """
    if not size or gray is None:
        return None
    ink = np.zeros(gray.shape, bool)
    for o in masks:
        ink |= o > 0
    if not ink.any():
        return None
    paper = float(np.median(gray[~ink])) if (~ink).any() else 255.0
    dark = float(np.percentile(gray[ink], 5))
    if paper - dark < 20:
        return None
    eff = np.clip((paper - gray.astype(np.float32)) / (paper - dark), 0, 1)
    k5 = np.ones((5, 5), np.uint8)
    got = want = 0.0
    for o, ch in zip(masks, chars):
        ra = ref_area(ch)
        if ch in SMALL or ra < 200:
            continue
        near = cv2.dilate((o > 0).astype(np.uint8), k5).astype(bool)
        got += float(eff[near].sum())
        want += ra * size * size
    return got / want if want > 0 else None


def same_style(g, size, weight, size_tol=0.12, weight_tol=0.12):
    """Is sample g from text of about this size and weight?"""
    ok = True
    if size and g.get("size"):
        ok &= abs(g["size"] / size - 1) < size_tol
    if weight and g.get("weight"):
        ok &= abs(g["weight"] / weight - 1) < weight_tol
    return ok


def text_size(boxes, chars):
    """Text size as a single number: median glyph height / reference height."""
    r = [b[3] / ref_height(c) for b, c in zip(boxes, chars) if ref_height(c) >= 30]
    return float(np.median(r)) if r else None


SMALL = set(".,:;'`\"-_~^*")


def _validate(tight, chars, owns, size, widths=None):
    """Reject a cut when any letter is clearly the wrong shape for its character.

    Catches two letters cut as one, a letter cut in half, or an empty box.
    """
    for o, b, ch in zip(owns, tight, chars):
        if int((o > 0).sum()) < 4:
            raise ValueError(f"'{ch}' has no ink")
    if not size:
        return
    # height check against a reference font
    for (gx, gy, gw, gh), ch in zip(tight, chars):
        if ch in ".," and gh > 0.75 * ref_height("x") * size + 3:
            raise ValueError(f"'{ch}' is too tall for punctuation")
        rh = ref_height(ch)
        if ch not in SMALL and rh >= 20:
            r = gh / (rh * size)
            if not 0.7 <= r <= 1.45:
                raise ValueError(f"'{ch}' is the wrong height")
    # width check: with the best-fitting width table, no letter far off
    tables = list(_width_tables()) + ([widths] if widths else [])
    pairs = [(b[2], ch) for b, ch in zip(tight, chars) if ch not in SMALL]
    if len(pairs) < 2:
        return
    # blur adds a pixel or two to every letter, which matters more for a narrow
    # '1' or 'l' than for an 'M': allow a little on top of the ratio
    slack = 0.1 * float(np.median([b[3] for b in tight]))
    worst_best = None
    overall_best = None
    for wt in tables:
        scale = sum(w for w, _ in pairs) / max(sum(wt(ch) for _, ch in pairs), 1e-6)
        worst = max(abs(np.log((w + slack) / (wt(ch) * scale + slack))) for w, ch in pairs)
        worst_best = worst if worst_best is None else min(worst_best, worst)
        # widths against height: the text should be about as wide as its
        # height predicts. Catches a box holding extra ink (every 'letter'
        # then comes out equally too wide, which the check above can't see).
        overall = abs(np.log(scale / size)) if size else 0.0
        overall_best = overall if overall_best is None else min(overall_best, overall)
    if worst_best > np.log(1.5):
        raise ValueError("a letter is the wrong width (letters cut wrongly)")
    if overall_best > np.log(1.6):
        raise ValueError("the letters are too wide or narrow for their height (box holds other text)")


def clean_library(lib, tol=0.25):
    """Drop samples that don't look like the other samples of the same character."""
    p = os.path.join(lib, "index.json")
    if not os.path.exists(p):
        return 0
    idx = json.load(open(p))
    by = {}
    for g in idx["glyphs"]:
        by.setdefault(g["char"], []).append(g)
    drop = set()
    for ch, gs in by.items():
        gs = [g for g in gs if g.get("size")]
        if len(gs) < 3:
            continue
        for g in gs:
            # compare only with samples of the same size and weight, so a few
            # bold ones are not thrown out as odd next to many regular ones
            peers = [q for q in gs if same_style(q, g["size"], g.get("weight"))]
            if len(peers) < 3:
                continue
            mw = np.median([q["ink_width"] / q["size"] for q in peers])
            mh = np.median([q["ink_height"] / q["size"] for q in peers])
            if (abs(g["ink_width"] / g["size"] / mw - 1) > tol + (0.15 if ch in SMALL else 0)
                    or abs(g["ink_height"] / g["size"] / mh - 1) > tol + (0.15 if ch in SMALL else 0)):
                drop.add(g["file"])
    if drop:
        idx["glyphs"] = [g for g in idx["glyphs"] if g["file"] not in drop]
        for f in drop:
            try:
                os.remove(os.path.join(lib, f))
            except OSError:
                pass
    _consensus_trim(lib, idx)
    json.dump(idx, open(p, "w"), indent=1)
    return len(drop)


def _consensus_trim(lib, idx):
    """For characters seen 3+ times at a similar size: build the shared shape
    and trim from each sample any ink the others don't have (a bit of a
    neighbouring letter stuck to it). Also scores each sample by how well it
    matches, so the cleanest ones are used first."""
    by = {}
    for g in idx["glyphs"]:
        by.setdefault(g["char"], []).append(g)
    k3 = np.ones((3, 3), np.uint8)
    for ch, gs in by.items():
        gs = [g for g in gs if g.get("size")]
        if len(gs) < 3:
            continue
        ims = [load_rgba(os.path.join(lib, g["file"])) for g in gs]
        # compare the dark ink itself, not the slightly padded paste mask
        masks = [((im[:, :, 3] > 127) & (ink_mask(cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY)) > 0))
                 .astype(np.uint8) for im in ims]
        # scale every sample to one common text size
        ref = float(np.median([g["size"] for g in gs]))
        scaled = []
        for g, m in zip(gs, masks):
            f = ref / g["size"]
            scaled.append(cv2.resize(m, (max(1, round(m.shape[1] * f)), max(1, round(m.shape[0] * f))),
                                     interpolation=cv2.INTER_NEAREST))
        # place them on one canvas, centred on their ink centre
        S = 2 * max(max(m.shape) for m in scaled) + 4
        offs, canv = [], []
        for m in scaled:
            ys, xs = np.nonzero(m)
            cyc, cxc = (ys.mean(), xs.mean()) if len(xs) else (m.shape[0] / 2, m.shape[1] / 2)
            oy, ox = int(round(S / 2 - cyc)), int(round(S / 2 - cxc))
            c = np.zeros((S, S), np.uint8)
            c[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
            offs.append((oy, ox))
            canv.append(c)
        areas = [float(c.sum()) or 1.0 for c in canv]

        def iou(a, b):
            return float((a & b).sum()) / (float((a | b).sum()) or 1.0)

        for i, (g, im, m) in enumerate(zip(gs, ims, masks)):
            # peers: same character with about the same amount of ink at the
            # common size (so a bold sample is never cleaned using regular
            # ones). Not chosen by shape, or samples sharing the same stray
            # bit would pick each other and keep it.
            peers = [j for j in range(len(gs)) if 0.75 <= areas[j] / areas[i] <= 1.33
                     and same_style(gs[j], None, g.get("weight"))]
            if len(peers) < 3:
                continue
            cons = (np.mean([canv[j] for j in peers], axis=0) >= 0.5).astype(np.uint8)
            g["fit"] = iou(canv[i], cons)
            oy, ox = offs[i]
            sh, sw = scaled[i].shape
            keep = cv2.dilate(cons, k3, iterations=1)[oy:oy + sh, ox:ox + sw]
            keep = cv2.resize(keep, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
            extra = m & (1 - keep)
            if extra.sum() < 3:  # a pixel or two is just scan noise
                continue
            a = im[:, :, 3].copy()
            a[cv2.dilate(extra, k3, iterations=2).astype(bool) & ~keep.astype(bool)] = 0
            im[:, :, 3] = a
            save(os.path.join(lib, g["file"]), im)
            ys, xs = np.nonzero(a > 127)
            if len(xs):
                g["ink_left"], g["ink_width"] = int(xs.min()), int(np.ptp(xs) + 1)


def learn_line(img, box, text, lib, max_cost=None, check=True, widths=None, record_line=True, stats=None,
               source=None):
    """Cut the letters of one known line out of img and add them to lib.

    Returns the number of letters saved. Raises ValueError when the line can't
    be matched (or matches worse than max_cost per letter).
    """
    x, y, w, h = box
    x, y = max(0, x), max(0, y)
    w, h = min(w, img.shape[1] - x), min(h, img.shape[0] - y)
    region = img[y:y + h, x:x + w]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    chars = [c for c in text if not c.isspace()]
    glyphs, mask, cost = split_glyphs(gray, text, want_cost=True, extra_widths=[widths] if widths else None)
    glyphs = [[int(v) for v in g] for g in glyphs]
    if len(glyphs) != len(chars):
        raise ValueError(f"Found {len(glyphs)} letter shapes but the text has {len(chars)} letters "
                         f"(spaces ignored). Check the text, or select just one line.")
    if max_cost is not None and cost / max(len(chars), 1) > max_cost:
        raise ValueError("Letter shapes don't match the text well enough.")

    owns = [_drop_fragments(o, c) for o, c in zip(own_ink(mask, glyphs), chars)]
    tight = []
    for o, g in zip(owns, glyphs):
        ys, xs = np.nonzero(o)
        tight.append([int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)] if len(xs) else g)

    size = text_size(tight, chars)
    _validate(tight, chars, owns, size, widths)
    tainted = _touching_outside(img, (x, y, w, h), owns)
    weight = stroke_weight(gray, owns, chars, size)
    pts =[(b[0] + b[2] / 2, b[1] + b[3]) for b, c in zip(tight, chars) if c not in DESCENDERS]
    tol = 0.15 * float(np.median([b[3] for b in tight]))
    k, b0 = fit_baseline([p[0] for p in pts], [p[1] for p in pts], tol) if pts else (0.0, float(h))

    os.makedirs(lib, exist_ok=True)
    idx_path = os.path.join(lib, "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {"glyphs": [], "lines": []}

    if check:
        chk = cv2.resize(region, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        chk = cv2.copyMakeBorder(chk, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for (gx, gy, gw, gh), ch in zip(tight, chars):
            cv2.rectangle(chk, (gx * 3, gy * 3), ((gx + gw) * 3, (gy + gh) * 3), (0, 0, 255), 1)
            cv2.putText(chk, ch, (gx * 3, h * 3 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 0, 0), 2)
        save(os.path.join(lib, f"check_{len(idx['lines']):02d}.png"), chk)

    # spacing between letters inside words, and between words
    gaps_in, gaps_word, i = [], [], 0
    for wi, word in enumerate(text.split()):
        for j in range(len(word)):
            if i > 0 and (j > 0 or wi > 0):
                g0, g1 = tight[i - 1], tight[i]
                (gaps_in if j > 0 else gaps_word).append(g1[0] - (g0[0] + g0[2]))
            i += 1

    pad = 2
    saved = 0
    for gi, ((gx, gy, gw, gh), ch, o) in enumerate(zip(tight, chars, owns)):
        if gi in tainted:  # joined to ink outside the box (e.g. a dash): skip it
            continue
        saved += 1
        x0, y0 = max(0, gx - pad), max(0, gy - pad)
        x1, y1 = min(w, gx + gw + pad), min(h, gy + gh + pad)
        alpha = cv2.dilate(o[y0:y1, x0:x1], np.ones((3, 3), np.uint8))
        name = f"g{len(idx['glyphs']):04d}.png"
        save(os.path.join(lib, name), np.dstack([region[y0:y1, x0:x1], alpha]))
        base_here = k * (gx + gw / 2) + b0
        idx["glyphs"].append({
            "char": ch, "file": name, "size": size, "weight": weight,
            "ink_left": gx - x0, "ink_width": gw, "ink_height": gh,
            "top_from_baseline": y0 - base_here,
            # where it came from, so Replace can tell the size and weight of
            # the text under a box from the letters learned there
            "src": source, "pos": [x + gx, y + gy, gw, gh],
        })
    if stats is not None:
        stats.setdefault("gaps_in", []).extend(gaps_in)
        stats.setdefault("size", []).append(size)
    if record_line:
        idx["lines"].append({
            "height": h, "size": size,
            "gap_letter": float(np.median(gaps_in)) if gaps_in else 1.0,
            "gap_word": float(np.median(gaps_word)) if gaps_word else h * 0.3,
        })
    json.dump(idx, open(idx_path, "w"), indent=1)
    return saved


def _touching_outside(img, box, owns):
    """Letters whose ink is joined to ink that continues past the left or right
    edge of the box (a dash or neighbouring letter the box cut through).
    Saving them would carry a stub of that ink along."""
    x, y, w, h = box
    pad = max(6, h // 3)
    X0, X1 = max(0, x - pad), min(img.shape[1], x + w + pad)
    if X0 == x and X1 == x + w:
        return set()
    ext = ink_mask(cv2.cvtColor(img[y:y + h, X0:X1], cv2.COLOR_BGR2GRAY))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ext, connectivity=8)
    lx, rx = x - X0, x - X0 + w  # the box, in ext coordinates
    # a letter clipped by a slightly tight box pokes out a few pixels;
    # a dash or a neighbouring letter runs well past the edge
    far = max(4, int(0.15 * h))
    tainted = set()
    for L in range(1, n):
        cx, cw = int(st[L, 0]), int(st[L, 2])
        crosses_left = cx < lx <= cx + cw - 1 and lx - cx > far
        crosses_right = cx <= rx - 1 < cx + cw - 1 and (cx + cw) - rx > far
        if not (crosses_left or crosses_right):
            continue
        inside = lab[:, lx:rx] == L
        for i, o in enumerate(owns):
            if (inside & (o > 0)).any():
                tainted.add(i)
    return tainted


# ---------------------------------------------------------------- ocr
def _bundle_dir():
    """Folder of the one-click Windows app (where the exe and its tesseract folder are), else None."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return None


def user_data_dir():
    """Per-user folder for downloaded data (the better OCR model)."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "edit-text-keep-font")


def tesseract_exe():
    """Find Tesseract: bundled with the app, TESSERACT_CMD, on PATH, or a usual install folder."""
    import shutil
    b = _bundle_dir()
    for c in ((os.path.join(b, "tesseract", "tesseract.exe") if b else None),
              os.environ.get("TESSERACT_CMD"),
              shutil.which("tesseract"),
              r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
              "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"):
        if c and os.path.exists(c):
            return c
    return None


def tessdata_dir():
    """A folder holding the high-accuracy English model, if there is one."""
    b = _bundle_dir()
    for d in ((os.path.join(b, "tesseract", "tessdata") if b else None),
              os.environ.get("ETKF_TESSDATA"),
              os.path.join(user_data_dir(), "tessdata"),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), "tessdata")):
        if d and os.path.exists(os.path.join(d, "eng.traineddata")):
            return d
    return None


def _tess_tsv(img, psm):
    import subprocess
    import tempfile
    exe = tesseract_exe()
    if not exe:
        raise ValueError("Tesseract OCR is not installed.")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "in.png")
        save(path, img)
        cmd = [exe, path, "stdout", "--psm", str(psm), "-l", "eng"]
        best = tessdata_dir()
        if best:
            cmd += ["--tessdata-dir", best, "--oem", "1"]  # higher-accuracy model
        r = subprocess.run(cmd + ["-c", "tessedit_create_tsv=1"],
                           capture_output=True, text=True, encoding="utf-8",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    rows = []
    lines = r.stdout.splitlines()
    if not lines:
        return rows
    head = lines[0].split("\t")
    if "level" not in head:
        raise ValueError("OCR failed: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) != len(head):
            continue
        row = dict(zip(head, parts))
        if row["level"] == "5" and row["text"].strip():
            rows.append(row)
    return rows


def ocr_lines(img, with_words=False):
    """Text lines found by Tesseract: [(box, text, lowest word confidence)].

    With with_words, each item also carries its words: [(box, text, conf)].
    """
    groups = {}
    for r in _tess_tsv(img, 3):
        key = (r["block_num"], r["par_num"], r["line_num"])
        groups.setdefault(key, []).append(r)
    out = []
    for words in groups.values():
        words.sort(key=lambda r: int(r["left"]))
        x0 = min(int(r["left"]) for r in words)
        y0 = min(int(r["top"]) for r in words)
        x1 = max(int(r["left"]) + int(r["width"]) for r in words)
        y1 = max(int(r["top"]) + int(r["height"]) for r in words)
        text = " ".join(r["text"].strip() for r in words)
        conf = min(float(r["conf"]) for r in words)
        item = ([x0, y0, x1 - x0, y1 - y0], text, conf)
        if with_words:
            item += ([([int(r["left"]), int(r["top"]), int(r["width"]), int(r["height"])],
                       r["text"].strip(), float(r["conf"])) for r in words],)
        out.append(item)
    return out


def ocr_text(img):
    """Read one line of text (used to know what the old text says)."""
    rows = _tess_tsv(img, 7)
    return " ".join(r["text"].strip() for r in rows)


def doc_width_table(lib):
    """Letter widths measured in this document (scaled by text size).

    Letters not seen yet fall back to Times widths, rescaled to match.
    """
    p = os.path.join(lib, "index.json")
    if not os.path.exists(p):
        return None
    per = {}
    for g in json.load(open(p))["glyphs"]:
        if g.get("size"):
            per.setdefault(g["char"], []).append(g["ink_width"] / g["size"])
    if len(per) < 5:
        return None
    table = {c: float(np.median(v)) for c, v in per.items()}
    ref = _width_tables()[0]
    ratio = float(np.median([table[c] / ref(c) for c in table]))

    def w(ch):
        return table.get(ch) or ref(ch) * ratio
    return w


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


def auto_learn(img, lib, min_conf=75, word_conf=60, max_cost=0.3, log=None, stop=None, lock=None, source=None):
    """OCR every line and learn as many letters as possible.

    1. Whole lines that read clearly (best spacing information).
    2. Lines that fail, or read less clearly: word by word, so one bad
       character doesn't lose the rest of the line.
    3. A second try for failed words, using letter widths measured in this
       document instead of a stock font.
    Returns (pieces learned, letters learned).
    """
    lock = lock or _nullctx()
    n_items = n_chars = 0
    retry = []

    def try_learn(box, text, **kw):
        nonlocal n_items, n_chars
        with lock:
            if stop and stop():
                raise InterruptedError
            n_chars += learn_line(img, box, text, lib, max_cost=max_cost, check=False, source=source, **kw)
            n_items += 1

    for (x, y, w, h), text, conf, words in ocr_lines(img, with_words=True):
        if stop and stop():
            return n_items, n_chars
        try:
            if conf >= min_conf and len(text.replace(" ", "")) >= 3:
                try_learn([x - 3, y - 3, w + 6, h + 6], text)
                continue
        except ValueError as e:
            if log:
                log(f"line '{text}': {e}; trying word by word")
        except InterruptedError:
            return n_items, n_chars
        stats = {}
        for (wx, wy, ww, wh), wtext, wconf in words:
            if wconf < word_conf or not wtext:
                continue
            wbox = [wx - 2, y - 3, ww + 4, h + 6]  # line height, so baselines line up
            try:
                try_learn(wbox, wtext, record_line=False, stats=stats)
            except ValueError:
                retry.append((wbox, wtext))
            except InterruptedError:
                return n_items, n_chars
        if stats.get("gaps_in") and len(words) > 1:  # spacing for this line
            gw = [words[i + 1][0][0] - (words[i][0][0] + words[i][0][2]) for i in range(len(words) - 1)]
            sizes = [s for s in stats.get("size", []) if s]
            with lock:
                p = os.path.join(lib, "index.json")
                idx = json.load(open(p))
                idx["lines"].append({"height": h, "size": float(np.median(sizes)) if sizes else None,
                                     "gap_letter": float(np.median(stats["gaps_in"])),
                                     "gap_word": float(np.median(gw))})
                json.dump(idx, open(p, "w"), indent=1)

    widths = doc_width_table(lib)
    if widths:
        for wbox, wtext in retry:
            try:
                try_learn(wbox, wtext, record_line=False, widths=widths)
            except ValueError:
                if log:
                    log(f"word '{wtext}' still doesn't match")
            except InterruptedError:
                break
    with lock:
        clean_library(lib)
    return n_items, n_chars


def cmd_autolearn(a):
    if not tesseract_exe():
        sys.exit("Tesseract OCR is not installed. See the README, or teach lines by hand with 'learn'.")
    try:
        _, n = auto_learn(load(a.image), a.lib, source=os.path.basename(a.image))
    except ValueError as e:
        sys.exit(str(e))
    print(f"Saved {n} letter samples. Library now has: {letters_in(a.lib)}")


def letters_in(lib):
    p = os.path.join(lib, "index.json")
    return "".join(sorted({g["char"] for g in json.load(open(p))["glyphs"]})) if os.path.exists(p) else ""


def cmd_learn(a):
    try:
        n = learn_line(load(a.image), parse_box(a.box), a.text, a.lib,
                       source=getattr(a, "source", None) or os.path.basename(a.image))
    except ValueError as e:
        sys.exit(str(e))
    print(f"Saved {n} letters. Library now has: {letters_in(a.lib)}")


# ---------------------------------------------------------------- replace
def paper_fill(img, box):
    """Erase ink inside box and fill it with paper that matches its surroundings."""
    x, y, w, h = box
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = np.zeros(gray.shape, np.uint8)
    m[y:y + h, x:x + w] = cv2.dilate(ink_mask(gray[y:y + h, x:x + w]), np.ones((5, 5), np.uint8))
    return erase_mask(img, m)


def erase_mask(img, m):
    """Fill the pixels in mask m with paper that matches the surroundings."""
    if not m.any():
        return img.copy()
    out = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
    # add back paper grain so the patch is not suspiciously smooth
    ys, xs = np.nonzero(m)
    x0, x1 = max(0, xs.min() - 10), xs.max() + 11
    y0, y1 = max(0, ys.min() - 10), ys.max() + 11
    ring = img[y0:y1, x0:x1]
    ring_ink = (ink_mask(cv2.cvtColor(ring, cv2.COLOR_BGR2GRAY)) > 0) | (m[y0:y1, x0:x1] > 0)
    paper = ring[~ring_ink]
    std = float(paper.std()) if paper.size else 0.0
    noise = np.random.normal(0, std * 0.8, out.shape).astype(np.float32)
    sel = m > 0
    blended = out.astype(np.float32)
    blended[sel] += noise[sel]
    return np.clip(blended, 0, 255).astype(np.uint8)


SIZE_TOL = 0.12    # samples within this of the text size are used as they are
SIZE_SCALE = 0.30  # within this, the closest sample is scaled to fit


def size_gap(cands, size):
    """How far the closest sample's size is from the wanted size (0 = same)."""
    if not size:
        return 0.0
    return min(abs((g.get("size") or size) / size - 1) for g in cands)


def has_weight(cands, weight):
    """Is there a sample with about this stroke weight (bold vs regular)?"""
    return not weight or any(same_style(g, None, weight) for g in cands)


def pick_glyph(cands, size, weight=None):
    """A typical-looking sample of the right size and weight (not an odd one out)."""
    if weight:
        same = [g for g in cands if same_style(g, None, weight)]
        cands = same or cands
    if size:
        near = [g for g in cands if g.get("size") and abs(g["size"] / size - 1) < SIZE_TOL]
        if not near:  # nothing close: take the closest size there is (scaled when pasting)
            best = size_gap(cands, size)
            near = [g for g in cands if abs((g.get("size") or size) / size - 1) <= best + 0.03]
        cands = near
    mw = np.median([g["ink_width"] for g in cands])
    mh = np.median([g.get("ink_height", 0) for g in cands])
    # cleanest first (closest to the shared shape), then most typical size
    ranked = sorted(cands, key=lambda g: (-round(g.get("fit", 0.0), 1),
                                          abs(g["ink_width"] - mw) + abs(g.get("ink_height", 0) - mh)))
    return random.choice(ranked[:2])


def cmd_replace(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    img = load(a.image)
    idx = json.load(open(os.path.join(a.lib, "index.json")))
    by_char = {}
    for g in idx["glyphs"]:
        by_char.setdefault(g["char"], []).append(g)
    missing = sorted({c for c in a.text if not c.isspace() and c not in by_char})
    if missing:
        sys.exit(f"No saved letters for: {' '.join(missing)}. Learn a line that contains them first.")

    x, y, w, h = parse_box(a.box)
    if getattr(a, "snap", True):
        x, y, w, h = snap_to_words(img, (x, y, w, h))
    gray = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    old_text = getattr(a, "old_text", None)
    if not old_text and tesseract_exe():
        try:
            old_text = ocr_text(cv2.copyMakeBorder(img[y:y + h, x:x + w], 10, 10, 10, 10, cv2.BORDER_REPLICATE))
        except Exception:
            old_text = None
    old = []
    old_owns = []
    if old_text:
        g, m, _ = split_glyphs(gray, old_text, want_cost=True)
        if len(g) == len([c for c in old_text if not c.isspace()]):
            owns = own_ink(m, g)
            old_owns = owns
            old = []
            for o, b in zip(owns, g):
                ys_, xs_ = np.nonzero(o)
                old.append([int(xs_.min()), int(ys_.min()), int(np.ptp(xs_) + 1), int(np.ptp(ys_) + 1)] if len(xs_) else list(b))
    if not old:
        old_text = None
        old, _ = split_glyphs(gray)

    # size of the old text, so letters of the same size are used
    size = getattr(a, "size", None)
    if size is None and old_text:
        size = text_size(old, [c for c in old_text if not c.isspace()])

    # weight (bold vs regular) of the old text, so the same style is used
    weight = (stroke_weight(gray, old_owns, [c for c in old_text if not c.isspace()], size)
              if old_owns else None)

    # Most reliable: letters learned from this very spot already tell the
    # text's size and weight (OCR of a hand-drawn box can misread it).
    source = getattr(a, "source", None) or os.path.basename(a.image)
    if source is not None:
        here = [g for g in idx["glyphs"] if g.get("src") == source and g.get("pos")
                and x <= g["pos"][0] + g["pos"][2] / 2 <= x + w and y <= g["pos"][1] + g["pos"][3] / 2 <= y + h]
        if here:
            sizes = [g["size"] for g in here if g.get("size")]
            weights = [g["weight"] for g in here if g.get("weight")]
            size = float(np.median(sizes)) if sizes else size
            weight = float(np.median(weights)) if weights else weight

    if (size or weight) and not getattr(a, "any_size", False):
        wrong = sorted({c for c in a.text if not c.isspace() and
                        (size_gap(by_char[c], size) > SIZE_SCALE or not has_weight(by_char[c], weight))})
        if wrong:
            sys.exit(f"These characters haven't been learned in this text size and style: {' '.join(wrong)}. "
                     f"Teach a line in the same size and style that contains them.")

    lines = idx["lines"]
    if size:
        same = [l for l in lines if l.get("size") and abs(l["size"] / size - 1) < 0.12]
        lines = same or lines
    gap_letter = a.letter_gap if a.letter_gap is not None else float(np.median([l["gap_letter"] for l in lines]))
    gap_word = a.word_gap if a.word_gap is not None else float(np.median([l["gap_word"] for l in lines]))

    out = img.copy() if a.keep else paper_fill(img, (x, y, w, h))

    # baseline: straight line through the bottoms of the old letters
    if a.baseline is not None:
        k, b0 = 0.0, float(a.baseline)
    elif old:
        chars = [c for c in old_text if not c.isspace()] if old_text else [None] * len(old)
        pts = [(x + bb[0] + bb[2] / 2, y + bb[1] + bb[3]) for bb, c in zip(old, chars) if c not in DESCENDERS]
        tol = 0.15 * float(np.median([bb[3] for bb in old]))
        k, b0 = fit_baseline([p[0] for p in pts], [p[1] for p in pts], tol)
    else:
        k, b0 = 0.0, y + h * 0.8

    if a.start_x is not None:
        pen = float(a.start_x)
    else:  # start where the old text started
        pen = float(x + min(bb[0] for bb in old)) if old else float(x)
    # lay out the new text first, so the rest of the line can be moved before pasting
    placed = []
    text_x0 = pen
    first = True
    for ch in a.text:
        if ch.isspace():
            pen += gap_word - gap_letter
            continue
        g = pick_glyph(by_char[ch], size, weight)
        rgba = load_rgba(os.path.join(a.lib, g["file"]))
        # a sample from slightly different-sized text is scaled to fit
        f = size / g["size"] if size and g.get("size") and abs(g["size"] / size - 1) >= SIZE_TOL else 1.0
        if f != 1.0:
            rgba = cv2.resize(rgba, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        ink_left, ink_width, top = g["ink_left"] * f, g["ink_width"] * f, g["top_from_baseline"] * f
        if not first:
            pen += gap_letter
        first = False
        gx = int(round(pen - ink_left))
        base_here = k * (pen + ink_width / 2) + b0
        gy = int(round(base_here + top))
        placed.append((rgba, gx, gy))
        pen += ink_width

    # move the rest of the line so the new text doesn't leave a gap or overlap
    if old and not a.keep and getattr(a, "reflow", True):
        old_right = x + max(bb[0] + bb[2] for bb in old)
        shift_rest_of_line(img, out, (x, y, w, h), old_right, int(round(pen - old_right)))

    for rgba, gx, gy in placed:
        paste_ink(out, rgba, gx, gy)
    save(a.out, out)
    print(f"Saved {a.out}")
    return int(text_x0), int(round(pen))  # where the new text starts and ends


def snap_to_words(img, box):
    """Grow a hand-drawn box to whole words on its line.

    Any word the box touches is taken in full (a box that clips half of
    "clicks" would otherwise leave "s" behind), and the box gets the full
    height of the line's letters.
    """
    x, y, w, h = box
    H, W = img.shape[:2]
    if w < 2 or h < 2:
        return box
    # the line: ink shapes that touch the box's middle rows
    sy0, sy1 = max(0, y - h), min(H, y + 2 * h)
    gray = cv2.cvtColor(img[sy0:sy1], cv2.COLOR_BGR2GRAY)
    ink = ink_mask(gray)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    mid0, mid1 = y - sy0 + h // 4, y - sy0 + h - h // 4
    comps = [st[L] for L in range(1, n)
             if st[L, 4] >= 3 and st[L, 1] < mid1 and st[L, 1] + st[L, 3] > mid0 and st[L, 3] < 3 * h]
    if not comps:
        return box
    comps.sort(key=lambda c: c[0])
    heights = sorted(c[3] for c in comps)
    line_h = heights[len(heights) // 2]
    word_gap = max(3, int(0.28 * line_h))  # letters closer than this belong to one word
    words, cur = [], None
    for c in comps:
        cx0, cx1 = c[0], c[0] + c[2]
        if cur and cx0 - cur[1] <= word_gap:
            cur[1] = max(cur[1], cx1)
        else:
            cur = [cx0, cx1]
            words.append(cur)
    hit = [wd for wd in words if wd[1] > x and wd[0] < x + w]
    if not hit:
        return box
    nx0 = min(x, min(wd[0] for wd in hit) - 2)
    nx1 = max(x + w, max(wd[1] for wd in hit) + 2)
    # full height of the letters on this line, within the selected words
    inside = [c for c in comps if c[0] < nx1 and c[0] + c[2] > nx0]
    ny0 = min(y, sy0 + min(c[1] for c in inside) - 2)
    ny1 = max(y + h, sy0 + max(c[1] + c[3] for c in inside) + 2)
    nx0, ny0 = max(0, nx0), max(0, ny0)
    return int(nx0), int(ny0), int(min(W, nx1) - nx0), int(min(H, ny1) - ny0)


def shift_rest_of_line(img, out, box, old_right, delta):
    """Move the ink to the right of the edited text (same line) sideways by delta.

    Reads the line from the original image `img`, erases it in `out` and puts it
    back shifted, so a shorter word closes up and a longer one makes room.
    """
    if abs(delta) < 2:
        return
    x, y, w, h = box
    H, W = img.shape[:2]
    start = max(old_right + 1, x + w)  # whatever is right of the box
    if start >= W - 1:
        return
    # look a little above and below the box, so tails of g/p/y and accents come
    # along; keep only ink shapes that touch the box's own rows (this line)
    sy0, sy1 = max(0, y - int(0.6 * h)), min(H, y + h + int(0.6 * h))
    gray = cv2.cvtColor(img[sy0:sy1, start:], cv2.COLOR_BGR2GRAY)
    ink = ink_mask(gray)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    core0, core1 = y - sy0, y - sy0 + h
    keep = np.zeros(ink.shape, np.uint8)
    for L in range(1, n):
        cy, ch_ = st[L, 1], st[L, 3]
        if cy < core1 and cy + ch_ > core0 and st[L, 4] >= 3:
            keep[lab == L] = 255
    if not keep.any():
        return  # nothing after the edited text on this line
    # whole-image mask of what moves
    moving = np.zeros((H, W), np.uint8)
    moving[sy0:sy1, start:] = keep
    moving = cv2.dilate(moving, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(moving)
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    piece = np.dstack([img[by0:by1, bx0:bx1], moving[by0:by1, bx0:bx1]])
    # erase the old position, then paste the same ink at the new one
    out[:] = erase_mask(out, cv2.dilate(moving, np.ones((3, 3), np.uint8)))
    paste_ink(out, piece, int(bx0 + delta), int(by0))


def load_rgba(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)


def paste_ink(dst, rgba, x, y):
    gh, gw = rgba.shape[:2]
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + gw), min(H, y + gh)
    if x0 >= x1 or y0 >= y1:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = cv2.GaussianBlur(src[:, :, 3], (3, 3), 0).astype(np.float32)[..., None] / 255.0
    roi = dst[y0:y1, x0:x1].astype(np.float32)
    ink = np.minimum(roi, src[:, :, :3].astype(np.float32))  # darken only: keeps paper grain
    dst[y0:y1, x0:x1] = (roi * (1 - a) + ink * a).astype(np.uint8)


# ---------------------------------------------------------------- pdf
# Uses pypdfium2 (Apache-2.0 / BSD-3-Clause), so the whole project stays
# permissively licensed.
def _file_hash(path):
    import hashlib
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def _top_objects(page):
    return list(page.get_objects(max_depth=1))


def _page_scan(page):
    """Index (among the page's top-level objects) of the one image that covers
    the page upright, or None."""
    import pypdfium2.raw as pr
    objs = _top_objects(page)
    imgs = [(i, o) for i, o in enumerate(objs) if o.type == pr.FPDF_PAGEOBJ_IMAGE]
    if len(imgs) != 1:
        return None
    i, o = imgs[0]
    a, b, c, d, e, f = o.get_matrix().get()
    if abs(b) > 1e-3 or abs(c) > 1e-3 or a <= 0 or d <= 0:
        return None  # rotated or flipped placement: fall back to rendering
    pw, ph = page.get_size()
    if a * d < 0.8 * pw * ph:
        return None
    return i


def _has_text(page):
    import pypdfium2.raw as pr
    return any(o.type == pr.FPDF_PAGEOBJ_TEXT for o in page.get_objects(max_depth=3))


def _remove_text(page):
    """Remove the hidden OCR text layer (top-level text, and forms holding only text)."""
    import pypdfium2.raw as pr
    # objects come depth-first: each top-level object followed by its contents
    groups = []
    for o in page.get_objects(max_depth=4):
        if o.level == 0:
            groups.append([o, []])
        elif groups:
            groups[-1][1].append(o)
    for top, inner in groups:
        if top.type == pr.FPDF_PAGEOBJ_TEXT:
            page.remove_obj(top)
        elif top.type == pr.FPDF_PAGEOBJ_FORM:
            # only drop a form when everything inside it is text
            leaves = [k for k in inner if k.type != pr.FPDF_PAGEOBJ_FORM]
            if leaves and all(k.type == pr.FPDF_PAGEOBJ_TEXT for k in leaves):
                page.remove_obj(top)


def cmd_pdf_pages(a):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(a.pdf)
    os.makedirs(a.out, exist_ok=True)
    manifest = {"pdf": os.path.abspath(a.pdf), "pages": []}
    for i in range(len(pdf)):
        page = pdf[i]
        name = f"page_{i + 1:03d}.png"
        path = os.path.join(a.out, name)
        idx = _page_scan(page)
        if idx is not None:
            obj = _top_objects(page)[idx]
            pil = obj.get_bitmap(render=False).to_pil()
            filters = obj.get_filters()
            ext = "jpg" if "DCTDecode" in filters else ("jpx" if "JPXDecode" in filters else "png")
            arr = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
            save(path, arr)
            entry = {"file": name, "mode": "image", "obj": idx, "ext": ext}
            how = f"original scan image, {pil.width}x{pil.height}"
        else:
            pil = page.render(scale=a.dpi / 72.0).to_pil()
            save(path, cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR))
            entry = {"file": name, "mode": "render", "dpi": a.dpi, "ext": "png"}
            how = f"rendered at {a.dpi} dpi (no single scan image found)"
        entry["text_layer"] = _has_text(page)
        entry["hash"] = _file_hash(path)
        manifest["pages"].append(entry)
        print(f"{path}: {how}" + ("  [has hidden OCR text]" if entry["text_layer"] else ""))
    pdf.close()
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)


def _set_image(pdf, page, obj, img, as_jpeg):
    """Put a BGR image into an image object, keeping JPEG scans as JPEG."""
    import io

    import pypdfium2 as pdfium
    from PIL import Image
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    is_gray = np.abs(img.astype(int) - gray[..., None]).max() < 4
    pil = Image.fromarray(gray) if is_gray else Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if as_jpeg:
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=92)
        buf.seek(0)
        obj.load_jpeg(buf, pages=[page], inline=False)
    else:
        obj.set_bitmap(pdfium.PdfBitmap.from_pil(pil))


def cmd_pdf_build(a):
    import pypdfium2 as pdfium
    import pypdfium2.raw as pr
    manifest = json.load(open(os.path.join(a.pages, "manifest.json")))
    pdf = pdfium.PdfDocument(a.pdf)
    changed = 0
    for i, entry in enumerate(manifest["pages"]):
        path = os.path.join(a.pages, entry["file"])
        if _file_hash(path) == entry["hash"]:
            continue
        changed += 1
        page = pdf[i]
        img = load(path)
        if entry["mode"] == "image":
            obj = _top_objects(page)[entry["obj"]]
            _set_image(pdf, page, obj, img, entry["ext"] in ("jpg", "jpx"))
            if not a.keep_text and entry.get("text_layer"):
                # the hidden OCR text would still say the old words: remove it
                _remove_text(page)
        else:
            # no single scan image: the edited render becomes the whole page
            for o in _top_objects(page):
                page.remove_obj(o)
            obj = pdfium.PdfImage.new(pdf)
            _set_image(pdf, page, obj, img, False)
            pw, ph = page.get_size()
            obj.set_matrix(pdfium.PdfMatrix().scale(pw, ph))
            page.insert_obj(obj)
        page.gen_content()
        print(f"Updated page {i + 1}")
    if not changed:
        pdf.close()
        print("No page images were changed; nothing to do.")
        return
    pdf.save(a.out)
    pdf.close()
    print(f"Saved {a.out}")


def main():
    p = argparse.ArgumentParser(prog="scanedit", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("lines", help="find text lines and print their boxes")
    s.add_argument("image")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_lines)

    s = sub.add_parser("learn", help="save the letters of a line whose text you know")
    s.add_argument("image")
    s.add_argument("--box", required=True, help="x,y,w,h of one text line")
    s.add_argument("--text", required=True, help="exact text in that box")
    s.add_argument("--lib", default="glyphs")
    s.set_defaults(fn=cmd_learn)

    s = sub.add_parser("autolearn", help="read the page with OCR and learn every clean letter")
    s.add_argument("image")
    s.add_argument("--lib", default="glyphs")
    s.set_defaults(fn=cmd_autolearn)

    s = sub.add_parser("replace", help="erase a box and write new text in it")
    s.add_argument("image")
    s.add_argument("--box", required=True, help="x,y,w,h of the text to replace")
    s.add_argument("--text", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--lib", default="glyphs")
    s.add_argument("--baseline", type=float, help="y of the text baseline (default: from old text)")
    s.add_argument("--start-x", type=float, help="x where new text starts (default: box left)")
    s.add_argument("--letter-gap", type=float)
    s.add_argument("--word-gap", type=float)
    s.add_argument("--keep", action="store_true", help="don't erase the box first")
    s.add_argument("--old-text", help="what the old text says (default: read it with OCR)")
    s.add_argument("--exact-box", dest="snap", action="store_false",
                   help="use the box exactly as given (default: grow it to whole words)")
    s.add_argument("--no-reflow", dest="reflow", action="store_false",
                   help="don't move the rest of the line to close or open the gap")
    s.add_argument("--any-size", action="store_true",
                   help="use letters learned at any text size (scaled), instead of stopping")
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=cmd_replace)

    s = sub.add_parser("pdf-pages", help="save each page of a scanned PDF as an image")
    s.add_argument("pdf")
    s.add_argument("--out", default="pages")
    s.add_argument("--dpi", type=int, default=300, help="only used when a page has no single scan image")
    s.set_defaults(fn=cmd_pdf_pages)

    s = sub.add_parser("pdf-build", help="put edited page images back into a copy of the PDF")
    s.add_argument("pdf")
    s.add_argument("pages", nargs="?", default="pages")
    s.add_argument("--out", required=True)
    s.add_argument("--keep-text", action="store_true",
                   help="keep the hidden OCR text on edited pages (it will still hold the old words)")
    s.set_defaults(fn=cmd_pdf_build)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
