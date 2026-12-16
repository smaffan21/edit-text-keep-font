"""Local web app for scanedit: upload a scanned PDF or image, edit text, export.

Run:  python scanedit_app.py      then open http://localhost:8765
Everything stays on this computer.
"""
import glob
import json
import os
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import quote, urlparse

import scanedit as se

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
PORT = int(os.environ.get("PORT", 8765))
LOCK = threading.Lock()
STATE = {"kind": None, "name": None, "pages": 0, "gen": 0,
         "learn": {"running": False, "done": 0, "total": 0, "lines": 0, "error": None}}


def auto_learn_all(gen):
    """Background: OCR each page and learn every line that reads clearly."""
    st = STATE["learn"]
    try:
        if not se.tesseract_exe():
            st["error"] = "Automatic learning needs Tesseract OCR, which isn't installed."
            return
        for n in range(1, STATE["pages"] + 1):
            if STATE["gen"] != gen:
                return
            img = se.load(page_path(n))
            _, n_chars = se.auto_learn(img, p("glyphs"), stop=lambda: STATE["gen"] != gen, lock=LOCK,
                                       source=f"page{n}")
            st["lines"] += n_chars  # counts letters
            st["done"] = n
    except Exception as e:
        st["error"] = f"Automatic learning stopped: {e}"
    finally:
        if STATE["gen"] == gen:
            st["running"] = False


def p(*parts):
    return os.path.join(WORK, *parts)


def page_path(n):
    return p("pages", f"page_{n:03d}.png")


def run(fn, **kw):
    """Call a scanedit command; turn its exit messages into errors."""
    try:
        fn(SimpleNamespace(**kw))
    except SystemExit as e:
        raise ValueError(str(e))


def letters():
    idx = p("glyphs", "index.json")
    if not os.path.exists(idx):
        return ""
    return "".join(sorted({g["char"] for g in json.load(open(idx))["glyphs"]}))


def do_upload(name, data):
    with LOCK:
        shutil.rmtree(WORK, ignore_errors=True)
        os.makedirs(p("pages"))
        os.makedirs(p("history"))
        ext = os.path.splitext(name)[1].lower()
        src = p("source" + ext)
        open(src, "wb").write(data)
        if ext == ".pdf":
            run(se.cmd_pdf_pages, pdf=src, out=p("pages"), dpi=300)
            STATE["kind"] = "pdf"
        else:
            img = se.load(src)
            se.save(page_path(1), img)
            STATE["kind"] = "image"
        STATE["name"] = os.path.splitext(name)[0]
        STATE["pages"] = len(glob.glob(p("pages", "page_*.png")))
        STATE["gen"] += 1
        STATE["learn"] = {"running": True, "done": 0, "total": STATE["pages"], "lines": 0, "error": None}
        threading.Thread(target=auto_learn_all, args=(STATE["gen"],), daemon=True).start()
        return info()


def info():
    pages = []
    for n in range(1, STATE["pages"] + 1):
        img = se.load(page_path(n))
        pages.append({"n": n, "w": img.shape[1], "h": img.shape[0],
                      "undo": len(glob.glob(p("history", f"page_{n:03d}_*.png")))})
    return {"name": STATE["name"], "kind": STATE["kind"], "pages": pages, "letters": letters(),
            "learn": dict(STATE["learn"])}


def do_lines(body):
    return {"lines": se.find_lines(se.load(page_path(body["page"])))}


def box_str(b):
    return ",".join(str(int(round(v))) for v in b)


def do_learn(body):
    with LOCK:
        before = set(glob.glob(p("glyphs", "check_*.png")))
        run(se.cmd_learn, image=page_path(body["page"]), box=box_str(body["box"]),
            text=body["text"], lib=p("glyphs"), source=f"page{body['page']}")
        new = sorted(set(glob.glob(p("glyphs", "check_*.png"))) - before)
        check = "/work/glyphs/" + os.path.basename(new[-1]) if new else None
        return {"letters": letters(), "check": check}


def do_replace(body):
    with LOCK:
        n = body["page"]
        src = page_path(n)
        k = len(glob.glob(p("history", f"page_{n:03d}_*.png")))
        shutil.copy(src, p("history", f"page_{n:03d}_{k:03d}.png"))
        try:
            run(se.cmd_replace, image=src, box=box_str(body["box"]), text=body["text"], out=src,
                source=f"page{n}",
                lib=p("glyphs"), baseline=None, start_x=None,
                letter_gap=body.get("letter_gap"), word_gap=body.get("word_gap"),
                keep=bool(body.get("keep")), any_size=bool(body.get("any_size")),
                seed=int(time.time()) % 100000)
        except Exception:
            os.replace(p("history", f"page_{n:03d}_{k:03d}.png"), src)
            raise
        return info()


def do_undo(body):
    with LOCK:
        n = body["page"]
        hist = sorted(glob.glob(p("history", f"page_{n:03d}_*.png")))
        if hist:
            os.replace(hist[-1], page_path(n))
        return info()


def do_clear_letters(body):
    with LOCK:
        shutil.rmtree(p("glyphs"), ignore_errors=True)
        return info()


def do_export():
    with LOCK:
        if STATE["kind"] == "pdf":
            out = p(f"{STATE['name']}_edited.pdf")
            src = glob.glob(p("source.pdf"))[0]
            # rebuild against the page images as first extracted, so repeat exports work
            shutil.copy(src, out + ".tmp")
            try:
                run(se.cmd_pdf_build, pdf=out + ".tmp", pages=p("pages"), out=out, keep_text=False)
            finally:
                os.remove(out + ".tmp")
            if not os.path.exists(out):  # nothing changed: hand back the original
                shutil.copy(src, out)
            return out, "application/pdf"
        out = p(f"{STATE['name']}_edited.png")
        shutil.copy(page_path(1), out)
        return out, "image/png"


ROUTES = {"/api/lines": do_lines, "/api/learn": do_learn, "/api/replace": do_replace,
          "/api/undo": do_undo, "/api/clear-letters": do_clear_letters}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                return self.send(200, open(os.path.join(HERE, "ui.html"), "rb").read(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self.send(200, info() if STATE["kind"] else {"pages": []})
            if path.startswith("/work/"):
                f = os.path.normpath(os.path.join(WORK, path[len("/work/"):]))
                if not f.startswith(WORK) or not os.path.isfile(f):
                    return self.send(404, {"error": "Not found"})
                return self.send(200, open(f, "rb").read(), "image/png")
            if path == "/api/export":
                out, ctype = do_export()
                name = os.path.basename(out)
                return self.send(200, open(out, "rb").read(), ctype,
                                 {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})
            self.send(404, {"error": "Not found"})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_POST(self):
        path = urlparse(self.path).path
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            if path == "/api/upload":
                name = self.headers.get("X-Filename", "upload.pdf")
                return self.send(200, do_upload(os.path.basename(name), data))
            if path in ROUTES:
                if not STATE["kind"]:
                    raise ValueError("Upload a file first.")
                return self.send(200, ROUTES[path](json.loads(data or b"{}")))
            self.send(404, {"error": "Not found"})
        except Exception as e:
            self.send(400, {"error": str(e)})


if __name__ == "__main__":
    shutil.rmtree(WORK, ignore_errors=True)  # start empty every time
    print(f"Scan editor running at http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
