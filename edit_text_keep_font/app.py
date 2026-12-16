"""Local web app: upload a scanned PDF or image, edit its text, export.

    edit-text-keep-font            (opens your browser)
    edit-text-keep-font --help

Runs on your computer; files never leave it. With --hosted it serves many
visitors (each gets a separate workspace, deleted after an hour).
"""
import argparse
import glob
import json
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import quote, urlparse

from . import __version__
from . import core as se

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_ROOT = os.path.join(tempfile.gettempdir(), "edit-text-keep-font", f"run-{os.getpid()}")
REPO_URL = "https://github.com/smaffan21/edit-text-keep-font"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
CONFIG = {"hosted": False, "max_mb": 50, "max_pages": 200, "ttl_min": 60}
LEARN_SLOTS = threading.Semaphore(max(1, (os.cpu_count() or 2) // 2))
SAMPLE = os.path.join(HERE, "samples", "sample.png")


def run(fn, **kw):
    """Call a core command; turn its exit messages into errors."""
    try:
        fn(SimpleNamespace(**kw))
    except SystemExit as e:
        raise ValueError(str(e))


def box_str(b):
    return ",".join(str(int(round(v))) for v in b)


class Session:
    """One person's workspace: their document, page images and learned letters."""

    def __init__(self, sid):
        self.sid = sid
        self.dir = os.path.join(WORK_ROOT, sid)
        self.lock = threading.Lock()
        self.last = time.time()
        self.state = {"kind": None, "name": None, "pages": 0, "gen": 0,
                      "learn": {"running": False, "done": 0, "total": 0, "lines": 0, "error": None}}

    def p(self, *parts):
        return os.path.join(self.dir, *parts)

    def page_path(self, n):
        return self.p("pages", f"page_{n:03d}.png")

    def letters(self):
        idx = self.p("glyphs", "index.json")
        if not os.path.exists(idx):
            return ""
        return "".join(sorted({g["char"] for g in json.load(open(idx))["glyphs"]}))

    # -- background learning
    def auto_learn_all(self, gen):
        st = self.state["learn"]
        try:
            if not se.tesseract_exe():
                st["error"] = ("Automatic learning is off because Tesseract OCR isn't installed. "
                               "You can still teach letters by hand.")
                return
            with LEARN_SLOTS:
                for n in range(1, self.state["pages"] + 1):
                    if self.state["gen"] != gen:
                        return
                    img = se.load(self.page_path(n))
                    _, n_chars = se.auto_learn(img, self.p("glyphs"), stop=lambda: self.state["gen"] != gen,
                                               lock=self.lock, source=f"page{n}")
                    st["lines"] += n_chars  # counts letter samples
                    st["done"] = n
        except Exception as e:
            st["error"] = f"Automatic learning stopped: {e}"
        finally:
            if self.state["gen"] == gen:
                st["running"] = False

    # -- actions
    def upload(self, name, data):
        ext = os.path.splitext(name)[1].lower()
        if ext != ".pdf" and ext not in IMAGE_TYPES:
            raise ValueError("Please upload a PDF or an image (PNG, JPG, TIFF, BMP or WebP).")
        if len(data) > CONFIG["max_mb"] * 1024 * 1024:
            raise ValueError(f"That file is too large. The limit is {CONFIG['max_mb']} MB.")
        with self.lock:
            self.state["gen"] += 1  # stops any learning still running for the old file
            shutil.rmtree(self.dir, ignore_errors=True)
            os.makedirs(self.p("pages"))
            os.makedirs(self.p("history"))
            src = self.p("source" + ext)
            open(src, "wb").write(data)
            try:
                if ext == ".pdf":
                    run(se.cmd_pdf_pages, pdf=src, out=self.p("pages"), dpi=300)
                    self.state["kind"] = "pdf"
                else:
                    se.save(self.page_path(1), se.load(src))
                    self.state["kind"] = "image"
            except Exception as e:
                self.state["kind"] = None
                raise ValueError(f"Couldn't open that file. {e}")
            self.state["name"] = re.sub(r"[^\w\-. ]+", "_", os.path.splitext(name)[0])[:80] or "document"
            self.state["pages"] = len(glob.glob(self.p("pages", "page_*.png")))
            if self.state["pages"] > CONFIG["max_pages"]:
                self.state["kind"] = None
                raise ValueError(f"That document has too many pages. The limit is {CONFIG['max_pages']}.")
            gen = self.state["gen"]
            self.state["learn"] = {"running": True, "done": 0, "total": self.state["pages"], "lines": 0,
                                   "error": None}
        threading.Thread(target=self.auto_learn_all, args=(gen,), daemon=True).start()
        return self.info()

    def info(self):
        if not self.state["kind"]:
            return {"pages": []}
        pages = []
        for n in range(1, self.state["pages"] + 1):
            img = se.load(self.page_path(n))
            pages.append({"n": n, "w": img.shape[1], "h": img.shape[0],
                          "undo": len(glob.glob(self.p("history", f"page_{n:03d}_*.png")))})
        return {"name": self.state["name"], "kind": self.state["kind"], "pages": pages,
                "letters": self.letters(), "learn": dict(self.state["learn"])}

    def lines(self, body):
        return {"lines": se.find_lines(se.load(self.page_path(int(body["page"]))))}

    def snap(self, body):
        box = [int(round(v)) for v in body["box"]]
        return {"box": list(se.snap_to_words(se.load(self.page_path(int(body["page"]))), box))}

    def learn(self, body):
        n = int(body["page"])
        with self.lock:
            before = set(glob.glob(self.p("glyphs", "check_*.png")))
            run(se.cmd_learn, image=self.page_path(n), box=box_str(body["box"]),
                text=body["text"], lib=self.p("glyphs"), source=f"page{n}")
            new = sorted(set(glob.glob(self.p("glyphs", "check_*.png"))) - before)
            check = "/work/glyphs/" + os.path.basename(new[-1]) if new else None
            return {"letters": self.letters(), "check": check}

    def replace(self, body):
        n = int(body["page"])
        with self.lock:
            src = self.page_path(n)
            k = len(glob.glob(self.p("history", f"page_{n:03d}_*.png")))
            snap = self.p("history", f"page_{n:03d}_{k:03d}.png")
            shutil.copy(src, snap)
            try:
                run(se.cmd_replace, image=src, box=box_str(body["box"]), text=body["text"], out=src,
                    source=f"page{n}", lib=self.p("glyphs"), baseline=None, start_x=None,
                    letter_gap=body.get("letter_gap"), word_gap=body.get("word_gap"),
                    keep=bool(body.get("keep")), any_size=bool(body.get("any_size")),
                    seed=int(time.time()) % 100000)
            except Exception:
                os.replace(snap, src)
                raise
        return self.info()

    def undo(self, body):
        n = int(body["page"])
        with self.lock:
            hist = sorted(glob.glob(self.p("history", f"page_{n:03d}_*.png")))
            if hist:
                os.replace(hist[-1], self.page_path(n))
        return self.info()

    def clear_letters(self, body):
        with self.lock:
            shutil.rmtree(self.p("glyphs"), ignore_errors=True)
        return self.info()

    def export(self):
        with self.lock:
            name = self.state["name"]
            if self.state["kind"] == "pdf":
                out = self.p(f"{name}_edited.pdf")
                src = self.p("source.pdf")
                tmp = out + ".tmp"
                shutil.copy(src, tmp)  # rebuild from the original each time
                try:
                    if os.path.exists(out):
                        os.remove(out)
                    run(se.cmd_pdf_build, pdf=tmp, pages=self.p("pages"), out=out, keep_text=False)
                finally:
                    os.remove(tmp)
                if not os.path.exists(out):  # nothing changed: hand back the original
                    shutil.copy(src, out)
                return out, "application/pdf"
            out = self.p(f"{name}_edited.png")
            shutil.copy(self.page_path(1), out)
            return out, "image/png"


SESSIONS = {}
SESSIONS_LOCK = threading.Lock()


def get_session(sid):
    with SESSIONS_LOCK:
        s = SESSIONS.get(sid) if sid else None
        if s is None:
            sid = secrets.token_urlsafe(16)
            s = SESSIONS[sid] = Session(sid)
        s.last = time.time()
        return s


def reaper():
    """Hosted mode: delete workspaces nobody has used for a while."""
    while True:
        time.sleep(60)
        cutoff = time.time() - CONFIG["ttl_min"] * 60
        with SESSIONS_LOCK:
            old = [k for k, s in SESSIONS.items() if s.last < cutoff]
            for k in old:
                s = SESSIONS.pop(k)
                s.state["gen"] += 1
                shutil.rmtree(s.dir, ignore_errors=True)


ROUTES = {"/api/lines": "lines", "/api/snap": "snap", "/api/learn": "learn", "/api/replace": "replace",
          "/api/undo": "undo", "/api/clear-letters": "clear_letters"}


class Handler(BaseHTTPRequestHandler):
    server_version = f"edit-text-keep-font/{__version__}"

    def log_message(self, fmt, *args):
        if os.environ.get("ETKF_VERBOSE"):
            sys.stderr.write("%s %s\n" % (self.command, self.path))

    def session(self):
        m = re.search(r"(?:^|;\s*)etkf=([\w-]+)", self.headers.get("Cookie", ""))
        s = get_session(m.group(1) if m else None)
        self._cookie = None if (m and m.group(1) == s.sid) else s.sid
        return s

    def send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if getattr(self, "_cookie", None):
            self.send_header("Set-Cookie", f"etkf={self._cookie}; Path=/; HttpOnly; SameSite=Lax")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            s = self.session()
            if path in ("/", "/index.html"):
                return self.send(200, open(os.path.join(HERE, "ui.html"), "rb").read(), "text/html; charset=utf-8")
            if path == "/api/config":
                return self.send(200, {"hosted": CONFIG["hosted"], "max_mb": CONFIG["max_mb"],
                                       "ocr": bool(se.tesseract_exe()), "sample": os.path.exists(SAMPLE),
                                       "version": __version__, "repo": REPO_URL})
            if path == "/api/info":
                return self.send(200, s.info())
            if path.startswith("/work/"):
                f = os.path.normpath(os.path.join(s.dir, path[len("/work/"):]))
                if not f.startswith(s.dir + os.sep) or not os.path.isfile(f):
                    return self.send(404, {"error": "Not found"})
                return self.send(200, open(f, "rb").read(), "image/png")
            if path == "/api/export":
                if not s.state["kind"]:
                    raise ValueError("Upload a file first.")
                out, ctype = s.export()
                return self.send(200, open(out, "rb").read(), ctype,
                                 {"Content-Disposition":
                                  f"attachment; filename*=UTF-8''{quote(os.path.basename(out))}"})
            self.send(404, {"error": "Not found"})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            s = self.session()
            size = int(self.headers.get("Content-Length", 0))
            if size > CONFIG["max_mb"] * 1024 * 1024 + 1024:
                raise ValueError(f"That file is too large. The limit is {CONFIG['max_mb']} MB.")
            data = self.rfile.read(size)
            if path == "/api/upload":
                name = os.path.basename(self.headers.get("X-Filename", "upload.pdf"))
                return self.send(200, s.upload(name, data))
            if path == "/api/sample":
                return self.send(200, s.upload("Sample page.png", open(SAMPLE, "rb").read()))
            if path in ROUTES:
                if not s.state["kind"]:
                    raise ValueError("Upload a file first.")
                return self.send(200, getattr(s, ROUTES[path])(json.loads(data or b"{}")))
            self.send(404, {"error": "Not found"})
        except Exception as e:
            self.send(400, {"error": str(e)})


def _free_port(host, start):
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port found from {start} to {start + 49}.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="edit-text-keep-font",
                                 description="Edit text in scanned PDFs and images while keeping the original font.")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                    help="address to listen on (default 127.0.0.1: this computer only)")
    ap.add_argument("--port", type=int, default=None, help="port (default 8765, or the next free one)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    ap.add_argument("--hosted", action="store_true", default=bool(os.environ.get("ETKF_HOSTED")),
                    help="public demo mode: smaller limits, workspaces deleted after an hour")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = ap.parse_args(argv)

    if a.hosted:
        CONFIG.update(hosted=True, max_mb=int(os.environ.get("ETKF_MAX_MB", 20)),
                      max_pages=int(os.environ.get("ETKF_MAX_PAGES", 10)))
        threading.Thread(target=reaper, daemon=True).start()
    shutil.rmtree(WORK_ROOT, ignore_errors=True)
    os.makedirs(WORK_ROOT, exist_ok=True)

    env_port = os.environ.get("PORT")
    port = a.port or (int(env_port) if env_port else _free_port(a.host, 8765))
    server = ThreadingHTTPServer((a.host, port), Handler)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0', '::') else a.host}:{port}"

    print(f"\n  Edit Text Keep Font {__version__}")
    print(f"  Open {url} in your browser.")
    if not se.tesseract_exe():
        print("  Note: Tesseract OCR isn't installed, so letters won't be learned automatically.")
        print(f"        See {REPO_URL}#install")
    print("  Press Ctrl+C (or close this window) to stop.\n")
    if not a.no_browser and not a.hosted:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
