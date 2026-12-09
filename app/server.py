"""Local web UI for the Vinyl Visualizer. Run start.bat, the browser opens by itself."""
import base64
import http.server
import io
import json
import mimetypes
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402
import snippet as SN  # noqa: E402

UI_FILE = os.path.join(E.APP_DIR, "ui.html")
SETTINGS_FILE = os.path.join(E.ROOT, "settings.json")
PRESETS_FILE = os.path.join(E.ROOT, "my_presets.json")
SNIP_SETTINGS_FILE = os.path.join(E.ROOT, "snippet_settings.json")
TOKEN = secrets.token_hex(16)

state_lock = threading.Lock()
job = {"id": 0, "stage": "idle", "progress": 0.0, "info": {}, "error": None, "kind": None, "output": None}
job_cancel = threading.Event()
audio_job = {"key": None, "stage": "idle", "progress": 0.0, "duration": None, "error": None}
encoders = {}
snip_job = {"id": 0, "stage": "idle", "progress": 0.0, "audio": None, "error": None}
snip_cancel = threading.Event()
snip_export = {"proc": None, "log": None, "output": None, "frames": 0, "lock": threading.Lock()}


# ------------------------------------------------------------------ helpers

def load_json(path, default):
    try:
        with open(path, encoding="utf8") as fh:
            return json.load(fh)
    except Exception:
        return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def rel_or_abs(path):
    """Store files inside VinylRenderer as relative paths (portable folder)."""
    if not path:
        return ""
    ap = os.path.abspath(path)
    root = os.path.abspath(E.ROOT)
    if ap.lower().startswith(root.lower() + os.sep):
        return os.path.relpath(ap, root).replace("\\", "/")
    return ap.replace("\\", "/")


_fonts = None


def list_fonts():
    global _fonts
    if _fonts is not None:
        return _fonts
    out, seen = [], set()
    fdir = os.path.join(E.ROOT, "fonts")
    for f in sorted(os.listdir(fdir)) if os.path.isdir(fdir) else []:
        if f.lower().endswith((".ttf", ".otf", ".ttc")):
            p = os.path.join(fdir, f)
            try:
                fam, sty = E.ImageFont.truetype(p, 12).getname()
                name = fam + ("" if sty in ("Regular", "Normal") else " " + sty)
            except Exception:
                name = os.path.splitext(f)[0]
            out.append({"name": "★ " + name, "path": "fonts/" + f})
            seen.add(os.path.abspath(p).lower())
    if os.name == "nt":
        import winreg
        windir = os.environ.get("WINDIR", r"C:\Windows")
        sources = [(winreg.HKEY_LOCAL_MACHINE, os.path.join(windir, "Fonts")),
                   (winreg.HKEY_CURRENT_USER, os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"))]
        for hive, base in sources:
            try:
                key = winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts")
            except OSError:
                continue
            i = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(key, i)
                except OSError:
                    break
                i += 1
                if not isinstance(val, str) or not val.lower().endswith((".ttf", ".otf", ".ttc")):
                    continue
                p = val if os.path.isabs(val) else os.path.join(base, val)
                if not os.path.isfile(p) or os.path.abspath(p).lower() in seen:
                    continue
                seen.add(os.path.abspath(p).lower())
                name = name.replace(" (TrueType)", "").replace(" (OpenType)", "").strip()
                out.append({"name": name, "path": p.replace("\\", "/")})
    head = [f for f in out if f["name"].startswith("★")]
    rest = sorted([f for f in out if not f["name"].startswith("★")], key=lambda f: f["name"].lower())
    _fonts = head + rest
    return _fonts


pick_lock = threading.Lock()
FILETYPES = {
    "audio": [("Аудио", "*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.opus *.wma *.aif *.aiff"), ("Все файлы", "*.*")],
    "image": [("Картинки", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Все файлы", "*.*")],
    "font": [("Шрифты", "*.ttf *.otf *.ttc"), ("Все файлы", "*.*")],
}


def pick_file(kind, current=""):
    import tkinter as tk
    from tkinter import filedialog
    with pick_lock:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        cur = E.resolve(current) if current else ""
        initdir = os.path.dirname(cur) if cur and os.path.isdir(os.path.dirname(cur)) else os.path.expanduser("~")
        try:
            if kind == "output":
                name = os.path.basename(cur) if cur else "video.mp4"
                path = filedialog.asksaveasfilename(parent=root, title="Куда сохранить видео", defaultextension=".mp4",
                                                    filetypes=[("MP4 видео", "*.mp4")], initialdir=initdir,
                                                    initialfile=name)
            else:
                titles = {"audio": "Выберите аудио", "image": "Выберите картинку", "font": "Выберите шрифт"}
                path = filedialog.askopenfilename(parent=root, title=titles.get(kind, "Файл"),
                                                  filetypes=FILETYPES.get(kind, [("Все файлы", "*.*")]),
                                                  initialdir=initdir)
        finally:
            root.destroy()
    return path or ""


def default_output(cfg):
    base = os.path.splitext(os.path.basename(E.resolve(cfg.get("audio", ""))))[0] or "video"
    base = "".join(c for c in base if c not in '<>:"/\\|?*').strip() or "video"
    if E.merged(cfg).get("aspect") == "9:16":
        base += " (Shorts)"
    os.makedirs(E.OUTPUT_DIR, exist_ok=True)
    p = os.path.join(E.OUTPUT_DIR, base + ".mp4")
    n = 2
    while os.path.exists(p):
        p = os.path.join(E.OUTPUT_DIR, "%s (%d).mp4" % (base, n))
        n += 1
    return p


# ------------------------------------------------------------------ jobs

def start_audio_analysis(cfg):
    cfg = E.merged(cfg)
    audio = cfg["audio"]
    if not audio or not os.path.isfile(E.resolve(audio)):
        with state_lock:
            audio_job.update(key=None, stage="idle", progress=0.0, duration=None, error=None)
        return
    key = (audio, int(cfg["fps"]), int(cfg["wave_bars"]))
    with state_lock:
        if audio_job["key"] == key and audio_job["stage"] in ("running", "done"):
            return
        audio_job.update(key=key, stage="running", progress=0.0, duration=None, error=None)

    def run():
        try:
            def pr(f):
                with state_lock:
                    if audio_job["key"] == key:
                        audio_job["progress"] = f
            an = E.analyze_audio(audio, key[1], key[2], progress=pr)
            with state_lock:
                if audio_job["key"] == key:
                    audio_job.update(stage="done", progress=1.0, duration=an["duration"])
        except Exception as ex:
            with state_lock:
                if audio_job["key"] == key:
                    audio_job.update(stage="error", error=str(ex))
    threading.Thread(target=run, daemon=True).start()


def start_render(cfg, test, t_frac):
    with state_lock:
        if job["stage"] in ("analyze", "build", "render", "verify", "starting"):
            raise RuntimeError("Рендер уже идёт")
        job_cancel.clear()
        job.update(id=job["id"] + 1, stage="starting", progress=0.0, info={}, error=None,
                   kind="test" if test else "full", output=None)
        jid = job["id"]
    cfg = E.merged(cfg)

    def pr(stage, f, info):
        with state_lock:
            if job["id"] == jid:
                job.update(stage=stage, progress=f, info=info)

    def run():
        try:
            if test:
                out = os.path.join(E.CACHE_DIR, "test_clip.mp4")
                an = E.analyze_audio(cfg["audio"], int(cfg["fps"]), int(cfg["wave_bars"]),
                                     progress=lambda f: pr("analyze", f, {}), cancel=job_cancel)
                start = max(0.0, min(an["duration"] - 15, t_frac * an["duration"]))
                info = E.render(cfg, out, pr, job_cancel, start=start, length=15)
            else:
                out = E.resolve(cfg["output"]) if cfg.get("output") else default_output(cfg)
                info = E.render(cfg, out, pr, job_cancel)
            with state_lock:
                if job["id"] == jid:
                    job.update(stage="done", progress=1.0, info=info, output=out)
        except Exception as ex:
            traceback.print_exc()
            with state_lock:
                if job["id"] == jid:
                    job.update(stage="cancelled" if job_cancel.is_set() else "error", error=str(ex))
    threading.Thread(target=run, daemon=True).start()


def start_recognition(audio):
    with state_lock:
        if snip_job["stage"] in ("starting", "separate", "model", "transcribe", "gaps", "align"):
            raise RuntimeError("Распознавание уже идёт")
        snip_cancel.clear()
        snip_job.update(id=snip_job["id"] + 1, stage="starting", progress=0.0, audio=audio, error=None)
        jid = snip_job["id"]

    def pr(stage, f):
        with state_lock:
            if snip_job["id"] == jid:
                snip_job.update(stage=stage, progress=f)

    def run():
        try:
            SN.recognize(audio, pr, snip_cancel)
            with state_lock:
                if snip_job["id"] == jid:
                    snip_job.update(stage="done", progress=1.0)
        except Exception as ex:
            traceback.print_exc()
            with state_lock:
                if snip_job["id"] == jid:
                    snip_job.update(stage="cancelled" if snip_cancel.is_set() else "error", error=str(ex))
    threading.Thread(target=run, daemon=True).start()


# ------------------------------------------------------------------ snippet export
# The browser draws every frame (the same code as the preview) and sends them here as
# JPEGs; ffmpeg turns them into an MP4 with the chosen piece of the song.

def snip_default_output(audio, aspect):
    base = os.path.splitext(os.path.basename(E.resolve(audio)))[0] or "snippet"
    base = "".join(c for c in base if c not in '<>:"/\\|?*').strip() or "snippet"
    base += " (сниппет %s)" % aspect.replace(":", "x")
    os.makedirs(E.OUTPUT_DIR, exist_ok=True)
    p = os.path.join(E.OUTPUT_DIR, base + ".mp4")
    n = 2
    while os.path.exists(p):
        p = os.path.join(E.OUTPUT_DIR, "%s (%d).mp4" % (base, n))
        n += 1
    return p


def snip_export_stop(kill=True):
    ex = snip_export
    proc = ex["proc"]
    if proc is not None:
        try:
            if kill:
                proc.kill()
            proc.wait(timeout=10)
        except Exception:
            pass
    if ex["log"] is not None:
        try:
            ex["log"].close()
        except Exception:
            pass
    ex.update(proc=None, log=None)


def snip_export_start(d):
    audio = E.resolve(d.get("audio", ""))
    if not os.path.isfile(audio):
        raise RuntimeError("Не найден аудиофайл")
    fps = int(d.get("fps", 30))
    w, h = int(d["w"]) // 2 * 2, int(d["h"]) // 2 * 2
    start, length = max(0.0, float(d.get("start", 0))), float(d["length"])
    fade = float(d.get("fade", 0))
    out = E.resolve(d["output"]) if d.get("output") else snip_default_output(audio, d.get("aspect", "9:16"))
    enc = E.pick_encoder("h264")
    if enc.endswith("_nvenc"):
        vargs = ["-c:v", enc, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0",
                 "-maxrate", "40M", "-bufsize", "80M", "-profile:v", "high", "-g", str(fps * 2)]
    elif enc == "libx264":
        vargs = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-g", str(fps * 2)]
    else:
        vargs = E.encoder_args(enc, 18, fps, False)
    af = []
    if fade > 0:
        af = ["-af", "afade=t=in:st=0:d=%.3f,afade=t=out:st=%.3f:d=%.3f" % (fade, max(0, length - fade), fade)]
    cmd = [E.find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
           "-ss", "%.3f" % start, "-t", "%.3f" % length, "-i", audio,
           "-map", "0:v", "-map", "1:a",
           "-vf", "scale=%d:%d:out_color_matrix=bt709:out_range=tv,format=yuv420p" % (w, h),
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-r", str(fps)] + vargs + af + ["-c:a", "aac", "-b:a", "256k", "-ar", "48000",
           "-t", "%.3f" % length, "-movflags", "+faststart", out]
    with snip_export["lock"]:
        snip_export_stop()
        os.makedirs(os.path.dirname(out), exist_ok=True)
        log = open(os.path.join(E.CACHE_DIR, "snippet_ffmpeg.log"), "w+b")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                                creationflags=E.NO_WINDOW)
        snip_export.update(proc=proc, log=log, output=out, frames=0)
    return {"output": out.replace("\\", "/"), "encoder": enc}


def _snip_log_tail():
    try:
        with open(os.path.join(E.CACHE_DIR, "snippet_ffmpeg.log"), "rb") as fh:
            return fh.read()[-1500:].decode("utf8", "replace").strip()
    except Exception:
        return ""


def snip_export_frames(data, count):
    with snip_export["lock"]:
        proc = snip_export["proc"]
        if proc is None:
            raise RuntimeError("Экспорт не запущен")
        if proc.poll() is not None:
            raise RuntimeError("ffmpeg остановился:\n" + _snip_log_tail())
        try:
            proc.stdin.write(data)
        except OSError:
            raise RuntimeError("ffmpeg остановился:\n" + _snip_log_tail())
        snip_export["frames"] += count
    return {"frames": snip_export["frames"]}


def snip_export_finish():
    with snip_export["lock"]:
        proc = snip_export["proc"]
        if proc is None:
            raise RuntimeError("Экспорт не запущен")
        try:
            proc.stdin.close()
        except OSError:
            pass
        rc = proc.wait(timeout=600)
        out, frames = snip_export["output"], snip_export["frames"]
        snip_export_stop(kill=False)
    if rc != 0 or not os.path.isfile(out):
        raise RuntimeError("ffmpeg завершился с ошибкой:\n" + _snip_log_tail())
    return {"output": out.replace("\\", "/"), "frames": frames, "size": os.path.getsize(out)}


# ------------------------------------------------------------------ http

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf8")
        elif isinstance(body, str):
            body = body.encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _authorized(self, query=None):
        tok = self.headers.get("X-Token") or (query or {}).get("token", [""])[0]
        return secrets.compare_digest(tok or "", TOKEN)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode("utf8") or "{}") if n else {}

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(url.query)
        if url.path == "/":
            with open(UI_FILE, encoding="utf8") as fh:
                html = fh.read().replace("__TOKEN__", TOKEN)
            return self._send(200, html, "text/html; charset=utf-8")
        if url.path == "/app/snip.js":
            with open(os.path.join(E.APP_DIR, "snip.js"), encoding="utf8") as fh:
                return self._send(200, fh.read(), "text/javascript; charset=utf-8")
        if not self._authorized(q):
            return self._send(403, {"error": "forbidden"})
        if url.path == "/api/state":
            with state_lock:
                return self._send(200, {"settings": E.merged(load_json(SETTINGS_FILE, {})),
                                        "defaults": E.DEFAULTS, "job": dict(job), "audio": dict(audio_job, key=None),
                                        "encoders": encoders, "presets": load_json(PRESETS_FILE, [])})
        if url.path == "/api/status":
            with state_lock:
                return self._send(200, {"job": dict(job), "audio": dict(audio_job, key=None)})
        if url.path == "/api/snip/state":
            with state_lock:
                return self._send(200, {"settings": load_json(SNIP_SETTINGS_FILE, {}), "job": dict(snip_job)})
        if url.path == "/api/fonts":
            return self._send(200, list_fonts())
        if url.path == "/file":
            return self._serve_file(E.resolve(q.get("path", [""])[0]))
        return self._send(404, {"error": "not found"})

    do_HEAD = do_GET

    def _serve_file(self, path):
        if not path or not os.path.isfile(path):
            return self._send(404, {"error": "no file"})
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        code = 200
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            else:
                start = max(0, size - int(b))
            end = min(end, size - 1)
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as fh:
            fh.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (ConnectionError, OSError):
                pass

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        try:
            if url.path == "/api/snip/export/frames":      # raw JPEGs, one after another
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n)
                return self._send(200, snip_export_frames(raw, int(self.headers.get("X-Frames") or 1)))
            data = self._body()
            if url.path == "/api/snip/export/start":
                return self._send(200, snip_export_start(data))
            if url.path == "/api/snip/export/finish":
                return self._send(200, snip_export_finish())
            if url.path == "/api/snip/export/cancel":
                with snip_export["lock"]:
                    snip_export_stop()
                return self._send(200, {"ok": True})
            if url.path == "/api/settings":
                save_json(SETTINGS_FILE, data.get("settings", {}))
                start_audio_analysis(data.get("settings", {}))
                return self._send(200, {"ok": True})
            if url.path == "/api/snip/settings":
                save_json(SNIP_SETTINGS_FILE, data.get("settings", {}))
                return self._send(200, {"ok": True})
            if url.path == "/api/snip/recognize":
                start_recognition(data.get("audio", ""))
                return self._send(200, {"ok": True})
            if url.path == "/api/snip/rerecognize":
                SN.forget_lyrics(data.get("audio", ""))
                start_recognition(data.get("audio", ""))
                return self._send(200, {"ok": True})
            if url.path == "/api/snip/cancel":
                snip_cancel.set()
                return self._send(200, {"ok": True})
            if url.path == "/api/snip/lyrics":
                a = data.get("audio", "")
                ok = bool(a) and os.path.isfile(E.resolve(a))
                return self._send(200, {"lyrics": SN.load_lyrics(a) if ok else None,
                                        "duration": E.probe_audio(a)["duration"] if ok else None})
            if url.path == "/api/snip/save":
                SN.save_lyrics(data.get("audio", ""), data.get("lyrics"))
                return self._send(200, {"ok": True})
            if url.path == "/api/snip/reset":
                return self._send(200, {"lyrics": SN.reset_lyrics(data.get("audio", ""))})
            if url.path == "/api/presets":
                save_json(PRESETS_FILE, data.get("presets", []))
                return self._send(200, {"ok": True})
            if url.path == "/api/pick":
                p = pick_file(data.get("kind", ""), data.get("current", ""))
                return self._send(200, {"path": rel_or_abs(p) if p else ""})
            if url.path == "/api/preview":
                cfg = data.get("settings", {})
                im, real = E.preview_image(cfg, float(data.get("t", 0.35)), H=int(data.get("h", 1080)))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=90)
                m = E.merged(cfg)
                warn = {"title": E.missing_glyphs(m["title_font"], m["title"]),
                        "timer": E.missing_glyphs(m["timer_font"], "0123456789:-")}
                return self._send(200, {"image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                                        "real_audio": real, "missing": warn})
            if url.path == "/api/render":
                start_render(data.get("settings", {}), bool(data.get("test")), float(data.get("t", 0.35)))
                return self._send(200, {"ok": True})
            if url.path == "/api/cancel":
                job_cancel.set()
                return self._send(200, {"ok": True})
            if url.path == "/api/reveal":
                p = E.resolve(data.get("path", ""))
                if os.path.isfile(p) and os.name == "nt":
                    subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])
                elif os.path.isdir(p) and os.name == "nt":
                    subprocess.Popen(["explorer", os.path.normpath(p)])
                return self._send(200, {"ok": True})
            if url.path == "/api/open":
                p = E.resolve(data.get("path", ""))
                if os.path.isfile(p) and os.name == "nt":
                    os.startfile(p)
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})
        except Exception as ex:
            traceback.print_exc()
            return self._send(500, {"error": str(ex)})


class QuietServer(http.server.ThreadingHTTPServer):
    """The browser drops connections all the time (seeking in the player, closing a
    tab): that is normal and must not print a scary traceback in the window."""

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def free_port(start=8765):
    for p in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("Нет свободного порта")


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.makedirs(E.CACHE_DIR, exist_ok=True)
    os.makedirs(E.OUTPUT_DIR, exist_ok=True)

    def detect():
        try:
            encoders.update(E.available_encoders())
        except Exception as ex:
            encoders["error"] = str(ex)
        list_fonts()
    threading.Thread(target=detect, daemon=True).start()
    start_audio_analysis(load_json(SETTINGS_FILE, {}))

    port = None
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    port = port or free_port()
    srv = QuietServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    url = "http://127.0.0.1:%d/" % port
    print("Vinyl Visualizer запущен: %s" % url)
    print("Не закрывайте это окно, пока работаете. Закрыть программу: Ctrl+C или закрыть окно.")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        job_cancel.set()


if __name__ == "__main__":
    main()
