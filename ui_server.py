#!/usr/bin/env python3
"""Local web UI backend for IdeaLens 2 Mini.

Serves a small static frontend and JSON endpoints that reuse idealens.py
(Detector.score / Detector.explain) against llama-server.
"""
import argparse
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import idealens as il  # noqa: E402

STATIC_DIR = HERE / "ui"
MAX_BODY = 20 * 1024 * 1024  # 20 MB
MODEL_LOCK = threading.Lock()
DEFAULT_CUTOFFS = {
    "ideas": {"catch_more": 0.8, "default": 0.85, "cautious": 0.95},
    "prose": {"catch_more": 0.8, "default": 0.85, "cautious": 0.95},
}


class App:
    def __init__(self, model_name, model_url):
        self.model_name = model_name
        self.cfg = il.load_config(model_name)
        self.model_url = model_url.rstrip("/")
        self._detector = None
        self._renderer = None

    def detector(self):
        if self._detector is None:
            self._renderer = il.renderer(self.cfg)
            backend = il.LlamaServer(self.cfg, self.model_url)
            self._detector = il.Detector(self.cfg, backend, self._renderer)
        return self._detector

    def status(self):
        ready = False
        context_size = None
        model_error = None
        try:
            r = requests.get(self.model_url + "/health", timeout=2)
            ready = r.status_code == 200
            if not ready:
                model_error = f"HTTP {r.status_code}"
        except requests.exceptions.ConnectionError:
            model_error = "Connection refused - is llama-server running?"
        except requests.RequestException as exc:
            model_error = str(exc)
        if ready:
            try:
                p = requests.get(self.model_url + "/props", timeout=2)
                if p.status_code == 200:
                    data = p.json()
                    gen = data.get("default_generation_settings") or {}
                    context_size = gen.get("n_ctx") or data.get("n_ctx")
            except (requests.RequestException, ValueError):
                pass
        has_modes = "cutoffs" in self.cfg
        cutoffs = self.cfg.get("cutoffs") or (DEFAULT_CUTOFFS if has_modes else {})
        return {
            "app": "idealens-ui",
            "version": 1,
            "model": self.model_name,
            "model_ready": ready,
            "model_url": self.model_url,
            "context_size": context_size,
            "modes": list(il.MODES) if has_modes else [],
            "cutoffs": cutoffs,
            "max_reply": il.MAX_REPLY,
            "model_error": model_error,
        }


def friendly_error(exc, model_url):
    """Map backend exceptions to (http_status, user-facing message)."""
    if isinstance(exc, ValueError):
        return 400, str(exc)
    if isinstance(exc, requests.exceptions.Timeout):
        return 504, "The model server timed out. Try a shorter text or check the server."
    if isinstance(exc, requests.exceptions.ConnectionError):
        return 503, (
            f"Model server is not reachable at {model_url}. "
            "Run start-idealens.ps1 to start it, then click Retry."
        )
    if isinstance(exc, requests.exceptions.HTTPError):
        status = getattr(exc.response, "status_code", None)
        detail = ""
        try:
            raw = exc.response.text.strip()
            detail = raw[:600]
        except Exception:
            pass
        low = detail.lower()
        if status == 400 and ("context" in low or "too long" in low or "n_ctx" in low):
            return 400, (
                "The text is too long for the model server's context. "
                "Use a shorter text or restart llama-server with a larger -c value."
            )
        if detail:
            return 502, f"Model server returned HTTP {status}: {detail}"
        return 502, f"Model server returned HTTP {status}."
    if isinstance(exc, RuntimeError):
        return 502, str(exc)
    return 500, f"Unexpected error: {exc}"


class Handler(BaseHTTPRequestHandler):
    server_version = "IdeaLensUI/1.0"

    def log_message(self, fmt, *args):
        sys.stdout.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))
        sys.stdout.flush()

    def _send_bytes(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, body, "application/json; charset=utf-8")

    def _send_error_json(self, code, message):
        self._send_json(code, {"error": message})

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Invalid Content-Length header.")
        if length <= 0:
            raise ValueError("Request body is empty.")
        if length > MAX_BODY:
            raise ValueError("Request body is too large.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("Request body must be valid UTF-8 JSON.")
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        return data

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._serve_static("index.html", "text/html; charset=utf-8")
        if path == "/static/app.js":
            return self._serve_static("app.js", "application/javascript; charset=utf-8")
        if path == "/static/style.css":
            return self._serve_static("style.css", "text/css; charset=utf-8")
        if path == "/api/status":
            return self._send_json(200, self.server.app.status())
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        return self._send_error_json(404, "Not found.")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/api/score", "/api/explain"):
            return self._send_error_json(404, "Not found.")
        try:
            data = self._read_json()
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("The document is empty.")
            app = self.server.app
            if path == "/api/score":
                mode = data.get("mode", "default")
                if mode not in il.MODES:
                    raise ValueError(f"Unknown mode: {mode!r}.")
                if "thresholds" in app.cfg and mode != "default":
                    raise ValueError("Modes are only for IdeaLens 2 Mini.")
                with MODEL_LOCK:
                    result = app.detector().score(text, mode)
                return self._send_json(200, result)
            with MODEL_LOCK:
                explanation = app.detector().explain(text)
            return self._send_json(200, explanation)
        except ValueError as exc:
            return self._send_error_json(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            code, message = friendly_error(exc, self.server.app.model_url)
            if code >= 500:
                traceback.print_exc()
            return self._send_error_json(code, message)

    def _serve_static(self, filename, content_type):
        path = STATIC_DIR / filename
        try:
            data = path.read_bytes()
        except OSError:
            return self._send_error_json(404, "Static file not found.")
        self._send_bytes(200, data, content_type)


def main():
    ap = argparse.ArgumentParser(description="IdeaLens 2 local web UI server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--llama-cpp", default="http://127.0.0.1:8099",
                    help="URL of the running llama-server")
    ap.add_argument("--model", default="mini", choices=("mini", "small"))
    a = ap.parse_args()
    app = App(a.model, a.llama_cpp)
    httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    httpd.daemon_threads = True
    httpd.app = app
    print(f"IdeaLens UI listening on http://{a.host}:{a.port}/", flush=True)
    print(f"Using llama-server at {app.model_url} (model={a.model})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
