"""Local push server for the live forecast chart (standard library only).

Routes (bound to localhost by default):

* ``GET /``                          the chart page (``static/chart.html``);
* ``GET /static/<file>``             files under ``static/`` (no path traversal);
* ``GET /api/snapshot?asset=BTC``    recent candles, forecasts and model info (JSON);
* ``GET /api/montecarlo?asset=BTC&step=15m&paths=100&steps=32[&seed=1]``  simulated
  price paths from the path model of that step size, with real candles on the same bars
  (JSON; 503 if no such model is trained);
* ``GET /api/stream``                Server-Sent Events: ``candle`` and ``forecast`` events
  as they happen, so the chart only appends; a comment every 15 s keeps it open.

Read-only: nothing here can change the predictor, the models or any portfolio.
"""

from __future__ import annotations

import contextlib
import json
import logging
import mimetypes
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
KEEPALIVE_SECONDS = 15


def is_running(port: int, host: str = "127.0.0.1") -> bool:
    """True if a forecast server answers on ``port``."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=0.5) as r:
            return r.status == 200
    except OSError:
        return False


class Broadcaster:
    """Fan-out of events to every connected stream client (slow clients drop events)."""

    def __init__(self, maxsize: int = 2000):
        self._clients: set[queue.Queue] = set()
        self._lock = threading.Lock()
        self.maxsize = maxsize

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(self.maxsize)
        with self._lock:
            self._clients.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._clients.discard(q)

    def publish(self, event: str, data: dict) -> None:
        message = f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            with contextlib.suppress(queue.Full):        # a stalled client misses events
                q.put_nowait(message)

    @property
    def clients(self) -> int:
        with self._lock:
            return len(self._clients)


def make_handler(snapshot: Any, broadcaster: Broadcaster, stop: threading.Event,
                 montecarlo: Any = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MeridianForecasts/1"

        def log_message(self, fmt: str, *args) -> None:       # route to our logger
            logger.debug("http: " + fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._file(STATIC / "chart.html")
            if url.path.startswith("/static/"):
                return self._file(STATIC / url.path.removeprefix("/static/"))
            if url.path == "/api/snapshot":
                asset = parse_qs(url.query).get("asset", [""])[0].upper()
                try:
                    data = snapshot(asset)
                except KeyError:
                    return self._send(404, b'{"error":"unknown asset"}', "application/json")
                return self._send(200, json.dumps(data).encode(), "application/json")
            if url.path == "/api/montecarlo":
                return self._montecarlo(parse_qs(url.query))
            if url.path == "/api/health":
                return self._send(200, b'{"ok":true}', "application/json")
            if url.path == "/api/stream":
                return self._stream()
            self._send(404, b"not found", "text/plain")

        def _montecarlo(self, q: dict) -> None:
            def num(key: str) -> int | None:
                v = q.get(key, [""])[0]
                return int(v) if v.strip().lstrip("-").isdigit() else None
            if montecarlo is None:
                return self._send(503, b'{"error":"no path models"}', "application/json")
            try:
                data = montecarlo(q.get("asset", [""])[0].upper(),
                                  q.get("step", [""])[0].strip() or None, num("paths"),
                                  num("steps"), num("seed"))
            except KeyError:
                return self._send(404, b'{"error":"unknown asset"}', "application/json")
            except (LookupError, ValueError) as exc:
                code = 503 if isinstance(exc, LookupError) else 409
                return self._send(code, json.dumps({"error": str(exc)}).encode(),
                                  "application/json")
            return self._send(200, json.dumps(data, separators=(",", ":")).encode(),
                              "application/json")

        def _file(self, path: Path) -> None:
            root = STATIC.resolve()
            target = path.resolve()
            if root not in target.parents or not target.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = broadcaster.subscribe()
            try:
                self.wfile.write(b"retry: 3000\n\n")
                self.wfile.flush()
                while not stop.is_set():
                    try:
                        message = q.get(timeout=KEEPALIVE_SECONDS)
                    except queue.Empty:
                        message = ": keep-alive\n\n"
                    self.wfile.write(message.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass                          # the browser went away
            finally:
                broadcaster.unsubscribe(q)

    return Handler


class ForecastServer:
    def __init__(self, snapshot: Any, broadcaster: Broadcaster, host: str = "127.0.0.1",
                 port: int = 8765, montecarlo: Any = None):
        self.stop = threading.Event()
        self.httpd = ThreadingHTTPServer((host, port), make_handler(snapshot, broadcaster,
                                                                    self.stop, montecarlo))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True,
                                       name="forecast-server")

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{'localhost' if host in ('127.0.0.1', '::1') else host}:{port}/"

    def start(self) -> ForecastServer:
        self.thread.start()
        return self

    def close(self) -> None:
        self.stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()
