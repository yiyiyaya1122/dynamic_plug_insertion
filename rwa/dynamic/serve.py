"""Serve the existing line preview and a small analysis endpoint on one port."""

from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .analyze import analyze_request, load_scene
from .cycle import analyze_cycle
from .insert_unplug import analyze_insert_unplug


ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "robot_web"


def serve(bind: str, port: int, scene_path) -> None:
    scene = load_scene(scene_path)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB), **kwargs)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/api/dynamic/health":
                body = json.dumps({"ok": True, "scene": scene.get("_path")}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in {"/api/dynamic/analyze", "/api/dynamic/cycle", "/api/dynamic/insert-unplug"}:
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                document = json.loads(raw.decode())
                if not isinstance(document, dict):
                    raise ValueError("Request must be an object")
                if path.endswith("/insert-unplug"):
                    report = analyze_insert_unplug(document, scene)
                elif path.endswith("/cycle"):
                    report = analyze_cycle(document, scene)
                else:
                    report = analyze_request(document, scene)
                status = 200
                body = json.dumps(report, ensure_ascii=False).encode()
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                status = 400
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((bind, port), Handler)
    print(f"Line preview http://{bind}:{port}/")
    print(f"Dynamic analysis POST /api/dynamic/analyze  scene {scene.get('_path')}")
    server.serve_forever()
