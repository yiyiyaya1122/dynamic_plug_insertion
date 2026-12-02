"""Serve the replay assets and the project's simulation.csv on loopback."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

root = Path(__file__).resolve().parent
assets = {
    "/": (root / "index.html", "text/html; charset=utf-8"),
    "/view.js": (root / "view.js", "text/javascript; charset=utf-8"),
    "/simulation.csv": (root.parent / "simulation.csv", "text/csv"),
}


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        item = assets.get(urlsplit(self.path).path)
        if item is None or not item[0].is_file():
            self.send_error(404)
            return
        data = item[0].read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", item[1])
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 18765), Viewer).serve_forever()
