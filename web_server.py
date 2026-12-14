"""
Serve the browser version (docs/) on this computer for testing:

    python web_server.py            then open http://localhost:8765

Browsers allow the camera on localhost, so the full app works here. Phones need the
published (https) copy.
"""
import http.server
import sys
from functools import partial

from paths import APP_DIR

TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
         ".wasm": "application/wasm", ".bin": "application/octet-stream", ".task": "application/octet-stream",
         ".html": "text/html", ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml",
         ".webmanifest": "application/manifest+json", ".ico": "image/x-icon"}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **TYPES}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(APP_DIR / "docs")))
    print(f"Air Writer web: http://localhost:{port}", flush=True)
    server.serve_forever()
