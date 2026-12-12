"""Exercise the Swift updater against a temporary loopback release."""

import hashlib
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

PAYLOAD = bytes([7]) * ((1 << 20) + 17)
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class Release(BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAYLOAD
        status = 200
        if self.path == "/SHA256SUMS":
            body = f"{DIGEST}  ORAM-arm64.app.zip\n".encode()
        elif self.path == "/release":
            status, body = 302, b""
        elif self.path == "/partial":
            body = PAYLOAD[:100]
        elif self.path != "/asset":
            # Even a matching digest cannot make an error response valid.
            status = 404
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "/asset")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main(binary):
    with HTTPServer(("127.0.0.1", 0), Release) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            subprocess.run([binary, f"http://127.0.0.1:{server.server_port}/"], check=True, timeout=30)
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main(sys.argv[1])
