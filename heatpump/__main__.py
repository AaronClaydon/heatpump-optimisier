"""Run the local optimiser and dashboard."""

import argparse
import json
import logging
import os
from base64 import b64decode
from binascii import Error as Base64Error
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .providers import HA
from .runtime import Runtime
from .simulation import Simulation, demo_settings

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def dashboard_handler(runtime, password):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, content, content_type="application/json"):
            if content_type == "application/json":
                content = json.dumps(content, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; frame-ancestors 'none'",
            )
            if code == 401:
                self.send_header(
                    "WWW-Authenticate",
                    'Basic realm="Heat Pump Optimiser", charset="UTF-8"',
                )
            self.end_headers()
            self.wfile.write(content)

        def allowed(self):
            if not password:
                request_host = urlsplit("//" + self.headers.get("Host", "")).hostname
                if request_host not in ("localhost", "127.0.0.1", "::1"):
                    self.send(
                        403,
                        {
                            "error": "Set UI_PASSWORD to access the dashboard by hostname."
                        },
                    )
                    return False
                return True
            auth = self.headers.get("Authorization", "")
            try:
                raw = (
                    b64decode(auth[6:], validate=True)
                    if auth.startswith("Basic ")
                    else b""
                )
            except (Base64Error, ValueError):
                raw = b""
            if compare_digest(raw, f"optimiser:{password}".encode()):
                return True
            self.send(401, {"error": "Sign in as optimiser."})
            return False

        def do_GET(self):
            if not self.allowed():
                return
            path = urlsplit(self.path).path
            if path in ASSETS:
                name, media = ASSETS[path]
                self.send(200, (STATIC / name).read_bytes(), media)
            elif path == "/api/status":
                self.send(200, runtime.snapshot())
            elif path == "/health":
                self.send(200, {"status": "running"})
            else:
                self.send(404, {"error": "Unknown page"})

        def do_POST(self):
            if not self.allowed():
                return
            if self.headers.get_content_type() != "application/json":
                self.send(415, {"error": "Use application/json"})
                return
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.send(403, {"error": "Configure from the dashboard origin."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 160_000:
                    raise ValueError("Invalid settings body size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/settings":
                    runtime.configure(payload)
                elif self.path == "/api/action" and payload.get("action") in (
                    "plan",
                    "train",
                    "reset",
                ):
                    runtime.trigger(payload["action"])
                else:
                    self.send(404, {"error": "Unknown action"})
                    return
            except (TypeError, KeyError, ValueError, AttributeError) as exc:
                self.send(400, {"error": str(exc)})
                return
            self.send(202, {"status": "queued"})

    return Handler


def serve(runtime, host, port, password):
    with ThreadingHTTPServer(
        (host, port), dashboard_handler(runtime, password)
    ) as server:
        logging.info("Dashboard ready on port %s", port)
        runtime.worker.start()
        try:
            server.serve_forever()
        finally:
            runtime.stopping.set()
            runtime.wakeup.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use generated readings and never connect to Home Assistant",
    )
    parser.add_argument(
        "--scenario",
        choices=("winter", "mild", "freezing", "cold-snap", "sunny"),
        default="winter",
    )
    parser.add_argument("--settings", type=Path)
    parser.add_argument(
        "--dhw",
        action="store_true",
        help="Include a simulated hot-water cylinder with --demo",
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--host", default=os.environ.get("BIND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    args = parser.parse_args()
    if args.dhw and not args.demo:
        parser.error(
            "--dhw is a simulation option. Configure live cylinder entities in settings instead"
        )
    args.data = args.data or Path(
        ("demo-dhw-data" if args.dhw else "demo-data")
        if args.demo
        else os.environ.get("DATA_DIR", "data")
    )
    if args.demo:
        client = Simulation(args.scenario, include_dhw=args.dhw)
        initial = demo_settings(include_dhw=args.dhw)
    else:
        token = os.environ.get("HA_TOKEN")
        if token_file := os.environ.get("HA_TOKEN_FILE"):
            token = Path(token_file).read_text().strip()
        url = os.environ.get("HA_URL")
        parsed = urlsplit(url or "")
        if (
            not token
            or parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            parser.error(
                "Set HA_URL and HA_TOKEN or HA_TOKEN_FILE, or start with --demo"
            )
        client = HA(url, token)
        initial = None
    if args.settings:
        initial = json.loads(args.settings.read_text())
    if initial is None and not (args.data / "settings.json").exists():
        parser.error("Supply --settings or put settings.json in the data directory")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        automatic = os.environ.get("ALLOW_AUTOMATIC", "").lower() == "true"
        password = os.environ.get("UI_PASSWORD")
        loopback = {"localhost", "127.0.0.1", "::1"}
        if (
            args.host not in loopback
            and os.environ.get("UI_PUBLISHED_ADDRESS") not in loopback
            and not password
        ):
            parser.error("Set UI_PASSWORD when the dashboard binds beyond loopback")
        serve(
            Runtime(args.data, client, initial, automatic=automatic),
            args.host,
            args.port,
            password,
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
