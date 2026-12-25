"""Serve the annotator to this computer, or to tablets on the same network with --lan.

  python annotator/serve.py --project annotations_via.json --images data/trainable --encoded data/encoded --lan

Needs only Python. Every change is written into the project file straight away; the file as it
was when the server started is kept next to it as <name>.backup-<time>.json.
With --lan the address contains a random key, and requests without it are refused.
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "utils"))
from predictions_to_via import build_via3

PAGE = {"index.html", "star.css", "star.js", "branches.js", "branch-worker.js", "decoder-worker.js"}
LOCK = threading.Lock()


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".mjs": "text/javascript"}
    project = images = encoded = None
    key = ""
    new_key = False

    def allowed(self) -> bool:
        self.new_key = False
        if not self.key:
            return True
        given = parse_qs(urlsplit(self.path).query).get("key", [""])[0]
        cookies = [c.strip() for c in self.headers.get("Cookie", "").split(";")]
        self.new_key = secrets.compare_digest(given.encode(), self.key.encode())
        return self.new_key or f"star_key={self.key}" in cookies

    def translate_path(self, path: str) -> str:
        name = unquote(urlsplit(path).path).lstrip("/") or "index.html"
        root, rest = HERE, name
        if name == "project":
            return str(self.project)
        if name.startswith("encoded/"):
            root, rest = self.encoded, name.removeprefix("encoded/")
        elif name not in PAGE:
            root = self.images
        target = (root / rest).resolve()
        return str(target if target.is_relative_to(root.resolve()) and target.is_file() else HERE / "missing")

    def send_head(self):                                       # answers both GET and HEAD
        if self.allowed():
            return super().send_head()
        self.send_error(HTTPStatus.FORBIDDEN, "Open the address printed by serve.py")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not self.allowed():
            return self.send_error(HTTPStatus.FORBIDDEN)
        if urlsplit(self.path).path != "/save":
            return self.send_error(HTTPStatus.NOT_FOUND)
        if self.headers.get_content_type() != "application/json":  # other websites cannot send this type here
            return self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            save(self.project, json.loads(body))
        except (KeyError, TypeError, ValueError, AssertionError) as error:
            return self.send_error(HTTPStatus.BAD_REQUEST, f"Not saved: {error}")
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def end_headers(self):
        if self.new_key:
            self.send_header("Set-Cookie", f"star_key={self.key}; Path=/; HttpOnly; SameSite=Strict; Max-Age=604800")
        self.send_header("Cache-Control", "no-cache")              # reuse files, but check for newer ones
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")   # these two allow a multi-threaded decoder
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_request(self, code="-", size="-"):
        pass


def save(project: Path, change: dict) -> None:
    """Write the changed regions of one image and drop the deleted ones; all others stay as on disk."""
    vid, regions, deleted = str(change["vid"]), change["metadata"], change["deleted"]
    for r in regions.values():
        assert str(r["vid"]) == vid and all(isinstance(v, (int, float)) for v in r["xy"]), "malformed region"
    with LOCK:
        data = json.loads(project.read_text())
        assert vid in data["view"], "unknown image"
        known = data["metadata"]
        assert all(str(known[k]["vid"]) == vid for k in (*regions, *deleted) if k in known), "region id used by another image"
        data["metadata"] = {k: m for k, m in {**known, **regions}.items() if k not in deleted}
        part = project.with_suffix(".part")
        part.write_text(json.dumps(data))
        part.replace(project)


def new_project(images: Path) -> dict:
    """An empty VIA3 project listing every image of a folder."""
    names = sorted(p.name for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert names, f"no jpg or png images in {images}"
    project = build_via3([{"id": n, "file_name": n} for n in names], {}, 0, "nanostar", images.resolve().name)[0]
    project["project"].update(creator="starMeter annotator", created=int(time.time() * 1000))
    return project


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, required=True, help="VIA3 project json, edited in place; created if missing")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--encoded", type=Path, required=True, help="output folder of encode.py, with the ort/ folder in it")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="also accept tablets on this network")
    args = ap.parse_args()

    if not args.project.exists():
        args.project.write_text(json.dumps(new_project(args.images)))
    shutil.copy2(args.project, args.project.with_name(f"{args.project.stem}.backup-{time.strftime('%Y%m%d-%H%M%S')}.json"))
    Handler.project, Handler.images, Handler.encoded = args.project.resolve(), args.images, args.encoded
    server = ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port), Handler)
    print(f"This computer: http://localhost:{args.port}/", end="")
    if args.lan:
        Handler.key = secrets.token_urlsafe(9)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))                            # sends nothing; finds this computer's address
            address = s.getsockname()[0]
        print(f"?key={Handler.key}\nTablet:        http://{address}:{args.port}/?key={Handler.key}", end="")
    print(flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
