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
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
PAGE = {"index.html", "star.css", "star.js", "branches.js", "branch-worker.js", "decoder-worker.js"}
LOCK = threading.Lock()


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".mjs": "text/javascript"}
    project = images = encoded = None
    key = ""

    def allowed(self) -> bool:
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

    def do_GET(self):
        self.new_key = False
        super().do_GET() if self.allowed() else self.send_error(HTTPStatus.FORBIDDEN, "Open the address printed by serve.py")

    def do_HEAD(self):
        self.new_key = False
        super().do_HEAD() if self.allowed() else self.send_error(HTTPStatus.FORBIDDEN)

    def do_POST(self):
        self.new_key = False
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not self.allowed():
            return self.send_error(HTTPStatus.FORBIDDEN)
        if urlsplit(self.path).path != "/save":
            return self.send_error(HTTPStatus.NOT_FOUND)
        try:
            save(self.project, json.loads(body))
        except (KeyError, TypeError, ValueError, AssertionError) as error:
            return self.send_error(HTTPStatus.BAD_REQUEST, f"Not saved: {error}")
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def end_headers(self):
        if getattr(self, "new_key", False):
            self.send_header("Set-Cookie", f"star_key={self.key}; Path=/; HttpOnly; SameSite=Strict; Max-Age=604800")
        self.send_header("Cache-Control", "no-cache")              # reuse files, but check for newer ones
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")   # these two allow a multi-threaded decoder
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_request(self, code="-", size="-"):
        pass


def save(project: Path, change: dict) -> None:
    """Replace the regions of one image, leaving all other images as they are on disk."""
    vid, regions = str(change["vid"]), change["metadata"]
    for r in regions.values():
        assert str(r["vid"]) == vid and all(isinstance(v, (int, float)) for v in r["xy"]), "malformed region"
    with LOCK:
        data = json.loads(project.read_text())
        assert vid in data["view"], "unknown image"
        others = {k: m for k, m in data["metadata"].items() if str(m["vid"]) != vid}
        assert not others.keys() & regions.keys(), "region id used by another image"
        data["metadata"] = {**others, **regions}
        part = project.with_suffix(".part")
        part.write_text(json.dumps(data))
        part.replace(project)


def new_project(images: Path) -> dict:
    """An empty VIA3 project listing every image of a folder."""
    names = sorted(p.name for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    assert names, f"no jpg or png images in {images}"
    files = {str(i): {"fid": str(i), "fname": n, "type": 2, "loc": 1, "src": n} for i, n in enumerate(names, 1)}
    return {
        "project": {"pid": "__VIA_PROJECT_ID__", "rev": "__VIA_PROJECT_REV_ID__", "rev_timestamp": "__VIA_PROJECT_REV_TIMESTAMP__",
                    "pname": images.resolve().name, "creator": "starMeter annotator", "created": int(time.time() * 1000), "vid_list": list(files)},
        "config": {"file": {"loc_prefix": {"1": "", "2": "", "3": "", "4": ""}},
                   "ui": {"file_content_align": "center", "file_metadata_editor_visible": True, "spatial_metadata_editor_visible": True,
                          "spatial_region_label_attribute_id": "", "gtimeline_visible_row_count": "4"}},
        "attribute": {"1": {"aname": "class", "anchor_id": "FILE1_Z0_XY1", "type": 3, "desc": "",
                            "options": {"nanostar": "nanostar"}, "default_option_id": ""}},
        "file": files, "metadata": {}, "view": {i: {"fid_list": [i]} for i in files},
    }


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
