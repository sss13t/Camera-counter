"""Serve the project folder on 127.0.0.1 so label_tool.html can load a clip,
its seat config and the system result by itself.

    python serve_label_tool.py 20261223-135927

opens the browser on label_tool.html with that clip. Range requests are
supported so the video can be seeked. Only this computer can connect.
"""
import argparse
import os
import re
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent


class RangeHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler plus single-range 'bytes=a-b' support."""

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
        if not m or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2)))
        end = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
        end = min(end, size - 1)
        if start > end:
            self.send_error(416, "Requested Range Not Satisfiable")
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        while remaining > 0:
            chunk = source.read(min(1 << 16, remaining))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except (ConnectionResetError, BrokenPipeError):
                break
            remaining -= len(chunk)
        self._remaining = None

    def end_headers(self):
        if "Range" not in self.headers:
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def log_message(self, *args):
        pass


def find_video(clip: str) -> str:
    for p in sorted((ROOT / "videos").glob(clip + ".*")):
        return p.relative_to(ROOT).as_posix()
    raise SystemExit(f"no video named {clip}.* in videos/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", help="clip name without extension, e.g. 20261223-135927")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    params = {"video": find_video(a.clip)}
    for key, rels in (("config", [f"configs/stations_config_{a.clip}.json"]),
                      ("result", [f"output/{a.clip}_lane_result.json", f"output/{a.clip}_result.json"])):
        for rel in rels:                            # the lane counter's result first, where there is one
            if (ROOT / rel).exists():
                params[key] = rel
                break
    url = f"http://127.0.0.1:{a.port}/label_tool.html?" + urlencode(params)

    server = ThreadingHTTPServer(("127.0.0.1", a.port), partial(RangeHandler, directory=str(ROOT)))
    print("label tool:", url, "\n(Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
