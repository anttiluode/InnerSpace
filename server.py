"""InnerSpace: a frozen Qwen explores Qwen's own concept space, watched in 3D.

python3.13 server.py              then open http://127.0.0.1:8010
python3.13 server.py --tiny       random tiny model, for checking the plumbing only
"""
import argparse
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import qwen
from explorer import Expedition, GOALS
from space import Space

HERE = os.path.dirname(os.path.abspath(__file__))


def build(args):
    if args.tiny:
        lm = qwen.tiny()
        sp = Space(lm, limit=args.limit or 600)
    else:
        print("loading Qwen3-1.7B...", flush=True)
        lm = qwen.load(args.model, args.revision, args.device)
        print("reading the 8,000 words at block 8 (cached after the first run)...", flush=True)
        sp = Space(lm, limit=args.limit, cache_dir=os.path.join(HERE, "runs"))
    return Expedition(lm, sp, goal=args.goal, start=args.start, seed=args.seed, step_delay=args.speed,
                      steer=args.steer)


def run_mind(exp, stop):
    def loop():
        while not stop.is_set():
            if exp.paused and not exp.queue:
                time.sleep(0.2)
                continue
            try:
                exp.think()
            except Exception as e:  # keep the page alive; show the error in the log
                exp.event(f"(error: {e!r})", "world")
                time.sleep(1.0)
            exp.wait(1.5)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def handler(exp):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/layout"):
                self.send(json.dumps(exp.layout()).encode())
            elif self.path.startswith("/state"):
                self.send(json.dumps(exp.state()).encode())
            elif self.path in ("/", "/index.html") or self.path.startswith("/?"):
                with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
                    self.send(f.read(), "text/html; charset=utf-8")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path.startswith("/cmd"):
                n = int(self.headers.get("Content-Length", 0))
                self.send(json.dumps(exp.command(json.loads(self.rfile.read(n) or b"{}"))).encode())
            else:
                self.send_response(404)
                self.end_headers()
    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=qwen.MODEL)
    ap.add_argument("--revision", default=qwen.REVISION)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--goal", default=GOALS[0])
    ap.add_argument("--start", default="thought", help="the word the explorer wakes up at")
    ap.add_argument("--speed", type=float, default=0.35, help="seconds per step")
    ap.add_argument("--steer", type=float, default=1.0, help="LISTEN strength, in median word lengths")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N words")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="random tiny Qwen3, plumbing only")
    args = ap.parse_args(argv)
    exp = build(args)
    stop = threading.Event()
    run_mind(exp, stop)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), handler(exp))
    url = f"http://127.0.0.1:{args.port}"
    print(f"InnerSpace is running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop.set()


if __name__ == "__main__":
    main()
