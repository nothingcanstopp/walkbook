"""Watch a run while it trains.

A small web server inside the training process. The page is the exported page with a row of robots
and the curves. Every two seconds it asks for the new lines of the log and, when there is one, the
newest policy. So the robots on screen are fresh ones walking on what the run has learned so far.
They are not the ones being trained, and they cost the run a little speed.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from torch import nn

from . import export



def weights(agent) -> bytes:
    """The actor as one buffer: a json note of where things are, then float32."""
    parts, at = [], 0

    def put(a) -> list[int]:
        nonlocal at
        a = np.asarray(a, dtype=np.float32).ravel()
        parts.append(a.tobytes())
        at += a.size
        return [at - a.size, a.size]

    head = {"updates": agent.iter, "mean": put(agent.norm.mean), "std": put(np.sqrt(agent.norm.var + 1e-8)), "layers": []}
    for m in agent.actor:
        if isinstance(m, nn.Linear):
            head["layers"].append({"w": put(m.weight.detach().numpy()), "b": put(m.bias.detach().numpy()), "rows": m.out_features})
    text = json.dumps(head).encode()
    return struct.pack("<I", len(text)) + text + b"".join(parts)


class Watch:
    def __init__(self, world, updates: int, robots: int = 5, port: int = 8420, log: Path | None = None):
        self.page = export.live(world, robots).encode()
        self.updates = updates
        self.shown = {"iter", "minutes", "fps", "fell", "reward", "vx_err", "step", "joint_err", "end_err"}
        self.lock = threading.Lock()
        self.rows: list[dict] = []
        if log and log.is_file():
            # a run that carries on shows the curve it already has
            self.rows = [{k: v for k, v in json.loads(line).items() if k in self.shown} for line in log.read_text().splitlines() if line.strip()]
        self.net, self.at = b"", -1
        self.over = self.told = False
        self.agent = None
        watch = self

        class Answer(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlparse(self.path)
                ask = parse_qs(url.query)
                if url.path == "/":
                    return self.reply(watch.page, "text/html; charset=utf-8")
                if url.path == "/rows":
                    with watch.lock:
                        rows = watch.rows[int(ask.get("from", ["0"])[0]):]
                        over = watch.over
                    self.reply(json.dumps({"rows": rows, "updates": watch.updates, "over": over}).encode(), "application/json")
                    watch.told = watch.told or over
                    return
                if url.path == "/net":
                    with watch.lock:
                        net, at = watch.net, watch.at
                    if at < 0 or at == int(ask.get("have", ["-1"])[0]):
                        self.send_response(204)
                        self.end_headers()
                        return
                    return self.reply(net, "application/octet-stream")
                self.send_error(404)

            def reply(self, body: bytes, kind: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        for p in range(port, port + 20):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", p), Answer)
                break
            except OSError:
                continue
        else:
            raise OSError(f"no free port between {port} and {port + 19}")
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __call__(self, agent, world, logs: dict) -> None:
        """After every update: keep the line of the log, and every fifth time the policy."""
        self.agent = agent
        row = {k: v for k, v in logs.items() if k in self.shown}
        fresh = weights(agent) if agent.iter % 5 == 0 or self.at < 0 else None
        with self.lock:
            self.rows.append(row)
            if fresh:
                self.net, self.at = fresh, agent.iter

    def finish(self) -> None:
        """Hand the page the last policy and wait a moment for it to hear that training is over."""
        fresh = weights(self.agent)
        with self.lock:
            self.net, self.at, self.over = fresh, self.agent.iter, True
        until = time.time() + 8
        while not self.told and time.time() < until:
            time.sleep(0.2)
        time.sleep(2.5)
        self.server.shutdown()
