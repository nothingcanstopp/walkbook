"""The far end of `walkbook cloud`: takes one robot, trains it, hands the run back.

Start it on any machine that has walkbook installed:

    python -m walkbook.job

It prints its address and a token. Whoever has both can send a robot and start a run, so it does
one job and then goes away: when the run has been fetched, or half an hour after it ended.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import machine

KEEP = ("policy.json", "log.jsonl", "run.json", "last.pt")
ALLOWED = {"--updates", "--robots", "--threads", "--seed", "--config", "--fps", "--start", "--end"}


def command(argv: list[str]) -> list[str]:
    """Only a training run, only on the files that were sent, only the knobs that are numbers or names."""
    if not argv or argv[0] not in ("train", "mimic"):
        raise ValueError("the job is `train` or `mimic`")
    for a in argv[1:]:
        if a.startswith("--") and a not in ALLOWED:
            raise ValueError(f"{a} cannot be set from far away")
        if a.startswith("/") or ".." in a:
            raise ValueError(f"{a} points outside the job")
    return [sys.executable, "-m", "walkbook.cli", *argv, "--out", "runs", "--name", "job"]


class Job:
    def __init__(self, work: Path):
        self.work, self.proc, self.born, self.ended = work, None, time.time(), None
        self.lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.proc is None:
            return "idle"
        code = self.proc.poll()
        if code is None:
            return "running"
        self.ended = self.ended or time.time()
        return "done" if code == 0 and (self.work / "runs/job/policy.json").is_file() else "failed"

    def start(self, body: bytes, argv: list[str]) -> None:
        with self.lock:
            if self.proc is not None:
                raise ValueError("this server already has its job")
            cmd = command(argv)
            self.work.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
                tar.extractall(self.work, filter="data")
            log = open(self.work / "train.log", "wb")
            self.proc = subprocess.Popen(cmd, cwd=self.work, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})

    def stale(self) -> bool:
        """Nobody sent a job for twenty minutes, or nobody fetched the run for thirty."""
        self.state
        return (self.proc is None and time.time() - self.born > 1200) or (self.ended is not None and time.time() - self.ended > 1800)


def serve(port: int, work: Path, token: str) -> None:
    job = Job(work)
    info = {**machine.describe(), "threads": machine.fast_cores()}
    bye = threading.Event()

    class Answer(BaseHTTPRequestHandler):
        def go(self) -> None:
            url = urlparse(self.path)
            ask = {k: v[0] for k, v in parse_qs(url.query).items()}
            if not secrets.compare_digest(self.headers.get("X-Walkbook-Token", ""), token):
                return self.reply(403, b"wrong token")
            try:
                if self.command == "GET" and url.path == "/state":
                    return self.reply(200, json.dumps({"state": job.state, **info}).encode())
                if self.command == "PUT" and url.path == "/job":
                    body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    job.start(body, json.loads(ask.get("argv", "[]")))
                    return self.reply(200, b"started")
                if self.command == "GET" and url.path == "/log":
                    log = work / "train.log"
                    text = b""
                    if log.is_file():
                        with log.open("rb") as f:
                            f.seek(int(ask.get("from", 0)))
                            text = f.read()
                    return self.reply(200, text, {"X-State": job.state})
                if self.command == "GET" and url.path == "/file" and ask.get("name") in KEEP:
                    f = work / "runs/job" / ask["name"]
                    return self.reply(200, f.read_bytes()) if f.is_file() else self.reply(404, b"not there")
                if self.command == "POST" and url.path == "/bye":
                    self.reply(200, b"bye")
                    return bye.set()
            except (ValueError, tarfile.TarError, json.JSONDecodeError) as e:
                return self.reply(400, str(e).encode())
            self.reply(404, b"no such thing")

        do_GET = do_PUT = do_POST = go

        def reply(self, code: int, body: bytes, more: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (more or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"walkbook job on port {port}, {info['threads']} threads on {info['chip']}", flush=True)
    while not bye.wait(5):
        if job.stale():
            print("nobody came back, going away", flush=True)
            break
    if job.proc is not None and job.proc.poll() is None:
        job.proc.terminate()
    server.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m walkbook.job", description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dir", default="job", help="where the robot and the run are kept")
    args = ap.parse_args()
    token = os.environ.get("WALKBOOK_TOKEN") or secrets.token_urlsafe(24)
    if not os.environ.get("WALKBOOK_TOKEN"):
        print(f"token {token}", flush=True)
    serve(args.port, Path(args.dir).resolve(), token)


if __name__ == "__main__":
    main()
