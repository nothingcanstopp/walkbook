"""Train on another machine and bring the run home.

    walkbook cloud robots/imago/imago.xml

With RUNPOD_API_KEY set, this rents a CPU machine from RunPod under your own account, installs
walkbook on it, sends the robot, follows the log, fetches the run and gives the machine back. The
machine removes itself when its job is over, and RunPod stops it at a deadline in any case, so a
laptop that goes to sleep does not leave it running.

With --at it uses a machine you already have, where `python -m walkbook.job` is running.

The physics is on the CPU here as everywhere in walkbook, so what you rent is cores, not a GPU.
"""

from __future__ import annotations

import io
import json
import os
import secrets
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import mujoco

from .robot import CannotTrain

RUNPOD = "https://api.runpod.io/v2"
IMAGE = "python:3.12-slim"
SOURCE = "https://github.com/nothingcanstopp/walkbook/archive/refs/heads/main.tar.gz"
BOOT = ("pip install -q torch --index-url https://download.pytorch.org/whl/cpu && "
        "pip install -q {source} && python -m walkbook.job --dir /job")


def pack(robot: Path, config: Path | None = None, clip: Path | None = None) -> tuple[bytes, str]:
    """The robot as one archive: the model with its includes folded in, the files it names, its .toml."""
    robot = Path(robot).resolve()
    spec = mujoco.MjSpec.from_file(str(robot))
    spec.compile()
    here = Path(spec.modelfiledir or robot.parent)
    root = ET.fromstring(spec.to_xml())
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    files: dict[str, Path] = {}

    # every file the model names goes into one flat folder under a new name
    for tag, key in (("mesh", "meshdir"), ("hfield", "meshdir"), ("skin", "meshdir"), ("texture", "texturedir")):
        folder = comp.get(key, comp.get("assetdir", ""))
        for el in root.iter(tag):
            for k in [k for k in el.attrib if k.startswith("file")]:
                src = Path(el.get(k))
                src = src if src.is_absolute() else here / folder / src
                files[f"{len(files):03d}_{src.name}"] = src
                el.set(k, f"{len(files) - 1:03d}_{src.name}")
    comp.attrib.pop("assetdir", None)
    comp.set("meshdir", "files")
    comp.set("texturedir", "files")

    name = robot.stem
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        def put(arc: str, data: bytes) -> None:
            info = tarfile.TarInfo(arc)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        put(f"{name}.xml", ET.tostring(root))
        side = config or robot.with_suffix(".toml")
        if Path(side).is_file():
            put(f"{name}.toml", Path(side).read_bytes())
        for arc, src in files.items():
            put(f"files/{arc}", src.read_bytes())
        if clip:
            put("clip.csv", Path(clip).read_bytes())
    return out.getvalue(), f"{name}.xml"


class Far:
    """A walkbook job server somewhere else."""

    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token

    def ask(self, method: str, path: str, body: bytes | None = None, timeout: float = 90) -> tuple[bytes, dict]:
        req = urllib.request.Request(self.url + path, data=body, method=method, headers={"X-Walkbook-Token": self.token, "User-Agent": "walkbook"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(), dict(r.headers)

    def state(self) -> dict | None:
        try:
            return json.loads(self.ask("GET", "/state", timeout=15)[0])
        except (urllib.error.URLError, OSError, ValueError):
            return None


def follow(far: Far, body: bytes, argv: list[str], out: Path, robot: Path, config: Path | None, clip: Path | None) -> Path:
    """Send the job, print its log as it grows, fetch the run."""
    from urllib.parse import quote

    far.ask("PUT", "/job?argv=" + quote(json.dumps(argv)), body, timeout=600)
    log, shown, state, quiet = b"", 0, "running", 0
    while state == "running":
        time.sleep(5)
        # the state is read first: whatever the log holds after the run has ended is all of it
        info = far.state()
        try:
            text = far.ask("GET", f"/log?from={len(log)}")[0]
        except (urllib.error.URLError, OSError):
            info = None
        if info is None:
            quiet += 1
            if quiet > 60:
                raise CannotTrain("the other machine stopped answering") from None
            continue
        quiet = 0
        log += text
        state = info["state"]
        # whole lines only. Not the robot's table, which was printed here already, and not the far
        # end's last lines, which name its own folders
        if not shown:
            at = log.find(b" robots on ")
            if at < 0:
                continue
            shown = log.rfind(b"\n", 0, at) + 1
        end = log.find(b"\n\nsaved ")
        upto = max(shown, end + 1 if end >= 0 else log.rfind(b"\n") + 1)
        print(log[shown:upto].decode(errors="replace"), end="", flush=True)
        shown = upto
    if state != "done":
        print(log[shown:].decode(errors="replace"), flush=True)
        raise CannotTrain("the run failed on the other machine, its log is above")

    out.mkdir(parents=True, exist_ok=True)
    for name in ("policy.json", "log.jsonl", "run.json", "last.pt"):
        (out / name).write_bytes(far.ask("GET", f"/file?name={name}", timeout=300)[0])
    # the policy remembers where its robot is; here that is the file the run was started from
    doc = json.loads((out / "policy.json").read_text())
    doc["robot"] = os.path.relpath(Path(robot).resolve(), out)
    side = config or Path(robot).with_suffix(".toml")
    doc["config"] = os.path.relpath(Path(side).resolve(), out) if Path(side).is_file() else None
    if clip and "clip" in doc:
        doc["clip"]["file"] = os.path.relpath(Path(clip).resolve(), out)
    (out / "policy.json").write_text(json.dumps(doc))
    return out / "policy.json"


def bye(far: Far) -> None:
    try:
        far.ask("POST", "/bye")
    except (urllib.error.URLError, OSError):
        pass


def runpod(method: str, path: str, body: dict | None = None):
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise CannotTrain("set RUNPOD_API_KEY to your own RunPod key, or use --at with a machine you already have")
    req = urllib.request.Request(RUNPOD + path, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "walkbook"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            text = r.read()
    except urllib.error.HTTPError as e:
        raise CannotTrain(f"RunPod said {e.code}: {e.read().decode(errors='replace')[:400]}") from None
    except (urllib.error.URLError, OSError) as e:
        raise CannotTrain(f"could not reach RunPod: {e}") from None
    return json.loads(text) if text else None


def said(pod_id: str, lines: int = 20) -> list[str]:
    """The last lines the machine printed. RunPod streams them, so this reads what is there and hangs up."""
    req = urllib.request.Request(f"{RUNPOD}/pods/{pod_id}/logs?tail={lines}", headers={
        "Authorization": f"Bearer {os.environ.get('RUNPOD_API_KEY', '')}", "Accept": "text/event-stream", "User-Agent": "walkbook"})
    out = []
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            for raw in r:
                if raw.startswith(b"data:"):
                    try:
                        out.append(str(json.loads(raw[5:]).get("line", "")).rstrip())
                    except ValueError:
                        pass
    except (urllib.error.URLError, OSError):
        pass
    return out[-lines:]


def alive(pod_id: str) -> bool:
    try:
        return (runpod("GET", f"/pods/{pod_id}") or {}).get("status") not in ("EXITED", "ERROR", "TERMINATED")
    except CannotTrain as e:
        return "said 404" not in str(e)


def flavors() -> list[dict]:
    got = runpod("GET", "/catalog/cpus")
    return got if isinstance(got, list) else next((v for v in got.values() if isinstance(v, list)), [])


def choose(cores: int, flavor: str | None) -> tuple[str, int, int, float | None]:
    """The machine type to rent: the one asked for, or the cheapest in stock that has this many cores."""
    cores = 1 << max(1, cores.bit_length() - 1)  # RunPod rents powers of two
    fit = []
    for f in flavors():
        most = (f.get("vcpu") or {}).get("max") or 0
        price = (f.get("price") or {}).get("securePerVcpu")
        if flavor and f.get("id") != flavor:
            continue
        if flavor or (most >= cores and f.get("availability") != "NONE"):
            n = min(cores, 1 << max(1, most.bit_length() - 1)) if most else cores
            fit.append((price if price is not None else 1e9, f["id"], n, n * (f.get("maxContainerDiskGbPerVcpu") or 10), price))
    if not fit:
        raise CannotTrain(f"RunPod has no CPU machine with {cores} cores right now" + (f" called {flavor}" if flavor else ""))
    _, fid, n, disk, price = min(fit)
    return fid, n, min(10, disk), price


def rent(name: str, cores: int, hours: float, flavor: str | None) -> tuple[dict, str]:
    fid, n, disk, price = choose(cores, flavor)
    token = secrets.token_urlsafe(24)
    stop = (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pod = runpod("POST", "/pods", {
        "name": f"walkbook-{name}", "image": IMAGE, "cpu": {"id": fid, "vcpuCount": n}, "disk": disk, "ports": ["8000/http"],
        "cmd": ["bash", "-c", BOOT.format(source=SOURCE)],
        "env": {"WALKBOOK_TOKEN": token, "PYTHONUNBUFFERED": "1", "MUJOCO_GL": "disable"},
        # the machine is gone when its job server exits, and stopped at the deadline whatever happens
        "restarts": {"policy": "NEVER", "terminateOnExit": True}, "stopAt": stop,
    })
    cost = pod.get("cost") or (price * n if price else None)
    print(f"rented {n} cores ({fid}) as {pod['id']}" + (f", ${cost:.2f} an hour" if cost else "") + f". RunPod stops it at {stop} at the latest.", flush=True)
    return pod, token


def give_back(pod_id: str) -> None:
    try:
        runpod("DELETE", f"/pods/{pod_id}")
        print(f"gave {pod_id} back", flush=True)
    except CannotTrain as e:
        if "said 404" in str(e):
            print(f"{pod_id} is gone already", flush=True)
        else:
            print(f"could not remove {pod_id} ({e}). Check with `walkbook cloud --list`", flush=True)


def listed() -> list[dict]:
    got = runpod("GET", "/pods")
    pods = got if isinstance(got, list) else next((v for v in got.values() if isinstance(v, list)), [])
    return [p for p in pods if str(p.get("name", "")).startswith("walkbook-")]


def run(robot: Path, argv: list[str], out: Path, config: Path | None = None, clip: Path | None = None, at: str | None = None,
        token: str | None = None, cores: int = 32, hours: float = 4.0, flavor: str | None = None) -> Path:
    body, main = pack(robot, config, clip)
    argv = [argv[0], main, *(["clip.csv"] if clip else []), *argv[1:]]
    print(f"{Path(robot).name} packed, {len(body) / 1e6:.1f} MB", flush=True)
    if at:
        far = Far(at, token or os.environ.get("WALKBOOK_TOKEN", ""))
        info = far.state()
        if not info:
            raise CannotTrain(f"nothing answers at {at} with this token")
        print(f"{info['threads']} threads on {info['chip']}\n", flush=True)
        try:
            return follow(far, body, argv, out, robot, config, clip)
        finally:
            bye(far)  # also when the run failed or was stopped here: that machine has done its one job

    pod, token = rent(Path(robot).stem, cores, hours, flavor)
    began = time.time()
    try:
        far = Far(f"https://{pod['id']}-8000.proxy.runpod.net", token)
        print("waiting for it to start and install walkbook", flush=True)
        last: list[str] = []
        while not (info := far.state()):
            last = said(pod["id"]) or last
            late = time.time() - began > 1200
            if late or not alive(pod["id"]):
                raise CannotTrain(("the machine did not come up in twenty minutes" if late else "the machine stopped before walkbook was up")
                                  + ". The last it said:\n  " + "\n  ".join(last or ["nothing"]))
            time.sleep(10)
        print(f"up after {(time.time() - began) / 60:.0f} min: {info['threads']} threads on {info['chip']}\n", flush=True)
        return follow(far, body, argv, out, robot, config, clip)
    finally:
        give_back(pod["id"])
        cost = pod.get("cost")
        if cost:
            print(f"about ${cost * (time.time() - began) / 3600:.2f} for {(time.time() - began) / 60:.0f} minutes", flush=True)
