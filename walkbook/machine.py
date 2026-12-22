"""What computer this is, for the thread count and for the times table."""

from __future__ import annotations

import os
import platform
import subprocess


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def fast_cores() -> int:
    """Performance cores on Apple Silicon (the efficiency cores slow the pool down), all cores elsewhere."""
    n = _sysctl("hw.perflevel0.physicalcpu") if platform.system() == "Darwin" else ""
    if n.isdigit() and int(n) > 0:
        return int(n)
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    # a container is often given fewer cores than the machine under it has
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


def describe() -> dict:
    chip, slow, ram = platform.processor() or platform.machine(), 0, 0
    if platform.system() == "Darwin":
        chip = _sysctl("machdep.cpu.brand_string") or chip
        slow = int(_sysctl("hw.perflevel1.physicalcpu") or 0)
        ram = int(_sysctl("hw.memsize") or 0)
    elif os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            chip = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), chip)
        with open("/proc/meminfo") as f:
            ram = int(next(line for line in f if line.startswith("MemTotal")).split()[1]) * 1024
    fast = fast_cores()
    cores = f"{fast}+{slow}" if slow else str(fast)
    return {"chip": chip, "cores": cores, "ram_gb": round(ram / 2 ** 30), "os": f"{platform.system()} {platform.release()}"}
