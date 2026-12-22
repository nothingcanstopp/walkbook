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
    quota, period = _cgroup("cpu.max", "cpu/cpu.cfs_quota_us"), _cgroup("", "cpu/cpu.cfs_period_us")
    if " " in quota:
        quota, period = quota.split()
    if quota.isdigit() and period.isdigit() and int(period) > 0:
        n = min(n, max(1, round(int(quota) / int(period))))
    return n


def _cgroup(new: str, old: str) -> str:
    """One line of what the container is allowed, wherever this kernel keeps it."""
    for name in (new, old):
        try:
            if name:
                with open(f"/sys/fs/cgroup/{name}") as f:
                    return f.read().strip()
        except OSError:
            pass
    return ""


def held() -> float:
    """Seconds this container has been stopped for using more than its share of the processor."""
    for line in _cgroup("cpu.stat", "cpu/cpu.stat").splitlines():
        name, _, value = line.partition(" ")
        if name == "throttled_usec" and value.isdigit():
            return int(value) / 1e6
        if name == "throttled_time" and value.isdigit():
            return int(value) / 1e9
    return 0.0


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
        cap = _cgroup("memory.max", "memory/memory.limit_in_bytes")
        if cap.isdigit():
            ram = min(ram, int(cap))
    fast = fast_cores()
    cores = f"{fast}+{slow}" if slow else str(fast)
    return {"chip": chip, "cores": cores, "ram_gb": round(ram / 2 ** 30), "os": f"{platform.system()} {platform.release()}"}
