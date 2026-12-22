"""walkbook look | train | mimic | cloud | play | export | times"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from .robot import CannotTrain, load


def look(args) -> int:
    print(load(args.robot, args.config).describe())
    return 0


def _run(args, robot, world) -> int:
    from . import ppo

    out = Path(args.out) / (args.name or robot.name)
    watch = None
    if args.watch:
        from .watch import Watch

        watch = Watch(world, args.updates, port=args.port, log=out / "log.jsonl" if args.resume else None)
        print(f"watch it at {watch.url}\n")
    path = ppo.train(world, out, args.updates, args.seed, args.resume, watch)
    if watch and watch.agent:
        watch.finish()
    print(f"\nsaved {path}\n")
    print(row(out))
    print(f"\nnext: walkbook play {out}")
    return 0


def train(args) -> int:
    from . import machine
    from .env import Walk

    robot = load(args.robot, args.config)
    print(robot.describe(), "\n")
    return _run(args, robot, Walk(robot, args.robots, args.threads or machine.fast_cores(), args.seed))


def mimic(args) -> int:
    from . import machine
    from .mimic import Clip, Mimic

    robot = load(args.robot, args.config, whole=True)
    clip = Clip(robot, args.clip, args.fps, args.start, args.end)
    print(f"{robot.name} copying {clip.name}: {clip.n * 0.02:.0f} s of motion, {len(robot.drive)} joints\n")
    if not args.name:
        args.name = f"{robot.name}_{clip.name}"
    return _run(args, robot, Mimic(robot, clip, args.robots, args.threads or machine.fast_cores(), args.seed))


def cloud(args) -> int:
    from . import cloud as C

    if args.list:
        for p in C.listed():
            print(p.get("id"), p.get("name"), p.get("status"), f"${p.get('cost')} an hour")
        return 0
    if args.stop:
        C.give_back(args.stop)
        return 0
    if not args.robot:
        raise CannotTrain("which robot?")
    # a robot that cannot be read should fail here, not on a rented machine
    robot = load(args.robot, args.config, whole=bool(args.clip))
    print(robot.describe(), "\n")
    argv, clip, name = ["train"], None, robot.name
    if args.clip:
        from .mimic import Clip

        clip = Clip(robot, args.clip, args.fps, args.start, args.end)
        argv = ["mimic", "--fps", str(args.fps), "--start", str(args.start)] + (["--end", str(args.end)] if args.end is not None else [])
        name = f"{robot.name}_{clip.name}"
        print(f"{robot.name} copying {clip.name}: {clip.n * 0.02:.0f} s of motion, {len(robot.drive)} joints\n")
    argv += ["--updates", str(args.updates), "--robots", str(args.robots), "--seed", str(args.seed)]
    if args.threads:
        argv += ["--threads", str(args.threads)]
    out = Path(args.out) / (args.name or name)
    try:
        path = C.run(Path(args.robot), argv, out, args.config, clip and clip.path, args.at, args.token, args.cores, args.hours, args.flavor)
    except KeyboardInterrupt:
        print("\nstopped. Nothing was fetched")
        return 130
    print(f"\nsaved {path}\n")
    print(row(out))
    print(f"\nnext: walkbook play {out}")
    return 0


def play(args) -> int:
    from . import play as P

    rep = P.report(args.run, args.speed, args.seconds, args.robot, args.clip)
    print(P.show(rep))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1))
        print(f"saved {args.json}")
    return 0


def export(args) -> int:
    from . import export as E

    out = E.page(Path(args.run), Path(args.out) if args.out else None, args.robot, args.clip)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB). Open it in a browser, or put it anywhere that serves files.")
    return 0


def row(run: Path) -> str:
    """One line of the README's table, from a run that finished on this machine."""
    info = json.loads((run / "run.json").read_text())
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    fps = statistics.median(r["fps"] for r in log)
    last = log[-1]
    return (f"| {info['chip']} | {info['cores']} | {info['ram_gb']} GB | {info['robot']} | {info['robots']} x {info['threads']} | "
            f"{last['iter']} | {last['steps'] / 1e6:.0f} M | {fps / 1e3:.1f} k | {last['minutes']:.1f} min |")


def times(args) -> int:
    print("| chip | cores | memory | robot | robots x threads | updates | steps | steps per second | wall time |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(row(Path(args.run)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="walkbook", description="Teach a legged robot to walk on a MacBook.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("look", help="read a robot file and say what was found in it")
    p.add_argument("robot")
    p.add_argument("--config", help="a .toml other than the one next to the robot")
    p.set_defaults(func=look)

    def knobs(p) -> None:
        p.add_argument("--config", help="a .toml other than the one next to the robot")
        p.add_argument("--name", help="folder name under runs/")
        p.add_argument("--out", default="runs")
        p.add_argument("--updates", type=int, default=1500)
        p.add_argument("--robots", type=int, default=4096)
        p.add_argument("--threads", type=int, help="default: the performance cores")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--resume", action="store_true", help="carry on from the last checkpoint")
        p.add_argument("--watch", action="store_true", help="serve a page that shows the run while it trains")
        p.add_argument("--port", type=int, default=8420, help="where --watch listens")

    p = sub.add_parser("train", help="train a walk")
    p.add_argument("robot")
    knobs(p)
    p.set_defaults(func=train)

    p = sub.add_parser("mimic", help="train the robot to copy a recorded motion")
    p.add_argument("robot")
    p.add_argument("clip", help="csv: base position, base quaternion (x y z w), joint angles")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--start", type=float, default=0.0, help="seconds into the clip")
    p.add_argument("--end", type=float, help="seconds into the clip")
    knobs(p)
    p.set_defaults(func=mimic)

    p = sub.add_parser("cloud", help="train on a rented machine, or on another one of yours")
    p.add_argument("robot", nargs="?")
    p.add_argument("--clip", help="a recording to copy, as in `walkbook mimic`, with its --fps, --start and --end")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float)
    p.add_argument("--config", help="a .toml other than the one next to the robot")
    p.add_argument("--name", help="folder name under runs/")
    p.add_argument("--out", default="runs")
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--robots", type=int, default=4096)
    p.add_argument("--threads", type=int, help="default: all the cores of the other machine")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cores", type=int, default=32, help="how many to rent")
    p.add_argument("--flavor", help="a RunPod CPU type, instead of the cheapest with that many cores")
    p.add_argument("--hours", type=float, default=4.0, help="RunPod stops the rented machine after this long, whatever happens")
    p.add_argument("--at", help="address of a machine where `python -m walkbook.job` runs, instead of renting")
    p.add_argument("--token", help="the token that machine printed")
    p.add_argument("--list", action="store_true", help="rented machines that are still there")
    p.add_argument("--stop", metavar="ID", help="give one back")
    p.set_defaults(func=cloud)

    p = sub.add_parser("play", help="walk a trained policy and print what it measured")
    p.add_argument("run", help="a run folder or a policy.json")
    p.add_argument("--speed", type=float, nargs="+", help="m/s to ask for; several give several walks")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--json", help="also write the report here")
    p.add_argument("--robot", help="the robot file, if it is not where the policy remembers it")
    p.add_argument("--clip", help="the motion file of a mimic policy, if it has moved")
    p.set_defaults(func=play)

    p = sub.add_parser("export", help="one web page with the robot walking in it")
    p.add_argument("run", help="a run folder or a policy.json")
    p.add_argument("-o", "--out", help="default: <run>/<robot>.html")
    p.add_argument("--robot", help="the robot file, if it is not where the policy remembers it")
    p.add_argument("--clip", help="the motion file of a mimic policy, if it has moved")
    p.set_defaults(func=export)

    p = sub.add_parser("times", help="this machine's row for the table in the README")
    p.add_argument("run", help="a finished run folder")
    p.set_defaults(func=times)

    args = ap.parse_args()
    try:
        return args.func(args)
    except CannotTrain as e:
        print(f"walkbook: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
