"""Walk a trained policy on one robot and measure it.

The report answers two questions. Does it walk: how far it got, how often it fell, how far it wandered
off its line. And is the motor enough: for every driven joint, the most torque and speed the walk
asked for, as a share of what the motor can give.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from . import robot as R
from .env import STEP, TOUCH, Layout, observe, rotate, unrotate, yaw_of
from .robot import DECIMATION, Robot


class Policy:
    """The network as numpy, read from policy.json."""

    def __init__(self, path: Path):
        path = Path(path)
        if path.is_dir():
            path = path / "policy.json"
        if not path.is_file():
            raise R.CannotTrain(f"{path} does not exist")
        self.path = path
        self.doc = doc = json.loads(path.read_text())
        self.kind = doc.get("kind", "walk")
        self.mean, self.std = np.array(doc["mean"]), np.array(doc["std"])
        self.layers = [(np.array(l["w"]), np.array(l["b"])) for l in doc["layers"]]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.mean) / self.std, -10, 10)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return np.clip(x, -1, 1)

    def robot(self, model: str | Path | None = None) -> Robot:
        """The robot this policy was trained on, with the stance and gains it was trained with."""
        doc, here = self.doc, self.path.parent
        path = Path(model) if model else here / doc["robot"]
        if not path.is_file():
            raise R.CannotTrain(f"{self.path} was trained on {Path(doc['robot']).name}, which is not at {path}. Say where it is with --robot")
        side = here / doc["config"] if doc.get("config") else None
        robot = R.load(path, side if side and side.is_file() else None, whole=self.kind == "mimic")
        if robot.drive != doc["drive"]:
            raise R.CannotTrain(f"{self.path} drives {len(doc['drive'])} joints that are not the ones {robot.path.name} has now")
        robot.stance, robot.scale = doc["stance"], doc["scale"]
        robot.height, robot.walk_speed, robot.stride_hz, robot.swing = doc["height"], doc["walk_speed"], doc["stride_hz"], doc["swing"]
        R.regain(robot, doc["kp"], doc["kd"])
        return robot

    def clip(self, robot: Robot, file: str | Path | None = None):
        """The recording a mimic policy follows."""
        from .mimic import Clip

        c = self.doc["clip"]
        path = Path(file) if file else self.path.parent / c["file"]
        if not path.is_file():
            raise R.CannotTrain(f"{self.path} follows {Path(c['file']).name}, which is not at {path}. Say where it is with --clip")
        return Clip(robot, path, c["fps"], c["start"], c["end"])


class Walker:
    """One robot, stepped the way training steps it."""

    def __init__(self, robot: Robot, policy: Policy):
        self.robot, self.policy = robot, policy
        self.m, self.lay = robot.model, Layout(robot)
        self.d = mujoco.MjData(self.m)
        self.state = np.zeros(mujoco.mj_stateSize(self.m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        self.clock = 2 * math.pi * robot.stride_hz * STEP
        self.cmd = np.zeros(3)
        self.stand()

    def stand(self, xy=(0.0, 0.0), yaw: float = 0.0) -> None:
        m, d, lay, robot = self.m, self.d, self.lay, self.robot
        mujoco.mj_resetData(m, d)
        qa = lay.pos - 1
        d.qpos[qa:qa + 3] = (*xy, robot.height + 0.005)
        turn = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        mujoco.mju_mulQuat(d.qpos[qa + 3:qa + 7], turn, np.array(robot.quat))
        for j, v in robot.stance.items():
            d.qpos[m.joint(j).qposadr[0]] = v
        d.ctrl[:] = lay.rest
        mujoco.mj_forward(m, d)
        self.last = np.zeros(len(robot.drive))
        self.phase = 0.0

    def read(self) -> np.ndarray:
        mujoco.mj_getState(self.m, self.d, self.state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return self.state

    def step(self) -> tuple[np.ndarray, np.ndarray]:
        """One policy step. Returns the torque and the joint speed of the driven joints on each physics step."""
        lay, d = self.lay, self.d
        s = self.read()
        a = self.policy(observe(lay, s, self.cmd, self.phase, self.last))
        d.ctrl[lay.act] = lay.target(a, self.phase, self.cmd.any())
        tau, qd = np.zeros((DECIMATION, len(a))), np.zeros((DECIMATION, len(a)))
        for i in range(DECIMATION):
            mujoco.mj_step(self.m, d)
            tau[i], qd[i] = d.sensordata[lay.frc], d.qvel[lay.qd - 1 - self.m.nq]
        self.last = a
        self.phase = (self.phase + self.clock) % (2 * math.pi)
        return tau, qd

    def pose(self) -> tuple[np.ndarray, float, float]:
        """Where the base is, which way it faces, and how upright it is (1 as in the stance)."""
        s = self.read()
        quat = s[self.lay.pos + 3:self.lay.pos + 7]
        up = float(unrotate(quat, np.array([0.0, 0.0, -1.0])) @ self.lay.down0)
        rel = np.zeros(4)
        mujoco.mju_mulQuat(rel, quat, np.array([self.lay.quat0[0], *(-self.lay.quat0[1:])]))
        return s[self.lay.pos:self.lay.pos + 3].copy(), float(yaw_of(rel)), up


def motors(robot: Robot, peak_tau: np.ndarray, rms: np.ndarray, peak_qd: np.ndarray) -> dict:
    """For every driven joint, what the motion asked of the motor and how much of the motor that is."""
    joints = {}
    for k, j in enumerate(robot.drive):
        row = {"peak_nm": round(float(peak_tau[k]), 2), "rms_nm": round(float(rms[k]), 2), "peak_rad_s": round(float(peak_qd[k]), 2)}
        if j in robot.peak:
            row["share_of_peak_torque"] = round(float(peak_tau[k] / robot.peak[j]), 3)
        if j in robot.rated:
            row["share_of_rated_torque"] = round(float(rms[k] / robot.rated[j]), 3)
        if j in robot.speed:
            row["share_of_no_load_speed"] = round(float(peak_qd[k] / robot.speed[j]), 3)
        joints[j] = row
    return joints


def follow(robot: Robot, policy: Policy, clip) -> dict:
    """Play a mimic policy through its clip once. When it loses the clip it is put back on it and goes on."""
    from . import mimic

    m, lay = robot.model, Layout(robot)
    d = mujoco.MjData(m)
    s0 = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(m, d, s0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    state = s0.copy()
    na = len(robot.drive)

    def onto(frame: int) -> None:
        mujoco.mj_setState(m, d, clip.state(lay, s0, np.array([frame]))[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mujoco.mj_forward(m, d)

    onto(0)
    last = np.zeros(na)
    lost = []
    peak_tau, peak_qd, sq, count = np.zeros(na), np.zeros(na), np.zeros(na), 0
    joint_sq, base, ends = 0.0, [], []
    for f in range(clip.n - 1):
        mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        a = policy(mimic.observe(lay, clip, state, f, last))
        d.ctrl[lay.act] = np.clip(clip.q[f + 1] + lay.scale * a, lay.lo, lay.hi)
        for _ in range(DECIMATION):
            mujoco.mj_step(m, d)
            tau, qd = d.sensordata[lay.frc], d.qvel[lay.qd - 1 - m.nq]
            peak_tau, peak_qd = np.maximum(peak_tau, np.abs(tau)), np.maximum(peak_qd, np.abs(qd))
            sq += tau ** 2
            count += 1
        last = a
        g = f + 1
        off = d.qpos[lay.pos - 1:lay.pos + 2] - clip.pos[g]
        turn = float(np.linalg.norm(mimic._between(d.qpos[lay.pos + 2:lay.pos + 6], clip.quat[g])))
        err = d.xpos[clip.ends] - clip.at[g]
        if not np.isfinite(d.qpos).all() or abs(off[2]) > 0.25 or np.linalg.norm(off[:2]) > 0.5 or turn > 0.9 or (np.abs(err[:, 2]) > 0.3).any():
            lost.append(round(g * STEP, 2))
            onto(g)
            last = np.zeros(na)
            continue
        joint_sq += float(((d.qpos[lay.q - 1] - clip.q[g]) ** 2).mean())
        base.append(float(np.linalg.norm(off)))
        ends.append(float(np.linalg.norm(err, axis=1).mean()))
    kept = max(len(base), 1)
    return {
        "clip": clip.name, "seconds": round((clip.n - 1) * STEP, 2), "lost": len(lost), "lost_at_s": lost,
        "joints_off_deg": round(math.degrees(math.sqrt(joint_sq / kept)), 2),
        "base_off_cm": round(100 * float(np.mean(base or [0])), 1), "base_off_cm_most": round(100 * float(np.max(base or [0])), 1),
        "ends_off_cm": round(100 * float(np.mean(ends or [0])), 1),
        "joints": motors(robot, peak_tau, np.sqrt(sq / max(count, 1)), peak_qd),
    }


def walk(walker: Walker, speed: float, seconds: float) -> dict:
    robot, lay = walker.robot, walker.lay
    walker.stand()
    walker.cmd[:] = (speed, 0.0, 0.0)
    falls, tilt, heights = [], 0.0, []
    forward = sideways = 0.0
    last_xy, yaw0 = np.zeros(2), 0.0
    turned, last_yaw = 0.0, 0.0
    steps, was_down = 0, np.ones(len(robot.feet), dtype=bool)
    peak_tau = np.zeros(len(robot.drive))
    peak_qd = np.zeros(len(robot.drive))
    sq, count = np.zeros(len(robot.drive)), 0
    for i in range(int(round(seconds / STEP))):
        tau, qd = walker.step()
        peak_tau = np.maximum(peak_tau, np.abs(tau).max(0))
        peak_qd = np.maximum(peak_qd, np.abs(qd).max(0))
        sq += (tau ** 2).sum(0)
        count += len(tau)
        pos, yaw, up = walker.pose()
        move = pos[:2] - last_xy
        forward += move[0] * math.cos(yaw0) + move[1] * math.sin(yaw0)
        sideways += -move[0] * math.sin(yaw0) + move[1] * math.cos(yaw0)
        turned += (yaw - last_yaw + math.pi) % (2 * math.pi) - math.pi
        last_xy, last_yaw = pos[:2].copy(), yaw
        tilt = max(tilt, math.degrees(math.acos(min(1.0, max(-1.0, up)))))
        heights.append(pos[2])
        down = walker.d.sensordata[lay.gap] < TOUCH
        steps += int((down & ~was_down).sum())
        was_down = down
        if up < 0.7 or pos[2] < 0.55 * robot.height or not np.isfinite(pos).all():
            falls.append(round((i + 1) * STEP, 2))
            walker.stand(last_xy if np.isfinite(last_xy).all() else (0.0, 0.0), yaw0)
            was_down[:] = True
    joints = motors(robot, peak_tau, np.sqrt(sq / max(count, 1)), peak_qd)
    return {
        "asked_mps": round(speed, 3), "seconds": seconds, "falls": len(falls), "fell_at_s": falls,
        "forward_m": round(forward, 3), "sideways_m": round(sideways, 3), "speed_mps": round(forward / seconds, 3),
        "turned_deg": round(math.degrees(turned), 1), "most_tilt_deg": round(tilt, 1), "height_m": round(float(np.mean(heights)), 3),
        "steps": steps, "stride_m": round(2 * forward / steps, 3) if steps else None, "joints": joints,
    }


def report(policy_path: Path, speeds: list[float] | None = None, seconds: float = 20.0, model: str | None = None, clip: str | None = None) -> dict:
    policy = Policy(policy_path)
    robot = policy.robot(model)
    rep = {"robot": robot.name, "kg": round(robot.mass, 2), "updates": policy.doc["updates"], "training_steps": policy.doc["steps"]}
    if policy.kind == "mimic":
        rep["clips"] = [follow(robot, policy, policy.clip(robot, clip))]
    else:
        walker = Walker(robot, policy)
        rep["walks"] = [walk(walker, v, seconds) for v in (speeds or [robot.walk_speed])]
    return rep


def _table(joints: dict) -> list[str]:
    rows = [f"  {'joint':26s} {'peak torque':>12s} {'of peak':>8s} {'rms':>9s} {'of rated':>9s} {'peak speed':>11s} {'of no-load':>11s}"]
    for j, r in joints.items():
        pct = lambda k: f"{r[k] * 100:.0f} %" if k in r else "-"
        rows.append(f"  {j:26s} {r['peak_nm']:8.1f} N m {pct('share_of_peak_torque'):>8s} {r['rms_nm']:5.1f} N m {pct('share_of_rated_torque'):>9s} "
                    f"{r['peak_rad_s']:5.1f} rad/s {pct('share_of_no_load_speed'):>11s}")
    # the short answer under the table
    rows.append("")
    worst = lambda k: max(((r[k], j) for j, r in joints.items() if k in r), default=None)
    top = worst("share_of_peak_torque")
    if top is None:
        rows.append("  no torque limits are known, so there is nothing to compare the torques with")
    elif top[0] >= 0.98:
        hit = [j for j, r in joints.items() if r.get("share_of_peak_torque", 0) >= 0.98]
        rows.append(f"  {', '.join(hit)} ran into the torque limit: too small a motor for this motion")
    else:
        rows.append(f"  no motor reached its torque limit. Closest: {top[1]} at {top[0] * 100:.0f} %")
    hot = worst("share_of_rated_torque")
    if hot and hot[0] > 1:
        rows.append(f"  {hot[1]} holds {hot[0] * 100:.0f} % of its rated torque on average: it would run hot")
    fast = worst("share_of_no_load_speed")
    if fast and fast[0] > 1:
        rows.append(f"  {fast[1]} has to turn at {fast[0] * 100:.0f} % of its no-load speed: the real motor cannot")
    return rows


def show(rep: dict) -> str:
    rows = []
    for c in rep.get("clips", []):
        rows.append(f"{rep['robot']} copying {c['clip']}: {c['seconds']:g} s")
        rows.append(f"  lost it  {c['lost']}" + (f" (at {', '.join(f'{t:g}' for t in c['lost_at_s'][:12])}{' ...' if c['lost'] > 12 else ''} s)" if c["lost"] else ""))
        rows.append(f"  joints   {c['joints_off_deg']:.1f} deg off the recording")
        rows.append(f"  base     {c['base_off_cm']:.1f} cm off, {c['base_off_cm_most']:.1f} cm at most")
        rows.append(f"  ends     hands and feet {c['ends_off_cm']:.1f} cm off")
        rows += ["", *_table(c["joints"]), ""]
    for w in rep.get("walks", []):
        rows.append(f"{rep['robot']}: {w['seconds']:g} s, asked for {w['asked_mps']:.2f} m/s")
        rows.append(f"  went     {w['forward_m']:.2f} m forward, {w['speed_mps']:.2f} m/s")
        rows.append(f"  drift    {abs(w['sideways_m']):.2f} m off the line, turned {abs(w['turned_deg']):.1f} deg")
        fell = f"{w['falls']}" + (f" (at {', '.join(f'{t:g}' for t in w['fell_at_s'])} s)" if w["falls"] else "")
        rows.append(f"  falls    {fell}")
        rows.append(f"  tilt     {w['most_tilt_deg']:.1f} deg at most")
        rows.append(f"  height   {w['height_m']:.2f} m")
        if w["steps"]:
            rows.append(f"  steps    {w['steps']}, {w['stride_m']:.2f} m a stride")
        rows += ["", *_table(w["joints"]), ""]
    return "\n".join(rows)
