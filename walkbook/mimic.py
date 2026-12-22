"""The second mode: copy a recorded motion instead of walking to a command.

A clip is a table with one row per frame: where the base is (x y z), how it is turned (quaternion,
x y z w) and the angle of every driven joint, in the order the model has them. The clips of the
LAFAN1 retargeting dataset for the Unitree G1 are in this form at 30 frames a second.

Every robot starts somewhere in the clip, in the pose and at the speed the clip has there, and is
paid for staying on it. The policy sees the next frame and how far it is off the recording, and
answers with corrections: target = the clip's joint angles + reach * action. With the action at zero
the servos already chase the recording, so what is left to learn is balance.
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from .env import Layout, unrotate
from .robot import DECIMATION, STEP, CannotTrain, Robot

# reward weights, per second
W = dict(pose=1.0, spin=0.3, root=0.8, facing=0.8, ends=1.0, torque=-0.2, rate=-0.03, limit=-5.0)
LOST = -1.0  # once, when it is too far from the clip to go on
LOOK = 2  # frames ahead the policy is shown
DOWN = np.array([0.0, 0.0, -1.0])


def _slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    dot = (a * b).sum(-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0, 1)
    th = np.arccos(dot)
    s = np.sin(th)
    t = t[:, None]
    wa = np.where(s < 1e-6, 1 - t, np.sin((1 - t) * th) / np.maximum(s, 1e-12))
    wb = np.where(s < 1e-6, t, np.sin(t * th) / np.maximum(s, 1e-12))
    q = wa * a + wb * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The turn that takes quaternion a to b, as an axis times an angle in a's frame. Batched, w x y z."""
    w = (a * b).sum(-1)
    v = a[..., :1] * b[..., 1:] - b[..., :1] * a[..., 1:] - np.cross(a[..., 1:], b[..., 1:])
    flip = np.where(w < 0, -1.0, 1.0)
    w, v = w * flip, v * flip[..., None]
    n = np.linalg.norm(v, axis=-1)
    angle = 2 * np.arctan2(n, w)
    return v * (angle / np.maximum(n, 1e-9))[..., None]


def _yaw(q: np.ndarray) -> np.ndarray:
    """Which way a quaternion (w x y z) faces, seen from above."""
    return np.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def _level(points: np.ndarray, base: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Points as seen from over the base, turned so the base faces +x. Heights stay heights above the floor."""
    d = points - base[..., None, :] * np.array([1.0, 1.0, 0.0])
    yaw = _yaw(quat)[..., None]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * d[..., 0] + s * d[..., 1], c * d[..., 1] - s * d[..., 0], d[..., 2]], -1)


def apart(lay: Layout, clip, state: np.ndarray, f, at: np.ndarray):
    """How far a robot is from frame f of the clip: the base's offset, its turn, its tilt, and where its
    hands, head and feet are against where the clip has them. The last is taken around the robot's own
    base, so a robot that has drifted a step to the side but moves right is not punished twice."""
    pos, quat = state[..., lay.pos:lay.pos + 3], state[..., lay.pos + 3:lay.pos + 7]
    off = pos - clip.pos[f]
    turn = np.linalg.norm(_between(quat, clip.quat[f]), axis=-1)
    tilt = np.arccos(np.clip((unrotate(quat, np.broadcast_to(DOWN, off.shape)) * clip.down[f]).sum(-1), -1.0, 1.0))
    return off, turn, tilt, _level(at, pos, quat) - clip.rel[f]


def gone(off, turn, tilt, ends) -> np.ndarray:
    """Too far from the clip to go on: fallen over, sunk, or somewhere else altogether."""
    return ((np.abs(off[..., 2]) > 0.25) | (tilt > 0.8) | (np.abs(ends[..., 2]) > 0.3).any(-1)
            | (np.linalg.norm(off[..., :2], axis=-1) > 1.0) | (turn > 1.5))


class Clip:
    """A recording at the policy's rate, with its speeds and where its bodies are in every frame."""

    def __init__(self, robot: Robot, path: str | Path, fps: float = 30.0, start: float = 0.0, end: float | None = None):
        m = robot.model
        self.path, self.fps, self.start, self.end = Path(path).resolve(), fps, start, end
        try:
            raw = np.loadtxt(path, delimiter=",", ndmin=2)
        except (OSError, ValueError) as e:
            raise CannotTrain(f"could not read {path} as a table of numbers: {e}") from None
        na = len(robot.drive)
        if raw.shape[1] != 7 + na:
            raise CannotTrain(f"{path} has {raw.shape[1]} columns; {robot.name} needs 7 for the base and {na} for its joints")
        a, b = int(start * fps), (len(raw) if end is None else min(len(raw), int(end * fps) + 1))
        raw = raw[a:b]
        if len(raw) < fps:
            raise CannotTrain(f"less than a second of motion between {start} s and {end} s in {path}")
        t = np.arange(int((len(raw) - 1) / fps / STEP) + 1) * STEP * fps
        i = np.minimum(t.astype(int), len(raw) - 2)
        f = (t - i)[:, None]
        self.pos = raw[i, :3] * (1 - f) + raw[i + 1, :3] * f
        xyzw = _slerp(raw[i, 3:7], raw[i + 1, 3:7], f[:, 0])
        self.quat = np.concatenate([xyzw[:, 3:], xyzw[:, :3]], 1)
        self.q = raw[i, 7:] * (1 - f) + raw[i + 1, 7:] * f
        self.n = n = len(t)
        self.name = Path(path).stem

        # the file's joint order is the model's; the policy's is robot.drive
        order = sorted(robot.drive, key=lambda j: m.joint(j).qposadr[0])
        self.q = self.q[:, [order.index(j) for j in robot.drive]]

        self.vel = np.gradient(self.pos, STEP, axis=0)
        self.qd = np.gradient(self.q, STEP, axis=0)
        nxt = np.concatenate([self.quat[1:], self.quat[-1:]])
        self.spin = _between(self.quat, nxt) / STEP  # in the base's own frame, as MuJoCo keeps it

        # where the tracked bodies are, by posing the model frame by frame
        lay = Layout(robot)
        d = mujoco.MjData(m)
        self.ends = [b for b in range(1, m.nbody) if not (m.body_parentid == b).any()]
        self.ends += [m.body(f).id for f in robot.feet if m.body(f).id not in self.ends]
        self.at = np.zeros((n, len(self.ends), 3))
        floor = int(m.sensor_refid[m.sensor(f"wb_gap_{robot.feet[0]}").id])
        low, fromto = np.inf, np.zeros(6)
        feet = [g for g in range(m.ngeom) if m.geom_bodyid[g] in [m.body(f).id for f in robot.feet]]
        for k in range(n):
            d.qpos[lay.pos - 1:lay.pos + 2] = self.pos[k]
            d.qpos[lay.pos + 2:lay.pos + 6] = self.quat[k]
            d.qpos[lay.q - 1] = self.q[k]
            mujoco.mj_kinematics(m, d)
            self.at[k] = d.xpos[self.ends]
            if k % 5 == 0:
                low = min(low, min(mujoco.mj_geomDistance(m, d, g, floor, 10.0, fromto) for g in feet))
        # a retargeted clip can float or sink a little: put its lowest footstep on the floor
        self.pos[:, 2] -= low
        self.at[:, :, 2] -= low
        self.lifted = float(low)
        self.rel = _level(self.at, self.pos, self.quat)
        self.down = unrotate(self.quat, np.broadcast_to(DOWN, self.pos.shape))

    def state(self, lay: Layout, s0: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """MuJoCo states with the robot on the clip at these frames."""
        s = np.tile(s0, (len(frames), 1))
        s[:, lay.pos:lay.pos + 3] = self.pos[frames]
        s[:, lay.pos + 3:lay.pos + 7] = self.quat[frames]
        s[:, lay.q] = self.q[frames]
        s[:, lay.vel:lay.vel + 3] = self.vel[frames]
        s[:, lay.vel + 3:lay.vel + 6] = self.spin[frames]
        s[:, lay.qd] = self.qd[frames]
        return s


def track(robot: Robot, bodies: list[int]) -> np.ndarray:
    """Add a position sensor for each tracked body to the robot's model; returns where they land in sensordata."""
    names = []
    for b in bodies:
        body = robot.model.body(b).name
        names.append(f"wb_at_{body}")
        if mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SENSOR, names[-1]) < 0:
            robot.spec.add_sensor(name=names[-1], type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=body)
    robot.model = robot.spec.compile()
    return np.array([robot.model.sensor(n).adr[0] for n in names])


def observe(lay: Layout, clip: Clip, state, frame, last, rng=None):
    """What the policy sees: its own body, how far it is off the clip, and the next frames of the clip."""
    quat = state[..., lay.pos + 3:lay.pos + 7]
    gyro = state[..., lay.vel + 3:lay.vel + 6]
    grav = unrotate(quat, np.broadcast_to([0.0, 0.0, -1.0], gyro.shape))
    q, qd = state[..., lay.q], state[..., lay.qd]
    if rng is not None:
        gyro = gyro + rng.uniform(-0.1, 0.1, gyro.shape)
        grav = grav + rng.uniform(-0.03, 0.03, grav.shape)
        q = q + rng.uniform(-0.01, 0.01, q.shape)
        qd = qd + rng.uniform(-0.5, 0.5, qd.shape)
    frame = np.asarray(frame)
    off = unrotate(quat, clip.pos[frame] - state[..., lay.pos:lay.pos + 3])
    turn = _between(quat, clip.quat[frame])
    parts = [gyro, grav, q - clip.q[frame], qd, last, off, turn]
    for k in range(1, LOOK + 1):
        f = np.minimum(frame + k, clip.n - 1)
        parts += [clip.q[f] - clip.q[frame], unrotate(quat, clip.pos[f] - clip.pos[frame]), _between(clip.quat[frame], clip.quat[f])]
    return np.concatenate(parts, -1)


def n_obs(na: int) -> int:
    return 12 + 3 * na + LOOK * (na + 6)


class Mimic:
    kind = "mimic"
    noise = 0.3  # the first actions scatter less than a walker's: every joint of the body is in play

    def __init__(self, robot: Robot, clip: Clip, n: int, threads: int, seed: int = 0, variants: int = 64, randomize: bool = True):
        self.robot, self.clip, self.n, self.rng = robot, clip, n, np.random.default_rng(seed)
        r = self.rng
        self.at = track(robot, clip.ends)
        m = robot.model
        self.lay = lay = Layout(robot)
        self.na = len(robot.drive)
        self.n_obs = n_obs(self.na)
        self.n_priv = self.n_obs + 6 + 3 * len(clip.ends)
        self.w = dict(W)
        jr = m.jnt_range[[m.joint(j).id for j in robot.drive]]
        mid, half = jr.mean(1), (jr[:, 1] - jr[:, 0]) / 2
        self.soft = (np.where(np.isfinite(lay.lo), mid - 0.95 * half, -np.inf), np.where(np.isfinite(lay.hi), mid + 0.95 * half, np.inf))

        kinds = [copy.copy(m) for _ in range(min(variants, n) if randomize else 1)]
        if randomize:
            d = mujoco.MjData(m)
            free = np.ones(m.nv, dtype=bool)
            free[lay.vel - 1 - m.nq:lay.vel - 1 - m.nq + 6] = False
            for k in kinds:
                k.geom_friction[:, 0] = m.geom_friction[:, 0] * r.uniform(0.6, 1.2)
                f = r.uniform(0.9, 1.1, m.nbody)
                k.body_mass[:] = m.body_mass * f
                k.body_inertia[:] = m.body_inertia * f[:, None]
                k.dof_damping[free] = m.dof_damping[free] * r.uniform(0.7, 1.4, int(free.sum()))
                kp, kd = r.uniform(0.9, 1.1, m.nu), r.uniform(0.85, 1.15, m.nu)
                k.actuator_gainprm[:, 0] = m.actuator_gainprm[:, 0] * kp
                k.actuator_biasprm[:, 1] = m.actuator_biasprm[:, 1] * kp
                k.actuator_biasprm[:, 2] = m.actuator_biasprm[:, 2] * kd
                mujoco.mj_setConst(k, d)
        self.models = [kinds[i % len(kinds)] for i in range(n)]
        self.threads = threads
        self.physics = 0.0
        self.pool = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(m) for _ in range(threads)]

        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        self.s0 = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(m, d, self.s0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.tile(self.s0, (n, 1))
        self.states = np.zeros((n, DECIMATION, self.s0.size))
        self.sensors = np.zeros((n, DECIMATION, m.nsensordata))
        self.ctrl = np.tile(lay.rest, (n, 1, 1))
        self.last = np.zeros((n, self.na))
        self.frame = np.zeros(n, dtype=int)
        self.off = np.zeros((n, len(clip.ends), 3))  # how far each tracked body is from where the clip has it
        self.reset(np.arange(n))

    def reset(self, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        r, lay, k = self.rng, self.lay, len(idx)
        self.frame[idx] = r.integers(0, self.clip.n - 25, k)
        s = self.clip.state(lay, self.s0, self.frame[idx])
        s[:, lay.q] = np.clip(s[:, lay.q] + r.uniform(-0.03, 0.03, (k, self.na)), lay.lo, lay.hi)
        s[:, lay.vel:lay.vel + 2] += r.uniform(-0.1, 0.1, (k, 2))
        self.state[idx] = s
        self.last[idx] = 0.0
        self.off[idx] = 0.0

    def observe(self, noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
        lay, clip = self.lay, self.clip
        obs = observe(lay, clip, self.state, self.frame, self.last, self.rng if noise else None)
        true = observe(lay, clip, self.state, self.frame, self.last) if noise else obs
        quat = self.state[:, lay.pos + 3:lay.pos + 7]
        vel = unrotate(quat, self.state[:, lay.vel:lay.vel + 3])
        want = unrotate(quat, clip.vel[self.frame])
        return obs, np.concatenate([true, vel, want, self.off.reshape(self.n, -1)], 1)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        n, lay, clip = self.n, self.lay, self.clip
        a = np.clip(action, -1.0, 1.0)
        nxt = np.minimum(self.frame + 1, clip.n - 1)
        self.ctrl[:, 0, lay.act] = np.clip(clip.q[nxt] + lay.scale * a, lay.lo, lay.hi)
        began = time.perf_counter()
        self.pool.rollout(self.models, self.datas, self.state, self.ctrl, nstep=DECIMATION, state=self.states, sensordata=self.sensors)
        self.physics += time.perf_counter() - began
        self.state = self.states[:, -1].copy()
        self.frame = nxt
        f = self.frame

        q, qd = self.state[:, lay.q], self.state[:, lay.qd]
        off, turn, tilt, ends = apart(lay, clip, self.state, f, self.sensors[:, -1][:, self.at[:, None] + np.arange(3)])
        self.off = ends
        tau = self.sensors[:, :, lay.frc]

        term = dict(
            pose=np.exp(-((q - clip.q[f]) ** 2).mean(1) / 0.2 ** 2),
            spin=np.exp(-((qd - clip.qd[f]) ** 2).mean(1) / 2.0 ** 2),
            root=np.exp(-(off ** 2).sum(1) / 0.3 ** 2),
            facing=np.exp(-turn ** 2 / 0.4 ** 2),
            ends=np.exp(-(ends ** 2).sum(2).mean(1) / 0.15 ** 2),
            torque=((tau / lay.peak) ** 2).mean(1).sum(1),
            rate=((a - self.last) ** 2).sum(1),
            limit=(np.clip(self.soft[0] - q, 0, None) + np.clip(q - self.soft[1], 0, None)).sum(1),
        )
        reward = sum(self.w[k] * v for k, v in term.items()) * STEP

        bad = ~np.isfinite(self.state).all(1)
        lost = bad | gone(off, turn, tilt, ends)
        timeout = (f >= clip.n - 1) & ~lost
        reward = np.where(lost, LOST, np.nan_to_num(reward))
        done = lost | timeout

        info = {k: float(np.nan_to_num(v).mean()) for k, v in term.items()}
        info["fell"] = float(lost.mean())
        info["joint_err"] = float(np.sqrt(((q - clip.q[f]) ** 2).mean()))
        info["end_err"] = float(np.linalg.norm(ends, axis=2).mean())
        self.last = a
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info

    def headline(self, logs: dict) -> str:
        return (f"lost {logs['fell'] * 100 / STEP:5.1f}%/s  joints off {np.degrees(logs['joint_err']):4.1f} deg  "
                f"hands and feet off {logs['end_err'] * 100:4.1f} cm")

    def remember(self, out) -> dict:
        """The policy file says which recording it follows; the motion itself stays in the user's file."""
        c = self.clip
        return {"clip": {"file": os.path.relpath(c.path, out), "fps": c.fps, "start": c.start, "end": c.end}}

    def close(self) -> None:
        self.pool.close()
