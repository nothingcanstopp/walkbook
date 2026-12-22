"""Thousands of copies of one robot learning to walk at once, on plain CPU MuJoCo.

One policy step is one call into mujoco.rollout: four physics steps for every robot, spread over the
cores. Observations, rewards and resets are numpy over the whole batch. The policy speaks in joint
targets around the stance, target = stance + fold + reach * action, and the model's own position servos
turn that into torque on every physics step, up to the motor's limit. The fold is not learned: while the
robot is told to move, the stride clock bends each leg in turn so that its sole comes off the floor.
Without it the policy finds that shuffling pays almost as well as stepping and never lifts a foot.

What the policy sees: turning rate and the direction of gravity in the base frame, the command, a
stride clock, the driven joints' angles and speeds, and its own last action. The critic also gets the
true speed, the height and what the feet are doing.
"""

from __future__ import annotations

import copy
import time

import mujoco
import numpy as np
from mujoco import rollout

from .robot import DECIMATION, STEP, Robot, _act

EPISODE = int(20.0 / STEP)
STANCE_SHARE = 0.6  # of a stride each foot is meant to be down
TOUCH = 0.004  # m: a foot this close to the floor is on it

# reward weights, per second (README has what each one is for)
W = dict(
    track_lin=1.2, track_ang=0.8, lag=-2.0, alive=0.3, step=0.5, lift=0.5,
    lin_z=-1.0, ang_xy=-0.05, tilt=-2.0, height=-7.0, torque=-0.2, rate=-0.03, acc=-2.5e-7, vel=-5e-4,
    limit=-5.0, hips=-0.6, swing=-0.1, slip=-1.0, narrow=-1.0, still=-0.3,
)
FALL = -1.0  # once, not per second


def yaw_of(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def unrotate(quat: np.ndarray, v: np.ndarray) -> np.ndarray:
    """World vector in the frame of the quaternion (w x y z), batched."""
    w, u = quat[..., :1], quat[..., 1:]
    t = 2 * np.cross(v, u)
    return v + w * t + np.cross(t, u)


def rotate(quat: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = quat[..., :1], quat[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Layout:
    """Where things are in MuJoCo's state and sensor vectors for this robot."""

    def __init__(self, robot: Robot):
        m = robot.model
        rb = m.body(robot.root).id
        fj = int(m.body_jntadr[rb])
        self.pos = 1 + int(m.jnt_qposadr[fj])
        self.vel = 1 + m.nq + int(m.jnt_dofadr[fj])
        ids = [m.joint(j).id for j in robot.drive]
        self.q = 1 + m.jnt_qposadr[ids]
        self.qd = 1 + m.nq + m.jnt_dofadr[ids]
        self.act = np.array([_act(m, j) for j in robot.drive])
        self.rest = np.zeros(m.nu)
        for j, v in robot.stance.items():
            self.rest[_act(m, j)] = v
        lim = m.jnt_limited[ids].astype(bool)
        self.lo = np.where(lim, m.jnt_range[ids, 0], -np.inf)
        self.hi = np.where(lim, m.jnt_range[ids, 1], np.inf)
        self.gap = np.array([m.sensor(f"wb_gap_{f}").adr[0] for f in robot.feet])
        self.foot_pos = np.array([m.sensor(f"wb_pos_{f}").adr[0] for f in robot.feet])
        self.foot_vel = np.array([m.sensor(f"wb_vel_{f}").adr[0] for f in robot.feet])
        self.frc = np.array([m.sensor(f"wb_frc_{j}").adr[0] for j in robot.drive])
        self.stance = np.array([robot.stance[j] for j in robot.drive])
        self.scale = np.array([robot.scale[j] for j in robot.drive])
        # a robot that names no torque limit is costed against what its servo gives for a radian of error
        self.peak = np.array([robot.peak.get(j, robot.kp[j]) for j in robot.drive])
        self.quat0 = np.array(robot.quat)
        self.down0 = unrotate(self.quat0, np.array([0.0, 0.0, -1.0]))
        self.unit = np.array([robot.walk_speed, robot.walk_speed, 1.0])  # one unit of command
        self.offset = np.pi * np.array(robot.group)
        self.swing = np.array([[leg.get(j, 0.0) for j in robot.drive] for leg in robot.swing])

    def share(self, phase):
        """Where each foot is in its stride, 0 to 1: on the ground until STANCE_SHARE, in the air after."""
        return (np.asarray(phase)[..., None] + self.offset) % (2 * np.pi) / (2 * np.pi)

    def target(self, action, phase, moving):
        """Joint targets for an action. While the robot is told to move, the clock folds each leg a
        little during its turn in the air; the action is added on top of that."""
        up = np.sin(np.pi * np.clip((self.share(phase) - STANCE_SHARE) / (1 - STANCE_SHARE), 0, 1)) ** 2
        fold = (up * np.asarray(moving)[..., None]) @ self.swing
        return np.clip(self.stance + fold + self.scale * action, self.lo, self.hi)


def observe(lay: Layout, state, cmd, phase, last, rng=None):
    """What the policy sees, from MuJoCo's state. With rng, the noise a real sensor would add."""
    quat = state[..., lay.pos + 3:lay.pos + 7]
    gyro = state[..., lay.vel + 3:lay.vel + 6]
    grav = unrotate(quat, np.broadcast_to([0.0, 0.0, -1.0], gyro.shape))
    q, qd = state[..., lay.q] - lay.stance, state[..., lay.qd]
    if rng is not None:
        gyro = gyro + rng.uniform(-0.1, 0.1, gyro.shape)
        grav = grav + rng.uniform(-0.03, 0.03, grav.shape)
        q = q + rng.uniform(-0.01, 0.01, q.shape)
        qd = qd + rng.uniform(-0.5, 0.5, qd.shape)
    clock = np.stack([np.cos(phase), np.sin(phase)], -1)
    return np.concatenate([gyro, grav, cmd / lay.unit, clock, q, qd, last], -1)


class Walk:
    kind = "walk"

    def __init__(self, robot: Robot, n: int, threads: int, seed: int = 0, variants: int = 64, randomize: bool = True):
        self.robot, self.n, self.rng = robot, n, np.random.default_rng(seed)
        r, m = self.rng, robot.model
        self.lay = lay = Layout(robot)
        self.na, self.nf = len(robot.drive), len(robot.feet)
        self.n_obs = 11 + 3 * self.na
        self.n_priv = self.n_obs + 4 + 2 * self.nf
        self.w = {**W, **robot.reward}
        unknown = set(self.w) - set(W)
        if unknown:
            raise ValueError(f"[reward] has no term called {', '.join(sorted(unknown))}")
        self.height, self.v0, self.clear = robot.height, robot.walk_speed, robot.clearance
        self.clock = 2 * np.pi * robot.stride_hz * STEP
        mid, half = (lay.lo + lay.hi) / 2, (lay.hi - lay.lo) / 2
        self.soft = (np.nan_to_num(mid - 0.95 * half, nan=-np.inf), np.nan_to_num(mid + 0.95 * half, nan=np.inf))
        self.sideways = np.array([robot.drive.index(j) for j in robot.sideways], dtype=int)

        # every robot is one of a few slightly different copies: other friction, masses, joints, gains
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
                k.dof_armature[free] = m.dof_armature[free] * r.uniform(0.8, 1.25, int(free.sum()))
                k.dof_frictionloss[free] = m.dof_frictionloss[free] * r.uniform(0.5, 1.5, int(free.sum()))
                kp, kd = r.uniform(0.9, 1.1, m.nu), r.uniform(0.85, 1.15, m.nu)
                k.actuator_gainprm[:, 0] = m.actuator_gainprm[:, 0] * kp
                k.actuator_biasprm[:, 1] = m.actuator_biasprm[:, 1] * kp
                k.actuator_biasprm[:, 2] = m.actuator_biasprm[:, 2] * kd
                mujoco.mj_setConst(k, d)
        self.models = [kinds[i % len(kinds)] for i in range(n)]
        self.threads = threads
        self.physics = 0.0  # seconds spent stepping, for the log
        self.pool = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(m) for _ in range(threads)]

        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        qa = lay.pos - 1
        d.qpos[qa + 2] = robot.height + 0.005
        d.qpos[qa + 3:qa + 7] = robot.quat
        for j, v in robot.stance.items():
            d.qpos[m.joint(j).qposadr[0]] = v
        self.s0 = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(m, d, self.s0, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        self.state = np.tile(self.s0, (n, 1))
        self.states = np.zeros((n, DECIMATION, self.s0.size))
        self.sensors = np.zeros((n, DECIMATION, m.nsensordata))
        self.ctrl = np.tile(lay.rest, (n, 1, 1))
        self.last = np.zeros((n, self.na))
        self.prev_qd = np.zeros((n, self.na))
        self.cmd = np.zeros((n, 3))
        self.phase = np.zeros(n)
        self.t = np.zeros(n, dtype=int)
        self.gap = np.zeros((n, self.nf))
        self.down = np.ones((n, self.nf), dtype=bool)
        self.reset(np.arange(n))
        self.t[:] = r.integers(0, EPISODE, n)  # so the first episodes do not all end together

    @property
    def quat(self):
        return self.state[:, self.lay.pos + 3:self.lay.pos + 7]

    def _command(self, idx: np.ndarray) -> None:
        """Forward, sideways (m/s) and turn (rad/s). Three in ten stand, two in ten go dead straight."""
        r, k = self.rng, len(idx)
        c = np.stack([r.uniform(-0.8, 1.6, k), r.uniform(-0.5, 0.5, k), r.uniform(-0.8, 0.8, k)], 1)
        kind = r.random(k)
        straight = (kind > 0.3) & (kind < 0.5)
        c[straight, 0] = r.uniform(0.3, 1.6, int(straight.sum()))
        c[straight, 1:] = 0.0
        c[np.abs(c) < 0.2] = 0.0
        c[kind < 0.3] = 0.0
        self.cmd[idx] = c * self.lay.unit

    def reset(self, idx: np.ndarray) -> None:
        r, k, lay = self.rng, len(idx), self.lay
        if k == 0:
            return
        s = np.tile(self.s0, (k, 1))
        yaw = r.uniform(-np.pi, np.pi, k)
        turn = np.stack([np.cos(yaw / 2), np.zeros(k), np.zeros(k), np.sin(yaw / 2)], 1)
        w0, v0 = lay.quat0[0], lay.quat0[1:]
        # the stance orientation, turned about the vertical
        s[:, lay.pos + 3] = turn[:, 0] * w0 - turn[:, 3] * v0[2]
        s[:, lay.pos + 4] = turn[:, 0] * v0[0] - turn[:, 3] * v0[1]
        s[:, lay.pos + 5] = turn[:, 0] * v0[1] + turn[:, 3] * v0[0]
        s[:, lay.pos + 6] = turn[:, 0] * v0[2] + turn[:, 3] * w0
        s[:, lay.q] = np.clip(s[:, lay.q] + r.uniform(-0.05, 0.05, (k, self.na)), lay.lo, lay.hi)
        s[:, lay.vel:lay.vel + 2] = r.uniform(-0.2, 0.2, (k, 2))
        s[:, lay.qd] = r.uniform(-0.2, 0.2, (k, self.na))
        self.state[idx] = s
        self.last[idx] = 0.0
        self.prev_qd[idx] = s[:, lay.qd]
        self.t[idx] = 0
        self.phase[idx] = r.uniform(0, 2 * np.pi, k)
        self.gap[idx], self.down[idx] = 0.0, True
        self._command(idx)

    def observe(self, noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """What the policy sees, and the same plus what only the critic may know."""
        lay = self.lay
        obs = observe(lay, self.state, self.cmd, self.phase, self.last, self.rng if noise else None)
        true = observe(lay, self.state, self.cmd, self.phase, self.last) if noise else obs
        vel = rotate(lay.quat0, unrotate(self.quat, self.state[:, lay.vel:lay.vel + 3])) / self.v0
        z = self.state[:, lay.pos + 2:lay.pos + 3] / self.height
        return obs, np.concatenate([true, vel, z, self.down, self.gap / self.clear], 1)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Returns reward, done, timeout and a few numbers to log; the robots that are done have already been reset."""
        n, lay = self.n, self.lay
        a = np.clip(action, -1.0, 1.0)
        self.ctrl[:, 0, lay.act] = lay.target(a, self.phase, self.cmd.any(1))
        began = time.perf_counter()
        self.pool.rollout(self.models, self.datas, self.state, self.ctrl, nstep=DECIMATION, state=self.states, sensordata=self.sensors)
        self.physics += time.perf_counter() - began
        self.state = self.states[:, -1].copy()
        sd = self.sensors[:, -1]
        self.t += 1
        self.phase = (self.phase + self.clock) % (2 * np.pi)

        quat = self.quat
        vel = rotate(lay.quat0, unrotate(quat, self.state[:, lay.vel:lay.vel + 3]))
        w = rotate(lay.quat0, self.state[:, lay.vel + 3:lay.vel + 6])
        grav = unrotate(quat, np.broadcast_to([0.0, 0.0, -1.0], (n, 3)))
        upright = grav @ lay.down0  # 1 standing as in the stance, 0 lying down
        q, qd = self.state[:, lay.q], self.state[:, lay.qd]
        h = self.state[:, lay.pos + 2]
        tau = self.sensors[:, :, lay.frc]
        self.gap = gap = np.clip(sd[:, lay.gap], 0, None)
        self.down = down = self.sensors[:, :, lay.gap].min(1) < TOUCH  # touched at some point during the step
        foot_v = np.stack([sd[:, lay.foot_vel], sd[:, lay.foot_vel + 1]], 2)
        foot_xy = np.stack([sd[:, lay.foot_pos], sd[:, lay.foot_pos + 1]], 2)

        still = ~self.cmd.any(1)
        want_down = (lay.share(self.phase) < STANCE_SHARE) | still[:, None]
        low = np.clip(1 - gap / self.clear, 0, None)
        off = ((self.cmd[:, :2] - vel[:, :2]) ** 2).sum(1)
        narrow = np.zeros(n)
        if self.nf == 2:
            # how far the left foot is to the left of the right one, seen from the base
            apart = rotate(lay.quat0, unrotate(quat, np.concatenate([foot_xy[:, 0] - foot_xy[:, 1], np.zeros((n, 1))], 1)))[:, 1]
            narrow = np.clip(0.8 - apart / self.robot.feet_apart, 0, None)

        term = dict(
            track_lin=np.exp(-off / self.v0 ** 2),
            track_ang=np.exp(-((self.cmd[:, 2] - w[:, 2]) ** 2) / 0.25),
            # the bell is nearly flat around a robot that just stands there; this one is a straight slope
            lag=np.sqrt(off) / (2 * self.v0) * ~still,
            alive=np.ones(n),
            step=(down == want_down).mean(1) * 2,
            lift=(np.clip(gap / self.clear, 0, 1) * ~want_down).mean(1) * 2,
            lin_z=(vel[:, 2] / (2 * self.v0)) ** 2,
            ang_xy=(w[:, :2] ** 2).sum(1),
            tilt=1 - upright ** 2,
            height=(h / self.height - 1) ** 2,
            torque=((tau / lay.peak) ** 2).mean(1).sum(1),
            rate=((a - self.last) ** 2).sum(1),
            acc=(((qd - self.prev_qd) / STEP) ** 2).sum(1),
            vel=(qd ** 2).sum(1),
            limit=(np.clip(self.soft[0] - q, 0, None) + np.clip(q - self.soft[1], 0, None)).sum(1),
            hips=((q - lay.stance)[:, self.sideways] ** 2).sum(1),
            swing=((low ** 2) * ~down * ~still[:, None]).mean(1) * 2,
            slip=((foot_v ** 2).sum(2) * down).mean(1) * 2 / (2 * self.v0) ** 2,
            narrow=narrow,
            still=np.abs(q - lay.stance).sum(1) * still,
        )
        reward = sum(self.w[k] * v for k, v in term.items()) * STEP

        bad = ~np.isfinite(self.state).all(1)
        fell = bad | (upright < 0.7) | (h < 0.55 * self.height)
        timeout = (self.t >= EPISODE) & ~fell
        reward = np.where(fell, FALL, np.nan_to_num(reward))
        done = fell | timeout

        info = {k: float(np.nan_to_num(v).mean()) for k, v in term.items()}
        moving = self.cmd[:, 0] != 0
        info["fell"] = float(fell.mean())
        info["cut"] = float((np.abs(tau).max(1) >= 0.999 * lay.peak).any(1).mean())  # share of steps with a motor at its limit
        info["vx_err"] = float(np.abs(self.cmd[moving, 0] - vel[moving, 0]).mean()) if moving.any() else 0.0

        self.last = a
        self.prev_qd = qd.copy()
        self._command(np.nonzero((self.t % 400 == 0) & ~done)[0])
        self.reset(np.nonzero(done)[0])
        return reward, done, timeout, info

    def headline(self, logs: dict) -> str:
        return (f"falls {logs['fell'] * 100 / STEP:5.1f}%/s  speed error {logs['vx_err'] / self.v0 * 100:3.0f}%  "
                f"feet in time {logs['step'] * 50:3.0f}%")

    def remember(self, out) -> dict:
        """What a policy file has to say about the task, besides the robot."""
        return {}

    def close(self) -> None:
        self.pool.close()
