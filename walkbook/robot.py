"""Read a robot from an MJCF file and work out what training needs to know about it.

Nothing here is specific to one robot. The file is compiled once as it is, to read its joints, motors
and keyframes, then again with a floor, a free base, a 5 ms step and a position servo on every driven
joint. That copy is stood on the floor in its stance to see which bodies touch it: those are the feet,
and the driven joints between a foot and the base are that foot's leg.

A file next to the model with the same name and .toml overrides anything found here (see README).
"""

from __future__ import annotations

import fnmatch
import math
import textwrap
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

DT = 0.005  # physics step, s
DECIMATION = 4  # physics steps per policy step
STEP = DT * DECIMATION
FLOOR = "walkbook_floor"

HINGE, SLIDE, FREE = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_FREE))


class CannotTrain(Exception):
    """The model is missing something no guess can fill in."""


@dataclass
class Robot:
    path: Path
    model: mujoco.MjModel
    spec: mujoco.MjSpec
    root: str  # the body that carries the free joint
    feet: list[str]
    group: list[int]  # which half of the stride each foot is on the ground
    legs: list[list[str]]  # per foot, its driven joints from the base down
    drive: list[str]  # joints the policy moves
    hold: list[str]  # joints with a motor that are kept at the stance
    stance: dict[str, float]
    kp: dict[str, float]
    kd: dict[str, float]
    peak: dict[str, float]  # N m; missing when the model gives no limit
    scale: dict[str, float]  # rad per unit of policy output
    speed: dict[str, float] = field(default_factory=dict)  # no-load speed, rad/s, only from the .toml
    rated: dict[str, float] = field(default_factory=dict)  # torque held all day, N m, only from the .toml
    height: float = 0.0  # of the base when standing, m
    mass: float = 0.0
    quat: tuple = (1.0, 0.0, 0.0, 0.0)  # how the base is turned when standing
    sideways: list[str] = field(default_factory=list)  # driven joints that are best left near the stance
    walk_speed: float = 0.0  # m/s, the walk asked for most
    stride_hz: float = 0.0
    clearance: float = 0.0  # m a swinging foot is asked to lift
    feet_apart: float = 0.0  # m between the two feet of a biped, sideways
    swing: list[dict[str, float]] = field(default_factory=list)  # per foot, how far each leg joint turns to lift the sole
    reward: dict[str, float] = field(default_factory=dict)  # weights changed in the .toml
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.stem

    def describe(self) -> str:
        m = self.model
        rows = [f"{self.name}: {self.mass:.1f} kg, base {self.height:.2f} m off the floor, {m.nu} motors on {m.njnt - 1} joints"]

        def row(label: str, text: str) -> None:
            rows.extend(textwrap.wrap(text, 100, initial_indent=f"{label:8s}", subsequent_indent=" " * 8, break_on_hyphens=False))

        row("feet", ", ".join(self.feet))
        for foot, leg in zip(self.feet, self.legs):
            row("leg", f"{foot}: {', '.join(leg)}")
        extra = [j for j in self.drive if not any(j in leg for leg in self.legs)]
        if extra:
            row("also", f"{', '.join(extra)} (moved by the policy)")
        if self.hold:
            row("held", ", ".join(self.hold))
        row("walk", f"{self.walk_speed:.2f} m/s, {self.stride_hz:.2f} strides a second, feet lift {self.clearance * 100:.0f} cm")
        rows.append("")
        rows.append(f"{'joint':28s} {'stance':>7s} {'kp':>7s} {'kd':>6s} {'peak N m':>9s} {'reach':>6s}")
        for j in self.drive:
            peak = f"{self.peak[j]:9.1f}" if j in self.peak else "        ?"
            rows.append(f"{j:28s} {round(self.stance[j], 2) + 0.0:7.2f} {self.kp[j]:7.1f} {self.kd[j]:6.2f} {peak} {self.scale[j]:6.2f}")
        if self.notes:
            rows.append("")
            for n in self.notes:
                row("note", n)
        return "\n".join(rows)


def _sidecar(path: Path, given: Path | None) -> dict:
    side = given or path.with_suffix(".toml")
    if not side.is_file():
        if given:
            raise CannotTrain(f"{given} does not exist")
        return {}
    with side.open("rb") as f:
        return tomllib.load(f)


def _per_joint(cfg: dict, key: str, joint: str):
    """A value from the [joint.<pattern>] tables; the last pattern that matches wins."""
    out = None
    for pattern, row in cfg.get("joint", {}).items():
        if key in row and fnmatch.fnmatch(joint, pattern):
            out = row[key]
    return out


def _spec(path: Path) -> mujoco.MjSpec:
    try:
        return mujoco.MjSpec.from_file(str(path))
    except ValueError as e:
        raise CannotTrain(f"MuJoCo could not read {path.name}: {e}") from None


def _raw(path: Path) -> mujoco.MjModel:
    spec = _spec(path)
    spec.compiler.discardvisual = True
    try:
        return spec.compile()
    except ValueError as e:
        raise CannotTrain(f"MuJoCo could not compile {path.name}: {e}") from None


def _peak(m: mujoco.MjModel, a: int) -> float | None:
    gear = abs(m.actuator_gear[a, 0]) or 1.0
    if m.actuator_forcelimited[a]:
        return float(np.abs(m.actuator_forcerange[a]).max() * gear)
    plain = m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
    if plain and m.actuator_ctrllimited[a]:
        return float(np.abs(m.actuator_ctrlrange[a]).max() * gear * abs(m.actuator_gainprm[a, 0]))
    j = m.actuator_trnid[a, 0]
    if m.jnt_actfrclimited[j]:
        return float(np.abs(m.jnt_actfrcrange[j]).max())
    return None


def _knee(m, d, foot: int, sole: np.ndarray, leg: list[str]) -> tuple[str, float] | None:
    """The joint that folds the leg, if the leg is stretched out nearly straight, and which way to turn
    it to fold: +1, -1, or 0 when the joint has no stop to tell. None when the leg is already bent."""
    def length() -> float:
        mujoco.mj_forward(m, d)
        end = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ sole
        last = d.xanchor[m.joint(leg[-1]).id]
        hip = d.xanchor[m.joint(leg[0]).id]
        # a foot hangs off its ankle; a leg that ends in a point is measured to the point
        if np.linalg.norm(end - last) < 0.25 * np.linalg.norm(end - hip):
            end = last
        return float(np.linalg.norm(end - hip))

    # turning the folding joint either way makes a straight leg shorter; any other joint only swings it
    was, probe, best = length(), 0.3, (0.0, None, 0.0)
    for j in leg[1:]:
        a = int(m.joint(j).qposadr[0])
        q = d.qpos[a]
        d.qpos[a] = q + probe
        more = (was - length()) / was
        d.qpos[a] = q - probe
        less = (was - length()) / was
        d.qpos[a] = q
        if (more + less) / 2 > best[0]:
            best = ((more + less) / 2, j, (more - less) / 2)
    mujoco.mj_forward(m, d)
    fold, j, lean = best
    # for two equal links bent by an angle b, length changes by about b / 4 per radian at the knee
    if j is None or fold < 0.003 or 4 * abs(lean) / probe > 0.25:
        return None
    jid = m.joint(j).id
    lo, hi = m.jnt_range[jid]
    if not m.jnt_limited[jid] or hi - lo > 2 * math.pi:
        return j, 0.0
    return j, (1.0 if d.qpos[int(m.joint(j).qposadr[0])] < (lo + hi) / 2 else -1.0)


def _crouch(m: mujoco.MjModel, d: mujoco.MjData, root: int, foot: int, sole: np.ndarray, leg: list[str], knee: tuple | None, drop: float) -> None:
    """Bend one leg until its sole is `drop` nearer the base, without turning the foot."""
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_forward(m, d)
    up = d.xmat[root].reshape(3, 3)[:, 2]
    want_pos = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ sole + drop * up
    want_mat = d.xmat[foot].reshape(3, 3).copy()
    turn = 0.3 if len(leg) >= 5 else 0.0  # a short leg cannot keep its foot level too
    ids = [m.joint(j).id for j in leg]
    dofs = [int(m.jnt_dofadr[j]) for j in ids]
    adr = [int(m.jnt_qposadr[j]) for j in ids]
    if knee:  # a straight leg has no direction to fold in until the knee is off its stop
        d.qpos[int(m.joint(knee[0]).qposadr[0])] += 0.15 * knee[1]
    for _ in range(100):
        mujoco.mj_forward(m, d)
        at = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ sole
        err_p = want_pos - at
        r = want_mat @ d.xmat[foot].reshape(3, 3).T
        err_r = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        if np.linalg.norm(err_p) < 1e-5 and turn * np.linalg.norm(err_r) < 1e-4:
            break
        mujoco.mj_jac(m, d, jacp, jacr, at, foot)
        j = np.vstack([jacp[:, dofs], turn * jacr[:, dofs]])
        e = np.concatenate([err_p, turn * err_r])
        step = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), e)
        for jid, a, dq in zip(ids, adr, step):
            q = d.qpos[a] + float(np.clip(dq, -0.2, 0.2))
            d.qpos[a] = float(np.clip(q, *m.jnt_range[jid])) if m.jnt_limited[jid] else q


def load(path: str | Path, config: str | Path | None = None, whole: bool = False) -> Robot:
    path = Path(path).resolve()
    if not path.is_file():
        raise CannotTrain(f"{path} does not exist")
    cfg = _sidecar(path, Path(config) if config else None)
    notes: list[str] = []
    raw = _raw(path)

    spec = _spec(path)
    spec.compiler.discardvisual = True
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if abs(raw.opt.timestep - DT) > 1e-9:
        notes.append(f"the model steps every {raw.opt.timestep * 1e3:g} ms; training steps every {DT * 1e3:g} ms")

    free = [j for j in spec.joints if int(j.type) == FREE]
    if not free:
        bodies = list(spec.worldbody.bodies)
        if not bodies:
            raise CannotTrain("the model has no body under the world")
        base = max(bodies, key=lambda b: len(b.find_all(mujoco.mjtObj.mjOBJ_BODY)))
        base.add_freejoint(name="walkbook_root")
        root = base.name
        notes.append(f"no free joint: {root} was given one")
    else:
        root = free[0].parent.name
        if len(free) > 1:
            notes.append(f"{len(free)} free bodies; {root} is taken as the robot")
    if not root:
        raise CannotTrain("the robot's base body has no name")

    floor = next((g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE), None)
    if floor is None:
        # said outright, because some models switch collisions off in their defaults
        floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
        notes.append("no floor: one was added")
    if not floor.name:
        floor.name = FLOOR
    floor_name = floor.name
    for s in list(spec.sensors):
        spec.delete(s)
    for k in list(spec.keys):
        spec.delete(k)

    # motors: every one that turns a joint becomes a position servo with a torque limit
    joint_of = {}
    for a in range(raw.nu):
        j = raw.actuator_trnid[a, 0]
        on_joint = raw.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and raw.jnt_type[j] in (HINGE, SLIDE)
        if on_joint:
            joint_of[raw.actuator(a).name] = raw.joint(j).name
        else:
            notes.append(f"motor {raw.actuator(a).name} does not turn a single joint: it is left at zero")
    movable = [raw.joint(j).name for j in range(raw.njnt) if raw.jnt_type[j] in (HINGE, SLIDE)]
    if not movable:
        raise CannotTrain("the model has no hinge or slide joints")
    added = False
    if not joint_of:
        added = True
        for j in movable:
            spec.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            joint_of[j] = j
        notes.append("no motors in the model: every joint got a servo, with gains guessed from the robot's weight")
    driven = list(dict.fromkeys(joint_of.values()))
    passive = [j for j in movable if j not in driven]
    if passive:
        notes.append(f"{len(passive)} joints have no motor and swing free: {', '.join(passive[:6])}{' ...' if len(passive) > 6 else ''}")

    # stance: the .toml, a keyframe, or the pose the model is drawn in
    stance = {j: float(raw.qpos0[raw.joint(j).qposadr[0]]) for j in driven}
    quat = (1.0, 0.0, 0.0, 0.0)
    rid = next((j for j in range(raw.njnt) if raw.jnt_type[j] == FREE), None)
    if rid is not None:
        quat = tuple(float(v) for v in raw.qpos0[raw.jnt_qposadr[rid] + 3:raw.jnt_qposadr[rid] + 7])
    keys = [raw.key(k).name for k in range(raw.nkey)]
    want = cfg.get("keyframe")
    if want is not None and want not in keys:
        raise CannotTrain(f"keyframe {want!r} is not in the model (it has: {', '.join(keys) or 'none'})")
    if want is None and keys:
        want = next((k for k in keys if any(w in k.lower() for w in ("home", "stand"))), keys[0])
    stance_from = "the pose the model is drawn in"
    if want is not None:
        q = raw.key_qpos[keys.index(want)]
        stance.update({j: float(q[raw.joint(j).qposadr[0]]) for j in driven})
        if rid is not None:
            quat = tuple(float(v) for v in q[raw.jnt_qposadr[rid] + 3:raw.jnt_qposadr[rid] + 7])
        stance_from = f"keyframe {want}"
    for j, v in cfg.get("stance", {}).items():
        if j not in stance:
            raise CannotTrain(f"[stance] names {j}, which is not a driven joint")
        stance[j] = float(v)

    peak, kp, kd = {}, {}, {}
    total = float(raw.body_mass.sum())
    for a_name, j in joint_of.items():
        if added:
            continue
        a = raw.actuator(a_name).id
        p = _peak(raw, a)
        if p:
            peak[j] = max(p, peak.get(j, 0.0))
        servo = raw.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and raw.actuator_biasprm[a, 1] < 0
        if servo:
            kp[j], kd[j] = float(-raw.actuator_biasprm[a, 1]), float(-raw.actuator_biasprm[a, 2])
    for j in driven:
        for table, key in ((peak, "peak"), (kp, "kp"), (kd, "kd")):
            v = _per_joint(cfg, key, j)
            if v is not None:
                table[j] = float(v)
    own = sorted(j for j in driven if j in kp and _per_joint(cfg, "kp", j) is None)
    no_peak = [j for j in driven if j not in peak]
    if no_peak and not added:
        notes.append(f"no torque limit on {', '.join(no_peak[:6])}{' ...' if len(no_peak) > 6 else ''}: the motor report can only give N m there")

    model, data = _stage(spec, root, driven, joint_of, stance, kp, kd, peak, total, quat)
    rb = model.body(root).id
    fj = int(model.body_jntadr[rb])
    qa, va = int(model.jnt_qposadr[fj]), int(model.jnt_dofadr[fj])

    # stand it up and see what touches the floor
    touching, height, lean = _settle(model, data, driven, stance, quat, floor_name, rb, qa)
    feet = list(cfg.get("feet", []))
    if feet:
        for f in feet:
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f) < 0:
                raise CannotTrain(f"feet names {f}, which is not a body in the model")
    else:
        if rb in touching:
            raise CannotTrain(
                f"in its stance ({stance_from}) the base body {root} rests on the floor, so the feet cannot be told apart. "
                "Give a keyframe with the legs under it, or name the feet in the .toml (feet = [...])")
        keep = [b for b in touching if not any(p in touching for p in _ancestors(model, b))]
        feet = [model.body(b).name for b in keep]
        if len(feet) < 2:
            raise CannotTrain(
                f"standing in its stance ({stance_from}) {len(feet)} body touches the floor; a walker needs at least two feet. "
                "Name them in the .toml (feet = [...])")
    fid = [model.body(f).id for f in feet]

    # legs, and which joints are the policy's
    act_joint = set(driven)
    legs = []
    for b in fid:
        chain = []
        for body in [b] + _ancestors(model, b):
            if body == rb:
                break
            for j in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body]):
                if model.joint(j).name in act_joint:
                    chain.append(model.joint(j).name)
        legs.append(chain[::-1])
        if not chain:
            raise CannotTrain(f"no driven joint between {model.body(b).name} and the base")
    # a joint above where the legs part (a waist under the base) belongs to no leg
    shared = {j for leg in legs for j in leg if sum(j in other for other in legs) > 1}
    legs = [[j for j in leg if j not in shared] for leg in legs]
    if any(not leg for leg in legs):
        raise CannotTrain("the feet hang from the same joints, so the legs cannot be told apart. Name the feet in the .toml (feet = [...])")
    in_legs = {j for leg in legs for j in leg}
    more, less = cfg.get("drive", []), cfg.get("hold", [])
    for j in list(more) + list(less):
        if j not in act_joint:
            raise CannotTrain(f"the .toml names {j}, which is not a driven joint")
    drive = [j for j in driven if (whole or j in in_legs or j in more) and j not in less]
    hold = [j for j in driven if j not in drive]

    # a servo that hits its torque limit a few degrees off target turns the policy's first tries into
    # bang-bang, and one that needs radians of error to push at all cannot hold a pose. The joints the
    # policy drives get kp = peak torque in both cases; the held ones stay as the model has them
    stiff = [j for j in drive if j in own and j in peak and not 0.25 * peak[j] <= kp[j] <= 2 * peak[j]]
    if stiff:
        worst = max(stiff, key=lambda j: max(kp[j] / peak[j], peak[j] / max(kp[j], 1e-9)))
        notes.append(
            f"the servo gains in the model are {'stiff' if kp[worst] > peak[worst] else 'soft'} for its motors "
            f"({worst}: kp {kp[worst]:g} against {peak[worst]:g} N m of torque): "
            f"on {len(stiff)} of the joints the policy drives, training uses kp = peak torque. Write kp in the .toml to keep yours")
        for a in spec.actuators:
            if a.target in stiff:
                kp[a.target], kd[a.target] = peak[a.target], peak[a.target] / 30.0
                a.set_to_position(kp=kp[a.target], kv=kd[a.target])
        model = spec.compile()
        data = mujoco.MjData(model)
    kept = [j for j in own if j not in stiff]
    if kept:
        notes.append(f"{len(kept)} joints keep the servo gains written in the model")

    # a robot drawn with straight legs gets its knees bent a little
    _pose(model, data, stance, quat, qa)
    mujoco.mj_forward(model, data)
    floor_id = model.geom(floor_name).id
    soles = [_sole(model, data, b, floor_id) for b in fid]
    knees = [_knee(model, data, b, sole, leg) for b, sole, leg in zip(fid, soles, legs)]
    if not cfg.get("stance") and all(k and k[1] for k in knees):
        drop = 0.0
        for b, sole, leg, knee in zip(fid, soles, legs, knees):
            hip = data.xanchor[model.joint(leg[0]).id]
            drop = float(cfg.get("crouch", 0.04)) * float(np.linalg.norm(data.xpos[b] + data.xmat[b].reshape(3, 3) @ sole - hip))
            _crouch(model, data, rb, b, sole, leg, knee, drop)
        for leg in legs:
            for j in leg:
                stance[j] = float(data.qpos[model.joint(j).qposadr[0]])
        notes.append(f"the legs are straight in {stance_from}: the knees were bent to bring the hips {drop * 100:.1f} cm down")
        _, height, lean = _settle(model, data, driven, stance, quat, floor_name, rb, qa)
    elif not cfg.get("stance") and any(knees):
        notes.append(f"the legs are stretched straight in {stance_from} and no joint stop says which way the knees bend: "
                     "give a keyframe with the legs bent, or a [stance] in the .toml. It will not learn from this pose")
    if lean > 0.01:
        notes.append(f"standing in its stance the weight is {lean * 100:.0f} cm outside its feet: it will tip over before it can learn; fix the stance")

    # how big a move one unit of policy output is: a quarter of the joint's travel, less for joints that
    # swing the leg sideways or twist it
    _pose(model, data, stance, quat, qa)
    mujoco.mj_forward(model, data)
    rot = data.xmat[rb].reshape(3, 3)
    scale, sideways = {}, []
    for j in drive:
        jid = model.joint(j).id
        span = float(model.jnt_range[jid, 1] - model.jnt_range[jid, 0]) if model.jnt_limited[jid] else 2.0
        pitch = model.jnt_type[jid] == SLIDE or abs((data.xaxis[jid] @ rot)[1]) > 0.7
        reach = np.clip(0.25 * span, 0.2, 0.6 if pitch else 0.3)
        if whole and j in peak:
            # following a recording, the servo's target is the recording, so the policy's reach is what
            # holds the body up: one unit is half the motor's torque, inside half the joint's travel
            reach = min(0.5 * peak[j] / kp[j], 0.5 * span)
        scale[j] = float(_per_joint(cfg, "scale", j) or reach)
        if j not in in_legs or (not pitch and not any(j == leg[-1] for leg in legs)):
            sideways.append(j)
    speed = {j: float(v) for j in driven if (v := _per_joint(cfg, "speed", j)) is not None}
    rated = {j: float(v) for j in driven if (v := _per_joint(cfg, "rated", j)) is not None}

    # left and right, front and back: neighbours along a side step in turn, and so do the two sides
    local = np.array([(data.xpos[b] - data.xpos[rb]) @ rot for b in fid])
    group = [0] * len(feet)
    for side in (1, -1):
        on = [i for i in range(len(feet)) if (local[i, 1] >= 0) == (side > 0)]
        on.sort(key=lambda i: -local[i, 0])
        for k, i in enumerate(on):
            group[i] = (k + (side < 0)) % 2
    if len(set(group)) < 2:
        group = [i % 2 for i in range(len(feet))]
    order = np.argsort([-local[i, 1] for i in range(len(feet))], kind="stable")
    feet, legs, group, fid = ([x[i] for i in order] for x in (feet, legs, group, fid))
    apart = float(abs(local[order[0], 1] - local[order[-1], 1])) if len(feet) == 2 else 0.0

    task = cfg.get("task", {})
    g = float(np.linalg.norm(model.opt.gravity)) or 9.81
    walk_speed = float(task.get("speed", 0.18 * math.sqrt(g * height)))
    stride_hz = float(task.get("stride_hz", 1.25 * math.sqrt(0.82 / height)))
    clearance = float(task.get("clearance", 0.085 * height))

    # the pose of each leg with its sole lifted by the clearance: the stride clock folds the leg towards it
    swing = []
    for b, leg in zip(fid, legs):
        _pose(model, data, stance, quat, qa)
        mujoco.mj_forward(model, data)
        _crouch(model, data, rb, b, _sole(model, data, b, floor_id), leg, None, clearance)
        swing.append({j: float(data.qpos[model.joint(j).qposadr[0]]) - stance[j] for j in leg if j in drive})

    model = _sensors(spec, model, feet, driven, floor_name)
    return Robot(
        path=path, model=model, spec=spec, root=root, feet=feet, group=group, legs=legs, drive=drive, hold=hold, stance=stance,
        kp={j: _gain(model, j)[0] for j in driven}, kd={j: _gain(model, j)[1] for j in driven}, peak=peak, scale=scale, speed=speed,
        rated=rated, height=height, mass=float(model.body_subtreemass[rb]), quat=quat, sideways=sideways, walk_speed=walk_speed,
        stride_hz=stride_hz, clearance=clearance, feet_apart=apart, swing=swing, reward=dict(cfg.get("reward", {})), notes=notes,
    )


def _ancestors(m: mujoco.MjModel, b: int) -> list[int]:
    out = []
    while b > 0:
        b = int(m.body_parentid[b])
        if b > 0:
            out.append(b)
    return out


def _act(m: mujoco.MjModel, joint: str) -> int:
    jid = m.joint(joint).id
    return int(np.nonzero((m.actuator_trnid[:, 0] == jid) & (m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))[0][0])


def _gain(m: mujoco.MjModel, joint: str) -> tuple[float, float]:
    a = _act(m, joint)
    return float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2]) + 0.0


def _stage(spec, root, driven, joint_of, stance, kp, kd, peak, total, quat):
    """Compile the training copy: one position servo on every driven joint, with the gains decided here."""
    seen, servo = set(), {}
    for a in list(spec.actuators):
        j = joint_of.get(a.name)
        if j is None:
            continue
        if j in seen:  # two motors on one joint: one servo is enough
            spec.delete(a)
            continue
        seen.add(j)
        servo[j] = a
    try:
        model = spec.compile()
    except ValueError as e:
        raise CannotTrain(f"MuJoCo could not compile the training copy: {e}") from None
    data = mujoco.MjData(model)
    qa = int(model.jnt_qposadr[model.body_jntadr[model.body(root).id]])
    _pose(model, data, stance, quat, qa)
    mujoco.mj_forward(model, data)
    # a robot that names no torques gets gains from its size: enough to carry its weight on a bent knee
    low = min((float(data.geom_xpos[g, 2]) for g in range(model.ngeom) if model.geom_bodyid[g] != 0), default=0.0)
    tall = max(float(data.qpos[qa + 2]) - low, 0.05)
    guess = 0.25 * total * float(np.linalg.norm(model.opt.gravity) or 9.81) * tall
    for j in driven:
        a = servo[j]
        p = kp.get(j) or peak.get(j) or guess
        d = kd.get(j)
        a.set_to_position(kp=p, kv=p / 30.0 if d is None else d)
        a.gear = [1, 0, 0, 0, 0, 0]
        a.inheritrange = 0
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE if j in peak else mujoco.mjtLimited.mjLIMITED_FALSE
        if j in peak:
            a.forcerange = [-peak[j], peak[j]]
    model = spec.compile()
    return model, mujoco.MjData(model)


def _pose(m, d, stance, quat, qa, z: float | None = None) -> None:
    mujoco.mj_resetData(m, d)
    d.qpos[qa + 3:qa + 7] = quat
    for j, v in stance.items():
        d.qpos[m.joint(j).qposadr[0]] = v
    if z is not None:
        d.qpos[qa + 2] = z


def _sole(m, d, body: int, floor: int) -> np.ndarray:
    """The point of a body nearest the floor, in the body's own frame."""
    best, at = 1e9, np.zeros(3)
    fromto = np.zeros(6)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body:
            dist = mujoco.mj_geomDistance(m, d, g, floor, 100.0, fromto)
            if dist < best:
                best, at = dist, fromto[:3].copy()
    return d.xmat[body].reshape(3, 3).T @ (at - d.xpos[body])


def _settle(m, d, driven, stance, quat, floor_name, rb, qa):
    """Put the robot on the floor in its stance with the servos holding it. Returns the bodies that
    touch the floor, the height of the base once it rests, and how far its weight is outside its feet."""
    floor = m.geom(floor_name).id
    _pose(m, d, stance, quat, qa, 0.0)
    mujoco.mj_forward(m, d)
    gap = min(
        mujoco.mj_geomDistance(m, d, g, floor, 100.0, None)
        for g in range(m.ngeom) if g != floor and m.geom_bodyid[g] != 0 and (m.geom_contype[g] or m.geom_conaffinity[g])
    )
    d.qpos[qa + 2] += 0.002 - gap
    for j in driven:
        d.ctrl[_act(m, j)] = stance[j]
    com = d.subtree_com[rb, :2].copy()
    touching, pts = [], []
    for _ in range(int(0.3 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        for c in d.contact[:d.ncon]:
            pair = (int(c.geom1), int(c.geom2))
            if floor in pair:
                b = int(m.geom_bodyid[pair[0] if pair[1] == floor else pair[1]])
                pts.append(c.pos[:2].copy())
                if b not in touching:
                    touching.append(b)
    lean = 0.0
    if pts:
        pts = np.array(pts)
        lean = float(np.linalg.norm(np.clip(pts.min(0) - com, 0, None) + np.clip(com - pts.max(0), 0, None)))
    return touching, float(d.qpos[qa + 2]), lean


def _sensors(spec, staged, feet, driven, floor_name) -> mujoco.MjModel:
    """The same model with what training reads every step: how far each foot is off the floor, where
    it is, how fast it moves, and the torque of every servo."""
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    for f in feet:
        spec.add_sensor(name=f"wb_gap_{f}", type=S.mjSENS_GEOMDIST, objtype=O.mjOBJ_BODY, objname=f, reftype=O.mjOBJ_GEOM,
                        refname=floor_name, cutoff=1.0)
        spec.add_sensor(name=f"wb_pos_{f}", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_XBODY, objname=f)
        spec.add_sensor(name=f"wb_vel_{f}", type=S.mjSENS_FRAMELINVEL, objtype=O.mjOBJ_XBODY, objname=f)
    for j in driven:
        spec.add_sensor(name=f"wb_frc_{j}", type=S.mjSENS_ACTUATORFRC, objtype=O.mjOBJ_ACTUATOR, objname=staged.actuator(_act(staged, j)).name)
    return spec.compile()


def regain(robot: Robot, kp: dict[str, float], kd: dict[str, float]) -> None:
    """Give the servos other gains than the ones load() decided, as when a policy was trained with them."""
    for a in robot.spec.actuators:
        if a.target in kp:
            a.set_to_position(kp=kp[a.target], kv=kd[a.target])
    robot.model = robot.spec.compile()
    robot.kp, robot.kd = dict(kp), dict(kd)
