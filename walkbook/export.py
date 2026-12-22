"""One web page with the robot walking in it.

The page carries everything about the robot: the physics model as MJCF text (collision shapes only,
mesh hulls written into it), the shapes to draw, the policy's numbers. It runs the same MuJoCo in the
browser (the official WebAssembly build) with the same step, servos and observation as training, so
what you see is the policy deciding live, not a recording. MuJoCo and three.js are loaded from a CDN
when the page opens; nothing else is fetched.
"""

from __future__ import annotations

import base64
import dataclasses
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np

from . import robot as R
from .env import STANCE_SHARE, Layout
from .play import Policy
from .robot import DECIMATION, DT, Robot

THREE = "0.182.0"
PLANE, MESH = int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_MESH)


def physics_xml(robot: Robot) -> tuple[str, mujoco.MjModel]:
    """The training model as one piece of text that compiles with no files beside it."""
    spec = robot.spec.copy()
    spec.compiler.saveinertial = True
    m = spec.compile()
    for mesh in spec.meshes:
        i = m.mesh(mesh.name).id
        # the hull is all MuJoCo collides with; put it back where the file had it
        g = m.mesh_graphadr[i]
        nv = int(m.mesh_graph[g])
        hull = m.mesh_graph[g + 2 + nv:g + 2 + 2 * nv]
        v = m.mesh_vert[m.mesh_vertadr[i] + hull].astype(float)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.mesh_quat[i])
        mesh.uservert = (v @ rot.reshape(3, 3).T + m.mesh_pos[i]).ravel()
        mesh.file, mesh.content_type = "", ""
        mesh.scale = [1, 1, 1]
        mesh.refpos, mesh.refquat = [0, 0, 0], [1, 0, 0, 0]
    xml = spec.to_xml()
    return xml, mujoco.MjModel.from_xml_string(xml)


def shapes(robot: Robot) -> tuple[list[dict], list[tuple[np.ndarray, np.ndarray]]]:
    """What to draw: the geoms MuJoCo's own viewer shows, each with the body it rides on."""
    full = R._spec(robot.path).compile()
    shown = [g for g in range(full.ngeom) if full.geom_type[g] != PLANE and full.geom_group[g] <= 2 and full.geom_rgba[g, 3] > 0]
    if not shown:
        shown = [g for g in range(full.ngeom) if full.geom_type[g] != PLANE]
    out, meshes, slot = [], [], {}
    for g in shown:
        mat = int(full.geom_matid[g])
        rgba = full.mat_rgba[mat] if mat >= 0 else full.geom_rgba[g]
        row = {"body": full.body(int(full.geom_bodyid[g])).name, "type": int(full.geom_type[g]), "size": [round(float(x), 5) for x in full.geom_size[g]],
               "pos": [round(float(x), 5) for x in full.geom_pos[g]], "quat": [round(float(x), 6) for x in full.geom_quat[g]],
               "rgba": [round(float(x), 3) for x in rgba]}
        if full.geom_type[g] == MESH:
            i = int(full.geom_dataid[g])
            if i not in slot:
                slot[i] = len(meshes)
                v = full.mesh_vert[full.mesh_vertadr[i]:full.mesh_vertadr[i] + full.mesh_vertnum[i]]
                f = full.mesh_face[full.mesh_faceadr[i]:full.mesh_faceadr[i] + full.mesh_facenum[i]]
                meshes.append((v, f))
            row["mesh"] = slot[i]
        out.append(row)
    return out, meshes


class Pack:
    """Arrays laid end to end in one buffer, with a note of where each one is."""

    def __init__(self):
        self.parts, self.at = [], 0

    def add(self, a: np.ndarray) -> dict:
        raw = np.ascontiguousarray(a).tobytes()
        note = {"at": self.at, "n": int(a.size), "kind": a.dtype.name}
        self.parts.append(raw)
        self.at += len(raw)
        return note

    def text(self) -> str:
        return base64.b64encode(gzip.compress(b"".join(self.parts), 9)).decode()


def scene(robot: Robot) -> tuple[dict, Pack]:
    """Everything the page needs about the robot, without a policy."""
    xml, m = physics_xml(robot)
    lay = Layout(dataclasses.replace(robot, model=m))
    pack = Pack()
    drawn, meshes = shapes(robot)
    for row in drawn:
        row["at"] = m.body(row.pop("body")).id
    packed = []
    for v, f in meshes:
        lo, span = v.min(0), np.maximum(v.max(0) - v.min(0), 1e-9)
        q = np.round((v - lo) / span * 65535).astype(np.uint16)
        packed.append({"lo": [float(x) for x in lo], "span": [float(x) for x in span], "vert": pack.add(q),
                       "face": pack.add(f.astype(np.uint16 if len(v) < 65536 else np.uint32))})
    ends = lambda a: [None if not np.isfinite(x) else float(x) for x in a]
    sim = {
        "pos": int(lay.pos - 1), "vel": int(lay.vel - 1 - m.nq), "root": m.body(robot.root).id,
        "q": (lay.q - 1).tolist(), "qd": (lay.qd - 1 - m.nq).tolist(), "act": lay.act.tolist(), "rest": lay.rest.tolist(),
        "lo": ends(lay.lo), "hi": ends(lay.hi), "pose": [[int(m.joint(j).qposadr[0]), v] for j, v in robot.stance.items()],
    }
    data = {
        "name": robot.name, "xml": xml, "sim": sim, "shapes": drawn, "meshes": packed,
        "stance": lay.stance.tolist(), "scale": lay.scale.tolist(), "swing": lay.swing.tolist(), "offset": lay.offset.tolist(), "on_ground": STANCE_SHARE,
        "quat": list(robot.quat), "height": robot.height,
        "speed": robot.walk_speed, "stride_hz": robot.stride_hz, "dt": DT, "every": DECIMATION, "kg": round(robot.mass, 1),
    }
    return data, pack


def html(robot: Robot, data: dict, pack: Pack) -> str:
    text = (Path(__file__).parent / "page.html").read_text()
    text = text.replace("__NAME__", robot.name).replace("__MUJOCO__", mujoco.__version__).replace("__THREE__", THREE)
    return text.replace("__DOC__", json.dumps(data).replace("</", "<\\/")).replace("__PACK__", pack.text())


def motion(pack: Pack, clip) -> dict:
    """A recording for the page: every frame's base pose, joint angles and speeds."""
    f = lambda a: pack.add(np.ascontiguousarray(a, dtype=np.float32))
    return {"name": clip.name, "n": clip.n, "pos": f(clip.pos), "quat": f(clip.quat), "q": f(clip.q), "vel": f(clip.vel), "spin": f(clip.spin), "qd": f(clip.qd)}


def page(run: Path, out: Path | None = None, model: str | None = None, clip: str | None = None) -> Path:
    policy = Policy(run)
    robot = policy.robot(model)
    data, pack = scene(robot)
    data["mean"], data["std"] = pack.add(policy.mean.astype(np.float32)), pack.add(policy.std.astype(np.float32))
    data["layers"] = [{"w": pack.add(w.astype(np.float32)), "b": pack.add(b.astype(np.float32)), "rows": int(w.shape[0])} for w, b in policy.layers]
    data["steps"] = policy.doc["steps"]
    if policy.kind == "mimic":
        data["clip"] = motion(pack, policy.clip(robot, clip))
    out = out or policy.path.parent / f"{robot.name}.html"
    out.write_text(html(robot, data, pack))
    return out


def live(world, robots: int = 5) -> str:
    """The same page with a row of robots and no policy in it: it asks the training run for the newest one."""
    data, pack = scene(world.robot)
    data["live"] = {"robots": robots}
    if world.kind == "mimic":
        data["clip"] = motion(pack, world.clip)
    return html(world.robot, data, pack)
