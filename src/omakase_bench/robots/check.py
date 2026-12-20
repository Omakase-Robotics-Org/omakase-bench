"""Smoke test of a robot description: load it, solve IK around each arm's home, render stills.

    omakase-bench robot check <name or directory> [--out DIR]

It answers the questions a new ``robot.yaml`` raises before any task runs: does the URDF build, do the
names in ``robot.yaml`` exist in it, where is each tool centre point at home, how much of the space around
it does the IK solver reach with the gripper pointing down, and what do the cameras see.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .spec import RobotSpec, load_robot

#: IK targets: offsets from the home TCP (m) and wrist angles (deg), gripper pointing down
OFFSETS = (-0.10, 0.0, 0.10)
WRIST_DEG = (0.0, 90.0)
#: an outside view of the robot, placed from the height of its highest TCP
VIEW = {"direction": (1.0, -0.8, 0.6), "distance": 2.2, "fovy": 45.0}


def check(robot: RobotSpec, out: Path | None = None, echo=print) -> bool:
    """Print the findings; write PNG stills to ``out``; False when an arm reaches none of its targets."""
    from ..harness.kinematics.ik import ik_solver
    from ..harness.kinematics.model import Kinematics
    kin = Kinematics(robot)
    solver = ik_solver(robot.ik_solver, kin)
    q = robot.default_joint_positions()
    kin.set_q(q)
    base = robot.mobile_base
    echo(f"robot {robot.name} v{robot.version}: {kin.model.njnt} joints, "
         f"base {base.drive if base else 'fixed'}, lift {'yes' if robot.lift_joint else 'no'}, "
         f"neck {', '.join(robot.neck) or 'no'}, cameras {', '.join(robot.cameras) or 'none'}, IK solver {robot.ik_solver}")
    good = True
    top = 0.0
    for name, arm in robot.arms.items():
        home, _ = kin.tcp_pose(name)
        top = max(top, float(home[2]))
        solved = total = 0
        for dx in OFFSETS:
            for dy in OFFSETS:
                for dz in OFFSETS:
                    for wrist in WRIST_DEG:
                        total += 1
                        rotation = kin.named_rotation(name, "down", np.radians(wrist))
                        solved += solver.solve_ik(name, home + (dx, dy, dz), rotation, q).ok
        good = good and solved > 0
        echo(f"  arm {name}: {len(arm.joints)} joints, side {arm.side or 'any'}, home TCP "
             f"({home[0]:.3f}, {home[1]:.3f}, {home[2]:.3f}), IK reaches {solved}/{total} targets within "
             f"{max(OFFSETS):g} m of it")
    for line, ok in posture_checks(robot, kin):
        echo(f"  {line}")
        good = good and ok
    if out is not None:
        for path in render(robot, out, top):
            echo(f"  wrote {path}")
    return good


def posture_checks(robot: RobotSpec, kin) -> list[tuple[str, bool]]:
    """Checks of the ``posture`` blocks and ``coupled_limits``: the three points are joints of the arm in
    chain order (or links), the wrist point is rigid to the TCP (under 1 mm over random postures), home is
    inside the band and within the coupled limits; named poses past a coupled limit's stop are reported. (line, passed) per check."""
    from ..harness.kinematics.posture import coupled_excess_deg, in_band, violations
    from ..harness.kinematics.posture_ik import PostureFrames
    out: list[tuple[str, bool]] = []
    try:
        frames = PostureFrames(kin)
    except (ValueError, KeyError) as exc:
        return [(f"posture: {exc}", False)]
    rng = np.random.default_rng(0)
    for name, p in frames.arms.items():
        arm = robot.arms[name]
        joints = [pt.joint for pt in (p.shoulder, p.elbow, p.wrist) if pt.joint]
        order = [arm.joints.index(j) for j in joints if j in arm.joints]
        chained = len(order) == len(joints) and order == sorted(order)
        out.append((f"arm {name} posture points {', '.join(joints) or 'links'}: "
                    f"{'joints of the arm in chain order' if chained else 'NOT joints of the arm in chain order'}",
                    chained))
        lo = np.array([kin._range[j][0] for j in arm.joints])
        hi = np.array([kin._range[j][1] for j in arm.joints])
        worst = 0.0
        for _ in range(50):
            kin.set_q(dict(zip(arm.joints, rng.uniform(lo, hi))))
            _, _, w = frames.points(name)
            pos, rot = kin.tcp_pose(name)
            worst = max(worst, float(np.linalg.norm(rot.T @ (w - pos) - frames.wrist_local[name])))
        out.append((f"arm {name} wrist point rigid to the TCP: largest deviation {worst * 1000:.3f} mm over 50 "
                    f"random postures", worst < 1e-3))
        home = dict(zip(arm.joints, arm.home))
        m = frames.metrics(name, home)
        bad = violations(m, frames.band[name])
        out.append((f"arm {name} home posture: h_E {m.h_e:+.3f} m, lateral {m.lat:+.3f} m, swivel {m.psi_deg:.1f} deg, "
                    + ("in band" if not bad else "OUT OF BAND: " + "; ".join(bad)), in_band(m, frames.band[name])))
    for c in robot.coupled_limits:
        a, b = c.joints
        past = []
        for pose, q in robot.poses.items():
            if a in q and b in q:
                excess = coupled_excess_deg(c.table, q[a], q[b])
                if excess > 1e-6:
                    past.append(f"{pose} by {excess:.1f} deg")
        homes = [n for n, arm in robot.arms.items() if a in arm.joints]
        home_ok = all(coupled_excess_deg(c.table, dict(zip(robot.arms[n].joints, robot.arms[n].home))[a],
                                         dict(zip(robot.arms[n].joints, robot.arms[n].home))[b]) <= 1e-6 for n in homes)
        # a named pose past the stop is reported, not failed: tasks published with it keep it; only home must hold
        out.append((f"coupled limit of {b} by {a}: home {'within' if home_ok else 'PAST'} the stop"
                    + (f"; named poses past the stop: {', '.join(past)} (warning)" if past else
                       f"; all {len(robot.poses)} named poses within it"), home_ok))
    return out


def render(robot: RobotSpec, out: Path, look_z: float = 1.0) -> list[Path]:
    """Stills of the robot at home in an empty scene: one outside view and one per robot camera."""
    from PIL import Image

    from ..backends.mujoco.backend import MujocoBackend
    from ..core.task import SceneCamera, SceneSpec
    d = np.array(VIEW["direction"], float)
    eye = np.array([0.0, 0.0, look_z * 0.7]) + d / np.linalg.norm(d) * VIEW["distance"]
    scene = SceneSpec(robot=robot.name, cameras=(SceneCamera("outside", tuple(eye), (0.0, 0.0, look_z * 0.7), VIEW["fovy"]),))
    backend = MujocoBackend()
    backend.load(robot, scene)
    backend.reset(scene, seed=0)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for camera in ("outside", *robot.cameras):
        path = out / f"{robot.name}_{camera}.png"
        Image.fromarray(backend.render(camera, 640, 480)).save(path)
        paths.append(path)
    backend.close()
    return paths


def main(name_or_dir: str, out: str | None = None) -> int:
    return 0 if check(load_robot(name_or_dir), Path(out) if out else None) else 1
