"""EXP-B3: the D1 arm seats the screw of EXP-B1 with a ratchet driver (arm in the loop, grasp left out).

    uv run python tools/design/tool_use_posture/exp_b3_arm_screw.py <out.json> [episodes]

The bench's MuJoCo scene of core/touch_cube (robot, table, servo gains, 2 ms physics) with two additions:
the screw of ``screw_proto`` (torsion tip model) standing in a block on the table, and a driver fixed in the
right hand in the power-grip pose of the design (tool across the hand, theta = 0, tip down). The grasp itself
is not simulated here; the arm, its position servos and the contact at the tip are.

The driver's shaft turns in its handle through a pawl: a hinge whose lower stop follows the shaft in 5 deg
teeth, so the handle drives the shaft when it turns on and runs free when it turns back.

Reference program: hand level, it orbits the tool axis over the continuous sweep the arm has at that point
(found by IK continuation), presses down through the position servo (the commanded height is lowered until
the measured tip force is near 15 N), turns on, ratchets back, and stops when the thread torque reaches the
middle of the window (ground truth).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import screw_proto as sp  # noqa: E402
from exp_b2_wrist_sweep import coupled_ok  # noqa: E402
from posture_proto import PostureSolver  # noqa: E402

from omakase_bench.backends.mujoco import backend as backend_mod  # noqa: E402
from omakase_bench.core.backend import make_backend  # noqa: E402
from omakase_bench.core.runner import RunConfig, run_episode  # noqa: E402
from omakase_bench.core.suite import load_suite  # noqa: E402
from omakase_bench.harness.kinematics.model import Kinematics  # noqa: E402
from omakase_bench.robots.spec import load_robot  # noqa: E402

ARM = "right"
TOOL_LEN = 0.135          # TCP (handle centre) to tip centre
TIP_R = 0.0025
BLOCK_TOP = 0.77
TOOTH = math.radians(5.0)
PUSH = 15.0
TARGET = 0.275
BIT = "16"                # tip and screw touch only each other
STATE: dict = {}


def tool_axis_local(kin) -> np.ndarray:
    ee = kin.spec.hand_of(ARM)
    return np.cross(np.array(ee.approach_axis, float), kin._closing_local[ee.name])


def inject(xml: str, screw_xy, t_local) -> str:
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    k = sp.PITCH / (2 * math.pi)
    snug = 2 * math.pi * sp.TURNS_TO_SNUG
    ET.SubElement(world, "geom", name="block", type="box", size="0.04 0.04 0.01", pos=f"{screw_xy[0]} {screw_xy[1]} {BLOCK_TOP - 0.01}",
                  contype="0", conaffinity="0", rgba="0.55 0.55 0.6 1")
    screw = ET.SubElement(world, "body", name="screw", pos=f"{screw_xy[0]} {screw_xy[1]} {BLOCK_TOP + sp.PITCH * sp.TURNS_TO_SNUG}")
    ET.SubElement(screw, "joint", name="screw_turn", type="hinge", axis="0 0 -1", range=f"0 {snug + math.radians(200):.5f}",
                  frictionloss=str(sp.T_RUN), damping="0.002", armature="2e-4", solreffriction="0.004 1",
                  solimpfriction="0.9999 0.9999 0.0001")
    ET.SubElement(screw, "joint", name="screw_advance", type="slide", axis="0 0 -1", armature="0.05")
    ET.SubElement(screw, "geom", name="head", type="cylinder", size="0.0066 0.001", pos="0 0 -0.001", mass="0.004",
                  contype="0", conaffinity="0", rgba="0.8 0.7 0.2 1")
    ET.SubElement(screw, "geom", name="recess_floor", type="cylinder", size="0.0034 0.001", pos="0 0 0.001", condim="4",
                  friction=f"1 {sp.R_EFF} 0.0001", solref="0.004 1", contype=BIT, conaffinity=BIT, mass="0.001")
    for i, a in enumerate(np.arange(8) * math.pi / 4):
        ET.SubElement(screw, "geom", name=f"recess_wall{i}", type="box", size="0.0016 0.0022 0.0015",
                      pos=f"{0.0050 * math.cos(a):.5f} {0.0050 * math.sin(a):.5f} 0.0035", euler=f"0 0 {a:.4f}",
                      friction="0.3 0.0001 0.0001", solref="0.004 1", contype=BIT, conaffinity=BIT, mass="0.0005")
    tcp = next(b for b in root.iter("body") if b.get("name") == f"{ARM}_ee_tcp")
    t = np.asarray(t_local, float)
    handle = ET.SubElement(tcp, "body", name="driver", pos="0 0 0", gravcomp="1")
    ET.SubElement(handle, "geom", name="driver_handle", type="cylinder", size="0.012", fromto=" ".join(f"{v:.5f}" for v in (*(-0.045 * t), *(0.045 * t))),
                  mass="0.05", contype="0", conaffinity="0", rgba="0.9 0.3 0.1 1")
    shaft = ET.SubElement(handle, "body", name="driver_shaft", pos="0 0 0", gravcomp="1")
    ET.SubElement(shaft, "joint", name="pawl", type="hinge", axis=" ".join(f"{v:.6f}" for v in t), range="-0.01 1000",
                  frictionloss="0.002", damping="0.0005", armature="5e-4", solreflimit="0.004 1", solimplimit="0.99 0.999 0.0001")
    ET.SubElement(shaft, "geom", name="driver_rod", type="capsule", size="0.0022", fromto=" ".join(f"{v:.5f}" for v in (*(0.045 * t), *((TOOL_LEN - 0.004) * t))),
                  mass="0.03", contype="0", conaffinity="0", rgba="0.7 0.7 0.75 1")
    ET.SubElement(shaft, "geom", name="tip", type="sphere", size=str(TIP_R), pos=" ".join(f"{v:.5f}" for v in TOOL_LEN * t), condim="4",
                  friction="1 0.0001 0.0001", solref="0.004 1", mass="0.002", contype=BIT, conaffinity=BIT)
    tendon = root.find("tendon")
    if tendon is None:
        tendon = ET.SubElement(root, "tendon")
    fixed = ET.SubElement(tendon, "fixed", name="helix")
    ET.SubElement(fixed, "joint", joint="screw_advance", coef="1")
    ET.SubElement(fixed, "joint", joint="screw_turn", coef=f"{-k:.8f}")
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    ET.SubElement(eq, "tendon", tendon1="helix", polycoef="0 1 0 0 0", solref="0.004 1", solimp="0.99 0.999 0.0001")
    return ET.tostring(root, encoding="unicode")


class World:
    """Screw law, pawl and measurements on the backend's model, updated every control tick."""

    def __init__(self, backend):
        self.b = backend
        m = backend.model
        self.turn, self.adv, self.pawl = (m.joint(n) for n in ("screw_turn", "screw_advance", "pawl"))
        self.snug = 2 * math.pi * sp.TURNS_TO_SNUG
        self.stripped = False
        self.stop = -0.01
        self.slip = 0.0
        self.cam_outs = 0
        self._run = 0.0
        self._last = None
        self.force: list[float] = []
        self.tip = m.geom("tip").id

    def q(self, j) -> float:
        return float(self.b.data.qpos[j.qposadr[0]])

    def thread_torque(self) -> float:
        return sp.T_RUN if self.stripped else sp.T_RUN + sp.K_T * max(0.0, self.q(self.turn) - self.snug)

    def shaft_angle(self) -> float:
        r = self.b.data.body("driver_shaft").xmat.reshape(3, 3)
        return -math.atan2(r[1, 0], r[0, 0])       # positive = turning on (clockwise seen from above)

    def tip_force(self) -> float:
        d, m = self.b.data, self.b.model
        f, total = np.zeros(6), 0.0
        for i, c in enumerate(d.contact[: d.ncon]):
            if self.tip in (c.geom1, c.geom2) and "recess_floor" in (m.geom(c.geom1).name, m.geom(c.geom2).name):
                mujoco.mj_contactForce(m, d, i, f)
                total += f[0]
        return total

    def tick(self) -> None:
        m = self.b.model
        if not self.stripped and self.thread_torque() > sp.T_STRIP:
            self.stripped = True
        m.dof_frictionloss[self.turn.dofadr[0]] = self.thread_torque()
        q = self.q(self.pawl)
        while q > self.stop + TOOTH:          # the pawl drops into the next tooth
            self.stop += TOOTH
        m.jnt_range[self.pawl.id] = (self.stop, self.stop + 1000.0)
        force = self.tip_force()
        self.force.append(force)
        now = (self.shaft_angle(), self.q(self.turn))
        if self._last is not None and force > 0.2:
            rel = abs(((now[0] - self._last[0] + math.pi) % (2 * math.pi) - math.pi) - (now[1] - self._last[1]))
            if rel > math.radians(0.3):
                self.slip += rel
                self._run += rel
                if self._run > math.radians(30):
                    self.cam_outs += 1
                    self._run = 0.0
            elif rel < math.radians(0.05):
                self._run = 0.0
        self._last = now


def rotation(kin, alpha: float) -> np.ndarray:
    a = np.array([math.cos(alpha), math.sin(alpha), 0.0])
    c = np.array([math.sin(alpha), -math.cos(alpha), 0.0])     # approach x closing = down: the tip points down
    return kin.target_rotation(ARM, a, c)


class Subject:
    name, kind, interface = "scripted/ratchet_driver", "scripted", "scripted"

    def __init__(self, lift: float, screw_xy):
        self.lift, self.screw_xy = lift, screw_xy

    def run(self, session):
        api, backend = session.api, session.backend
        world = STATE["world"] = World(backend)
        original = STATE.setdefault("scene_tick", backend._scene_tick)    # one wrapper, whatever the episode
        backend._scene_tick = lambda: (original(), world.tick())
        kin, solver = api.kin, PostureSolver(api.kin)
        joints = list(api.spec.arms[ARM].joints)
        api.set_lift(self.lift)
        base = api._base_pose()
        assert abs(base[0]) < 1e-6 and abs(base[1]) < 1e-6, "the prototype scene keeps the base at the origin"

        def tcp_target(press: float) -> np.ndarray:
            floor = BLOCK_TOP + 0.002 + sp.PITCH * sp.TURNS_TO_SNUG - world.q(world.adv)
            return np.array([self.screw_xy[0], self.screw_xy[1], floor + TIP_R + TOOL_LEN - press])

        # the continuous sweep of the tool angle at this point, from the best start
        q_now = api._q()
        best = None
        for a0 in range(-180, 180, 30):
            start = solver.solve_ik(ARM, tcp_target(0.0), rotation(kin, math.radians(a0)), q_now)
            if not start.ok or not coupled_ok(start.q[5], start.q[6]):
                continue
            ends = []
            for direction in (1.0, -1.0):
                q, alpha = np.array(start.q), float(a0)
                while abs(alpha - a0) < 360:
                    alpha += direction * 5.0
                    res = solver.base.solve_ik(ARM, tcp_target(0.0), rotation(kin, math.radians(alpha)),
                                               {**q_now, **dict(zip(joints, q))}, restarts=0, iters=100)
                    if not res.ok or np.max(np.abs(np.array(res.q) - q)) > 0.35 or not coupled_ok(res.q[5], res.q[6]):
                        alpha -= direction * 5.0
                        break
                    q = np.array(res.q)
                ends.append(alpha)
            if best is None or ends[0] - ends[1] > best[1] - best[0]:
                best = (ends[1], ends[0], a0, np.array(start.q))
        lo, hi, a0, q_start = best
        lo, hi = lo + 5.0, hi - 5.0                       # stay off the ends of the sweep
        STATE.update(sweep=(lo, hi))
        # to the start of the first stroke, above the screw, then down
        above = tcp_target(0.0) + [0, 0, 0.04]
        api._cartesian(ARM, above, [rotation(kin, math.radians(a0))])
        q = np.array([api._q()[j] for j in joints])
        samples = {"n": 0, "band": 0, "j1": []}

        def go(alpha: float, press: float, extra_z: float, dt: float) -> bool:
            nonlocal q
            res = solver.base.solve_ik(ARM, tcp_target(press) + [0, 0, extra_z], rotation(kin, math.radians(alpha)),
                                       {**api._q(), **dict(zip(joints, q))}, restarts=0, iters=100)
            if not res.ok:
                return False
            q = np.array(res.q)
            session.command_joints(dict(zip(joints, q)))
            session.advance(dt)
            mt = solver.posture.metrics(ARM, session.backend.joint_positions())
            samples["n"] += 1
            samples["band"] += solver.posture.in_band(mt)
            samples["j1"].append(session.backend.joint_positions()[joints[0]])
            return True

        alpha = float(a0)
        while alpha < hi:                                   # to the top of the sweep, still above the screw
            alpha = min(hi, alpha + 2.5)
            go(alpha, 0.0, 0.04, 0.04)
        for z in np.linspace(0.04, 0.0, 21):
            go(alpha, 0.0, float(z), 0.06)
        press, strokes, done = 0.0, 0, False
        t_start = backend.sim_time()
        def record() -> None:
            t = world.thread_torque() - sp.T_RUN
            pressing = [f for f in world.force if f > 0.5]
            STATE["result"] = {
                "seated": bool(sp.WINDOW[0] <= t <= sp.WINDOW[1] and not world.stripped), "seat_torque": t,
                "turns": world.q(world.turn) / (2 * math.pi), "stripped": world.stripped, "cam_outs": world.cam_outs,
                "slip_deg": math.degrees(world.slip), "strokes": strokes, "sweep_deg": hi - lo,
                "time_s": backend.sim_time() - t_start, "tip_force_mean": float(np.mean(pressing)) if pressing else 0.0,
                "tip_force_p05_p95": [float(np.percentile(pressing, 5)), float(np.percentile(pressing, 95))] if pressing else [0, 0],
                "helix_residual_um": 1e6 * abs(world.q(world.adv) - sp.PITCH / (2 * math.pi) * world.q(world.turn)),
                "in_band_pct": 100.0 * samples["band"] / max(samples["n"], 1),
                "j1_swing_deg": float(np.degrees(max(samples["j1"]) - min(samples["j1"]))),
                "press_cmd_mm": 1000 * press}

        try:
            while not done and strokes < 40 and backend.sim_time() - t_start < 150:
                strokes += 1
                for target, step in ((lo, -2.5), (hi, 2.5)):    # turn on, then ratchet back
                    while (alpha - target) * step < 0:
                        alpha += step
                        slow = step < 0 and world.thread_torque() - sp.T_RUN > 0.4 * TARGET
                        go(alpha, press, 0.0, 0.10 if slow else 0.04)
                        press = float(np.clip(press + 0.00015 * (PUSH - world.force[-1]), 0.0, 0.03))
                        if step < 0 and world.thread_torque() - sp.T_RUN >= TARGET:
                            done = True
                            break
                    if os.environ.get("B3_TRACE"):
                        print(f"stroke {strokes} {'on ' if step < 0 else 'back'} t {backend.sim_time():6.1f} turns {world.q(world.turn) / 6.2832:5.2f} "
                              f"thread {world.thread_torque():.3f} force {np.mean(world.force[-20:]):5.1f} press {1000 * press:4.1f} mm "
                              f"slip {math.degrees(world.slip):6.1f} pawl {math.degrees(world.q(world.pawl)):7.1f}", flush=True)
                    if done or world.stripped:
                        break
                if world.stripped:
                    break
            session.advance(0.3)
            for z in np.linspace(0.0, 0.04, 11):
                go(alpha, 0.0, float(z), 0.06)
        finally:
            record()
            backend._scene_tick = original
        return "finished"


def main() -> None:
    out = Path(sys.argv[1])
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    kin = Kinematics(load_robot("d1"))
    t_local = tool_axis_local(kin)
    rng = np.random.default_rng(0)
    build = backend_mod.build_scene
    backend = make_backend("mujoco")
    task = next(t for t in load_suite("core@1").tasks if t.id == "core/touch_cube")
    task = dataclasses.replace(task, budget=dataclasses.replace(task.budget, sim_seconds=400.0))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(episodes):
            xy = (float(rng.uniform(0.40, 0.48)), float(rng.uniform(-0.28, -0.16)))
            lift = float(rng.choice([0.10, 0.20]))
            if os.environ.get("B3_ONLY") and k != int(os.environ["B3_ONLY"]):
                continue
            backend_mod.build_scene = lambda robot, scene, visual=None: inject(build(robot, scene, visual), xy, t_local)
            seed = next(s for s in range(100, 200) if task.resolve(s).values.get("cube.xy", (0, 1))[1] > 0.0)
            res = run_episode(task, seed + k, Subject(lift, xy), backend, RunConfig(out_dir=Path(tmp), video=False), Path(tmp) / "e")
            if "scene_tick" in STATE:
                backend._scene_tick = STATE["scene_tick"]      # the next reset must not run this episode's pawl
            row = {"episode": k, "screw_xy": xy, "lift": lift, "exit": res["exit_reason"], "detail": res["exit_detail"][:300],
                   **STATE.get("result", {})}
            STATE.pop("result", None)
            rows.append(row)
            print(json.dumps(row, default=float), flush=True)
    ok = [r for r in rows if r.get("seated")]
    summary = {"seated": len(ok), "episodes": len(rows)}
    for key in ("seat_torque", "turns", "strokes", "sweep_deg", "time_s", "tip_force_mean", "in_band_pct", "j1_swing_deg", "cam_outs"):
        vals = [r[key] for r in rows if key in r]
        if vals:
            summary[key] = {"min": float(np.min(vals)), "median": float(np.median(vals)), "max": float(np.max(vals))}
    print(json.dumps(summary, indent=1))
    out.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
