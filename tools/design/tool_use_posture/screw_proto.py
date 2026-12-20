"""EXP-B1: a helical screw joint, a seating torque law and two tip-engagement models, on a test stand.

    uv run python tools/design/tool_use_posture/screw_proto.py <out.json>

The driver hangs from a stand that stands in for the arm: lateral springs (arm compliance), a force-
controlled axial slide and a torque-limited spin about the driver axis. Physics options are those of the
bench's MuJoCo scene (2 ms, implicitfast, elliptic cones, impratio 5).

Screw: a hinge (turn) and a slide (advance) coupled through a fixed tendon held at length 0
(advance - pitch / 2 pi * turn = 0) by a stiff tendon equality. Thread
friction is a friction loss on the hinge, set before every physics step from the turn angle:
T_f = T_run before the head seats, T_run + k_t * (angle past snug) after, and T_run once the thread is
stripped (angle past snug over the strip angle, latched).

Tip models:
  torsion  a ball tip in a round recess; torque passes through the torsional friction of the one
           contact on the recess floor, so the largest torque is r_eff * axial force (cam-out law).
  slot     a flat blade in a V slot of flank angle beta; torque passes through the flank contacts,
           which push the blade out with T * tan(beta) / r_arm.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

PITCH = 0.001            # m per turn
TURNS_TO_SNUG = 4.0      # the pre-started screw stands 4 mm proud
T_RUN = 0.03             # N m, running torque of the free thread
K_T = 0.30 / math.radians(60.0)   # N m per rad past snug: 0.30 N m at 60 deg
WINDOW = (0.20, 0.35)    # N m, seated
T_STRIP = 0.50           # N m
R_EFF = 0.025            # m, torsional friction of the recess floor (cam-out torque per newton)
CONTROL_DT = 0.02


def xml(tip: str, r_eff: float = R_EFF, beta_deg: float = 14.0, dt: float = 0.002) -> str:
    snug = 2 * math.pi * TURNS_TO_SNUG
    k = PITCH / (2 * math.pi)
    if tip == "torsion":
        recess = f"""
        <geom name="recess_floor" type="cylinder" size="0.0034 0.001" pos="0 0 0.001" condim="4" friction="1 {r_eff} 0.0001" solref="0.004 1"/>
        """ + "".join(
            f'<geom name="recess_wall{i}" type="box" size="0.0016 0.0022 0.0015" '
            f'pos="{0.0050 * math.cos(a):.5f} {0.0050 * math.sin(a):.5f} 0.0035" euler="0 0 {a:.4f}" friction="0.3 0.0001 0.0001"/>'
            for i, a in enumerate(np.arange(8) * math.pi / 4))
        tipgeom = '<geom name="tip" type="sphere" size="0.0025" pos="0 0 0" condim="4" friction="1 0.0001 0.0001" mass="0.002"/>'
    else:
        b = math.radians(beta_deg)
        # two flank blocks leaning away from the slot by beta, 1.4 mm apart at the slot floor
        recess = '<geom name="recess_floor" type="cylinder" size="0.0066 0.001" pos="0 0 0.001" friction="0.3 0.0001 0.0001"/>'
        for i, s in enumerate((1.0, -1.0)):
            recess += (f'<geom name="flank{i}" type="box" size="0.0066 0.0020 0.0020" '
                       f'pos="0 {s * (0.0007 + 0.0020 * math.cos(b) + 0.0020 * math.sin(b)):.5f} {0.002 + 0.0020 * math.cos(b) - 0.0020 * math.sin(b) + 0.0003:.5f}" '
                       f'euler="{-s * b:.4f} 0 0" friction="0.15 0.0001 0.0001"/>')
        tipgeom = '<geom name="tip" type="box" size="0.0035 0.0006 0.0025" pos="0 0 0.0022" friction="0.15 0.0001 0.0001" mass="0.002"/>'
    return f"""
<mujoco>
  <compiler angle="radian"/>
  <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <default><geom contype="1" conaffinity="1" solref="0.004 1"/></default>
  <worldbody>
    <geom name="part" type="box" size="0.05 0.05 0.01" pos="0 0 -0.01" contype="0" conaffinity="0" rgba="0.6 0.6 0.6 1"/>
    <body name="screw" pos="0 0 {PITCH * TURNS_TO_SNUG}">
      <joint name="screw_turn" type="hinge" axis="0 0 -1" range="0 {snug + math.radians(200):.5f}" frictionloss="{T_RUN}" damping="0.002" armature="2e-4"
             solreffriction="0.004 1" solimpfriction="0.9999 0.9999 0.0001"/>
      <joint name="screw_advance" type="slide" axis="0 0 -1" armature="0.05"/>
      <geom name="head" type="cylinder" size="0.0066 0.001" pos="0 0 -0.001" mass="0.004" contype="0" conaffinity="0"/>
      {recess}
    </body>
    <body name="stand_x" pos="0 0 0.012">
      <joint name="sx" type="slide" axis="1 0 0" stiffness="1500" damping="20" armature="0.3"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
      <body name="stand_y"><joint name="sy" type="slide" axis="0 1 0" stiffness="1500" damping="20" armature="0.3"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <body name="stand_z"><joint name="sz" type="slide" axis="0 0 -1" damping="30" armature="0.3"/>
          <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
          <body name="driver"><joint name="spin" type="hinge" axis="0 0 -1" damping="0.002" armature="2e-4"/>
            <geom name="shaft" type="capsule" size="0.0022" fromto="0 0 0.004 0 0 0.09" mass="0.03" contype="0" conaffinity="0"/>
            <geom name="handle" type="cylinder" size="0.014 0.045" pos="0 0 0.135" mass="0.05" contype="0" conaffinity="0"/>
            {tipgeom}
          </body></body></body></body>
  </worldbody>
  <tendon><fixed name="helix"><joint joint="screw_advance" coef="1"/><joint joint="screw_turn" coef="{-k:.8f}"/></fixed></tendon>
  <equality><tendon tendon1="helix" polycoef="0 1 0 0 0" solref="0.004 1" solimp="0.99 0.999 0.0001"/></equality>
  <actuator>
    <motor name="push" joint="sz" ctrlrange="-5 60"/>
    <velocity name="turn" joint="spin" kv="2.0" ctrlrange="-6 6" forcerange="-1.0 1.0"/>
    <position name="px" joint="sx" kp="0"/><position name="py" joint="sy" kp="0"/>
  </actuator>
  <sensor><actuatorfrc name="spin_torque" actuator="turn"/></sensor>
</mujoco>"""


class Stand:
    """One screw and one driver on the stand. ``offset`` (m) is the stand's lateral error, ``tilt`` is not
    modelled here (the stand keeps the driver on the screw axis direction)."""

    def __init__(self, tip: str, offset=(0.0, 0.0), dt: float = 0.002, **kw):
        self.m = mujoco.MjModel.from_xml_string(xml(tip, dt=dt, **kw))
        self.d = mujoco.MjData(self.m)
        self.tip = tip
        self.j = {n: self.m.joint(n) for n in ("screw_turn", "screw_advance", "spin", "sx", "sy", "sz")}
        self.dof_turn = int(self.j["screw_turn"].dofadr[0])
        self.snug = 2 * math.pi * TURNS_TO_SNUG
        # the lateral springs rest at the offset
        self.m.qpos_spring[self.j["sx"].qposadr[0]] = offset[0]
        self.m.qpos_spring[self.j["sy"].qposadr[0]] = offset[1]
        self.d.qpos[self.j["sx"].qposadr[0]] = offset[0]
        self.d.qpos[self.j["sy"].qposadr[0]] = offset[1]
        self.stripped = False
        self.slip = 0.0            # rad the driver turned more than the screw while the tip touched the head
        self.cam_outs = 0
        self._slip_run = 0.0
        self.peak_torque = 0.0
        self.sub = int(round(CONTROL_DT / dt))
        self.hold = None           # a fixed thread torque for the cam-out measurement

    def q(self, name: str) -> float:
        return float(self.d.qpos[self.j[name].qposadr[0]])

    def past_snug(self) -> float:
        return max(0.0, self.q("screw_turn") - self.snug)

    def thread_torque(self) -> float:
        """Torque it takes to turn the screw on at its present angle (the hinge's friction loss)."""
        return T_RUN if self.stripped else T_RUN + K_T * self.past_snug()

    def law(self) -> None:
        """The thread law, applied before every physics step."""
        if not self.stripped and K_T * self.past_snug() + T_RUN > T_STRIP:
            self.stripped = True
        self.m.dof_frictionloss[self.dof_turn] = self.hold if self.hold is not None else self.thread_torque()

    def tick(self, push: float, rate: float, torque_cap: float = 1.0) -> None:
        self.d.ctrl[0] = push
        self.d.ctrl[1] = rate
        self.m.actuator_forcerange[1] = (-torque_cap, torque_cap)
        a0, s0 = self.q("spin"), self.q("screw_turn")
        for _ in range(self.sub):
            self.law()
            mujoco.mj_step(self.m, self.d)
        self.peak_torque = max(self.peak_torque, abs(float(self.d.sensordata[0])))
        rel = (self.q("spin") - a0) - (self.q("screw_turn") - s0)
        touching = any(self.m.geom(c.geom1).name == "tip" or self.m.geom(c.geom2).name == "tip"
                       for c in self.d.contact[: self.d.ncon])
        if touching and abs(rel) > math.radians(0.2):
            self.slip += abs(rel)
            self._slip_run += abs(rel)
            if self._slip_run > math.radians(30):      # one cam-out per 30 deg of continuous slip
                self.cam_outs += 1
                self._slip_run = 0.0
        elif abs(rel) < math.radians(0.05):
            self._slip_run = 0.0

    def run(self, seconds: float, push: float, rate: float, torque_cap: float = 1.0, until=None) -> None:
        for _ in range(int(seconds / CONTROL_DT)):
            self.tick(push, rate, torque_cap)
            if until is not None and until(self):
                return

    def verdict(self) -> dict:
        t = self.thread_torque() - T_RUN
        return {"turns": self.q("screw_turn") / (2 * math.pi), "advance_mm": 1000 * self.q("screw_advance"),
                "seat_torque": t, "seated": WINDOW[0] <= t <= WINDOW[1] and not self.stripped, "stripped": self.stripped,
                "cam_outs": self.cam_outs, "slip_deg": math.degrees(self.slip), "time_s": self.d.time,
                "peak_driver_torque": self.peak_torque}


def scripted(stand: Stand, push: float = 15.0, target: float = 0.275, rate: float = 4.0) -> dict:
    """Reference: press, turn at ``rate`` rad/s until the thread torque reaches the middle of the window
    (read from ground truth), slow down for the last part, stop, lift off."""
    stand.run(0.4, push, 0.0)
    stand.run(20.0, push, rate, until=lambda s: s.thread_torque() - T_RUN > 0.5 * target)
    stand.run(10.0, push, 0.6, until=lambda s: s.thread_torque() - T_RUN >= target)
    stand.run(0.3, push, 0.0)
    stand.run(0.4, -3.0, 0.0)
    return stand.verdict()


def cam_out_torque(tip: str, push: float, **kw) -> float:
    """Largest torque the tip passes at a given axial force: the screw is held (large thread torque) and
    the driver torque cap is raised until the tip slips 20 deg or rises 2 mm."""
    stand = Stand(tip, **kw)
    stand.run(0.4, push, 0.0)
    stand.hold = 5.0
    seated_at = stand.q("sz")
    cap = 0.02
    while cap < 1.0:
        a0 = stand.q("spin")
        stand.run(0.5, push, 3.0, torque_cap=cap)
        if abs(stand.q("spin") - a0) > math.radians(20) or seated_at - stand.q("sz") > 0.002:
            return cap
        cap += 0.01
    return float("nan")


def main() -> None:
    out = {}
    rng = np.random.default_rng(0)
    for tip in ("torsion", "slot"):
        res = {}
        # 1. cam-out torque against axial force
        res["cam_out"] = {str(f): cam_out_torque(tip, f) for f in (5.0, 10.0, 15.0, 20.0)}
        # 2. scripted seating over perturbed starts
        rows = []
        t0 = time.monotonic()
        sim = 0.0
        for k in range(40):
            off = rng.uniform(-0.001, 0.001, 2)
            stand = Stand(tip, offset=off)
            stand.d.qpos[stand.j["spin"].qposadr[0]] = rng.uniform(-math.pi, math.pi)   # blade against slot
            v = scripted(stand, push=float(rng.uniform(13.0, 17.0)))
            sim += v["time_s"]
            rows.append(v)
        res["scripted"] = {"seated": sum(r["seated"] for r in rows), "n": len(rows),
                           "stripped": sum(r["stripped"] for r in rows),
                           "cam_outs_total": sum(r["cam_outs"] for r in rows),
                           "seat_torque_min_max": [min(r["seat_torque"] for r in rows), max(r["seat_torque"] for r in rows)],
                           "turns_mean": float(np.mean([r["turns"] for r in rows])),
                           "time_mean_s": float(np.mean([r["time_s"] for r in rows])),
                           "realtime_factor": sim / (time.monotonic() - t0)}
        # 3. failure modes the predicate must see
        low = scripted(Stand(tip), push=4.0)                       # too little axial force
        over = Stand(tip)
        over.run(0.4, 25.0, 0.0)
        over.run(20.0, 25.0, 4.0, until=lambda s: s.stripped)     # keeps turning
        over.run(0.5, 25.0, 4.0)
        res["low_push"] = low
        res["over_torque"] = over.verdict()
        far = scripted(Stand(tip, offset=(0.006, 0.0)), push=15.0)  # tip beside the recess
        res["misplaced_6mm"] = far
        # 4. axial force alone must not turn the screw; a torque under the thread torque must not creep it
        press = Stand(tip)
        press.run(10.0, 60.0, 0.0)
        res["axial_60N_10s_turn_deg"] = math.degrees(press.q("screw_turn"))
        held = Stand(tip)
        held.run(0.4, 15.0, 0.0)
        held.run(20.0, 15.0, 4.0, until=lambda s: s.thread_torque() - T_RUN > 0.25)
        a = held.q("screw_turn")
        held.run(20.0, 15.0, 4.0, torque_cap=0.8 * held.thread_torque())
        res["creep_deg_20s_at_80pct"] = math.degrees(held.q("screw_turn") - a)
        res["helix_residual_um"] = 1e6 * abs(held.q("screw_advance") - PITCH / (2 * math.pi) * held.q("screw_turn"))
        # 5. time step sensitivity of the scripted result
        res["dt"] = {}
        for dt in (0.002, 0.001, 0.0005):
            res["dt"][str(dt)] = scripted(Stand(tip, dt=dt))
        out[tip] = res
        print(tip, json.dumps(res, indent=1, default=float), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
