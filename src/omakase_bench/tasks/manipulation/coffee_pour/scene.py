"""The coffee-pour cell: a glass coffee server with a loop handle and a paper cup on a table.

The generator places the server and the cup in a band in front of the pouring arm, the handle turned
towards that arm's side and the spout towards the cup, and accepts a layout only when every waypoint of
the reference pour (:func:`plan.pour_plan`) has an IK solution for that arm at the scene's torso lift, each
solved from the solution of the waypoint before it. Everything a real installation would know about the
cell goes into the ``layout`` text; the positions of the server and the cup do not.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from ....core.task import SceneSpec, Shape
from ....objects.vessels import Cup, Jug
from .plan import PourParams, PourPlan, pour_plan

Values = dict[str, Any]


def _mm(v: float) -> int:
    return int(round(v * 1000))


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


@lru_cache(maxsize=4)
def _kinematics(preset: str):
    from ....harness.kinematics.model import Kinematics
    from ....robots.spec import load_robot
    spec = load_robot(preset)
    return spec, Kinematics(spec)


def reachable(preset: str, lift: float | None, arm: str, plan: PourPlan, home_pose: str = "",
              step_m: float = 0.02, step_deg: float = 5.0) -> tuple[bool, str]:
    """The arm can carry out the plan from the robot's home pose: the row waypoints in steps of at most
    ``step_m`` and ``step_deg``, each solved from the joints of the step before (no restarts, as a row step)
    within the row tolerances (3 mm, 3 deg), turning no joint by more than a radian; and the pour as
    :meth:`EEController.tilt_and_return` plans it (2 deg samples, no joint more than 0.35 rad between them)."""
    from ....harness.ee_control import row_rotation
    from ....harness.kinematics.ik import ik_solver
    spec, kin = _kinematics(preset)
    q = spec.with_home(home_pose).default_joint_positions()
    if lift is not None and spec.lift_joint:
        q[spec.lift_joint] = float(lift)
    kin.set_q(q)
    solver = ik_solver(spec.ik_solver, kin)
    hand = spec.hand_of(arm)
    joints = spec.arms[arm].joints
    lo, hi = hand.fingertip_offset
    tcp, rot = kin.tcp_pose(arm)
    approach = rot @ np.array(hand.approach_axis, float)
    closing = rot @ kin._closing_local[hand.name]
    pos = tcp + approach * lo
    cur_yaw = (math.degrees(math.atan2(-closing[0], closing[1])) - hand.yaw_zero_deg + 180.0) % 360.0 - 180.0
    cur_tilt = math.degrees(math.acos(float(np.clip(-approach[2], -1.0, 1.0))))

    def go(tip, yaw, tilt, grip, name, step, jump):
        nonlocal q, pos, cur_yaw, cur_tilt
        turn = (yaw - cur_yaw + 180.0) % 360.0 - 180.0
        n = max(1, int(math.ceil(max(float(np.linalg.norm(tip - pos)) / step_m, abs(turn) / step,
                                     abs(tilt - cur_tilt) / step))))
        for k in range(1, n + 1):
            u = k / n
            r = row_rotation(kin, arm, cur_yaw + turn * u, cur_tilt + (tilt - cur_tilt) * u)
            target = pos + (tip - pos) * u - r @ np.array(hand.approach_axis, float) * (hi if grip else lo)
            res = solver.solve_ik(arm, target, r, q, pos_tol=0.003, ang_tol=math.radians(3.0), restarts=0)
            if not res.ok:
                return f"{name}: {res.reason}"
            if float(np.max(np.abs(np.array(res.q) - np.array([q[j] for j in joints])))) > jump:
                return f"{name}: a joint would turn by more than {jump:g} rad"
            q.update(zip(joints, res.q))
            kin.set_q(q)
        pos, cur_yaw, cur_tilt = np.asarray(tip, float), cur_yaw + turn, float(tilt)
        return ""

    for wp in plan.before:
        why = go(wp.tip, wp.yaw, wp.tilt, wp.grip, wp.name, step_deg, 1.0)
        if why:
            return False, why
    back = (pos.copy(), cur_yaw, cur_tilt, dict(q))
    why = go(plan.pour.tip, cur_yaw, plan.pour.tilt, 1, "pour", 2.0, 0.35)
    if why:
        return False, why
    pos, cur_yaw, cur_tilt, q = back
    kin.set_q(q)
    for wp in plan.after:
        why = go(wp.tip, wp.yaw, wp.tilt, wp.grip, wp.name, step_deg, 1.0)
        if why:
            return False, why
    return True, ""


def _table(scene: SceneSpec) -> Shape:
    return next(f for f in scene.fixtures if f.name == "table")


def coffee_pour(scene: SceneSpec, rng: np.random.Generator, p: Mapping[str, Any]) -> tuple[SceneSpec, Values]:
    t = _table(scene)
    (sx, sy, sz), (cx, cy, cz) = t.size, t.pos
    top = cz + sz / 2
    jug_size = tuple(float(v) for v in p["server"]["size"])
    jug = Jug.of(jug_size)
    cup_kind = str(p.get("cup", "large"))
    cup_size = tuple(float(v) for v in p["cups"][cup_kind])
    cup = Cup.of(cup_size)
    arm, margin = str(p["arm"]), float(p.get("table_margin", 0.05))
    bx, by, byaw = scene.base
    if abs(byaw) > 1e-9:
        raise ValueError("coffee_pour plans in the world frame and needs the robot base at yaw 0")
    plan_params = PourParams(**(p.get("pour") or {}))
    why = ""
    for attempt in range(int(p.get("max_attempts", 60))):
        x, y = rng.uniform(*p["server_x"]), rng.uniform(*p["server_y"])
        spout = math.radians(rng.uniform(*p["spout_deg"]))
        bearing = spout + math.radians(rng.uniform(*p["cup_bearing_deg"]))
        dist = rng.uniform(*p["cup_distance"])
        cup_xy = np.array([x + dist * math.cos(bearing), y + dist * math.sin(bearing)])
        jug_pos = np.array([x, y, top + jug.height / 2])
        cup_pos = np.array([cup_xy[0], cup_xy[1], top + cup.height / 2])
        u = np.array([math.cos(spout), math.sin(spout)])
        ring = np.array([(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)])
        outline = np.vstack([np.array([x, y]) + jug.body_radius * ring, cup_xy + cup.rim_radius * ring,
                             [np.array([x, y]) - (jug.body_radius + jug.handle_reach) * u,
                              np.array([x, y]) + (jug.body_radius + jug.spout_reach) * u]])
        lo, hi = np.array([cx - sx / 2 + margin, cy - sy / 2 + margin]), np.array([cx + sx / 2 - margin, cy + sy / 2 - margin])
        if not (np.all(outline >= lo) and np.all(outline <= hi)):
            why = "off the table"
            continue
        plan = pour_plan(jug_pos - [bx, by, 0], _yaw_quat(spout), jug, cup_pos - [bx, by, 0], cup, plan_params)
        ok, why = reachable(scene.robot, scene.lift, arm, plan, scene.home_pose)
        if ok:
            break
    else:
        raise ValueError(f"no reachable coffee_pour layout in {attempt + 1} attempts (last: {why})")
    glass = tuple(p["server"].get("color", (0.80, 0.88, 0.92, 0.35)))
    server = Shape("server", "jug", jug_size, tuple(float(v) for v in jug_pos), yaw=spout, color=glass,
                   mass=float(p["server"]["mass"]), friction=float(p["server"].get("friction", 1.0)),
                   label="coffee server")
    paper_color = p.get("cup_color", "white")
    paper = Shape("cup", "cup", cup_size, tuple(float(v) for v in cup_pos),
                  color=paper_color if isinstance(paper_color, str) else tuple(paper_color), mass=float(p.get("cup_mass", 0.012)), friction=1.0, label="paper cup")
    values = {"goal": _goal(p, arm), "layout": _layout(scene, p, jug, cup, top, arm),
              "arm": arm, "server_xy": [round(float(x), 4), round(float(y), 4)],
              "spout_deg": round(math.degrees(spout), 2), "cup_xy": [round(float(v), 4) for v in cup_xy],
              "cup": cup_kind, "layout_attempts": attempt + 1}
    return replace(scene, objects=(*scene.objects, server, paper)), values


def _goal(p: Mapping[str, Any], arm: str) -> str:
    j = p["judge"]
    return (f"Pour coffee into the paper cup with the {arm} arm: pick the coffee server up by its handle, hold its "
            f"spout over the cup tilted at least {int(j['pour_tilt_deg'])} degrees for at least "
            f"{float(j['pour_seconds']):g} s, then set the server back down upright on the table.")


def _layout(scene: SceneSpec, p: Mapping[str, Any], jug: Jug, cup: Cup, top: float, arm: str) -> str:
    t = _table(scene)
    (sx, sy, _), (cx, cy, _) = t.size, t.pos
    base = top + jug.height / 2
    _, bar_lo, bar_hi = jug.outer_bar()
    lip = base + jug.spout_lip()[2]
    return (
        f"Cell layout: the table top is at z={_mm(top)} and spans x {_mm(cx - sx / 2)}..{_mm(cx + sx / 2)}, "
        f"y {_mm(cy - sy / 2)}..{_mm(cy + sy / 2)}. A glass coffee server and a white paper cup stand on it in front "
        f"of the {arm} arm. The server: a glass body {_mm(2 * jug.body_radius)} mm across and {_mm(jug.height)} mm "
        f"tall with a black lid, about {float(p['server']['mass']):g} kg with the coffee in it. On one side a black "
        f"loop handle, {_mm(jug.handle_thickness)} mm thick across: a top bar and a bottom bar reach "
        f"{_mm(jug.handle_reach)} mm out from the glass and are joined by an upright outer bar {_mm(jug.bar)} mm deep "
        f"that runs from z={_mm(base + bar_lo)} to z={_mm(base + bar_hi)}. On the opposite side the spout, its lip "
        f"{_mm(jug.spout_reach)} mm out from the glass at z={_mm(lip)}; {_mm(jug.width)} mm from the handle's outer "
        f"face to the spout lip. The handle points roughly back towards the robot's {_side(scene, arm)} arm and the "
        f"spout away from the robot, towards the cup. The cup: {_mm(cup.height)} mm tall, rim "
        f"{_mm(2 * cup.rim_radius)} mm across, base {_mm(2 * cup.base_radius)} mm across, light and easily knocked "
        "over. Positions are not given; find them in the camera image.")


def _side(scene: SceneSpec, arm: str) -> str:
    from ....robots.spec import load_robot
    side = load_robot(scene.robot).arms[arm].side
    return side or arm
