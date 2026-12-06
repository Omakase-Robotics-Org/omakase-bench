"""Geometry of the pour: where the fingertips go for a jug held by its handle, from grasp to set-down.

The jug is pinched across the outer bar of its handle with the gripper level, pointing from the handle at
the body: an end-effector row with a tilt of 90 degrees, whose lean direction (:func:`ee_control.lean_axis`)
is the direction from the handle to the spout. The jaws then close along the jug's y axis. Lowering the
tilt turns the gripper, and the jug held rigidly in it, about that axis through the fingertip centre
(:func:`ee_control.lean_turn`): the spout goes down. That is the pour.

:func:`pour_plan` turns a jug pose and a cup pose into fingertip waypoints (position, yaw, tilt, gripper).
The generator checks the waypoints with the robot's IK before it accepts a layout, and the reference
solution follows the same waypoints, so the two cannot disagree about what is reachable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ....harness.ee_control import lean_axis, lean_turn
from ....objects.vessels import Cup, Jug, rotation

DOWN = np.array([0.0, 0.0, -1.0])
#: row tilt of a level gripper
LEVEL = 90.0


@dataclass(frozen=True)
class Waypoint:
    tip: np.ndarray          # fingertip centre, base frame (m)
    yaw: float               # deg, ee-row convention
    tilt: float              # deg, ee-row convention
    grip: int                # 0 open, 1 closed
    name: str
    hold_steps: int = 0      # steps to stay once arrived


@dataclass(frozen=True)
class Pour:
    """The pour as one pre-planned motion (:meth:`EEController.tilt_and_return`): from the waypoint before it,
    the fingertips go in a straight line to ``tip`` while the row tilt goes to ``tilt``, stay ``hold_s``,
    and come back the same way."""
    tip: np.ndarray
    tilt: float
    hold_s: float


@dataclass(frozen=True)
class PourPlan:
    before: list[Waypoint]       # from the start pose to the handle, the lift and the pose over the cup
    pour: Pour
    after: list[Waypoint]        # back over the server's place, set down, release, back off


@dataclass(frozen=True)
class PourParams:
    tilt_deg: float = 50.0             # how far the jug is tilted from upright to pour
    hold_s: float = 2.0                # at full tilt
    lip_inside: float = 0.022          # m, spout lip inside the rim's near edge, in plan view
    lip_above_rim: float = 0.015       # m
    clearance: float = 0.035           # m, jug above the rim wherever it overhangs the cup (the arm sags about 10 mm under it)
    grip_depth: float = 0.012          # m, fingertip centre past the outer face of the handle bar
    back_off: float = 0.05             # m, fingertips behind the handle before closing in, along the jaws' lean
    lift: float = 0.04                 # m, at least this straight up after closing
    set_down_gap: float = 0.002        # m, jug bottom above its start height when the jaws open


def grip_yaw(spout_deg: float) -> float:
    """Row yaw whose jaws close across the handle, for a jug whose spout points at ``spout_deg`` (base frame):
    yaw 0 closes along the base y axis, the jug's y axis lies at ``spout + 90``. In (-90, 90]."""
    d = (spout_deg + 90.0) % 180.0 - 90.0
    return d if d > -90.0 else d + 180.0


def _outline(jug: Jug) -> np.ndarray:
    """Points on the jug's outline (object frame) that can come over a cup: the wall and the spout."""
    pts = [(jug.body_radius * math.cos(a), jug.body_radius * math.sin(a), z)
           for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)
           for z in np.linspace(jug.bottom_z(), jug.bottom_z() + jug.body_height, 6)]
    lip = jug.spout_lip()
    pts += [(lip[0], 0.014, lip[2] - 0.012), (lip[0], -0.014, lip[2] - 0.012)]
    return np.array(pts)


def pour_plan(jug_pos, jug_quat, jug: Jug, cup_pos, cup: Cup, p: PourParams = PourParams()) -> PourPlan:
    """Fingertip waypoints that take the jug by its handle, pour into the cup and put the jug back.

    Positions are in the frame ``jug_pos`` and ``cup_pos`` are given in (the robot's base frame). The jug is
    upright with its spout pointing away from the robot (positive x component) and the cup upright on the
    same support. The handle is approached level, from behind its outer bar at the bar's height."""
    jug_pos, cup_pos = np.asarray(jug_pos, float), np.asarray(cup_pos, float)
    rot = rotation(jug_quat)
    spout_dir = np.array([rot[0, 0], rot[1, 0], 0.0])
    spout_dir /= np.linalg.norm(spout_dir)
    closing = rot[:, 1].copy()
    if float(np.dot(lean_axis(closing), spout_dir)) < 0.99:
        raise ValueError("the spout must point away from the robot for a level grasp of the handle")
    yaw = grip_yaw(math.degrees(math.atan2(spout_dir[1], spout_dir[0])))
    grip = jug_pos + rot @ jug.grip_point(p.grip_depth)
    lip = jug_pos + rot @ jug.spout_lip()
    d_lip = lip - grip
    pts = (rot @ _outline(jug).T).T + jug_pos - grip
    rim_z = cup_pos[2] + cup.rim_z()
    toward = cup_pos[:2] - lip[:2]
    toward /= np.linalg.norm(toward)
    lip_xy = cup_pos[:2] - toward * (cup.rim_radius - p.lip_inside)

    def tip_for(tilt: float) -> np.ndarray:
        """Fingertips that put the lip at its pour point with the jug tilted ``tilt``, the jug clear of the rim."""
        turn = lean_turn(closing, DOWN, -tilt)          # lowering the row tilt lowers the spout
        rel_lip, rel = turn @ d_lip, (turn @ pts.T).T
        tip_xy = lip_xy - rel_lip[:2]
        over = np.linalg.norm(rel[:, :2] + tip_xy - cup_pos[:2], axis=1) < cup.rim_radius + 0.006
        z = rim_z + p.lip_above_rim - rel_lip[2]
        if over.any():
            z = max(z, rim_z + p.clearance - float(rel[over, 2].min()))
        return np.array([tip_xy[0], tip_xy[1], z])

    start, end = tip_for(0.0), tip_for(p.tilt_deg)
    # the straight line between the two keeps the jug clear of the rim if every pose on it is at least as high
    # as the lowest that clears it at that tilt
    for a in np.linspace(0.0, p.tilt_deg, 11):
        on_line = start + (end - start) * (a / p.tilt_deg)
        start[2] += max(0.0, tip_for(a)[2] - on_line[2])
    back = grip - spout_dir * p.back_off
    up = grip.copy()
    up[2] = max(start[2], grip[2] + p.lift)
    down = grip + [0.0, 0.0, p.set_down_gap]
    before = [Waypoint(back, yaw, LEVEL, 0, "behind the handle"),
              Waypoint(grip, yaw, LEVEL, 0, "at the handle"),
              Waypoint(grip, yaw, LEVEL, 1, "close", hold_steps=2),
              Waypoint(up, yaw, LEVEL, 1, "lift"),
              Waypoint(start, yaw, LEVEL, 1, "over the cup")]
    after = [Waypoint(np.array([down[0], down[1], up[2]]), yaw, LEVEL, 1, "back over its place"),
             Waypoint(down, yaw, LEVEL, 1, "set down"),
             Waypoint(down, yaw, LEVEL, 0, "release", hold_steps=2),
             Waypoint(down - spout_dir * p.back_off, yaw, LEVEL, 0, "back off")]
    return PourPlan(before, Pour(end, LEVEL - p.tilt_deg, p.hold_s), after)
