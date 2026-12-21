"""The scripted subject: it runs the reference solution a task package registers.

Reference solutions are hand-written programs that read ground truth. They are the upper bound of each
task on a backend: if one fails, the task, the scene or the robot API is broken, not a model. They call
the same robot API as every other subject and are scored the same way. This module also holds what such
programs share.
"""
from __future__ import annotations

import math

import numpy as np

from ..harness.api import RobotAPI
from ..harness.session import Session
from .base import SubjectCard


def object_pose(session: Session, name: str) -> tuple[np.ndarray, float, tuple]:
    """Ground truth of a scene object in the robot's base frame: position, yaw (rad), size."""
    snap = session.oracle()
    o = snap.objects[name]
    api = session.api
    w, x, y, z = o.quat
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - api._base_pose()[2]
    return api.world_to_base(o.pos), yaw, o.size


def tip_reach(api: RobotAPI, arm: str) -> float:
    """Fingertip reach past the TCP along the approach direction (``end_effectors.<name>.tip_reach``)."""
    return api.spec.hand_of(arm).tip_reach


def grasp_wrist(yaw: float) -> float:
    """Jaws close along a cube face normal: wrist angle in (-45, 45] degrees."""
    d = math.degrees(yaw) % 90.0
    return d - 90.0 if d > 45.0 else d


def side_grasp(api: RobotAPI, arm: str, p, yaw: float, tilt_deg: float, turn: float = 0) -> tuple[float, np.ndarray]:
    """A tilted grasp of a box from the robot's side: the wrist angle (deg) at which the jaws close across the
    pair of faces whose normal is nearest the horizontal direction from the arm's shoulder through ``p``
    (``turn`` quarter turns further: the other face pair, or the same pair from the other side), and the
    approach axis that ``move_ee(..., wrist_deg, tilt_deg)`` gives with it."""
    s = api._shoulder(arm)
    heading = math.atan2(p[1] - s[1], p[0] - s[0])
    phi = yaw + (round((heading - yaw) / (math.pi / 2)) + turn) * (math.pi / 2)
    wrist = math.degrees(phi)
    # move_ee leans the hand away from the shoulder whichever way the wrist is turned
    rot = api.tilt_rotation(arm, p, tilt_deg, api._rotation_for(arm, "down", wrist))
    return wrist, rot @ np.array(api.spec.hand_of(arm).approach_axis, float)


def _assess(api: RobotAPI, arm: str, points, wrist_deg: float, tilt_deg: float,
            approach: str = "down") -> tuple[int, float] | None:
    """(waypoints out of the posture band, summed posture cost) of the straight-line moves through ``points``
    with ``move_ee(..., approach, wrist_deg, tilt_deg)`` (either jaw order, chosen as ``move_ee`` chooses), from
    the current joints, under the task's IK rules (the motion guard, the coupled limits, the elbow rule); None
    if a point has no straight line to it or, with ``posture: require``, only one outside the band. The cost (``PostureSolver.cost``: distance from the working posture
    plus travel) does not see the band: a solution the solver's fallback finds with the elbow above the
    shoulder can cost less than an in-band one."""
    q = dict(api._q())
    joints = list(api.spec.arms[arm].joints)
    key = getattr(api.ik, "cost", None)
    cost, out = 0.0, 0
    try:
        for pt in points:
            pt = np.asarray(pt, float)
            rots = [api._rotation_for(arm, approach, w) for w in (wrist_deg, wrist_deg + 180.0)]
            if tilt_deg:
                rots = [api.tilt_rotation(arm, pt, tilt_deg, r) for r in rots]
            now = np.array([q[j] for j in joints])
            sols = [(r, rot) for r, rot in ((api.ik.solve_ik(arm, pt, rot, q), rot) for rot in rots) if r.ok]
            sols.sort(key=lambda s: (s[0].in_band is False, key(arm, np.array(s[0].q), now) if key else 0.0))
            api.kin.set_q(q)
            start_p, start_r = api.kin.tcp_pose(arm)
            n = max(1, int(math.ceil(float(np.linalg.norm(pt - start_p)) / 0.01)))
            for res, rot in sols:
                path = api._straight_path(arm, joints, q, start_p, start_r, pt, rot, n)
                if path is not None:
                    break
            else:
                return None
            if res.in_band is False and api.posture_mode == "require":
                return None
            out += res.in_band is False
            cost += key(arm, path[-1], now) if key else 0.0
            q.update(zip(joints, (float(v) for v in path[-1])))
    finally:
        api._q()
    return out, cost


#: tilts the posture reference programs try
TILTS = (0.0, 15.0, 30.0, 45.0, 60.0)
#: wrist turns (quarter turns) of ``side_grasp`` for a grasp or touch that any wrist angle serves
EIGHTH_TURNS = (0, 0.5, -0.5, 1, -1, 1.5, -1.5, 2)


def tilted_plan(api: RobotAPI, arm: str, p, yaw: float, points, tilts=TILTS, turns=(0, 1, -1, 2)):
    """The grasp (tilt, wrist_deg, approach) from the robot's side whose waypoints ``points(approach)`` all
    have an acceptable solution, with the least posture cost; None if none has."""
    best = None
    for tilt in tilts:
        for turn in turns:
            wrist, a = side_grasp(api, arm, p, yaw, tilt, turn)
            got = _assess(api, arm, points(a), wrist, tilt)
            if got is not None and (best is None or got < best[0]):
                best = (got, (tilt, wrist, a))
    return None if best is None else best[1]


def wrist_plan(api: RobotAPI, arm: str, points, approach: str) -> float | None:
    """The wrist angle (deg) of ``move_ee(..., approach, wrist)`` with the least posture cost over the straight lines
    through ``points``, for a motion that any wrist angle serves (a press with the closed jaws); None if none has
    them."""
    got = [(g, w) for w in (15.0 * k for k in range(-5, 7)) if (g := _assess(api, arm, points, w, 0.0, approach)) is not None]
    return min(got)[1] if got else None


def posture_lift(api: RobotAPI, session: Session, arm: str, z_tcp: float, tilt_deg: float) -> None:
    """Raise the torso to the posture lift rule's height when the task's lift is below it (``RobotAPI.min_lift``)."""
    need = api.min_lift(arm, z_tcp, tilt_deg)
    now = api.get_state.__wrapped__(api).get("lift_m", 0.0)
    if need > now + 1e-3:
        api.set_lift(need)


def drive_to(api: RobotAPI, x: float, y: float, turn_after_deg: float | None = None) -> None:
    """Reach (x, y) in the current base frame by turn, drive, turn, which a differential base
    can follow; the final turn restores the starting heading unless ``turn_after_deg`` is given
    as the heading change relative to it."""
    heading = math.degrees(math.atan2(y, x)) if math.hypot(x, y) > 1e-3 else 0.0
    if abs(heading) > 0.05:
        api.move_base(turn_deg=heading)
    api.move_base(forward_m=math.hypot(x, y))
    final = (0.0 if turn_after_deg is None else turn_after_deg) - heading
    if abs(final) > 0.05:
        api.move_base(turn_deg=final)


class ScriptedSubject:
    kind = "scripted"
    interface = "scripted"

    def __init__(self, name: str = "oracle"):
        self.name = f"scripted/{name}"

    def card(self) -> SubjectCard:
        from ..tasks import packages
        return SubjectCard(self.name, self.kind, self.interface,
                           detail={"reads_ground_truth": True,
                                   "programs": sorted(t for p in packages() for t in p.scripted)})

    def run(self, session: Session) -> str:
        from ..tasks import scripted_program
        program = scripted_program(session.task.id)
        if program is None:
            raise NotImplementedError(f"no scripted program for {session.task.id}")
        program(session.api, session)
        session.advance(0.5)
        return "finished"
