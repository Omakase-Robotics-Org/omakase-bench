"""Reference solutions that act through end-effector rows: a task package registers its pick-and-place
moves (``TaskPackage.moves``) and ``solve`` or ``solve_turn`` as its program.

It reads ground truth (an upper bound and a check of the task, never a model
condition) and turns the task's pick-and-place moves into fingertip waypoints.
One row is emitted per step and the next waypoint is taken up when the
measured fingertip pose has arrived, so the step limit and the IK of the
end-effector interface are part of what it exercises.

In a task that opts into posture (task YAML ``posture``) each move keeps one yaw and one tilt from its pick to
its release (an object held in the jaws turns with them), chosen among the grasps the object allows and the
tilts up to ``ee.tilt.max_deg``: the least posture cost among those whose every step the task's IK solves,
dry-run from where the arms will be. Without posture the
waypoints are the straight-down ones of the published suites.
"""
from __future__ import annotations

import math

import numpy as np

from ..harness.ee_control import ArmTarget, EEController, EELimits, format_row, parse_row, step_goal
from ..harness.session import Session

GRASP_INSERTION = 0.014  # m, fingertip centre below the object top when the jaws start closing
HOVER = 0.03             # m, fingertips above the object top before descending
RELEASE_GAP = 0.003      # m, object bottom above its support when the jaws open
CLEARANCE = 0.02         # m, carried object's bottom above the tallest obstacle on the way
RETREAT = 0.05           # m, straight up after the release, before moving sideways
ARRIVE_M = 0.004         # grasp and release poses
PASS_M = 0.015           # poses the arm only passes through
ARRIVE_DEG = 3.0
#: a held object stands on its support when the fingertips move less than REST_M (m) a step for REST_STEPS steps
#: within REST_GAP_M of the release pose: a round object can slip that far down between leaning pads
REST_M, REST_STEPS, REST_GAP_M = 0.001, 3, 0.025
#: waypoints of ``move_waypoints`` at the grasp yaw: above the object, at it, jaws closed, raised
GRASP_WAYPOINTS = 4


def move_waypoints(move: dict, tilt: float | None = None, insertion: float = GRASP_INSERTION) -> list[list]:
    """[arm, fingertip target, yaw, gripper, steps to stay once there, arrival tolerance] for one
    pick and place (or lift), the fingertips ``insertion`` below the object's top at the grasp; with ``tilt``
    each waypoint also carries that tilt (deg) as a seventh value."""
    if tilt is not None:
        # the pads lean with the tilt: the same insertion along them is less of the object's height
        return [w + [tilt] for w in move_waypoints(move, insertion=GRASP_INSERTION * math.cos(math.radians(tilt)))]
    arm, top, yaw = move["arm"], np.asarray(move["top"], float), float(move.get("yaw", 0.0))
    grasp = top - [0, 0, insertion]
    hover = top + [0, 0, HOVER]
    hover[2] = max(hover[2], move.get("approach_z", 0.0))
    out = [[arm, hover, yaw, 0, 0, PASS_M], [arm, grasp, yaw, 0, 0, ARRIVE_M], [arm, grasp, yaw, 1, 2, ARRIVE_M]]
    if "lift" in move:
        return out + [[arm, grasp + [0, 0, move["lift"]], yaw, 1, 2, ARRIVE_M]]
    xy = np.asarray(move["place"], float)
    bottom_to_tip = move["height"] - insertion
    carry_z = move["clear_z"] + CLEARANCE + bottom_to_tip
    release = np.array([xy[0], xy[1], move["support_z"] + RELEASE_GAP + bottom_to_tip])
    return out + [[arm, np.array([top[0], top[1], carry_z]), yaw, 1, 0, PASS_M],
                  [arm, np.array([xy[0], xy[1], carry_z]), yaw, 1, 0, PASS_M],
                  [arm, release, yaw, 1, 0, ARRIVE_M], [arm, release, yaw, 0, 1, ARRIVE_M],
                  [arm, release + [0, 0, RETREAT], yaw, 0, 0, PASS_M]]


class Follower:
    """Emits the next row of a waypoint list, given the measured fingertip pose."""

    def __init__(self, controller: EEController, moves: list[dict]):
        self.controller = controller
        self.wps = [w for m in moves for w in move_waypoints(m)]
        #: open the jaws once a held object stands on its support before the fingertips are at the release pose
        self.release_at_rest = False
        self._low: tuple | None = None

    def _arrived(self) -> bool:
        arm, tip, yaw, _, _, tol = self.wps[0][:6]
        pos, cur = self.controller.tip_pose(arm)
        ok = bool(np.linalg.norm(tip - pos) < tol and abs((yaw - cur + 180) % 360 - 180) < ARRIVE_DEG)
        if ok and len(self.wps[0]) > 6 and self.controller.max_tilt_deg:
            ok = abs(self.wps[0][6] - self.controller.tilt(arm)) < ARRIVE_DEG
        return ok

    def _at_rest(self) -> bool:
        """Lowering a held object to its release pose no longer moves the fingertips (``REST_M`` a step)."""
        if not self.release_at_rest or len(self.wps) < 2 or not (self.wps[0][3] == 1 and self.wps[1][3] == 0):
            self._low = None
            return False
        tip, goal, before = self.controller.tip_pose(self.wps[0][0])[0], np.asarray(self.wps[0][1], float), self._low
        z = float(tip[2])
        self._low = (z, 1 if before is None or abs(z - before[0]) > REST_M else before[1] + 1)
        return self._low[1] >= REST_STEPS and z - goal[2] < REST_GAP_M and float(np.hypot(*(tip - goal)[:2])) < PASS_M

    def finished(self) -> bool:
        """The last waypoint is reached and held for its steps."""
        return len(self.wps) == 1 and self._arrived() and self.wps[0][4] <= 0

    def row(self) -> str:
        """The next action row (canonical text, without ``a:``)."""
        while len(self.wps) > 1 and self._arrived() and self.wps[0][4] <= 0:
            self.wps.pop(0)
        if self._at_rest():
            self.wps.pop(0)
        arm, tip, yaw, g = self.wps[0][:4]
        tilt = self.wps[0][6] if len(self.wps[0]) > 6 else 0
        if self._arrived():
            self.wps[0][4] -= 1
        row = {a: None for a in self.controller.arms}
        row[arm] = ArmTarget(tuple(int(v) for v in np.round(tip * 1000)), int(round(yaw)), g, None, int(round(tilt)))
        return format_row(row, self.controller.arms)


def make_controller(session: Session) -> EEController:
    """The task's end-effector controller, with the arms at the task's start pose."""
    cfg = session.task.raw.get("ee", {})
    controller = EEController(session, EELimits.from_mapping(cfg.get("limits")))
    controller.max_tilt_deg = float((cfg.get("tilt") or {}).get("max_deg", 0.0))
    controller.move_to_start(cfg.get("start", {}), cfg.get("start_path", "joint") == "staged")
    return controller


def make_follower(session: Session, controller: EEController) -> Follower:
    from ..tasks import package_for
    plan = package_for(session.task.id).moves[session.task.id]
    snap = session.oracle()
    moves = plan(snap, session.episode.values, session.task.raw.get("params", {}))
    if session.posture_mode == "off":
        return Follower(controller, moves)
    follower = Follower(controller, [])
    follower.release_at_rest = True
    follower.wps = posture_waypoints(controller, moves, snap)
    return follower


# --- posture: one yaw and tilt per move ----------------------------------------------------------------

#: gap (m) kept between the open hand and the neighbouring objects at the grasp and the release
HAND_MARGIN = 0.002
#: step (deg) of the yaws tried on a round object
ROUND_STEP = 15


def _objects(snap) -> list[tuple[str, np.ndarray, float, tuple]]:
    """(name, position in the robot's base frame, yaw in deg, size) of every free object."""
    from ..core.frames import to_base
    out = []
    for name, o in snap.objects.items():
        if o.kind != "object":
            continue
        w, x, y, z = o.quat
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - snap.base[2])
        out.append((name, to_base(snap.base, np.asarray(o.pos, float)), yaw, tuple(o.size)))
    return out


def _tray_walls(session: Session) -> np.ndarray:
    """Points at most 10 mm apart on both faces of the walls of the scene's trays, in the robot's base frame (n, 3)."""
    from ..core.frames import to_base
    base, out = session.oracle().base, [np.zeros((0, 3))]
    for f in session.episode.scene.fixtures:
        if f.type != "tray":
            continue
        half = np.array(f.size, float) / 2
        zs = np.linspace(-half[2], half[2], int(math.ceil(f.size[2] / 0.01)) + 1)
        for axis in (0, 1):
            along = np.linspace(-half[axis], half[axis], int(math.ceil(f.size[axis] / 0.01)) + 1)
            pts = np.zeros((4, len(along), len(zs), 3))
            pts[..., axis] = along[None, :, None]
            outer, inner = half[1 - axis], half[1 - axis] - f.wall
            pts[..., 1 - axis] = np.array([-outer, -inner, inner, outer])[:, None, None]
            pts[..., 2] = zs
            c, sn = math.cos(f.yaw), math.sin(f.yaw)
            world = pts.reshape(-1, 3) @ np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1.0]]) + np.asarray(f.pos, float)
            out.append(np.array([to_base(base, w) for w in world]))
    return np.vstack(out)


def _nearest(objects, xy) -> tuple | None:
    return min(objects, key=lambda o: float(np.linalg.norm(o[1][:2] - np.asarray(xy)[:2])), default=None)


def _grasp_yaws(move: dict, objects) -> list[tuple[float, list[float]]]:
    """(yaw at the grasp, yaws at the release) in deg the move's object allows: a yaw the move names and its half
    turn; else across a pair of faces of a box (quarter turns from its yaw), or any multiple of ``ROUND_STEP``
    for a round object, which may also turn between the grasp and the release."""
    if "yaw" in move:
        y = float(move["yaw"])
        return [(v, [v]) for v in (y, (y + 360.0) % 360.0 - 180.0)]
    o = _nearest(objects, move["top"])
    if o is not None and len(o[3]) == 3:
        return [(v, [v]) for v in (((o[2] + 90.0 * k + 180.0) % 360.0) - 180.0 for k in range(4))]
    turns = [float(v) for v in range(-180, 180, ROUND_STEP)]
    return [(v, turns if "place" in move else [v]) for v in turns]


def _hand_boxes(controller: EEController, arm: str) -> np.ndarray:
    """The hand's collision geoms with the jaws at the opening a row's ``g 0`` commands, as boxes (n, 2, 3) of
    (lowest, highest) coordinates along the jaw-closing axis, the hand's side and the approach axis, from the
    fingertip centre."""
    kin, hand = controller.kin, controller.spec.hand_of(arm)
    m, d = kin.model, kin.data
    root = m.body(hand.link).id

    def in_hand(body: int) -> bool:
        while body > 0 and body != root:
            body = int(m.body_parentid[body])
        return body == root

    # the kinematic model has no linkage constraint: the hand's joints stand fully open, the jaw links are then
    # moved in by their stroke and the bars behind them stay out
    q = dict(controller._q())
    q.update({m.joint(k).name: float(m.qpos0[m.jnt_qposadr[k]]) for k in range(m.njnt) if in_hand(int(m.jnt_bodyid[k]))})
    q.update({f.joint: f.open for f in hand.fingers})
    kin.set_q(q)
    inward = controller._gripper_target(arm, ArmTarget((0, 0, 0), 0, 0))[0] * hand.max_opening / 2
    pads = {m.body(name).id for name in hand.pad_links}
    tcp, rot = kin.tcp_pose(arm)
    approach = rot @ np.array(hand.approach_axis, float)
    closing = rot @ kin._closing_local[hand.name]
    frame = np.stack([closing, np.cross(approach, closing), approach])
    tip = tcp + approach * controller._tip_offset(arm, q)
    out = []
    for g in range(m.ngeom):
        if not in_hand(int(m.geom_bodyid[g])) or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        centre, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        turn = frame @ d.geom_xmat[g].reshape(3, 3)
        mid = frame @ (d.geom_xpos[g] - tip) + turn @ centre
        reach = np.abs(turn) @ half
        if int(m.geom_bodyid[g]) in pads:
            mid = mid - [math.copysign(inward, mid[0]), 0.0, 0.0]
        out.append((mid - reach, mid + reach))
    controller._q()
    return np.array(out)


def _surface(pos: np.ndarray, size: tuple) -> np.ndarray:
    """Points on an upright object (a box counts as the cylinder around it), at most 10 mm apart in height."""
    radius, height = (size[0], size[1]) if len(size) == 2 else (0.5 * math.hypot(size[0], size[1]), size[2])
    a = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
    ring = np.vstack([np.stack([np.cos(a), np.sin(a)], 1) * r for r in (radius, radius / 2, 0.0)])
    zs = np.linspace(-height / 2, height / 2, max(2, int(math.ceil(height / 0.01)) + 1))
    return pos + np.array([[x, y, z] for z in zs for x, y in ring])


def _hand_clear(controller: EEController, arm: str, yaw: float, tilt: float, tip: np.ndarray, objects,
                skip: set[str], boxes: np.ndarray, walls: np.ndarray) -> bool:
    """Does the open hand (``boxes``) at ``yaw`` and ``tilt`` with its fingertips at ``tip`` keep ``HAND_MARGIN``
    from every object not in ``skip`` and from the points ``walls``?"""
    rot = controller._rotation(arm, yaw, tilt)
    hand = controller.spec.hand_of(arm)
    approach = rot @ np.array(hand.approach_axis, float)
    closing = rot @ controller.kin._closing_local[hand.name]
    frame = np.stack([closing, np.cross(approach, closing), approach])
    lo, hi = boxes[:, 0] - HAND_MARGIN, boxes[:, 1] + HAND_MARGIN
    for solid in [walls] + [_surface(pos, size) for name, pos, _, size in objects if name not in skip]:
        pts = (solid - tip) @ frame.T
        if bool(np.any(np.all((pts[:, None] > lo) & (pts[:, None] < hi), axis=2))):
            return False
    return True


def _tilts(controller: EEController) -> list[float]:
    """Tilts (deg) tried, both signs, in steps of 15 up to the task's ``ee.tilt.max_deg``."""
    top = int(controller.max_tilt_deg // 15)
    return [0.0] + [s * 15.0 * k for k in range(1, top + 1) for s in (1, -1)]


def _dry_run(controller: EEController, wps: list[list], q: dict) -> tuple[float, dict] | None:
    """Step the controller's IK through ``wps`` from the joints ``q`` as the rows would (``max_step_m`` and
    ``max_yaw_step_deg`` per step, continuation solves, the same joint-step limit), without moving anything:
    (summed posture cost, final joints), or None where a step has no answer."""
    ik, lim, kin = controller.ik, controller.limits, controller.kin
    q = dict(q)
    cost_fn = getattr(ik, "cost", None)
    total = 0.0
    hand = controller.spec.hand_of
    for arm, tip, yaw, g, _, tol, tilt in wps:
        joints = controller.spec.arms[arm].joints
        lo, hi = hand(arm).fingertip_offset
        # the arrival check below keeps the finger joints of ``q``: with a narrow task preshape the two offsets can
        # differ by more than ARRIVE_M, and a reachable waypoint is then passed over
        offset = lo + (hi - lo) * (0.5 if g else 0.0)
        for _ in range(60):
            kin.set_q(q)
            pos, cur = controller.tip_pose(arm, q)
            cur_tilt = controller.tilt(arm, q)
            target = ArmTarget(tuple(int(v) for v in np.round(np.asarray(tip) * 1000)), int(round(yaw)), g, None,
                               int(round(tilt)))
            goal, yaw_goal = step_goal(pos, cur, target, lim)
            tilt_goal = cur_tilt + float(np.clip(tilt - cur_tilt, -lim.max_yaw_step_deg, lim.max_yaw_step_deg))
            rot = controller._rotation(arm, yaw_goal, tilt_goal)
            approach = rot @ np.array(hand(arm).approach_axis, float)
            res = ik.solve_ik(arm, goal - approach * offset, rot, q, pos_tol=lim.ik_pos_tol_m,
                              ang_tol=math.radians(lim.ik_ang_tol_deg), restarts=0)
            if not res.ok and hasattr(ik, "rejoin"):
                res = ik.rejoin(arm, goal - approach * offset, rot, q, pos_tol=lim.ik_pos_tol_m,
                                ang_tol=math.radians(lim.ik_ang_tol_deg))
            now = np.array([q[j] for j in joints])
            if not res.ok or float(np.max(np.abs(np.array(res.q) - now))) > lim.max_joint_step_rad:
                kin.set_q(q)
                return None
            if cost_fn is not None:
                total += cost_fn(arm, np.array(res.q), now)
            q.update(zip(joints, (float(v) for v in res.q)))
            kin.set_q(q)
            p2, y2 = controller.tip_pose(arm, q)
            if (float(np.linalg.norm(np.asarray(tip) - p2)) < tol and abs((yaw - y2 + 180) % 360 - 180) < ARRIVE_DEG
                    and abs(tilt - controller.tilt(arm, q)) < ARRIVE_DEG):
                break
        else:
            return None
    return total, q


def posture_waypoints(controller: EEController, moves: list[dict], snap) -> list[list]:
    """The waypoints of ``moves``, each move at the yaw and tilt of least posture cost whose open hand clears
    the neighbouring objects at the grasp and release and whose every step the task's IK solves from where the
    previous move leaves the arms; a move without one keeps yaw 0 and no tilt (its rows then report the
    unreachable steps). A later move's neighbours are checked where the earlier moves put them."""
    q = dict(controller._q())
    objects = _objects(snap)
    boxes = {arm: _hand_boxes(controller, arm) for arm in {move["arm"] for move in moves}}
    walls = _tray_walls(controller.session)
    out: list[list] = []
    for move in moves:
        held = _nearest(objects, move["top"])
        skip = {held[0]} if held is not None else set()
        arm, best = move["arm"], None

        def clear(yaw: float, tilt: float, wps: list[list]) -> bool:
            """The open hand clears the neighbours at the waypoint where ``wps`` first close or still hold low."""
            return all(_hand_clear(controller, arm, yaw, tilt, np.asarray(w[1]), objects, skip, boxes[arm],
                                   walls)
                       for w in wps if w[3] == 1 and w[5] == ARRIVE_M)

        for tilt in _tilts(controller):
            released: dict[float, list[list] | None] = {}
            for yaw, releases in _grasp_yaws(move, objects):
                pick = move_waypoints({**move, "yaw": yaw}, tilt)[:GRASP_WAYPOINTS]
                if not clear(yaw, tilt, pick):
                    continue
                got = _dry_run(controller, pick, q)
                if got is None or (best is not None and got[0] >= best[0]):
                    continue
                for turn in releases:
                    if turn not in released:
                        rest = move_waypoints({**move, "yaw": turn}, tilt)[GRASP_WAYPOINTS:]
                        released[turn] = rest if clear(turn, tilt, rest) else None
                    if released[turn] is None:
                        continue
                    end = _dry_run(controller, released[turn], got[1])
                    if end is not None and (best is None or got[0] + end[0] < best[0]):
                        best = (got[0] + end[0], pick + released[turn], end[1])
        if held is not None:
            # the object stands where the move puts it for the moves after it
            pos = held[1].copy()
            if "place" in move:
                pos = np.array([*np.asarray(move["place"], float)[:2], float(move["support_z"]) + move["height"] / 2])
            elif "lift" in move:
                pos[2] += float(move["lift"])
            objects = [(n, pos if n == held[0] else p, y, sz) for n, p, y, sz in objects]
        if best is None:
            out += move_waypoints(move, 0.0)
            continue
        out += best[1]
        q = best[2]
    controller.kin.set_q(controller._q())
    return out


def solve(api, session: Session) -> None:
    controller = make_controller(session)
    follower = make_follower(session, controller)
    for _ in range(int(session.task.raw.get("ee", {}).get("horizon", 40))):
        controller.step(parse_row(follower.row(), controller.arms, tilt=bool(controller.max_tilt_deg)))


def solve_turn(api, session: Session) -> None:
    """One turn of a multi-robot task: the robot's move for this turn, ending when it is done."""
    controller = make_controller(session)
    follower = make_follower(session, controller)
    for _ in range(int(session.task.raw.get("ee", {}).get("horizon", 40))):
        if follower.finished():
            return
        controller.step(parse_row(follower.row(), controller.arms, tilt=bool(controller.max_tilt_deg)))
