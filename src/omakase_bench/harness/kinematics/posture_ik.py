"""The posture band on the bench's robot-only model: points, metrics and the posture IK solver ``dls_posture``.

:class:`PostureFrames` reads the shoulder, elbow and wrist points a robot declares (``arms.<arm>.posture`` in
``robot.yaml``) from :class:`~omakase_bench.harness.kinematics.model.Kinematics` and measures, once, what the
geometry of :mod:`.posture` needs: segment lengths, the wrist offset in the TCP frame, the largest wrist
bend and the shoulder height at zero lift. Nothing here names a robot.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Mapping, Sequence

import mujoco
import numpy as np

from ...robots.spec import ArmPosture, PosturePoint
from .ik import DlsSolver, IKResult, register_ik_solver
from .posture import (ArmGeometry, PostureBand, PostureMetrics, coupled_excess_deg, elbow_target, in_band,
                      posture_metrics, project_coupled, violations)

if TYPE_CHECKING:
    from .model import Kinematics

CLEARANCE_MODES = ("off", "soft", "hard")
#: random wrist configurations sampled to find the largest wrist bend, before a local refinement
_BEND_SAMPLES = 3000


class PostureFrames:
    """Shoulder, elbow and wrist points of every arm that declares them, on one ``Kinematics``."""

    def __init__(self, kin: "Kinematics"):
        self.kin = kin
        spec = kin.spec
        self.arms: dict[str, ArmPosture] = {n: a.posture for n, a in spec.arms.items() if a.posture is not None}
        self.band: dict[str, PostureBand] = {n: PostureBand.from_mapping(p.band) for n, p in self.arms.items()}
        self._geometry: dict[str, ArmGeometry] = {}
        self._lengths: dict[str, tuple[float, float, float, float]] = {}
        self.wrist_local: dict[str, np.ndarray] = {}
        m = kin.model
        saved = kin.data.qpos.copy()
        for arm, p in self.arms.items():
            for point in (p.shoulder, p.elbow, p.wrist):
                if point.joint and point.joint not in kin._qadr:
                    raise ValueError(f"robot {spec.name}: arms.{arm}.posture names joint {point.joint!r}, "
                                     "which the URDF does not have")
                if point.link:
                    m.body(point.link)
            kin.set_q(dict(zip(spec.arms[arm].joints, spec.arms[arm].home)))
            if spec.lift_joint:
                kin.set_q({spec.lift_joint: 0.0})
            s, e, w = self.points(arm)
            pos, rot = kin.tcp_pose(arm)
            self.wrist_local[arm] = rot.T @ (w - pos)
            approach = np.array(spec.hand_of(arm).approach_axis, float)
            self._lengths[arm] = (float(np.linalg.norm(e - s)), float(np.linalg.norm(w - e)),
                                  float(-self.wrist_local[arm] @ approach), float(s[2]))
        kin.data.qpos[:] = saved
        mujoco.mj_kinematics(m, kin.data)

    def geometry(self, arm: str) -> ArmGeometry:
        """Lengths, wrist offset, largest wrist bend and shoulder height of ``arm`` (the bend is measured on
        first use: about half a second)."""
        if arm not in self._geometry:
            upper, fore, wrist, z0 = self._lengths[arm]
            saved = self.kin.data.qpos.copy()
            bend = self._largest_bend(arm)
            self.kin.data.qpos[:] = saved
            mujoco.mj_kinematics(self.kin.model, self.kin.data)
            self._geometry[arm] = ArmGeometry(upper, fore, wrist, bend, z0, self.arms[arm].outboard)
        return self._geometry[arm]

    # --- points -------------------------------------------------------------------------------
    def _point(self, point: PosturePoint) -> np.ndarray:
        d, m = self.kin.data, self.kin.model
        if point.joint:
            return d.xanchor[m.joint(point.joint).id].copy()
        b = d.body(point.link)
        return b.xpos + b.xmat.reshape(3, 3) @ np.asarray(point.offset, float)

    def points(self, arm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(S, E, W) at the model's current joints."""
        p = self.arms[arm]
        return self._point(p.shoulder), self._point(p.elbow), self._point(p.wrist)

    def metrics(self, arm: str, q: Mapping[str, float] | None = None) -> PostureMetrics:
        if q is not None:
            self.kin.set_q(q)
        s, e, w = self.points(arm)
        return posture_metrics(s, e, w, self.arms[arm].outboard)

    def elbow_target(self, arm: str, position: Sequence[float], rotation: np.ndarray, psi_deg: float) -> np.ndarray:
        """The elbow point at swivel ``psi_deg`` for a TCP pose; the shoulder is read at the model's present
        torso state."""
        s = self._point(self.arms[arm].shoulder)
        w = np.asarray(position, float) + rotation @ self.wrist_local[arm]
        upper, fore, _, _ = self._lengths[arm]
        return elbow_target(s, w, upper, fore, psi_deg, self.arms[arm].outboard)

    # --- measured once ---------------------------------------------------------------------------
    def _wrist_joints(self, arm: str) -> list[str]:
        joints = list(self.kin.spec.arms[arm].joints)
        elbow = self.arms[arm].elbow.joint
        return joints[joints.index(elbow) + 1:] if elbow in joints else joints[-3:]

    def _bend(self, arm: str, q: Mapping[str, float]) -> float:
        self.kin.set_q(q)
        _, e, w = self.points(arm)
        approach = self.kin.approach_axis(arm)
        f = (w - e) / max(float(np.linalg.norm(w - e)), 1e-12)
        return math.degrees(math.acos(float(np.clip(f @ approach, -1.0, 1.0))))

    def _largest_bend(self, arm: str) -> float:
        """Largest angle between forearm and approach axis over the wrist joints' range and the robot's
        coupled limits with their margins: random samples, then a coordinate refinement of the best."""
        kin = self.kin
        joints = self._wrist_joints(arm)
        lo = np.array([kin._range[j][0] for j in joints])
        hi = np.array([kin._range[j][1] for j in joints])

        def legal(q: np.ndarray) -> np.ndarray:
            named = dict(zip(joints, q))
            for c in kin.spec.coupled_limits:
                a, b = c.joints
                if a in named and b in named:
                    named[b] = project_coupled(c.table, named[a], named[b], c.margin_deg)
            return np.array([named[j] for j in joints])

        rng = np.random.default_rng(0)
        best_q, best = None, -1.0
        for _ in range(_BEND_SAMPLES):
            q = legal(rng.uniform(lo, hi))
            v = self._bend(arm, dict(zip(joints, q)))
            if v > best:
                best_q, best = q, v
        step = 0.1
        while step > 1e-3:
            improved = False
            for k in range(len(joints)):
                for sgn in (1.0, -1.0):
                    q = best_q.copy()
                    q[k] = float(np.clip(q[k] + sgn * step, lo[k], hi[k]))
                    q = legal(q)
                    v = self._bend(arm, dict(zip(joints, q)))
                    if v > best + 1e-9:
                        best_q, best, improved = q, v, True
            if not improved:
                step /= 2
        return float(best)


def coupled_share_excess(spec, q: Mapping[str, float], joints: Sequence[str]) -> bool:
    """True when any coupled limit among ``joints`` is past its stop (margin not kept) at ``q``."""
    names = set(joints)
    for c in spec.coupled_limits:
        a, b = c.joints
        if a in names and b in names and coupled_excess_deg(c.table, q[a], q[b]) > 1e-6:
            return True
    return False


def coupled_violation(spec, q: Mapping[str, float], joints: Sequence[str], margin: bool = True) -> str:
    """'' when the joints satisfy the robot's coupled limits (with their margins), else which joint is past."""
    names = set(joints)
    for c in spec.coupled_limits:
        a, b = c.joints
        if a in names and b in names and a in q and b in q:
            excess = coupled_excess_deg(c.table, q[a], q[b], c.margin_deg if margin else 0.0)
            if excess > 1e-6:
                return f"{b} {excess:.0f} deg past its limit at {a}"
    return ""


class PostureSolver:
    """``IKSolver`` ``dls_posture``: damped least squares on the tool pose, with the arm pulled in the null
    space of the tool task toward its working posture (``posture.ready_offset_deg``: home with the elbow
    flared out and the jaws pitched down), so that a reach is a small joint change from that posture rather
    than a re-solved arm.

    A full solve (a new target) descends from the current joints, the working posture and the arm's seed
    poses; among the converged results the robot's motion guard accepts (and, with ``coupled`` set, inside the
    coupled joint limits) it returns the one with the least weighted distance from the working posture plus
    travel from the current joints (``posture.weights``) plus the excursion cost (``posture.excursion``: a joint
    such as J2 costs beyond a deadband from the working posture, and no result goes past its cap), among those
    the guard leaves ``clearance_hard`` of room (``clearance_mode``). A continuation solve (``restarts=0`` or explicit ``seeds``) is one shorter
    descent from its seed; near the body it also tries a start moved away from it within the null space of the
    tool task. Without an acceptable result it returns what ``dls``
    returns, refused when the guard or the coupled limits refuse it. The posture band is measured on every
    result and reported, never required. Arms without a posture block get ``dls`` unchanged.
    """

    pull_iters, polish_iters = 120, 60
    cont_pull_iters, cont_polish_iters = 30, 40
    #: null-space step toward the working posture per iteration, as a share of the weighted joint error
    pull_gain = 0.15
    #: per-joint reach toward the working posture of one continuation solve (rad)
    cont_ready_step = math.radians(2.0)
    #: a candidate may swing a joint at most this much further (rad) than the solution from the current joints
    branch_margin = math.radians(35.0)
    #: how guard clearance enters the solve (``CLEARANCE_MODES``): ``"off"``; ``"soft"``, a cost on clearance
    #: below ``clearance_soft``; ``"hard"``, candidates below ``clearance_hard`` lose to any above it, and
    #: without one the largest clearance wins
    clearance_mode = "hard"
    #: clearance below which the soft cost and the continuation push act (m)
    clearance_soft = 0.030
    #: weight of the soft cost at zero clearance, in units of the posture cost
    clearance_weight = 10.0
    #: least clearance the hard selection asks for (m): a guard body margin of 5 mm plus 20 mm
    clearance_hard = 0.025
    #: largest per-joint move of a continuation's start along the clearance direction (rad); the push of one
    #: continuation step, so at most a joint's speed over one path sample
    clearance_step = math.radians(2.0)
    #: finite-difference step of the clearance gradient (rad)
    clearance_fd = 1e-3
    #: room to a coupled joint limit (deg) below which a continuation step moves its start away from the limit
    #: within the null space of the tool task
    coupled_near = 10.0
    #: largest joint move [rad] of the full solve that takes over an end-effector row without a continuation step
    #: (:meth:`rejoin`)
    rejoin_step = math.radians(40.0)
    #: False: the posture block's elbow_below_shoulder is not enforced (a comparison run)
    elbow_rule = True
    #: largest per-joint move of that start (rad); 0 turns it off
    coupled_step = math.radians(2.0)

    def __init__(self, kin: "Kinematics", coupled: bool = False, clearance_mode: str | None = None,
                 ready: str | None = None):
        if clearance_mode is not None:
            if clearance_mode not in CLEARANCE_MODES:
                raise ValueError(f"clearance_mode must be one of {CLEARANCE_MODES}, got {clearance_mode!r}")
            self.clearance_mode = clearance_mode
        self.kin = kin
        self.base = DlsSolver(kin)
        self.frames = PostureFrames(kin)
        self.coupled = coupled
        if ready is not None:
            for name, a in kin.spec.arms.items():
                if a.posture is not None and ready not in a.posture.ready_postures:
                    raise ValueError(f"arm {name}: no ready posture {ready!r}; "
                                     f"have: {', '.join(sorted(a.posture.ready_postures)) or 'none'}")
        self.ready_name = ready
        self.guard = kin.spec.motion_guard()
        self._checks: dict = {}
        self.stats = {"full": 0, "accepted": 0, "fallback": 0, "continuation": 0, "guard_refused": 0}

    # --- helpers --------------------------------------------------------------------------------
    def ready(self, arm: str) -> np.ndarray:
        """The arm's working posture (rad): home plus ``posture.ready_offset_deg``, or plus the named
        ``posture.ready_postures`` entry the solver was built with."""
        a = self.kin.spec.arms[arm]
        off = a.posture.ready_offset_deg if a.posture else {}
        if a.posture is not None and self.ready_name is not None:
            off = a.posture.ready_postures[self.ready_name]
        return np.array([h + math.radians(off.get(j, 0.0)) for j, h in zip(a.joints, a.posture_home)])

    def _weights(self, arm: str) -> np.ndarray:
        a = self.kin.spec.arms[arm]
        w = a.posture.weights if a.posture and a.posture.weights else ()
        return np.array(w, float) if len(w) == len(a.joints) else np.ones(len(a.joints))

    def _excursion(self, arm: str):
        """``(joint index, deadband rad, cap rad, weight, reference rad, below only)`` of the arm's excursion
        limit, or None. The reference is home plus ``ref_offset_deg`` when set, else the working posture."""
        a = self.kin.spec.arms[arm]
        e = a.posture.excursion if a.posture else None
        if e is None:
            return None
        j = list(a.joints).index(e.joint)
        ref = (a.posture_home[j] + math.radians(e.ref_offset_deg)) if e.ref_offset_deg is not None \
            else float(self.ready(arm)[j])
        return j, math.radians(e.deadband_deg), math.radians(e.cap_deg), e.weight, ref, e.side == "below"

    def excursion(self, arm: str, q: Sequence[float]) -> float:
        """How far the arm's excursion joint is from its reference in the limited direction(s) (rad)."""
        e = self._excursion(arm)
        if e is None:
            return -math.inf
        d = float(q[e[0]]) - e[4]
        return -d if e[5] else abs(d)

    def clip_to_cap(self, arm: str, q: Sequence[float]) -> np.ndarray:
        """``q`` with the excursion joint moved back to its cap where it is past it."""
        q = np.array(q, float)
        e = self._excursion(arm)
        if e is not None:
            q[e[0]] = max(q[e[0]], e[4] - e[2])
            if not e[5]:
                q[e[0]] = min(q[e[0]], e[4] + e[2])
        return q

    def within_cap(self, arm: str, q: Sequence[float]) -> bool:
        """Is the arm's excursion joint within its cap of the reference?"""
        e = self._excursion(arm)
        return e is None or self.excursion(arm, q) <= e[2] + 1e-9

    def _flipped(self, arm: str, q: np.ndarray) -> np.ndarray:
        """``q`` with J1 and J3 turned half a turn toward the other side of zero, clipped to the joint box (with
        the excursion cap): a seed in the other branch of the shoulder, where an arm that reaches forward and down
        keeps J2 near home's instead of swinging it."""
        kin = self.kin
        joints = kin.spec.arms[arm].joints
        lo = np.array([kin._range[j][0] for j in joints])
        hi = np.array([kin._range[j][1] for j in joints])
        e = self._excursion(arm)
        if e is not None:
            lo[e[0]] = max(lo[e[0]], e[4] - e[2])
            if not e[5]:
                hi[e[0]] = min(hi[e[0]], e[4] + e[2])
        out = np.array(q, float)
        for i in (0, 2):
            out[i] += -math.pi if out[i] > 0 else math.pi
        return np.clip(out, lo, hi)

    def _project(self, arm: str, q: np.ndarray) -> np.ndarray:
        if not self.coupled or not self.kin.spec.coupled_limits:
            return q
        joints = list(self.kin.spec.arms[arm].joints)
        for c in self.kin.spec.coupled_limits:
            a, b = c.joints
            if a in joints and b in joints:
                ia, ib = joints.index(a), joints.index(b)
                q[ib] = project_coupled(c.table, q[ia], q[ib], c.margin_deg)
        return q

    def elbow_above(self, arm: str, full: Mapping[str, float]) -> float:
        """How far (m) the elbow stands above the shoulder at the joints ``full`` where the posture block forbids it;
        0 when it does not."""
        if not self.elbow_rule or arm not in self.frames.arms or not self.frames.arms[arm].elbow_below_shoulder:
            return 0.0
        return max(0.0, float(self.frames.metrics(arm, full).h_e))

    def refusal(self, arm: str, q: Sequence[float], q_current: Mapping[str, float]) -> str:
        """Why the arm may not take ``q`` (the elbow above the shoulder where the posture block forbids it, the
        motion guard, the coupled limits), '' if it may."""
        joints = self.kin.spec.arms[arm].joints
        full = {**q_current, **dict(zip(joints, (float(v) for v in q)))}
        if self.coupled:
            why = coupled_violation(self.kin.spec, full, joints)
            if why:
                return f"wrist limit: {why}"
        h_e = self.elbow_above(arm, full)
        self.kin.set_q(q_current)
        if h_e > 0.0:
            return f"elbow {round(1000 * h_e)} mm above the shoulder"
        if self.guard is not None:
            c = self._check(full)
            if not c.ok:
                self.stats["guard_refused"] += 1
                return f"motion guard: {c.violations[0]}"
        return ""

    def _sweep_clear(self, arm: str, q_from: np.ndarray, q_to: np.ndarray, q_current: Mapping[str, float],
                     step: float = 0.05, keep: bool = True) -> bool:
        """Does the motion guard pass the arm at every sample of the straight joint move ``q_from`` -> ``q_to``
        (``step`` rad apart on the joint that moves most)? A change of shoulder branch is a long joint move
        whose middle can cross the head or torso even when both ends are clear. With ``keep`` and the clearance
        in the solve (``clearance_mode``) every sample, the end included, also keeps ``clearance_hard``."""
        n = max(1, int(math.ceil(float(np.max(np.abs(q_to - q_from))) / step)))
        keep = keep and self.clearance_mode != "off" and self.guard is not None
        for i in range(1, n + 1):
            q = q_from + (q_to - q_from) * (i / n)
            if (i < n and self.refusal(arm, q, q_current)) or \
                    (keep and self.clearance(arm, q, q_current) < self.clearance_hard):
                return False
        return True

    def clearance(self, arm: str, q: Sequence[float], q_current: Mapping[str, float]) -> float:
        """The motion guard's smallest clearance (m) of the arm at ``q``, the other joints at ``q_current``: body
        and chest, arm-arm and hand-arm, each as the raw distance; ``inf`` without a guard."""
        if self.guard is None:
            return math.inf
        joints = self.kin.spec.arms[arm].joints
        c = self._check({**q_current, **dict(zip(joints, (float(v) for v in q)))})
        return float(min(c.body, c.arm_arm))

    def _check(self, full: Mapping[str, float]):
        """The motion guard's verdict at ``full``. The last few are kept: a continuation step's seed is the
        previous step's answer, and a full solve's candidates were judged before they are ranked."""
        key = tuple(sorted(full.items()))
        c = self._checks.get(key)
        if c is None:
            c = self.guard.check(full)
            if len(self._checks) >= 16:
                self._checks.pop(next(iter(self._checks)))
            self._checks[key] = c
        return c

    def clearance_cost(self, c: float) -> float:
        """The soft clearance cost of clearance ``c`` (m): zero at ``clearance_soft`` and above,
        ``clearance_weight`` at zero."""
        short = max(0.0, self.clearance_soft - float(c)) / self.clearance_soft
        return self.clearance_weight * short * short

    def clearance_direction(self, arm: str, q: np.ndarray, q_current: Mapping[str, float], hi: np.ndarray):
        """``(clearance, d)``: ``d`` the forward-difference gradient of the clearance at ``q`` projected on the
        null space of the TCP Jacobian (the motions that keep the hand where it is), scaled to a largest
        component of 1 (zero when the clearance does not change that way, and not computed at ``clearance_soft``
        or more)."""
        h = self.clearance_fd
        c0 = self.clearance(arm, q, q_current)
        if c0 >= self.clearance_soft:
            return c0, np.zeros(len(q))
        g = np.zeros(len(q))
        for i in range(len(q)):
            dq = h if q[i] + h <= hi[i] else -h
            qi = q.copy()
            qi[i] += dq
            g[i] = (self.clearance(arm, qi, q_current) - c0) / dq
        kin = self.kin
        spec_arm = kin.spec.arms[arm]
        kin.set_q({**q_current, **dict(zip(spec_arm.joints, (float(v) for v in q)))})
        mujoco.mj_kinematics(kin.model, kin.data)
        mujoco.mj_comPos(kin.model, kin.data)
        jacp = np.zeros((3, kin.model.nv))
        jacr = np.zeros((3, kin.model.nv))
        mujoco.mj_jacSite(kin.model, kin.data, jacp, jacr, kin.model.site(f"{spec_arm.end_effector}_tcp").id)
        dofs = [kin._dofadr[j] for j in spec_arm.joints]
        jm = np.vstack([jacp[:, dofs], jacr[:, dofs]])
        g = g - np.linalg.pinv(jm) @ (jm @ g)
        kin.set_q(q_current)
        m = float(np.max(np.abs(g)))
        return c0, (g / m if m > 0 and math.isfinite(m) else np.zeros(len(q)))

    def _null_direction(self, arm: str, q: np.ndarray, q_current: Mapping[str, float], g: np.ndarray) -> np.ndarray:
        """``g`` projected on the null space of the TCP Jacobian at ``q``, scaled to a largest component of 1."""
        kin = self.kin
        spec_arm = kin.spec.arms[arm]
        kin.set_q({**q_current, **dict(zip(spec_arm.joints, (float(v) for v in q)))})
        mujoco.mj_kinematics(kin.model, kin.data)
        mujoco.mj_comPos(kin.model, kin.data)
        jacp = np.zeros((3, kin.model.nv))
        jacr = np.zeros((3, kin.model.nv))
        mujoco.mj_jacSite(kin.model, kin.data, jacp, jacr, kin.model.site(f"{spec_arm.end_effector}_tcp").id)
        dofs = [kin._dofadr[j] for j in spec_arm.joints]
        jm = np.vstack([jacp[:, dofs], jacr[:, dofs]])
        g = g - np.linalg.pinv(jm) @ (jm @ g)
        kin.set_q(q_current)
        m = float(np.max(np.abs(g)))
        return g / m if m > 0 and math.isfinite(m) else np.zeros(len(q))

    def _coupled_room(self, arm: str, q: np.ndarray):
        """``(room deg, limit)`` to the nearest coupled limit of the arm with its margin kept, or None."""
        if not self.coupled or not self.kin.spec.coupled_limits:
            return None
        joints = list(self.kin.spec.arms[arm].joints)
        rooms = []
        for c in self.kin.spec.coupled_limits:
            a, b = c.joints
            if a in joints and b in joints:
                ia, ib = joints.index(a), joints.index(b)
                rooms.append((-coupled_excess_deg(c.table, q[ia], q[ib], c.margin_deg), ia, ib, c))
        return min(rooms, key=lambda r: r[0]) if rooms else None

    def coupled_push(self, arm: str, q: np.ndarray, q_current: Mapping[str, float]) -> np.ndarray:
        """The move of a continuation start away from the nearest coupled limit within the null space of the tool
        task (rad), up to ``coupled_step`` per joint in proportion to how far inside ``coupled_near`` it is;
        zero with room to spare."""
        near = self._coupled_room(arm, q)
        if near is None or self.coupled_step <= 0 or near[0] >= self.coupled_near:
            return np.zeros(len(q))
        room, ia, ib, c = near
        h = self.clearance_fd
        g = np.zeros(len(q))
        for i in (ia, ib):
            qi = q.copy()
            qi[i] += h
            g[i] = (-coupled_excess_deg(c.table, qi[ia], qi[ib], c.margin_deg) - room) / h
        share = min(1.0, (self.coupled_near - room) / self.coupled_near)
        return self.coupled_step * share * self._null_direction(arm, q, q_current, g)

    def _active(self) -> bool:
        return self.clearance_mode != "off" and self.guard is not None

    def _pick(self, arm: str, cands: list, q_current: Mapping[str, float]):
        """The full-solve winner among ``(cost, q, pe, ae)``: the least cost; with clearance, ``"soft"`` adds the
        clearance cost and ``"hard"`` prefers candidates at ``clearance_hard`` or more (the largest clearance
        when none is). Ties keep the candidate order."""
        if not self._active():
            key = [c for c, *_ in cands]
        else:
            cl = [self.clearance(arm, q, q_current) for _, q, _, _ in cands]
            if self.clearance_mode == "soft":
                key = [c + self.clearance_cost(x) for (c, *_), x in zip(cands, cl)]
            elif any(x >= self.clearance_hard for x in cl):
                key = [c if x >= self.clearance_hard else math.inf for (c, *_), x in zip(cands, cl)]
            else:
                key = [-x for x in cl]
        i = min(range(len(cands)), key=lambda k: key[k])
        return cands[i][1:]

    def _continue(self, arm, target, rotation, seed, ref, pos_tol, ang_tol, q_current):
        """One continuation step from ``seed``, as ``(q, pe, ae)`` or None. Its null-space reference is the seed
        moved at most ``cont_ready_step`` per joint toward the working posture, so that many small steps drift
        back toward it instead of away. With clearance below ``clearance_soft`` at the seed, the descent starts
        from the seed moved along the clearance direction (``clearance_direction``) by up to ``clearance_step``
        per joint, with that point as its reference: in proportion to the shortfall (``"soft"``), or as a second
        candidate tried when the first ends below ``clearance_hard`` (``"hard"``, the larger clearance kept when
        neither reaches it)."""
        kin = self.kin
        seed = np.asarray(seed, float)
        seed = seed + self.coupled_push(arm, seed, q_current)
        near = seed + np.clip(ref - seed, -self.cont_ready_step, self.cont_ready_step)
        starts = [(seed, near)]
        if self._active():
            joints = kin.spec.arms[arm].joints
            hi = np.array([kin._range[j][1] for j in joints])
            c0, d = self.clearance_direction(arm, np.asarray(seed, float), q_current, hi)
            if c0 < self.clearance_soft and np.any(d):
                push = self.clearance_step * d
                if self.clearance_mode == "soft":
                    push = push * min(1.0, (self.clearance_soft - c0) / self.clearance_soft)
                    starts = [(seed + push, seed + push)]
                else:
                    starts.append((seed + push, seed + push))
        found = []
        for start, r in starts:
            kin.set_q(q_current)
            q, pe, ae, ok = self._descend(arm, target, rotation, start, r, pos_tol, ang_tol,
                                          self.cont_pull_iters, self.cont_polish_iters)
            kin.set_q(q_current)
            if not ok or not self.within_cap(arm, q) or self.refusal(arm, q, q_current):
                continue
            if len(starts) == 1:
                return q, pe, ae
            c = self.clearance(arm, q, q_current)
            if c >= self.clearance_hard:
                return q, pe, ae
            found.append((c, q, pe, ae))
        if not found:
            return None
        return max(found, key=lambda f: f[0])[1:]

    def _annotate(self, arm: str, res: IKResult, q_current: Mapping[str, float]) -> IKResult:
        """``res`` with its posture metrics and band verdict, refused when the guard or the limits refuse it."""
        if arm not in self.frames.arms:
            return res
        joints = self.kin.spec.arms[arm].joints
        m = self.frames.metrics(arm, {**q_current, **dict(zip(joints, res.q))})
        self.kin.set_q(q_current)
        ok, reason = res.ok, res.reason
        if ok:
            why = self.refusal(arm, res.q, q_current)
            if why:
                ok, reason = False, why
        return IKResult(ok, res.q, res.position_error, res.angle_error, reason, m, in_band(m, self.frames.band[arm]))

    def _descend(self, arm, target, rotation, seed, ref, pos_tol, ang_tol, pull_iters, polish_iters):
        kin = self.kin
        spec_arm = kin.spec.arms[arm]
        joints = spec_arm.joints
        site_id = kin.model.site(f"{spec_arm.end_effector}_tcp").id
        lo = np.array([kin._range[j][0] for j in joints])
        hi = np.array([kin._range[j][1] for j in joints])
        e = self._excursion(arm)
        if e is not None:
            lo[e[0]] = max(lo[e[0]], e[4] - e[2])
            if not e[5]:
                hi[e[0]] = min(hi[e[0]], e[4] + e[2])
        dofs = [kin._dofadr[j] for j in joints]
        qadr = [kin._qadr[j] for j in joints]
        w = self._weights(arm)
        w = w / w.max()
        jacp = np.zeros((3, kin.model.nv))
        jacr = np.zeros((3, kin.model.nv))
        q = self._project(arm, np.clip(np.asarray(seed, float), lo, hi))
        eye6, eyen = np.eye(6), np.eye(len(joints))
        for it in range(pull_iters + polish_iters):
            kin.data.qpos[qadr] = q
            mujoco.mj_kinematics(kin.model, kin.data)
            mujoco.mj_comPos(kin.model, kin.data)
            err_p = target - kin.data.site_xpos[site_id]
            cur = kin.data.site_xmat[site_id].reshape(3, 3)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (rotation @ cur.T).flatten())
            if quat[0] < 0:
                quat = -quat
            err_r = 2.0 * quat[1:]
            pulling = it < pull_iters and ref is not None
            if not pulling and np.linalg.norm(err_p) < pos_tol * 0.25 and np.linalg.norm(err_r) < ang_tol * 0.25:
                break
            mujoco.mj_jacSite(kin.model, kin.data, jacp, jacr, site_id)
            e = np.concatenate([err_p, 0.3 * err_r])
            jm = np.vstack([jacp[:, dofs], 0.3 * jacr[:, dofs]])
            lam = 1e-3 + 0.05 * float(np.dot(e, e))
            inv = np.linalg.inv(jm @ jm.T + lam * eye6)
            dq = jm.T @ inv @ e
            if pulling:
                dq = dq + (eyen - jm.T @ inv @ jm) @ (self.pull_gain * w * (ref - q))
            step = float(np.max(np.abs(dq)))
            if step > 0.3:
                dq = dq * (0.3 / step)
            q = self._project(arm, np.clip(q + dq, lo, hi))
        kin.data.qpos[qadr] = q
        mujoco.mj_kinematics(kin.model, kin.data)
        pe = float(np.linalg.norm(target - kin.data.site_xpos[site_id]))
        cur = kin.data.site_xmat[site_id].reshape(3, 3)
        ae = float(np.arccos(np.clip((np.trace(rotation @ cur.T) - 1) / 2, -1, 1)))
        return q, pe, ae, pe <= pos_tol and ae <= ang_tol

    def cost(self, arm: str, q: np.ndarray, now: np.ndarray) -> float:
        """Weighted squared distance from the working posture plus half the weighted squared travel."""
        w = self._weights(arm)
        ready = self.ready(arm)
        c = float(np.sum(w * (q - ready) ** 2) + 0.5 * np.sum(w * (q - now) ** 2))
        e = self._excursion(arm)
        if e is not None and e[3] > 0:
            c += e[3] * max(self.excursion(arm, q) - e[1], 0.0) ** 2
        return c

    # --- IKSolver ------------------------------------------------------------------------------
    def solve_ik(self, arm: str, position: Sequence[float], rotation: np.ndarray | None,
                 q_current: Mapping[str, float], *, pos_tol: float = 0.004, ang_tol: float = 0.05,
                 iters: int = 200, restarts: int = 30, seeds: Sequence[np.ndarray] | None = None) -> IKResult:
        base = dict(pos_tol=pos_tol, ang_tol=ang_tol, iters=iters, restarts=restarts, seeds=seeds)
        if arm not in self.frames.arms:
            return self.base.solve_ik(arm, position, rotation, q_current, **base)
        if rotation is None:
            return self._annotate(arm, self._stock(arm, position, rotation, q_current, base), q_current)
        kin = self.kin
        joints = kin.spec.arms[arm].joints
        target = np.array(position, float)
        kin.set_q(q_current)
        now = np.array([q_current.get(j, 0.0) for j in joints])
        ref = self.ready(arm)
        if seeds is not None or restarts == 0:
            self.stats["continuation"] += 1
            seed = np.asarray(seeds[0], float) if seeds is not None else now
            # a continuation step (a sample of a straight move, an end-effector row) stays on the arm's branch
            found = self._continue(arm, target, rotation, seed, ref, pos_tol, ang_tol, q_current)
            if found is not None:
                q, pe, ae = found
                return self._annotate(arm, IKResult(True, tuple(float(v) for v in q), pe, ae), q_current)
            return self._annotate(arm, self._stock(arm, position, rotation, q_current, base), q_current)
        self.stats["full"] += 1
        named = [np.array([kin.spec.pose(p)[j] for j in joints]) if p != "home" else np.array(kin.spec.arms[arm].home)
                 for p in self.frames.arms[arm].seeds]
        best: list = []
        reach = None
        for k, seed in enumerate((now, ref, *named)):
            kin.set_q(q_current)
            q, pe, ae, ok = self._descend(arm, target, rotation, seed, ref, pos_tol, ang_tol,
                                          self.pull_iters, self.polish_iters)
            kin.set_q(q_current)
            if not ok or not self.within_cap(arm, q) or self.refusal(arm, q, q_current):
                continue
            jump = float(np.max(np.abs(q - now)))
            if k == 0:
                reach = jump
            elif reach is not None and jump > reach + self.branch_margin:
                # the solution from the current joints holds: no other branch that swings a joint further
                continue
            best.append((self.cost(arm, q, now), q, pe, ae))
        if not best and self._excursion(arm) is not None:
            # the other shoulder branch, tried only when the working posture's has no answer within the excursion
            # cap, and taken when the straight joint move there keeps clearance_hard throughout, else when the
            # guard passes all of it (a branch change is a long move whose middle can cross the head or torso)
            kin.set_q(q_current)
            q, pe, ae, ok = self._descend(arm, target, rotation, self._flipped(arm, ref), None, pos_tol, ang_tol,
                                          0, self.pull_iters + self.polish_iters)
            kin.set_q(q_current)
            if ok and self.within_cap(arm, q) and not self.refusal(arm, q, q_current) \
                    and (self._sweep_clear(arm, now, q, q_current)
                         or self._sweep_clear(arm, now, q, q_current, keep=False)):
                best.append((self.cost(arm, q, now), q, pe, ae))
        if best:
            self.stats["accepted"] += 1
            q, pe, ae = self._pick(arm, best, q_current)
            return self._annotate(arm, IKResult(True, tuple(float(v) for v in q), pe, ae), q_current)
        self.stats["fallback"] += 1
        return self._annotate(arm, self._stock(arm, position, rotation, q_current, base), q_current)

    def _stock(self, arm, position, rotation, q_current, options) -> IKResult:
        """The stock solver's answer, refused past the excursion cap; with coupled limits enforced, its seeds are
        projected first."""
        if self.coupled and options.get("seeds") is not None:
            options = {**options, "seeds": [self._project(arm, np.array(s, float)) for s in options["seeds"]]}
        return self._capped(arm, self.base.solve_ik(arm, position, rotation, q_current, **options))

    def rejoin(self, arm: str, position: Sequence[float], rotation: np.ndarray, q_current: Mapping[str, float], *,
               pos_tol: float = 0.004, ang_tol: float = 0.05) -> IKResult:
        """A full solve for an end-effector row whose continuation step has no answer (the branch runs out, e.g. a
        descent that would take the excursion joint past its cap), refused when a joint would move more than
        ``rejoin_step`` from where the arm is."""
        res = self.solve_ik(arm, position, rotation, q_current, pos_tol=pos_tol, ang_tol=ang_tol)
        now = np.array([q_current[j] for j in self.kin.spec.arms[arm].joints])
        if res.ok and float(np.max(np.abs(np.array(res.q) - now))) > self.rejoin_step:
            return IKResult(False, res.q, res.position_error, res.angle_error,
                            f"unreachable: the nearest full solve moves a joint more than "
                            f"{math.degrees(self.rejoin_step):.0f} deg")
        return res

    def solve_ik_near(self, arm, position, rotation, q_current, **options) -> IKResult:
        res = self.base.solve_ik_near(arm, position, rotation, q_current, **options)
        if arm not in self.frames.arms:
            return res
        if res.ok and not self.within_cap(arm, res.q):
            # the nearest answer swings the excursion joint past its cap: the posture solve instead
            return self.solve_ik(arm, position, rotation, q_current,
                                 **{k: v for k, v in options.items() if k != "tries"})
        return self._annotate(arm, res, q_current)

    def _capped(self, arm: str, res: IKResult) -> IKResult:
        """``res`` refused when it takes the excursion joint past its cap."""
        if res.ok and not self.within_cap(arm, res.q):
            j = self.kin.spec.arms[arm].posture.excursion.joint
            return IKResult(False, res.q, res.position_error, res.angle_error,
                            f"{j} past its excursion cap from the working posture")
        return res


register_ik_solver("dls_posture", PostureSolver)
