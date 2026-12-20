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
    travel from the current joints (``posture.weights``). A continuation solve (``restarts=0`` or explicit
    ``seeds``) is one shorter descent from its seed. Without an acceptable result it returns what ``dls``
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

    def __init__(self, kin: "Kinematics", coupled: bool = False):
        self.kin = kin
        self.base = DlsSolver(kin)
        self.frames = PostureFrames(kin)
        self.coupled = coupled
        self.guard = kin.spec.motion_guard()
        self.stats = {"full": 0, "accepted": 0, "fallback": 0, "continuation": 0, "guard_refused": 0}

    # --- helpers --------------------------------------------------------------------------------
    def ready(self, arm: str) -> np.ndarray:
        """The arm's working posture (rad)."""
        a = self.kin.spec.arms[arm]
        off = a.posture.ready_offset_deg if a.posture else {}
        return np.array([h + math.radians(off.get(j, 0.0)) for j, h in zip(a.joints, a.home)])

    def _weights(self, arm: str) -> np.ndarray:
        a = self.kin.spec.arms[arm]
        w = a.posture.weights if a.posture and a.posture.weights else ()
        return np.array(w, float) if len(w) == len(a.joints) else np.ones(len(a.joints))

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

    def refusal(self, arm: str, q: Sequence[float], q_current: Mapping[str, float]) -> str:
        """Why the arm may not take ``q`` (the motion guard, the coupled limits), '' if it may."""
        joints = self.kin.spec.arms[arm].joints
        full = {**q_current, **dict(zip(joints, (float(v) for v in q)))}
        if self.coupled:
            why = coupled_violation(self.kin.spec, full, joints)
            if why:
                return f"wrist limit: {why}"
        if self.guard is not None:
            c = self.guard.check(full)
            if not c.ok:
                self.stats["guard_refused"] += 1
                return f"motion guard: {c.violations[0]}"
        return ""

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
        return float(np.sum(w * (q - self.ready(arm)) ** 2) + 0.5 * np.sum(w * (q - now) ** 2))

    # --- IKSolver ------------------------------------------------------------------------------
    def solve_ik(self, arm: str, position: Sequence[float], rotation: np.ndarray | None,
                 q_current: Mapping[str, float], *, pos_tol: float = 0.004, ang_tol: float = 0.05,
                 iters: int = 200, restarts: int = 30, seeds: Sequence[np.ndarray] | None = None) -> IKResult:
        base = dict(pos_tol=pos_tol, ang_tol=ang_tol, iters=iters, restarts=restarts, seeds=seeds)
        if rotation is None or arm not in self.frames.arms:
            return self.base.solve_ik(arm, position, rotation, q_current, **base)
        kin = self.kin
        joints = kin.spec.arms[arm].joints
        target = np.array(position, float)
        kin.set_q(q_current)
        now = np.array([q_current.get(j, 0.0) for j in joints])
        ref = self.ready(arm)
        if seeds is not None or restarts == 0:
            self.stats["continuation"] += 1
            seed = np.asarray(seeds[0], float) if seeds is not None else now
            # a continuation step (a sample of a straight move, an end-effector row) stays on the arm's branch:
            # its null-space reference is the seed moved at most ``cont_ready_step`` per joint toward the
            # working posture, so that many small steps drift back toward it instead of away
            near = seed + np.clip(ref - seed, -self.cont_ready_step, self.cont_ready_step)
            q, pe, ae, ok = self._descend(arm, target, rotation, seed, near, pos_tol, ang_tol,
                                          self.cont_pull_iters, self.cont_polish_iters)
            kin.set_q(q_current)
            if ok and not self.refusal(arm, q, q_current):
                return self._annotate(arm, IKResult(True, tuple(float(v) for v in q), pe, ae), q_current)
            return self._annotate(arm, self._stock(arm, position, rotation, q_current, base), q_current)
        self.stats["full"] += 1
        named = [np.array([kin.spec.pose(p)[j] for j in joints]) if p != "home" else np.array(kin.spec.arms[arm].home)
                 for p in self.frames.arms[arm].seeds]
        best, reach = None, None
        for k, seed in enumerate((now, ref, *named)):
            kin.set_q(q_current)
            q, pe, ae, ok = self._descend(arm, target, rotation, seed, ref, pos_tol, ang_tol,
                                          self.pull_iters, self.polish_iters)
            kin.set_q(q_current)
            if not ok or self.refusal(arm, q, q_current):
                continue
            jump = float(np.max(np.abs(q - now)))
            if k == 0:
                reach = jump
            elif reach is not None and jump > reach + self.branch_margin:
                # the solution from the current joints holds: no other branch that swings a joint further
                continue
            c = self.cost(arm, q, now)
            if best is None or c < best[0]:
                best = (c, q, pe, ae)
        if best is not None:
            self.stats["accepted"] += 1
            _, q, pe, ae = best
            return self._annotate(arm, IKResult(True, tuple(float(v) for v in q), pe, ae), q_current)
        self.stats["fallback"] += 1
        return self._annotate(arm, self._stock(arm, position, rotation, q_current, base), q_current)

    def _stock(self, arm, position, rotation, q_current, options) -> IKResult:
        """The stock solver's answer; with coupled limits enforced, its seeds are projected first."""
        if self.coupled and options.get("seeds") is not None:
            options = {**options, "seeds": [self._project(arm, np.array(s, float)) for s in options["seeds"]]}
        return self.base.solve_ik(arm, position, rotation, q_current, **options)

    def solve_ik_near(self, arm, position, rotation, q_current, **options) -> IKResult:
        return self._annotate(arm, self.base.solve_ik_near(arm, position, rotation, q_current, **options), q_current) \
            if arm in self.frames.arms else self.base.solve_ik_near(arm, position, rotation, q_current, **options)


register_ik_solver("dls_posture", PostureSolver)
