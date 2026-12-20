"""Prototype of the posture prior on the bench's backend-neutral kinematics (CPU, MuJoCo + numpy).

Not the implementation: ``docs/design/tool_use_posture.md`` section 2 describes the module that replaces it.
A robot declares three joints per arm whose anchors are the shoulder, elbow and wrist points; everything
else is measured on the robot-only model, so nothing here is specific to one robot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import mujoco
import numpy as np

from omakase_bench.harness.kinematics.ik import DlsSolver, IKResult

#: what robot.yaml would carry (section 2.2 of the design); the D1 values
D1_POSTURE = {
    "left": {"shoulder": "left_arm_joint2", "elbow": "left_arm_joint4", "wrist": "left_arm_joint7", "outboard": 1.0},
    "right": {"shoulder": "right_arm_joint2", "elbow": "right_arm_joint4", "wrist": "right_arm_joint7", "outboard": -1.0},
}


@dataclass(frozen=True)
class Band:
    elbow_margin_m: float = 0.05
    tall_slope: float = 0.5
    psi_deg: tuple = (-15.0, 75.0)
    lat_m: tuple = (-0.03, 0.25)
    psi_order_deg: tuple = (30.0, 15.0, 45.0, 60.0, 0.0, 75.0)


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


class Posture:
    """Shoulder, elbow and wrist points of each arm, the band metrics and the elbow target of a tool pose."""

    def __init__(self, kin, frames: Mapping[str, Mapping] = D1_POSTURE, band: Band = Band()):
        self.kin, self.frames, self.band = kin, frames, band
        m = kin.model
        self._jid = {arm: {k: m.joint(f[k]).id for k in ("shoulder", "elbow", "wrist")} for arm, f in frames.items()}
        self.len: dict[str, tuple[float, float]] = {}
        self.wrist_local: dict[str, np.ndarray] = {}
        q0 = {m.joint(i).name: float(kin.data.qpos[m.jnt_qposadr[i]]) for i in range(m.njnt) if m.jnt_type[i] != 0}
        for arm in frames:
            home = dict(zip(kin.spec.arms[arm].joints, kin.spec.arms[arm].home))
            kin.set_q(home)
            s, e, w = self.sew(arm)
            self.len[arm] = (float(np.linalg.norm(e - s)), float(np.linalg.norm(w - e)))
            p, r = kin.tcp_pose(arm)
            self.wrist_local[arm] = r.T @ (w - p)
        kin.set_q(q0)

    def sew(self, arm: str):
        a = self.kin.data.xanchor
        j = self._jid[arm]
        return a[j["shoulder"]].copy(), a[j["elbow"]].copy(), a[j["wrist"]].copy()

    def _basis(self, arm: str, s, w):
        a = _unit(w - s)
        down = np.array([0.0, 0.0, -1.0])
        r = _unit(down - np.dot(down, a) * a)
        o = np.cross(a, r)
        if o[1] * self.frames[arm]["outboard"] < 0:
            o = -o
        return a, r, o

    def metrics(self, arm: str, q: Mapping[str, float] | None = None) -> dict:
        if q is not None:
            self.kin.set_q(q)
        s, e, w = self.sew(arm)
        a, r, o = self._basis(arm, s, w)
        d = e - s
        d = d - np.dot(d, a) * a
        return {"h_e": float(e[2] - s[2]), "lat": float(self.frames[arm]["outboard"] * (e[1] - s[1])),
                "psi": float(np.degrees(np.arctan2(np.dot(d, o), np.dot(d, r)))), "w_rel": float(w[2] - s[2])}

    def in_band(self, mt: Mapping[str, float]) -> bool:
        b = self.band
        return bool(mt["h_e"] <= max(-b.elbow_margin_m, b.tall_slope * mt["w_rel"]) + 1e-9
                    and b.psi_deg[0] <= mt["psi"] <= b.psi_deg[1] and b.lat_m[0] <= mt["lat"] <= b.lat_m[1])

    def elbow_target(self, arm: str, position, rotation, psi_deg: float) -> np.ndarray:
        """Point of the elbow circle at swivel ``psi_deg`` for a TCP pose; the shoulder is read at the
        model's current torso state."""
        s = self.kin.data.xanchor[self._jid[arm]["shoulder"]].copy()
        w = np.asarray(position, float) + rotation @ self.wrist_local[arm]
        a, r, o = self._basis(arm, s, w)
        lu, lf = self.len[arm]
        d = float(np.linalg.norm(w - s))
        x = (d * d + lu * lu - lf * lf) / (2 * max(d, 1e-9))
        rho = float(np.sqrt(max(lu * lu - x * x, 0.0)))
        psi = np.radians(psi_deg)
        return s + a * x + rho * (np.cos(psi) * r + np.sin(psi) * o)


class PostureSolver:
    """``IKSolver`` with the swivel-targeted elbow task in the null space of the tool task.

    A full solve scans swivel candidates from the current joints and the home pose and returns the first
    converged solution inside the band; when none exists it returns what ``DlsSolver`` returns, so a target
    the base solver reaches is never lost. A continuation solve (``restarts=0`` or explicit ``seeds``) is
    one descent from its seed pulled toward the swivel of the arm's last full solve.
    """

    def __init__(self, kin, frames: Mapping[str, Mapping] = D1_POSTURE, band: Band = Band(), pull_iters: int = 120,
                 polish_iters: int = 60, continuation_pull: bool = True):
        self.kin = kin
        self.base = DlsSolver(kin)
        self.posture = Posture(kin, frames, band)
        self.pull_iters, self.polish_iters = pull_iters, polish_iters
        self.continuation_pull = continuation_pull
        self._psi: dict[str, float] = {}
        self.stats = {"full": 0, "in_band": 0, "fallback": 0, "continuation": 0}

    def _descend(self, arm: str, target, rotation, seed, e_star, pos_tol, ang_tol, pull_iters, polish_iters):
        kin = self.kin
        spec_arm = kin.spec.arms[arm]
        joints = spec_arm.joints
        site_id = kin.model.site(f"{spec_arm.end_effector}_tcp").id
        lo = np.array([kin._range[j][0] for j in joints])
        hi = np.array([kin._range[j][1] for j in joints])
        dofs = [kin._dofadr[j] for j in joints]
        qadr = [kin._qadr[j] for j in joints]
        elbow_j = self.posture._jid[arm]["elbow"]
        elbow_body = int(kin.model.jnt_bodyid[elbow_j])
        jacp = np.zeros((3, kin.model.nv))
        jacr = np.zeros((3, kin.model.nv))
        jace = np.zeros((3, kin.model.nv))
        q = np.clip(np.asarray(seed, float), lo, hi)
        eye6, eye7 = np.eye(6), np.eye(len(joints))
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
            pulling = it < pull_iters and e_star is not None
            if not pulling and np.linalg.norm(err_p) < pos_tol * 0.25 and np.linalg.norm(err_r) < ang_tol * 0.25:
                break
            mujoco.mj_jacSite(kin.model, kin.data, jacp, jacr, site_id)
            e = np.concatenate([err_p, 0.3 * err_r])
            jm = np.vstack([jacp[:, dofs], 0.3 * jacr[:, dofs]])
            lam = 1e-3 + 0.05 * float(np.dot(e, e))
            inv = np.linalg.inv(jm @ jm.T + lam * eye6)
            dq = jm.T @ inv @ e
            if pulling:
                elbow = kin.data.xanchor[elbow_j]
                mujoco.mj_jac(kin.model, kin.data, jace, None, elbow, elbow_body)
                je = jace[:, dofs]
                de = e_star - elbow
                n = float(np.linalg.norm(de))
                if n > 0.05:
                    de = de * (0.05 / n)
                dqe = je.T @ np.linalg.solve(je @ je.T + 1e-4 * np.eye(3), de)
                dq = dq + (eye7 - jm.T @ inv @ jm) @ dqe
            step = float(np.max(np.abs(dq)))
            if step > 0.3:
                dq = dq * (0.3 / step)
            q = np.clip(q + dq, lo, hi)
        kin.data.qpos[qadr] = q
        mujoco.mj_kinematics(kin.model, kin.data)
        pe = float(np.linalg.norm(target - kin.data.site_xpos[site_id]))
        cur = kin.data.site_xmat[site_id].reshape(3, 3)
        ae = float(np.arccos(np.clip((np.trace(rotation @ cur.T) - 1) / 2, -1, 1)))
        return q, pe, ae, pe <= pos_tol and ae <= ang_tol

    def solve_ik(self, arm: str, position: Sequence[float], rotation, q_current: Mapping[str, float], *,
                 pos_tol: float = 0.004, ang_tol: float = 0.05, iters: int = 200, restarts: int = 30,
                 seeds=None) -> IKResult:
        if rotation is None or arm not in self.posture.frames:
            return self.base.solve_ik(arm, position, rotation, q_current, pos_tol=pos_tol, ang_tol=ang_tol,
                                      iters=iters, restarts=restarts, seeds=seeds)
        kin = self.kin
        joints = kin.spec.arms[arm].joints
        target = np.array(position, float)
        kin.set_q(q_current)
        now = np.array([q_current.get(j, 0.0) for j in joints])
        if seeds is not None or restarts == 0:
            self.stats["continuation"] += 1
            seed = np.asarray(seeds[0], float) if seeds is not None else now
            if self.continuation_pull and arm in self._psi:
                e_star = self.posture.elbow_target(arm, target, rotation, self._psi[arm])
                q, pe, ae, ok = self._descend(arm, target, rotation, seed, e_star, pos_tol, ang_tol, 30, 40)
                kin.set_q(q_current)
                if ok:
                    return IKResult(True, tuple(float(v) for v in q), pe, ae)
            return self.base.solve_ik(arm, position, rotation, q_current, pos_tol=pos_tol, ang_tol=ang_tol,
                                      iters=iters, restarts=restarts, seeds=seeds)
        self.stats["full"] += 1
        for seed in (now, np.array(kin.spec.arms[arm].home)):
            for psi in self.posture.band.psi_order_deg:
                kin.set_q(q_current)
                e_star = self.posture.elbow_target(arm, target, rotation, psi)
                q, pe, ae, ok = self._descend(arm, target, rotation, seed, e_star, pos_tol, ang_tol,
                                              self.pull_iters, self.polish_iters)
                if ok:
                    mt = self.posture.metrics(arm)
                    if self.posture.in_band(mt):
                        self._psi[arm] = mt["psi"]
                        self.stats["in_band"] += 1
                        kin.set_q(q_current)
                        return IKResult(True, tuple(float(v) for v in q), pe, ae)
        kin.set_q(q_current)
        self.stats["fallback"] += 1
        self._psi.pop(arm, None)
        return self.base.solve_ik(arm, position, rotation, q_current, pos_tol=pos_tol, ang_tol=ang_tol,
                                  iters=iters, restarts=restarts)

    def solve_ik_near(self, arm, position, rotation, q_current, **options):
        return self.base.solve_ik_near(arm, position, rotation, q_current, **options)
