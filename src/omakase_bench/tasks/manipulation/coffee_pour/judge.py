"""The pour judge: an episode monitor (:mod:`omakase_bench.core.monitor`) that follows the server and the cup
tick by tick. No liquid is simulated; the pour is judged from the geometry of the spout and the cup.

Stages, each counted only after the one before it:

1. ``grasp``: both fingertip pads of one gripper touch the server's handle at the same time, and no gripper
   has touched any other part of the server (body, lid, spout) before.
2. ``lift``: the server, pinched by its handle, is at least ``lift_m`` above where it started.
3. ``pour``: the spout lip lies inside the cup's rim in plan view while the server is tilted at least
   ``pour_tilt_deg`` from upright and pinched by its handle, for ``pour_seconds`` without a break.
4. ``set_down``: the server rests on a fixture (the table) within ``rest_height_m`` of its start height,
   tilted at most ``upright_deg``, slower than ``rest_speed``.

Faults, each ending the chance of success: a gripper touching the server anywhere but the handle
(``body_contact``); the server in free flight above its start height, or lying tipped over, without a
gripper on it (``dropped``); the cup tilted more than ``cup_tilt_deg`` or moved more than ``cup_move_m`` in
plan view (``cup``) at any tick. ``success`` holds when all four stages are reached with no fault.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ....core.backend import OracleSnapshot
from ....core.predicates import Verdict
from ....objects.vessels import Cup, Jug, rotation, tilt_deg, to_world

STAGES = ("grasp", "lift", "pour", "set_down")
_PAD = re.compile(r"^(.*)_pad\d+$")


@dataclass(frozen=True)
class Thresholds:
    lift_m: float = 0.030
    pour_tilt_deg: float = 36.0
    pour_seconds: float = 1.0
    upright_deg: float = 15.0
    rest_height_m: float = 0.006
    rest_speed: float = 0.05
    cup_tilt_deg: float = 15.0
    cup_move_m: float = 0.030
    #: consecutive ticks of free flight that count as a drop
    drop_ticks: int = 3
    drop_height_m: float = 0.02
    tipped_deg: float = 60.0

    @classmethod
    def of(cls, d: Mapping[str, Any] | None) -> "Thresholds":
        d = dict(d or {})
        return cls(**{k: (int(v) if k == "drop_ticks" else float(v)) for k, v in d.items()})


class PourMonitor:
    """Built per episode with the episode's values and the task's ``params``; fed every control tick."""

    def __init__(self, values: Mapping[str, Any], params: Mapping[str, Any]):
        self.server = str(params.get("server_name", "server"))
        self.cup = str(params.get("cup_name", "cup"))
        self.th = Thresholds.of(params.get("judge"))
        self.reached: dict[str, float | None] = {s: None for s in STAGES}
        self.faults: dict[str, tuple[float, str]] = {}
        self.pour_since: float | None = None
        self.best_pour = 0.0
        self.max_tilt = 0.0
        self.max_height = 0.0
        self._free = 0

    # --- observation ---------------------------------------------------------------------------
    def _fault(self, name: str, t: float, why: str) -> None:
        self.faults.setdefault(name, (t, why))

    def observe(self, snap: OracleSnapshot) -> None:
        th, s, c = self.th, self.server, self.cup
        jug, cup = snap.objects[s], snap.objects[c]
        t = float(snap.time)
        start_s, start_c = np.array(snap.initial[s]), np.array(snap.initial[c])

        ctilt = tilt_deg(cup.quat)
        cmove = float(np.linalg.norm(np.array(cup.pos[:2]) - start_c[:2]))
        if ctilt > th.cup_tilt_deg or cmove > th.cup_move_m:
            self._fault("cup", t, f"cup tilted {ctilt:.0f} deg, moved {cmove * 1000:.0f} mm")

        others = {f"{s}.{p}" for p in ("body", "spout")}
        touched = sorted({b for a, b in snap.contacts_ever if a in others and b.endswith("_hand")})
        if touched:
            self._fault("body_contact", t, f"{', '.join(touched)} touched the server off its handle")

        pads: dict[str, int] = {}
        for a, b in snap.contacts:
            m = _PAD.match(b) if a == f"{s}.handle" else None
            if m:
                pads[m.group(1)] = pads.get(m.group(1), 0) + 1
        pinched = any(n >= 2 for n in pads.values())
        gripped = any(a == s and (b.endswith("_hand") or _PAD.match(b)) for a, b in snap.contacts)
        support = any(a == s and b in snap.objects and snap.objects[b].kind == "fixture" for a, b in snap.contacts)
        height = float(jug.pos[2] - start_s[2])
        jtilt = tilt_deg(jug.quat)
        self.max_tilt = max(self.max_tilt, jtilt)
        self.max_height = max(self.max_height, height)

        if self.reached["grasp"] is not None and self.reached["set_down"] is None:
            free = not gripped and not support and height > th.drop_height_m
            self._free = self._free + 1 if free else 0
            if self._free >= th.drop_ticks:
                self._fault("dropped", t, f"the server fell from {height * 1000:.0f} mm")
            if not gripped and jtilt > th.tipped_deg:
                self._fault("dropped", t, f"the server tipped over ({jtilt:.0f} deg)")

        r = self.reached
        if r["grasp"] is None:
            if pinched and "body_contact" not in self.faults:
                r["grasp"] = t
        elif r["lift"] is None:
            if pinched and height >= th.lift_m:
                r["lift"] = t
        elif r["pour"] is None:
            over = self.lip_over_cup(snap)
            if pinched and jtilt >= th.pour_tilt_deg and over:
                self.pour_since = t if self.pour_since is None else self.pour_since
                self.best_pour = max(self.best_pour, t - self.pour_since)
                if t - self.pour_since >= th.pour_seconds - 1e-9:
                    r["pour"] = t
            else:
                self.pour_since = None
        elif r["set_down"] is None:
            if (support and jtilt <= th.upright_deg and abs(height) <= th.rest_height_m
                    and float(np.linalg.norm(jug.lin_vel)) < th.rest_speed):
                r["set_down"] = t

    def lip_over_cup(self, snap: OracleSnapshot) -> bool:
        """The spout lip is inside the cup's rim, seen from above."""
        jug, cup = snap.objects[self.server], snap.objects[self.cup]
        lip = to_world(jug.pos, jug.quat, Jug.of(jug.size).spout_lip())
        c = Cup.of(cup.size)
        rim = np.asarray(cup.pos, float) + rotation(cup.quat) @ np.array([0.0, 0.0, c.rim_z()])
        return float(np.linalg.norm(lip[:2] - rim[:2])) < c.rim_radius

    # --- verdicts --------------------------------------------------------------------------------
    def stage_ok(self, stage: str) -> bool:
        return self.reached[stage] is not None

    def success(self) -> bool:
        return all(self.stage_ok(s) for s in STAGES) and not self.faults

    def summary(self) -> str:
        parts = []
        for s in STAGES:
            at = self.reached[s]
            parts.append(f"{s} {'at %.1f s' % at if at is not None else 'no'}")
        if self.reached["pour"] is None:
            parts.append(f"longest pour {self.best_pour:.1f} s, largest tilt {self.max_tilt:.0f} deg")
        faults = "; ".join(f"{k} at {t:.1f} s ({why})" for k, (t, why) in self.faults.items())
        return ", ".join(parts) + ("; faults: " + faults if faults else "; no faults")

    def verdict(self, check: str) -> Verdict:
        if check == "success":
            return Verdict(self.success(), self.summary())
        if check in STAGES:
            at = self.reached[check]
            return Verdict(at is not None, f"{check} reached at {at:.1f} s" if at is not None else f"{check} not reached")
        if check == "cup_ok":
            f = self.faults.get("cup")
            return Verdict(f is None, "cup undisturbed" if f is None else f"{f[1]} at {f[0]:.1f} s")
        if check in ("body_contact", "dropped"):
            f = self.faults.get(check)
            return Verdict(f is None, f"no {check}" if f is None else f"{f[1]} at {f[0]:.1f} s")
        raise ValueError(f"unknown coffee_pour check {check!r}; known: success, {', '.join(STAGES)}, cup_ok, "
                         "body_contact, dropped")
