"""A check of every recorded video frame: the robot's motion guard, joint wraps and the state of held tools.

``FrameCheck`` is given to a :class:`~omakase_bench.harness.session.Recorder` (``check=``) and records one row
per captured frame; :func:`gate` turns the rows into a verdict with its numbers. A video that fails the gate
shows a motion the robot would refuse or a physically wrong episode, and is not to be published.

Rules:

- guard: the robot's motion guard (:mod:`omakase_bench.robots.guard`) accepts every frame's configuration;
- wrap: no arm joint beyond +-180 deg, no joint jumping more than ``max_jump_deg`` between two frames, and no
  joint sweeping more than ``max_span_deg`` over the episode (a near-full turn of a wrist joint);
- posture (``posture=True``, robots that declare a posture band): every frame of an arm away from home inside
  the band (whose ceiling lets the elbow rise above the shoulder for a high wrist only); the elbow height,
  lateral flare and flare angle are reported;
- tools: a tool more than ``lift_m`` above where it started touches something (is not in free flight), and a
  tool touching the robot anywhere but the gripper pads is a failure in every frame. Frames where a lifted
  tool touches a single pad and nothing else, or is not held by both pads, are counted and reported.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


class FrameCheck:
    def __init__(self, robot, tools: Sequence[str] = (), posture: bool = False):
        self.robot = robot
        self.frames = None
        if posture:
            from .kinematics.model import Kinematics
            from .kinematics.posture_ik import PostureFrames
            self.frames = PostureFrames(Kinematics(robot))
        self.guard = robot.motion_guard()
        self.joints = [j for a in robot.arms.values() for j in a.joints]
        self.tools = tuple(tools)
        self._start_z: dict[str, float] = {}

    def __call__(self, backend, t: float) -> dict[str, Any]:
        q = backend.joint_positions()
        row: dict[str, Any] = {"t": round(t, 3), "q": [float(q[j]) for j in self.joints]}
        if self.guard is not None:
            c = self.guard.check(q)
            row["guard"] = {"ok": c.ok, "body": c.body, "arm_arm": c.arm_arm, "self": c.self_,
                            "why": c.violations[0] if c.violations else ""}
        if self.frames is not None:
            from .kinematics.posture import in_band
            self.frames.kin.set_q(q)
            arms = {}
            for arm in self.frames.arms:
                a = self.robot.arms[arm]
                if max(abs(q[j] - h) for j, h in zip(a.joints, a.home)) < 0.05:
                    continue
                m = self.frames.metrics(arm)
                sh, el, _ = self.frames.points(arm)
                up = el - sh
                arms[arm] = {"in_band": bool(in_band(m, self.frames.band[arm])), "h_e": float(m.h_e),
                             "lat": float(m.lat),
                             # outward angle of the upper arm from hanging (the elbow's flare), in the plane
                             # across the body
                             "flare_deg": float(np.degrees(np.arctan2(m.lat, -up[2])))}
            row["posture"] = arms
        if self.tools:
            snap = backend.oracle()
            pads = {f"{arm}_pad{k}" for arm, a in self.robot.arms.items()
                    for k in range(len(self.robot.end_effectors[a.end_effector].pad_links))}
            tools = {}
            for name in self.tools:
                z = float(snap.objects[name].pos[2])
                self._start_z.setdefault(name, z)
                touching = {b for a, b in snap.contacts if a.split(".")[0] == name}
                # the oracle names a pad contact both ``<arm>_padK`` and ``<arm>_hand``; ``<arm>_hand`` alone is
                # the rest of the hand, ``robot`` any other robot part
                off_pad = sorted(b for b in touching if b == "robot" or (
                    b.endswith("_hand") and not any(p.startswith(b[:-len("hand")]) for p in touching & pads)))
                held = snap.held_by.get(name)
                rests = any(b != "robot" and not b.startswith(tuple(f"{a}_" for a in self.robot.arms))
                            for b in touching)
                tools[name] = {"lift": z - self._start_z[name], "held": held, "rests": rests,
                               "pads": sorted(b for b in touching if b in pads), "off_pad": off_pad}
            row["tools"] = tools
        return row


def gate(rows: list[dict[str, Any]], *, max_jump_deg: float = 30.0, max_span_deg: float = 180.0,
         lift_m: float = 0.02, joint_names: Sequence[str] = ()) -> dict[str, Any]:
    """Verdict over the rows of :class:`FrameCheck`: ``ok`` and the numbers behind it."""
    out: dict[str, Any] = {"frames": len(rows), "failures": []}
    fail = out["failures"]
    if not rows:
        fail.append("no frames")
        out["ok"] = False
        return out
    q = np.degrees(np.array([r["q"] for r in rows]))
    names = list(joint_names) or [f"q{i}" for i in range(q.shape[1])]
    beyond = np.abs(q) > 180.0
    if beyond.any():
        fail.append(f"{int(beyond.any(axis=1).sum())} frames with a joint beyond 180 deg")
    jumps = np.abs(np.diff(q, axis=0)) if len(q) > 1 else np.zeros((0, q.shape[1]))
    span = q.max(axis=0) - q.min(axis=0)
    travel = jumps.sum(axis=0)
    out["max_jump_deg"] = round(float(jumps.max()), 1) if jumps.size else 0.0
    out["max_span_deg"] = {names[i]: round(float(span[i]), 1) for i in np.argsort(-span)[:3]}
    out["travel_deg"] = {names[i]: round(float(travel[i]), 1) for i in range(len(names))}
    if jumps.size and jumps.max() > max_jump_deg:
        fail.append(f"a joint jumps {jumps.max():.0f} deg between frames")
    if span.max() > max_span_deg:
        fail.append(f"{names[int(span.argmax())]} sweeps {span.max():.0f} deg")
    guarded = [r["guard"] for r in rows if "guard" in r]
    if guarded:
        mm = lambda k: round(1000 * min(g[k] for g in guarded), 1)
        out["guard"] = {"min_body_mm": mm("body"), "min_arm_arm_mm": mm("arm_arm"), "min_self_mm": mm("self"),
                        "refused_frames": sum(not g["ok"] for g in guarded)}
        bad = [g["why"] for g in guarded if not g["ok"]]
        if bad:
            fail.append(f"motion guard refuses {len(bad)} frames ({bad[0]})")
    post = [v for r in rows for v in (r.get("posture") or {}).values()]
    if any("posture" in r for r in rows):
        above = sum(1 for v in post if v["h_e"] > 0.0)
        out_band = sum(1 for v in post if not v["in_band"])
        out["posture"] = {"arm_frames": len(post), "elbow_above_shoulder": above, "out_of_band": out_band,
                          "max_elbow_height_mm": round(1000 * max((v["h_e"] for v in post), default=0.0), 1),
                          "max_lateral_mm": round(1000 * max((v["lat"] for v in post), default=0.0), 1),
                          "max_flare_deg": round(max((v["flare_deg"] for v in post), default=0.0), 1)}
        if out_band:
            fail.append(f"posture out of band in {out_band} arm-frames")
    tool_rows = [r["tools"] for r in rows if "tools" in r]
    if tool_rows:
        stats: dict[str, Any] = {}
        for name in tool_rows[0]:
            seq = [tr[name] for tr in tool_rows]
            loose = sum(1 for s in seq if s["lift"] > lift_m and not s["held"] and not s["rests"] and not s["pads"])
            one_pad = sum(1 for s in seq if s["lift"] > lift_m and not s["held"] and not s["rests"] and s["pads"])
            off = sum(1 for s in seq if s["off_pad"])
            stats[name] = {"frames_lifted": sum(1 for s in seq if s["lift"] > lift_m),
                           "frames_held": sum(1 for s in seq if s["held"]),
                           "lifted_free": loose, "lifted_one_pad_only": one_pad,
                           "lifted_not_held": sum(1 for s in seq if s["lift"] > lift_m and not s["held"]),
                           "off_pad_frames": off,
                           "max_lift_m": round(max(s["lift"] for s in seq), 3)}
            if loose:
                fail.append(f"{name} in free flight in {loose} frames")
            if off:
                fail.append(f"{name} touches the robot off the pads in {off} frames")
        out["tools"] = stats
    out["ok"] = not fail
    return out

