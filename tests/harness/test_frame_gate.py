"""The every-frame video gate on synthetic frame rows."""
from __future__ import annotations

import math

from omakase_bench.harness.frame_gate import gate

R = math.radians


def rows(qs, **extra):
    return [{"t": 0.1 * i, "q": [R(v) for v in q], **{k: v[i] for k, v in extra.items()}} for i, q in enumerate(qs)]


def clear(n):
    return [{"ok": True, "body": 0.04, "arm_arm": 0.3, "self": 0.05, "why": ""}] * n


def test_smooth_clear_motion_passes():
    out = gate(rows([[0, 0], [5, 2], [10, 4]], guard=clear(3)))
    assert out["ok"], out["failures"]
    assert out["guard"] == {"min_body_mm": 40.0, "min_arm_arm_mm": 300.0, "min_self_mm": 50.0, "refused_frames": 0}


def test_wrap_jump_and_span_fail():
    assert any("beyond 180" in f for f in gate(rows([[170, 0], [185, 0]]))["failures"])
    assert any("jumps" in f for f in gate(rows([[0, 0], [40, 0]]))["failures"])
    sweep = [[a, 0] for a in range(-100, 101, 10)]
    assert any("sweeps" in f for f in gate(rows(sweep))["failures"])


def test_guard_refusal_fails():
    g = clear(2) + [{"ok": False, "body": -0.002, "arm_arm": 0.3, "self": 0.05, "why": "link into body"}]
    out = gate(rows([[0, 0]] * 3, guard=g))
    assert not out["ok"]
    assert out["guard"]["refused_frames"] == 1 and out["guard"]["min_body_mm"] == -2.0


def test_posture_out_of_band_fails_and_elbow_height_is_reported():
    inside = {"right": {"in_band": True, "h_e": 0.02, "lat": 0.1, "flare_deg": 20.0}}
    outside = {"right": {"in_band": False, "h_e": 0.05, "lat": 0.2, "flare_deg": 45.0}}
    ok = gate(rows([[0, 0]] * 2, posture=[inside, inside]))
    assert ok["ok"] and ok["posture"]["elbow_above_shoulder"] == 2
    bad = gate(rows([[0, 0]] * 2, posture=[inside, outside]))
    assert not bad["ok"] and bad["posture"]["out_of_band"] == 1
    assert bad["posture"]["max_flare_deg"] == 45.0


def tool(lift, held=None, rests=False, pads=(), off=()):
    return {"driver": {"lift": lift, "held": held, "rests": rests, "pads": list(pads), "off_pad": list(off)}}


def test_tool_free_flight_and_off_pad_fail():
    held = gate(rows([[0, 0]] * 2, tools=[tool(0.0, rests=True), tool(0.1, held="right", pads=["right_pad0"])]))
    assert held["ok"], held["failures"]
    free = gate(rows([[0, 0]] * 2, tools=[tool(0.0, rests=True), tool(0.1)]))
    assert any("free flight" in f for f in free["failures"])
    off = gate(rows([[0, 0]], tools=[tool(0.0, rests=True, off=["robot"])]))
    assert any("off the pads" in f for f in off["failures"])
