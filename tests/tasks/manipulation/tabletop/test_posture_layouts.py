"""Layouts and reference moves of the tabletop tasks that opt into posture."""
import numpy as np
import pytest

from omakase_bench.core.suite import load_suite
from omakase_bench.tasks.manipulation.tabletop import generators, posture


def _scene_and_params(ref, name):
    task = next(t for t in load_suite(ref).tasks if t.id == name)
    return task, task.raw["params"]


@pytest.mark.parametrize("seed", range(5))
def test_the_angled_row_keeps_its_pitch_and_its_answer(seed):
    task, p = _scene_and_params("manip@1", "manip/clutter_pick")
    base = task.resolve(seed).scene
    straight, v0 = generators.clutter_pick(base, np.random.default_rng(seed), p)
    turned, v1 = posture.clutter_pick_angled(base, np.random.default_rng(seed), {**p, "row_turn_deg": 45})
    a, b = (np.array([o.pos[:2] for o in s.objects]) for s in (straight, turned))
    gaps = lambda pts: np.linalg.norm(pts[:, None] - pts[None], axis=2)
    assert np.allclose(gaps(a), gaps(b))
    assert {k: v for k, v in v0.items() if k != "layout"} == {k: v for k, v in v1.items() if k != "layout"}
    outer = np.argmax(np.abs(b[:, 1]))
    assert b[outer, 0] == b[:, 0].min(), "the row's outer end is the one nearer the robot"
    assert "turned 45 deg" in v1["layout"] and "parallel to the y axis" not in v1["layout"]


def test_sort_takes_the_nearest_cylinder_first_only_when_the_task_says_so(monkeypatch):
    initial = {"c1": (0.45, 0.2, 0.8), "c2": (0.35, 0.2, 0.8), "c3": (0.40, -0.2, 0.8)}
    snap = type("Snap", (), {"initial": initial})()
    seen = []
    monkeypatch.setattr(generators, "sort_moves", lambda s, v, p: seen.append(list(v["colours"])) or [])
    v = {"colours": {"c1": "red", "c2": "blue", "c3": "red"}}
    posture.sort_moves(snap, v, {})
    posture.sort_moves(snap, v, {"pick_order": "nearest_first"})
    assert seen == [["c1", "c2", "c3"], ["c2", "c3", "c1"]]
    with pytest.raises(ValueError, match="pick_order"):
        posture.sort_moves(snap, v, {"pick_order": "random"})
