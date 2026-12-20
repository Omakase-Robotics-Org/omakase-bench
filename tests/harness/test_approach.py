import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from omakase_bench.core.backend import make_backend
from omakase_bench.core.runner import RunConfig, run_episode
from omakase_bench.core.suite import find_task
from omakase_bench.core.task import load_task
from omakase_bench.harness.api import Refused
from omakase_bench.harness.docgen import coerce_arguments, python_stubs, tool_specs
from omakase_bench.harness.session import Session
from omakase_bench.robots.spec import load_robot
from omakase_bench.subjects.agents import CodeAgent, _with_posture, tools_system
from omakase_bench.subjects.scripted import ScriptedSubject


def _task(tmp_path: Path, task_id: str, **extra):
    raw = yaml.safe_load(find_task(task_id).source.read_text())
    raw.update(extra)
    path = tmp_path / f"{task_id.split('/')[-1]}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_task(path)


def _session(task, seed=0):
    backend = make_backend("mujoco")
    episode = task.resolve(seed)
    robot = load_robot(task.robot).with_home(episode.scene.home_pose)
    backend.load(robot, episode.scene)
    backend.reset(episode.scene, seed=seed)
    return Session(episode, backend, robot)


def test_published_tasks_are_offered_the_api_they_were_measured_with():
    d1 = load_robot("d1")
    specs = {s.name: s for s in tool_specs(d1)}
    assert "move_ee_pose" not in specs and "tilt_deg" not in specs["move_ee"].parameters["properties"]
    assert "tilt_deg" not in python_stubs(d1) and "move_ee_pose" not in python_stubs(d1)
    with pytest.raises(ValueError, match="unknown argument"):
        coerce_arguments("move_ee", {"arm": "left", "x": 0.4, "y": 0.1, "z": 0.9, "tilt_deg": 30}, d1)
    on = frozenset({"posture"})
    specs = {s.name: s for s in tool_specs(d1, None, on)}
    assert specs["move_ee"].parameters["properties"]["tilt_deg"] == {"type": "number", "default": 0.0}
    assert specs["move_ee_pose"].parameters["properties"]["approach_xyz"]["type"] == "array"
    assert "tilt_deg leans the gripper" in specs["move_ee"].description
    assert coerce_arguments("move_ee_pose", {"arm": "left", "x": 0.4, "y": 0.1, "z": 0.9, "approach_xyz": [1, 0, -1],
                                             "closing_xyz": [0, 1, 0]}, d1, on)["approach_xyz"] == [1.0, 0.0, -1.0]


def test_the_posture_paragraph_is_in_the_prompt_of_opted_in_tasks_only(tmp_path):
    published = _session(find_task("core/touch_cube"))
    assert _with_posture(tools_system(published.robot), published) == tools_system(published.robot)
    for mode, words in (("prefer", "result says 'posture: out of band'"), ("require", "refused before anything moves")):
        s = _session(_task(tmp_path, "core/touch_cube", posture=mode))
        text = _with_posture(CodeAgent(None, "x").system(s.robot, s.gripper, s.api.features), s)
        assert "Arm posture: keep each elbow at least 50 mm below its shoulder" in text and words in text
        assert "tilt_deg: float = 0.0" in text


def test_tilt_leans_the_jaws_about_their_closing_axis_away_from_the_shoulder(tmp_path):
    s = _session(_task(tmp_path, "core/touch_cube", posture="prefer"))
    api = s.api
    for arm, y in (("left", 0.20), ("right", -0.20)):
        r = api.move_ee(arm, 0.42, y, 0.86, "down", 0.0, 40.0)
        assert r["error_mm"] < 2 and "posture" in r
        api.kin.set_q(api._q()); rot = api.kin.tcp_pose(arm)[1]
        hand = api.spec.hand_of(arm)
        approach, closing = rot @ np.array(hand.approach_axis), rot @ api.kin._closing_local[hand.name]
        assert math.degrees(math.acos(-approach[2])) == pytest.approx(40.0, abs=1.0)
        assert abs(closing[2]) < 0.02                                    # the jaws stay level
        assert approach[0] > 0                                           # leaning away from the robot
    with pytest.raises(Refused, match="tilt_deg applies to approach"):
        api.move_ee("left", 0.42, 0.2, 0.9, "forward", 0.0, 20.0)
    plain = _session(find_task("core/touch_cube"))
    with pytest.raises(Refused, match="move_ee has no argument tilt_deg"):
        plain.api.move_ee("left", 0.42, 0.2, 0.9, "down", 0.0, 20.0)
    with pytest.raises(Refused, match="unknown function move_ee_pose"):
        plain.api.move_ee_pose("left", 0.42, 0.2, 0.9, [0, 0, -1], [0, 1, 0])


def test_move_ee_pose_takes_any_orientation(tmp_path):
    s = _session(_task(tmp_path, "core/touch_cube", posture="prefer"))
    a = np.array([1.0, 0.3, -1.0])
    r = s.api.move_ee_pose("right", 0.45, -0.15, 0.88, list(a), [0.0, 1.0, 0.0])
    assert r["error_mm"] < 2
    s.api.kin.set_q(s.api._q()); rot = s.api.kin.tcp_pose("right")[1]
    got = rot @ np.array(s.api.spec.hand_of("right").approach_axis)
    assert float(got @ (a / np.linalg.norm(a))) > math.cos(math.radians(1.0))
    with pytest.raises(Refused, match="three numbers"):
        s.api.move_ee_pose("right", 0.45, -0.15, 0.88, [0, 0], [0, 1, 0])


def test_min_lift_follows_the_elbow_floor(tmp_path):
    api = _session(_task(tmp_path, "core/touch_cube", posture="prefer")).api
    lo, hi = api.spec.lift_range
    lifts = [api.min_lift("right", 0.78, t) for t in (0.0, 30.0, 45.0, 60.0)]
    assert all(lo <= v <= hi for v in lifts)
    assert lifts == sorted(lifts, reverse=True) and lifts[0] > lifts[-1]


@pytest.mark.parametrize("task_id", ["core/touch_cube", "core/cube_to_tray"])
def test_the_tilted_reference_programs_pass_through_the_public_api(tmp_path, task_id):
    raw = yaml.safe_load(find_task(task_id).source.read_text())
    task = _task(tmp_path, task_id, posture="prefer", scene={**raw["scene"], "robot": {**raw["scene"]["robot"], "lift": 0.20}})
    r = run_episode(task, 0, ScriptedSubject(), make_backend("mujoco"), RunConfig(out_dir=tmp_path, video=False), tmp_path / "e")
    assert r["success"], r["evidence"]
    assert any(e["kind"] == "api" and e["name"] == "move_ee" and e["arguments"].get("tilt_deg") for e in
               (__import__("json").loads(line) for line in (tmp_path / "e" / "trace.jsonl").read_text().splitlines()))
