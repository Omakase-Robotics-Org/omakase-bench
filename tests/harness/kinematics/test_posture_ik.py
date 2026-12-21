import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from omakase_bench.core.backend import make_backend
from omakase_bench.core.runner import RunConfig, run_episode
from omakase_bench.core.suite import find_task, load_suite
from omakase_bench.core.task import load_task
from omakase_bench.harness.api import Refused
from omakase_bench.harness.kinematics.ik import ik_solver
from omakase_bench.harness.kinematics.model import Kinematics
from omakase_bench.harness.kinematics.posture_ik import PostureSolver
from omakase_bench.harness.session import Session
from omakase_bench.robots.spec import load_robot
from omakase_bench.subjects.scripted import ScriptedSubject


def _task_with(tmp_path: Path, task_id: str, **extra) -> object:
    raw = yaml.safe_load(find_task(task_id).source.read_text())
    raw.update(extra)
    path = tmp_path / f"{task_id.split('/')[-1]}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))      # key order fixes the variables' draws
    return load_task(path)


def _session(task, seed=0):
    backend = make_backend("mujoco")
    episode = task.resolve(seed)
    robot = load_robot(task.robot).with_home(episode.scene.home_pose)
    backend.load(robot, episode.scene)
    backend.reset(episode.scene, seed=seed)
    return Session(episode, backend, robot)


def test_the_posture_solver_finds_an_in_band_forward_pose_and_keeps_a_jaws_down_target():
    kin = Kinematics(load_robot("d1"))
    solver = ik_solver("dls_posture", kin)
    q = kin.spec.default_joint_positions()
    fwd = solver.solve_ik("right", (0.5, -0.15, 0.95), kin.named_rotation("right", "forward", math.radians(90)), q)
    assert fwd.ok and fwd.in_band
    down = kin.named_rotation("right", "down", 0.0)
    res = solver.solve_ik("right", (0.45, -0.15, 0.85), down, q)
    stock = ik_solver("dls", kin).solve_ik("right", (0.45, -0.15, 0.85), down, q)
    # the stock answer swings J2 past the one-sided excursion cap; every answer within it raises the elbow above
    # the shoulder (the other shoulder branch), which the posture block refuses
    assert stock.ok and not solver.within_cap("right", stock.q)
    assert not res.ok


def test_a_require_task_refuses_a_jaws_down_target_and_moves_nothing(tmp_path):
    # the posture solver itself refuses it (J2 cap, elbow above the shoulder) before the band check
    task = _task_with(tmp_path, "core@1/touch_cube", posture="require")
    session = _session(task)
    before = session.backend.joint_positions()
    with pytest.raises(Refused, match=r"cannot reach"):
        session.api.move_ee("right", 0.42, -0.10, 0.85, "down", 0.0)
    after = session.backend.joint_positions()
    assert all(abs(after[j] - before[j]) < 1e-9 for a in session.robot.arms.values() for j in a.joints)


def test_a_prefer_task_moves_and_reports_the_posture(tmp_path):
    task = _task_with(tmp_path, "core@1/touch_cube", posture="prefer")
    session = _session(task)
    out = session.api.move_ee("right", 0.5, -0.15, 0.95, "forward", 90.0)
    assert out["posture"]["in_band"] is True and out["posture"]["elbow_above_shoulder_mm"] <= 0


def test_a_published_task_reports_no_posture_in_api_results():
    session = _session(next(t for t in load_suite("core@1").tasks if t.id == "core/touch_cube"))
    out = session.api.move_ee("right", 0.42, -0.10, 0.85, "down", 0.0)
    assert "posture" not in out and session.posture_mode == "off"


def test_command_joints_holds_an_arm_past_its_coupled_limit_in_a_posture_task(tmp_path):
    task = _task_with(tmp_path, "core@1/touch_cube", posture="prefer")
    session = _session(task)
    notes = session.command_joints({"right_arm_joint6": math.radians(55), "right_arm_joint7": math.radians(45)})
    assert notes == ["right: wrist limit"]
    plain = _session(next(t for t in load_suite("core@1").tasks if t.id == "core/touch_cube"))
    assert plain.command_joints({"right_arm_joint6": math.radians(55), "right_arm_joint7": math.radians(45)}) == []


def test_require_on_a_robot_without_a_posture_block_is_refused_at_load(tmp_path):
    task = _task_with(tmp_path, "core@1/touch_cube", posture="require")
    from omakase_bench.core.task import with_robot
    with pytest.raises(ValueError, match="declares no posture block"):
        _session(with_robot(task, "arm6"))


def _arm6_with_posture(tmp_path: Path) -> Path:
    src = Path(load_robot("arm6").preset_dir)
    d = tmp_path / "arm6_posture"
    shutil.copytree(src, d)
    raw = yaml.safe_load((d / "robot.yaml").read_text())
    raw["arms"]["arm"]["posture"] = {"shoulder": "joint2", "elbow": "joint3", "wrist": "joint5"}
    raw["ik"] = {"solver": "dls_posture"}
    (d / "robot.yaml").write_text(yaml.safe_dump(raw))
    return d


@pytest.mark.parametrize("task_id", ["core/touch_cube", "core/cube_to_tray", "core/press_button"])
def test_arm6_runs_core_with_a_posture_block_and_the_posture_solver(tmp_path, task_id):
    from omakase_bench.core.task import with_robot
    robot_dir = _arm6_with_posture(tmp_path)
    task = with_robot(next(t for t in load_suite("core@1").tasks if t.id == task_id), str(robot_dir))
    res = run_episode(task, 0, ScriptedSubject(), make_backend("mujoco"), RunConfig(out_dir=tmp_path, video=False),
                      tmp_path / "e")
    assert res["success"], res["exit_detail"]
    assert res["posture"]["samples"] > 0 and "in_band_share" in res["posture"]


def test_robot_check_reports_the_posture_checks(tmp_path):
    from omakase_bench.robots.check import check
    lines: list[str] = []
    assert check(load_robot("d1"), echo=lines.append)
    text = "\n".join(lines)
    assert "wrist point rigid to the TCP" in text and "home posture" in text and "in band" in text
    assert "coupled limit of right_arm_joint7 by right_arm_joint6: home within the stop" in text
    # arm6 holds its elbow above the shoulder at home: a posture block with the default band says so
    lines.clear()
    assert not check(load_robot(_arm6_with_posture(tmp_path)), echo=lines.append)
    assert any("home posture" in line and "OUT OF BAND: elbow above shoulder" in line for line in lines)


# --- motion guard in the session ------------------------------------------------------------------------
_INTO_BELLY = {"right_arm_joint1": 53.7, "right_arm_joint2": 141.4, "right_arm_joint3": -131.0,
               "right_arm_joint4": -60.5}


def test_a_posture_task_drops_arm_targets_the_motion_guard_refuses(tmp_path):
    s = _session(_task_with(tmp_path, "core@1/touch_cube", posture="prefer"))
    q0 = s.backend.joint_positions()
    notes = s.command_joints({j: math.radians(v) for j, v in _INTO_BELLY.items()})
    s.advance(0.5)
    q1 = s.backend.joint_positions()
    assert any("guard" in n for n in notes)
    assert max(abs(q1[j] - q0[j]) for j in _INTO_BELLY) < math.radians(1.0)
    assert s.guard.to_json()["refused_ticks"] == 0


def test_a_published_task_only_measures_the_guard(tmp_path):
    s = _session(_task_with(tmp_path, "core@1/touch_cube"))
    s.command_joints({j: math.radians(v) for j, v in _INTO_BELLY.items()})
    s.advance(1.5)
    rec = s.guard.to_json()
    assert rec["refused_ticks"] > 0 and rec["min_body_mm"] < 0
    assert "first_refusal" in rec


def test_the_ready_posture_is_home_with_the_elbow_out_and_the_jaws_down():
    robot = load_robot("d1")
    solver = ik_solver("dls_posture", Kinematics(robot))
    full = {j: h for a in robot.arms.values() for j, h in zip(a.joints, a.home)}
    for arm, sign in (("right", 1.0), ("left", -1.0)):
        a = robot.arms[arm]
        ready = dict(zip(a.joints, solver.ready(arm)))
        home = dict(zip(a.joints, a.home))
        assert math.degrees(ready[f"{arm}_arm_joint2"] - home[f"{arm}_arm_joint2"]) == pytest.approx(-10.0)
        assert math.degrees(ready[f"{arm}_arm_joint7"] - home[f"{arm}_arm_joint7"]) == pytest.approx(60.0 * sign)
        assert robot.motion_guard().check({**full, **ready}).ok


# --- clearance ---------------------------------------------------------------------------------------------------
def _near_the_body(kin, solver, arm, n, lo_m=0.008, hi_m=0.024):
    """``n`` postures of ``arm`` the guard accepts with a clearance in ``[lo_m, hi_m]``, the rest at the default."""
    rng = np.random.default_rng(5)
    q0 = kin.spec.default_joint_positions()
    joints = kin.spec.arms[arm].joints
    lo = np.array([kin._range[j][0] for j in joints])
    hi = np.array([kin._range[j][1] for j in joints])
    out = []
    for _ in range(50000):
        q = np.clip(np.array(kin.spec.arms[arm].home) + rng.normal(0.0, 0.6, 7), lo, hi)
        if not solver.refusal(arm, q, q0) and lo_m <= solver.clearance(arm, q, q0) <= hi_m:
            out.append(q)
            if len(out) == n:
                return out
    raise AssertionError("too few postures near the body")


def test_the_clearance_mode_is_hard_by_default_and_validated():
    kin = Kinematics(load_robot("d1"))
    assert ik_solver("dls_posture", kin).clearance_mode == "hard"
    from omakase_bench.harness.kinematics.posture_ik import PostureSolver
    with pytest.raises(ValueError, match="clearance_mode"):
        PostureSolver(kin, clearance_mode="nope")


def test_hard_selection_takes_the_least_cost_candidate_with_enough_clearance_else_the_clearest():
    from omakase_bench.harness.kinematics.posture_ik import PostureSolver
    kin = Kinematics(load_robot("d1"))
    s = PostureSolver(kin)
    cheap, mid, far = np.zeros(7), np.ones(7), np.full(7, 2.0)
    cands = [(1.0, cheap, 0.0, 0.0), (2.0, mid, 0.0, 0.0), (3.0, far, 0.0, 0.0)]
    for table, want in (({0.0: 0.010, 1.0: 0.030, 2.0: 0.050}, mid), ({0.0: 0.010, 1.0: 0.015, 2.0: 0.012}, mid)):
        s.clearance = lambda arm, q, cur, t=table: t[float(q[0])]
        assert s._pick("right", cands, {})[0] is want
    s.clearance_mode = "off"
    assert s._pick("right", cands, {})[0] is cheap
    s.clearance_mode = "soft"
    s.clearance = lambda arm, q, cur: 0.005 if q[0] == 0.0 else 0.040
    assert s._pick("right", cands, {})[0] is mid


def test_continuation_steps_near_the_body_keep_the_hand_and_never_end_closer_than_without_the_term():
    from omakase_bench.harness.kinematics.posture_ik import PostureSolver
    kin = Kinematics(load_robot("d1"))
    on, off = PostureSolver(kin), PostureSolver(kin, clearance_mode="off")
    arm = "left"
    q0 = kin.spec.default_joint_positions()
    joints = kin.spec.arms[arm].joints
    gained = []
    for q in _near_the_body(kin, on, arm, 12):
        start = {**q0, **dict(zip(joints, q))}
        kin.set_q(start)
        p, r = kin.tcp_pose(arm)
        a = on.solve_ik(arm, p, r, start, restarts=0)
        b = off.solve_ik(arm, p, r, start, restarts=0)
        assert a.ok is b.ok
        if not a.ok:
            continue
        kin.set_q({**start, **dict(zip(joints, a.q))})
        assert np.linalg.norm(kin.tcp_pose(arm)[0] - p) < 0.004
        assert np.max(np.abs(np.array(a.q) - q)) < math.radians(5.0)
        ca, cb = on.clearance(arm, a.q, start), on.clearance(arm, b.q, start)
        assert ca >= cb - 1e-9
        gained.append(ca - cb)
    assert max(gained) > 0.001


def test_clip_to_cap_raises_only_a_shoulder_below_the_cap():
    kin = Kinematics(load_robot("d1"))
    solver = ik_solver("dls_posture", kin)
    home = np.array(kin.spec.arms["right"].home)
    low, high = home.copy(), home.copy()
    low[1], high[1] = math.radians(20.0), math.radians(110.0)
    floor = home[1] - math.radians(27.4 + 28.0)
    assert solver.clip_to_cap("right", low)[1] == pytest.approx(floor)
    assert np.array_equal(solver.clip_to_cap("right", high), high)
    assert np.array_equal(np.delete(solver.clip_to_cap("right", low), 1), np.delete(low, 1))


def test_rejoin_refuses_a_full_solve_that_moves_a_joint_further_than_rejoin_step():
    kin = Kinematics(load_robot("d1"))
    solver = ik_solver("dls_posture", kin)
    q = kin.spec.default_joint_positions()
    down = kin.named_rotation("right", "forward", math.radians(90))
    full = solver.solve_ik("right", (0.5, -0.15, 0.95), down, q)
    now = np.array([q[j] for j in kin.spec.arms["right"].joints])
    assert full.ok and np.max(np.abs(np.array(full.q) - now)) > solver.rejoin_step
    assert not solver.rejoin("right", (0.5, -0.15, 0.95), down, q).ok
    solver.rejoin_step = math.pi * 2
    assert solver.rejoin("right", (0.5, -0.15, 0.95), down, q).ok


def test_no_posture_answer_puts_the_elbow_above_the_shoulder():
    kin = Kinematics(load_robot("d1"))
    solver = ik_solver("dls_posture", kin)
    q = kin.spec.default_joint_positions()
    rng = np.random.default_rng(0)
    for _ in range(12):
        p = (rng.uniform(0.3, 0.55), rng.uniform(-0.35, 0.05), rng.uniform(0.8, 1.1))
        res = solver.solve_ik("right", p, kin.named_rotation("right", "forward", math.radians(90)), q)
        if res.ok:
            assert res.posture.h_e <= 0.0


def test_another_start_pose_keeps_the_working_posture():
    preset = load_robot("d1")
    moved = preset.with_home("side_idle").with_home("elbows_out_idle")
    a, b = (PostureSolver(Kinematics(s), coupled=True, ready="flared_ready") for s in (preset, moved))
    assert moved.arms["left"].home != preset.arms["left"].home
    for arm in preset.arms:
        np.testing.assert_allclose(a.ready(arm), b.ready(arm))
        q = np.zeros(7)
        assert a.excursion(arm, q) == pytest.approx(b.excursion(arm, q))


def test_a_position_only_answer_keeps_the_elbow_rule_and_the_cap():
    kin = Kinematics(load_robot("d1"))
    solver, q = ik_solver("dls_posture", kin), {**kin.spec.default_joint_positions(), "lift_joint": 0.30}
    high = ik_solver("dls", kin).solve_ik("right", (0.45, -0.35, 1.8), None, q)
    assert high.ok and solver.refusal("right", high.q, q)
    assert not solver.solve_ik("right", (0.45, -0.35, 1.8), None, q).ok


def test_the_near_solve_past_the_cap_keeps_the_tolerances(monkeypatch):
    solver = ik_solver("dls_posture", Kinematics(load_robot("d1")))
    q, asked = solver.kin.spec.default_joint_positions(), {}
    monkeypatch.setattr(solver, "within_cap", lambda arm, q: False)
    monkeypatch.setattr(solver, "solve_ik", lambda *a, **k: asked.update(k))
    solver.kin.set_q(q)
    pos, rot = solver.kin.tcp_pose("right")
    solver.solve_ik_near("right", pos, rot, q, pos_tol=1e-3, ang_tol=1e-2, tries=2)
    assert asked == {"pos_tol": 1e-3, "ang_tol": 1e-2}


def test_joint_commands_of_a_posture_task_keep_the_elbow_below_the_shoulder():
    session = _session(find_task("core@2/touch_cube"))
    joints = session.robot.arms["right"].joints
    q = session.backend.joint_positions()
    up = {**{j: q[j] for j in joints}, joints[1]: math.radians(-20.0)}
    assert session.api.ik.elbow_above("right", {**q, **up}) > 0.05
    notes = session.command_joints(up)
    assert len(notes) == 1 and "above the shoulder" in notes[0]
    session.advance(0.5)
    now = session.backend.joint_positions()
    assert max(abs(now[j] - q[j]) for j in joints) < math.radians(1.0)
    plain = _session(find_task("core@1/touch_cube"))
    assert plain.command_joints(up) == []


def test_a_raised_elbow_may_come_down(monkeypatch):
    session = _session(find_task("core@2/touch_cube"))
    joints = session.robot.arms["right"].joints
    q = session.backend.joint_positions()
    # measured joints with the elbow raised, commanded back to where the arm really is
    monkeypatch.setattr(session.backend, "joint_positions", lambda: {**q, joints[1]: math.radians(-20.0)})
    assert not any("above the shoulder" in n for n in session.command_joints({j: q[j] for j in joints}))
