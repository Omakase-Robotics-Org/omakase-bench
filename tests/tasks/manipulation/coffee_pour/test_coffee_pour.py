"""manip/coffee_pour: the pour judge on synthetic trajectories, the cell, the reference solution, the ee
interface end to end."""
import math
from dataclasses import replace

import numpy as np
import pytest

from omakase_bench.backends.mujoco.backend import MujocoBackend
from omakase_bench.core.backend import ObjectState, OracleSnapshot
from omakase_bench.core.runner import RunConfig, run
from omakase_bench.core.suite import _code_refs, find_task
from omakase_bench.core.task import robot_for
from omakase_bench.harness.session import RunBudget
from omakase_bench.models.base import Capabilities, Reply, Usage
from omakase_bench.objects.vessels import Cup, Jug, tilt_deg, to_world
from omakase_bench.subjects import build_subject
from omakase_bench.subjects.ee_agent import EEAgent
from omakase_bench.tasks import package_for
from omakase_bench.tasks.manipulation.coffee_pour import pour_line, reference_plan, waypoint_row
from omakase_bench.tasks.manipulation.coffee_pour.judge import PourMonitor

TASK = "manip/coffee_pour"
JUG = (0.0625, 0.133, 0.042, 0.013, 0.013)
CUP = (0.045, 0.092, 0.030)
TOP = 0.74
PARAMS = {"judge": {"lift_m": 0.030, "pour_tilt_deg": 36, "pour_seconds": 1.0, "upright_deg": 15,
                    "cup_tilt_deg": 15, "cup_move_m": 0.030}}


# --- synthetic trajectories ----------------------------------------------------------------------

def _quat(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    h = math.radians(deg) / 2
    return (math.cos(h), *(axis * math.sin(h)))


SERVER0 = np.array([0.45, -0.25, TOP + JUG[1] / 2])
CUP0 = np.array([0.62, -0.13, TOP + CUP[1] / 2])
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
PINCH = {("server.handle", "right_pad0"), ("server.handle", "right_pad1"), ("server", "right_pad0"),
         ("server", "right_pad1"), ("server", "right_hand"), ("server.handle", "right_hand")}


class Trajectory:
    """Feeds a PourMonitor snapshots at 50 Hz; contacts seen so far accumulate into contacts_ever."""

    def __init__(self, cup=CUP0):
        self.cup0 = np.asarray(cup, float)
        self.monitor = PourMonitor({}, PARAMS)
        self.t = 0.0
        self.ever: set = set()

    def tick(self, seconds=0.02, server=SERVER0, quat=UPRIGHT, cup=CUP0, cup_quat=UPRIGHT, contacts=(),
             speed=0.0):
        contacts = frozenset(contacts)
        n = max(1, int(round(seconds / 0.02)))
        for _ in range(n):
            self.t += 0.02
            self.ever |= contacts
            objects = {
                "server": ObjectState("server", "object", "coffee server", tuple(server), tuple(quat), JUG,
                                      (0.0, 0.0, -speed)),
                "cup": ObjectState("cup", "object", "paper cup", tuple(cup), tuple(cup_quat), CUP),
                "table": ObjectState("table", "fixture", "table", (0.63, 0.0, 0.37), UPRIGHT, (0.6, 1.0, 0.74)),
            }
            self.monitor.observe(OracleSnapshot(
                time=self.t, objects=objects, articulated={}, base=(0, 0, 0), base_footprint=(0, 0), tcp={},
                gripper_opening={}, contacts=contacts, contacts_ever=frozenset(self.ever), held_by={},
                initial={"server": tuple(SERVER0), "cup": tuple(self.cup0)}, regions={}))
        return self


def _pour_pose(tilt=50.0, over=True):
    """A server pose tilted ``tilt`` deg about the axis across its handle, the spout lip over the cup's rim
    (or 80 mm beside it), and the cup position that goes with it."""
    jug = Jug.of(JUG)
    quat = _quat((0, 1, 0), tilt)                 # the spout (+x) goes down
    centre = SERVER0 + [0.0, 0.0, 0.10]
    lip = to_world(centre, quat, jug.spout_lip())
    cup = np.array([lip[0] + 0.02 + (0.0 if over else 0.08), lip[1], CUP0[2]])
    return centre, quat, cup


def _until_lifted(tr: Trajectory, cup=CUP0):
    tr.tick(0.5, cup=cup)
    tr.tick(0.3, cup=cup, contacts=PINCH | {("server", "table")})
    return tr.tick(0.3, server=SERVER0 + [0, 0, 0.05], cup=cup, contacts=PINCH)


def _full(pour_seconds=1.3, tilt=50.0, over=True, cup_quat=UPRIGHT, extra_ever=()):
    centre, quat, cup = _pour_pose(tilt, over)
    tr = _until_lifted(Trajectory(cup), cup)
    tr.tick(pour_seconds, server=centre, quat=quat, cup=cup, cup_quat=cup_quat, contacts=PINCH | set(extra_ever))
    tr.tick(0.5, server=SERVER0 + [0, 0, 0.05], cup=cup, contacts=PINCH)
    return tr.tick(0.3, server=SERVER0, cup=cup, contacts=PINCH | {("server", "table"), ("server.body", "table")})


def test_a_handle_grasp_lift_pour_and_set_down_succeeds_stage_by_stage():
    m = _full().monitor
    assert m.verdict("success").ok, m.summary()
    assert [m.verdict(s).ok for s in ("grasp", "lift", "pour", "set_down", "cup_ok")] == [True] * 5
    assert m.reached["grasp"] < m.reached["lift"] < m.reached["pour"] < m.reached["set_down"]


def test_a_grasp_on_the_glass_body_fails():
    body = {("server.body", "right_pad0"), ("server.body", "right_pad1"), ("server.body", "right_hand"),
            ("server", "right_pad0"), ("server", "right_pad1"), ("server", "right_hand")}
    centre, quat, cup = _pour_pose()
    tr = Trajectory(cup).tick(0.5, cup=cup)
    tr.tick(0.3, cup=cup, contacts=body)
    tr.tick(0.3, server=SERVER0 + [0, 0, 0.05], cup=cup, contacts=body)
    tr.tick(1.3, server=centre, quat=quat, cup=cup, contacts=body)
    tr.tick(0.3, server=SERVER0, cup=cup, contacts=body | {("server", "table")})
    m = tr.monitor
    assert not m.verdict("success").ok and not m.verdict("grasp").ok and not m.verdict("body_contact").ok
    assert "touched the server off its handle" in m.summary()


def test_touching_the_body_after_a_handle_grasp_also_fails():
    m = _full(extra_ever={("server.body", "right_hand")}).monitor
    assert m.verdict("pour").ok and not m.verdict("success").ok and not m.verdict("body_contact").ok


def test_a_knocked_cup_fails_whatever_else_was_done():
    m = _full(cup_quat=_quat((1, 0, 0), 30)).monitor
    assert all(m.verdict(s).ok for s in ("grasp", "lift", "pour", "set_down"))
    assert not m.verdict("cup_ok").ok and not m.verdict("success").ok
    assert "cup tilted 30 deg" in m.summary()


def test_a_cup_pushed_more_than_30_mm_fails():
    centre, quat, cup = _pour_pose()
    tr = _until_lifted(Trajectory(cup), cup)
    tr.tick(0.1, cup=cup + [0.04, 0, 0], contacts=PINCH, server=SERVER0 + [0, 0, 0.05])
    assert not tr.monitor.verdict("cup_ok").ok


@pytest.mark.parametrize("kw, why", [({"pour_seconds": 0.6}, "too short"), ({"tilt": 30.0}, "too shallow"),
                                     ({"over": False}, "beside the cup")])
def test_a_pour_that_is_too_short_too_shallow_or_beside_the_cup_does_not_count(kw, why):
    m = _full(**kw).monitor
    assert m.verdict("lift").ok and not m.verdict("pour").ok and not m.verdict("success").ok, why
    assert not m.verdict("set_down").ok           # stages count in order


def test_a_pour_before_the_lift_does_not_count():
    centre, quat, cup = _pour_pose()
    tr = Trajectory(cup).tick(0.5, cup=cup)
    # pinched and tilted over the cup, but the handle was never pinched while the server was lifted 30 mm
    tr.tick(1.5, server=SERVER0 + [0, 0, 0.02], quat=quat, cup=cup, contacts=PINCH)
    m = tr.monitor
    assert m.verdict("grasp").ok and not m.verdict("lift").ok and not m.verdict("pour").ok


def test_a_dropped_server_fails():
    centre, quat, cup = _pour_pose()
    tr = _until_lifted(Trajectory(cup), cup)
    tr.tick(0.1, server=SERVER0 + [0, 0, 0.08], cup=cup, speed=1.0)       # no contact: falling
    tr.tick(0.3, server=SERVER0, cup=cup, contacts={("server", "table")})
    m = tr.monitor
    assert not m.verdict("dropped").ok and not m.verdict("success").ok


def test_a_server_tipped_over_on_the_table_fails():
    tr = _until_lifted(Trajectory())
    tr.tick(0.2, server=SERVER0, quat=_quat((0, 1, 0), 90), contacts={("server", "table")})
    assert not tr.monitor.verdict("dropped").ok


def test_set_down_needs_the_server_upright_and_resting_on_the_table():
    centre, quat, cup = _pour_pose()
    tr = _until_lifted(Trajectory(cup), cup)
    tr.tick(1.3, server=centre, quat=quat, cup=cup, contacts=PINCH)
    tr.tick(0.3, server=SERVER0 + [0, 0, 0.004], quat=_quat((0, 1, 0), 20), cup=cup, contacts=PINCH | {("server", "table")})
    assert not tr.monitor.verdict("set_down").ok                         # tilted 20 deg
    tr.tick(0.3, server=SERVER0 + [0, 0, 0.02], cup=cup, contacts=PINCH)
    assert not tr.monitor.verdict("set_down").ok                         # held 20 mm above the table
    tr.tick(0.3, server=SERVER0, cup=cup, contacts=PINCH | {("server", "table")})
    assert tr.monitor.verdict("set_down").ok and tr.monitor.verdict("success").ok


def test_unknown_checks_are_refused():
    with pytest.raises(ValueError, match="unknown coffee_pour check"):
        PourMonitor({}, PARAMS).verdict("spilled")


# --- the cell ----------------------------------------------------------------------------------------

def test_the_official_layouts_are_reachable_and_the_prompt_states_no_positions():
    task = find_task(TASK)
    assert task.status == "draft" and task.interfaces == frozenset({"ee", "scripted"})
    params = task.raw["params"]
    for seed in range(10):
        ep = task.resolve(seed)
        v = ep.values
        assert params["spout_deg"][0] <= v["spout_deg"] <= params["spout_deg"][1]
        server = ep.scene.element("server")
        cup = ep.scene.element("cup")
        assert server.type == "jug" and cup.type == "cup" and server.mass == pytest.approx(0.97)
        assert math.dist(server.pos[:2], cup.pos[:2]) >= 0.18 - 1e-9
        for value in (*server.pos[:2], *cup.pos[:2]):
            assert f"{round(value * 1000)}" not in v["layout"]
    assert "Positions are not given" in task.resolve(0).values["layout"]


def test_the_jug_reports_contacts_per_part():
    task = find_task(TASK)
    ep = task.resolve(0)
    backend = MujocoBackend()
    backend.load(robot_for(task, ep.scene), ep.scene)
    backend.reset(ep.scene, seed=0)
    snap = backend.oracle()
    assert ("server", "table") in snap.contacts and ("server.body", "table") in snap.contacts
    assert ("cup", "table") in snap.contacts and ("cup.body", "table") in snap.contacts
    assert tilt_deg(snap.objects["server"].quat) < 1.0
    names = {backend.model.geom(g).name for g in range(backend.model.ngeom)}
    assert {"server.body", "server.handle", "server.handle.1", "server.spout", "cup.body"} <= names


def test_a_suite_that_freezes_the_task_hashes_its_monitor_code():
    refs = _code_refs(find_task(TASK).raw)
    assert {"omakase_bench.tasks.manipulation.coffee_pour.scene", "omakase_bench.tasks.manipulation.coffee_pour.judge",
            "omakase_bench.core.monitor"} <= refs


# --- end to end -----------------------------------------------------------------------------------------

def _run(tmp_path, subject, seeds, task=None):
    cfg = RunConfig(out_dir=tmp_path, video=False, run_budget=RunBudget(None, None))
    return run([subject], [task or find_task(TASK)], list(seeds), cfg, progress=lambda s: None)["episodes"]


def test_the_reference_solution_pours_on_the_official_layouts(tmp_path):
    assert package_for(TASK).name == "manipulation/coffee_pour"
    episodes = _run(tmp_path, build_subject("scripted/oracle"), range(10))
    ok = [e for e in episodes if e["success"]]
    assert len(ok) >= 9, [e["evidence"] for e in episodes]
    assert all({g["name"]: g["ok"] for g in e["subgoals"]} == {"grasp": True, "lift": True, "pour": True,
                                                               "set_down": True, "cup_ok": True} for e in ok)


def test_the_reference_solution_pours_into_the_small_cup(tmp_path):
    task = find_task(TASK)
    raw = {**task.raw, "params": {**task.raw["params"], "cup": "small"}}
    episode = _run(tmp_path, build_subject("scripted/oracle"), (0,), replace(task, raw=raw))[0]
    assert episode["success"], episode["evidence"]
    assert episode["variation"]["cup"] == "small"
    assert Cup.of(raw["params"]["cups"]["small"]).rim_radius == pytest.approx(0.035)


class _Rows:
    """Stands in for a model on the ee interface: sends the reference plan, rows to the handle and over the cup
    (each repeated until the fingertips are there), one pour line, rows to set the server down."""
    capabilities = Capabilities()
    name = "fake/model"

    def __init__(self):
        self.agent, self.todo, self.requests, self.sent = None, None, [], 0

    def respond(self, request):
        self.requests.append(request)
        usage = Usage(input_tokens=10, output_tokens=5, usd=0.001)
        controller, session = self.agent.controller, self.agent.session
        if self.todo is None:
            plan = reference_plan(session)
            self.todo = [[wp, wp.hold_steps] for wp in plan.before] + [[plan.pour, 0]] + \
                        [[wp, wp.hold_steps] for wp in plan.after]
        item, hold = self.todo[0]
        if item is not None and not hasattr(item, "name"):          # the pour: one line, once
            self.todo.pop(0)
            self.sent = 0
            return Reply(text=pour_line(controller, "right", item), usage=usage)
        row = waypoint_row(controller, "right", item)
        if self.sent and (controller.arrived(row, 0.006, 3.0) or self.sent >= 3):
            if hold > 0:
                self.todo[0][1] -= 1
            elif len(self.todo) > 1:
                self.todo.pop(0)
                self.sent = 0
                return self.respond(request)
        self.sent += 1
        from omakase_bench.harness.ee_control import format_row
        return Reply(text="a: " + format_row(row, controller.arms), usage=usage)


def test_a_model_sending_the_reference_rows_and_one_pour_line_pours_through_the_ee_interface(tmp_path):
    model = _Rows()
    agent = EEAgent(model, "fake/model")
    model.agent = agent
    episode = _run(tmp_path, agent, (1,))[0]
    assert episode["success"] and episode["exit_reason"] == "success", episode["evidence"]
    prefix = (tmp_path / episode["artifacts"]["prompt_prefix"]).read_text()
    assert "Tilted grasps" in prefix and "up to 90 deg" in prefix and "coffee server" in prefix
    assert "Pour: instead of an action row" in prefix and "Pour coffee into the paper cup with the right arm" in prefix
    x, y = episode["variation"]["server_xy"]
    assert f"{round(x * 1000)}" not in prefix and f"{round(y * 1000)}" not in prefix
    trace = (tmp_path / episode["artifacts"]["trace"]).read_text()
    assert trace.count('"name": "ee_pour"') == 1        # the pour ran as one call


def test_the_pour_is_planned_whole_and_refused_without_moving_when_part_of_it_is_unreachable():
    task = find_task(TASK)
    ep = task.resolve(0)
    robot = robot_for(task, ep.scene)
    backend = MujocoBackend()
    backend.load(robot, ep.scene)
    backend.reset(ep.scene, seed=0)
    from omakase_bench.harness.ee_control import EEController
    from omakase_bench.harness.session import Session
    session = Session(ep, backend, robot)
    c = EEController(session)
    c.max_tilt_deg = 90
    before = backend.joint_positions()
    out = c.tilt_and_return("right", (1500, -200, 900), 40, 2.0)     # 1.5 m out: no solution
    assert "refused" in out and "nothing moved" in out
    assert backend.joint_positions() == before and backend.sim_time() == pytest.approx(session.backend.sim_time())
    assert "refused, the hold" in c.tilt_and_return("right", (400, -200, 900), 40, 9.0)
    assert "refused, the tilt" in c.tilt_and_return("right", (400, -200, 900), 120, 1.0)
