"""The posture planner and follower of the ee reference programs."""
import numpy as np

from omakase_bench.core.backend import make_backend
from omakase_bench.core.suite import load_suite
from omakase_bench.harness.session import Session
from omakase_bench.robots.spec import load_robot
from omakase_bench.subjects import scripted_ee as ee


def _controller(ref, name):
    task = next(t for t in load_suite(ref).tasks if t.id == name)
    backend, episode, robot = make_backend("mujoco"), task.resolve(0), load_robot(task.robot)
    backend.load(robot, episode.scene)
    backend.reset(episode.scene, seed=0)
    return ee.make_controller(Session(episode, backend, robot))


def test_the_open_hand_is_checked_against_neighbours_and_tray_walls():
    c = _controller("manip@2", "manip/sort")
    boxes, walls = ee._hand_boxes(c, "left"), ee._tray_walls(c.session)
    tip, none = np.array([0.40, 0.10, 0.80]), np.zeros((0, 3))
    post = lambda dy: [("post", np.array([0.40, 0.10 + dy, 0.79]), 0.0, (0.015, 0.06))]
    clear = lambda objects, w=none, at=tip: ee._hand_clear(c, "left", 0.0, 0.0, at, objects, set(), boxes, w)
    assert clear([]) and clear(post(0.10)) and not clear(post(0.045))
    trays = [f for f in c.session.episode.scene.fixtures if f.type == "tray"]
    assert trays and len(walls)
    centre, half = np.array(trays[0].pos), trays[0].size[1] / 2
    assert clear([], walls, centre + [0, 0, 0.03])
    assert not clear([], walls, centre + [0, half - 0.04, 0.0])
    # a pad that overlaps the wall's inner face and stops short of its outer one
    assert not clear([], walls, centre + [0, 0.020, 0.010])


def test_a_held_object_that_stands_early_is_released():
    class Controller:
        arms, max_tilt_deg, z = ("left",), 0.0, 0.82

        def tip_pose(self, arm):
            return np.array([0.4, 0.2, self.z]), 0.0

    release = np.array([0.4, 0.2, 0.806])
    wps = lambda: [["left", release, 0.0, 1, 0, 0.004], ["left", release, 0.0, 0, 1, 0.004]]
    f = ee.Follower(Controller(), [])
    f.wps, f.release_at_rest = wps(), True
    rows = [f.row() for _ in range(4)]
    assert len(f.wps) == 1 and rows[0] != rows[-1]
    aside = ee.Follower(Controller(), [])
    aside.wps, aside.release_at_rest = [[w[0], w[1] + [0.04, 0, 0], *w[2:]] for w in wps()], True
    assert len({aside.row() for _ in range(8)}) == 1 and len(aside.wps) == 2
    held = ee.Follower(Controller(), [])
    held.wps = wps()
    assert len({held.row() for _ in range(8)}) == 1 and len(held.wps) == 2


def test_a_require_task_plans_no_waypoint_outside_the_band(monkeypatch):
    from omakase_bench.subjects import scripted
    c = _controller("core@2", "core/touch_cube")
    api = c.session.api
    got = scripted._assess(api, "right", [(0.43, -0.13, 0.80)], 90.0, 30.0)
    assert got is not None and got[0] == 1
    monkeypatch.setattr(api, "posture_mode", "require")
    assert scripted._assess(api, "right", [(0.43, -0.13, 0.80)], 90.0, 30.0) is None
