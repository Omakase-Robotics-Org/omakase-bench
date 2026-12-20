"""The D1 motion guard: its kinematics agree with the bench's model, and it accepts home and refuses a known
arm-into-body posture."""
from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from omakase_bench.core.backend import make_backend
from omakase_bench.core.suite import load_suite
from omakase_bench.core.task import load_task
from omakase_bench.robots.d1.guard.guard import MotionGuard
from omakase_bench.robots.guard import load_guard
from omakase_bench.robots.spec import load_robot


@pytest.fixture(scope="module")
def d1():
    return load_robot("d1")


def _home(robot) -> dict[str, float]:
    return {j: h for a in robot.arms.values() for j, h in zip(a.joints, a.home)}


def test_guard_fk_matches_bench_model(d1):
    task = load_task(load_suite("core@1").path / "touch_cube.yaml")
    ep = task.resolve(0)
    b = make_backend("mujoco")
    b.load(d1, ep.scene)
    b.reset(ep.scene, seed=0)
    m, d = b.model, b.data
    g = MotionGuard()
    rng = np.random.default_rng(0)
    torso = m.body("torso_link").id
    for _ in range(10):
        q = {}
        for side, arm in (("A", "left"), ("B", "right")):
            q[side] = [rng.uniform(lo * 0.8, hi * 0.8) for lo, hi in g.limits_deg[side]]
            for i, v in enumerate(q[side]):
                d.qpos[m.jnt_qposadr[m.joint(f"{arm}_arm_joint{i + 1}").id]] = math.radians(v)
        mujoco.mj_kinematics(m, d)
        rt, pt = d.xmat[torso].reshape(3, 3), d.xpos[torso]
        for side, arm in (("A", "left"), ("B", "right")):
            _, tfs = g._arm_capsules(side, q[side])
            for k in range(1, 8):
                link = f"{arm}_arm_link{k}"
                bench = rt.T @ (d.xpos[m.body(link).id] - pt)
                assert np.linalg.norm(bench - np.array(tfs[link].t)) < 1e-5
    for side, arm in (("A", "left"), ("B", "right")):
        for i, (lo, hi) in enumerate(g.limits_deg[side]):
            r = m.jnt_range[m.joint(f"{arm}_arm_joint{i + 1}").id]
            assert math.isclose(lo, math.degrees(r[0]), abs_tol=0.01)
            assert math.isclose(hi, math.degrees(r[1]), abs_tol=0.01)


def test_home_is_clear(d1):
    c = d1.motion_guard().check(_home(d1))
    assert c.ok
    assert c.body > 0.040 and c.arm_arm > 0.2


def test_arm_into_torso_is_refused(d1):
    q = _home(d1)
    # the upper arm pressed in against the belly
    for k, deg in zip((1, 2, 3, 4), (53.7, 141.4, -131.0, -60.5)):
        q[f"right_arm_joint{k}"] = math.radians(deg)
    c = d1.motion_guard().check(q, arms=("right",))
    assert not c.ok
    assert c.body < 0.0
    assert "torso_belly" in c.violations[0]


def test_load_guard_by_name():
    g = load_guard("d1.guard")
    assert hasattr(g, "check")
