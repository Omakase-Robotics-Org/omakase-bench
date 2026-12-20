import math
from pathlib import Path

import numpy as np
import pytest

from omakase_bench.harness.kinematics.posture import (PostureBand, coupled_excess_deg, elbow_floor, elbow_target,
                                                      in_band, posture_metrics, project_coupled, violations)

LEFT, RIGHT = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
BAND = PostureBand()


def _arm(outboard, h_e=-0.20, lat=0.05, wrist=(0.40, 0.0, -0.30)):
    """Shoulder at the origin, wrist ``wrist`` (y mirrored to the arm's side), elbow at height ``h_e`` and
    ``lat`` outboard, halfway along x."""
    side = outboard[1]
    S = np.zeros(3)
    W = np.array([wrist[0], side * wrist[1], wrist[2]])
    E = np.array([wrist[0] / 2, side * lat, h_e])
    return S, E, W


@pytest.mark.parametrize("outboard", [LEFT, RIGHT])
def test_a_low_elbow_is_in_band_on_either_side(outboard):
    m = posture_metrics(*_arm(outboard), outboard)
    assert m.h_e == pytest.approx(-0.20)
    assert m.lat == pytest.approx(0.05)
    assert 0 < m.psi_deg < 75          # outboard of the plane below the shoulder-wrist line
    assert in_band(m, BAND)


@pytest.mark.parametrize("outboard", [LEFT, RIGHT])
def test_elbow_height_edge(outboard):
    def height(h):
        return [v for v in violations(posture_metrics(*_arm(outboard, h_e=h), outboard), BAND) if v.startswith("elbow")
                and "board" not in v]
    assert height(-0.051) == []
    assert "too high" in height(-0.049)[0]
    assert height(0.02) == ["elbow above shoulder"]


def test_a_tall_target_lets_the_elbow_rise_to_the_middle_of_shoulder_and_wrist():
    S, _, W = _arm(LEFT, wrist=(0.40, 0.0, 0.30))
    for h, ok in ((0.149, True), (0.151, False)):
        m = posture_metrics(S, np.array([0.20, 0.05, h]), W, LEFT)
        assert ("elbow above shoulder" not in violations(m, BAND)) is ok
    # the same elbow height with the wrist below the shoulder is out of band
    m = posture_metrics(S, np.array([0.20, 0.05, 0.149]), np.array([0.40, 0.0, -0.30]), LEFT)
    assert "elbow above shoulder" in violations(m, BAND)


@pytest.mark.parametrize("outboard", [LEFT, RIGHT])
def test_lateral_edges(outboard):
    S = np.zeros(3)
    W = np.array([0.0, 0.0, -0.45])
    for lat, ok in ((-0.029, True), (-0.031, False), (0.249, True), (0.251, False)):
        E = np.array([0.2, outboard[1] * lat, -0.2])
        m = posture_metrics(S, E, W, outboard)
        assert (BAND.lateral_m[0] <= m.lat <= BAND.lateral_m[1]) is ok
        assert any("of the shoulder" in v for v in violations(m, BAND)) is (not ok)


@pytest.mark.parametrize("outboard", [LEFT, RIGHT])
def test_swivel_edges_follow_the_elbow_target(outboard):
    S = np.zeros(3)
    W = np.array([0.35, outboard[1] * 0.05, -0.30])
    for psi, ok in ((-14.0, True), (-16.0, False), (74.0, True), (76.0, False)):
        E = elbow_target(S, W, 0.2646, 0.2646, psi, outboard)
        assert np.linalg.norm(E - S) == pytest.approx(0.2646, abs=1e-9)
        assert np.linalg.norm(W - E) == pytest.approx(0.2646, abs=1e-9)
        m = posture_metrics(S, E, W, outboard)
        assert m.psi_deg == pytest.approx(psi, abs=1e-6)
        assert any(v.startswith("swivel") for v in violations(m, BAND)) is (not ok)


def test_elbow_floor_matches_the_closed_form_of_the_design():
    # c(alpha) = 0.2475 cos(alpha) + 0.2646 cos(alpha + gamma), gamma 80 deg at the stop, 60 with 20 deg margin
    assert elbow_floor(0, 0.2475, 0.2646, 80, 0) == pytest.approx(0.29, abs=0.005)
    assert elbow_floor(0, 0.2475, 0.2646, 80, 20) == pytest.approx(0.38, abs=0.005)
    assert elbow_floor(45, 0.2475, 0.2646, 80, 20) == pytest.approx(0.11, abs=0.005)
    assert elbow_floor(90, 0.2475, 0.2646, 80, 0) < 0


def test_coupled_limit_table_and_projection():
    table = [[0, 90], [30, 65], [55, 39], [60, 33.8]]
    assert coupled_excess_deg(table, math.radians(30), math.radians(64)) < 0
    assert coupled_excess_deg(table, math.radians(-30), math.radians(-66)) == pytest.approx(1.0)
    assert coupled_excess_deg(table, math.radians(30), math.radians(60), margin_deg=10) == pytest.approx(5.0)
    assert math.degrees(project_coupled(table, math.radians(55), math.radians(-80), 10)) == pytest.approx(-29.0)


def test_d1_home_is_in_band_and_its_geometry_is_measured():
    from omakase_bench.harness.kinematics.model import Kinematics
    from omakase_bench.harness.kinematics.posture_ik import PostureFrames
    from omakase_bench.robots.spec import load_robot
    spec = load_robot("d1")
    frames = PostureFrames(Kinematics(spec))
    for arm in ("left", "right"):
        m = frames.metrics(arm, dict(zip(spec.arms[arm].joints, spec.arms[arm].home)))
        assert m.h_e == pytest.approx(-0.220, abs=0.001)
        assert m.lat == pytest.approx(0.013, abs=0.001)
        assert m.psi_deg == pytest.approx(9.3, abs=0.1)
        assert in_band(m, frames.band[arm])
        upper, fore, wrist, _ = frames._lengths[arm]
        assert upper == pytest.approx(0.2646, abs=1e-3) and fore == pytest.approx(0.2646, abs=1e-3)
        assert wrist == pytest.approx(0.2475, abs=1e-3)


def test_posture_and_coupled_limit_blocks_are_validated(tmp_path):
    import shutil

    import yaml

    from omakase_bench.robots.spec import load_robot
    src = Path(load_robot("arm6").preset_dir)
    d = tmp_path / "arm6"
    shutil.copytree(src, d)
    raw = yaml.safe_load((d / "robot.yaml").read_text())
    raw["arms"]["arm"]["posture"] = {"shoulder": "joint2", "elbow": "joint3"}
    (d / "robot.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="missing"):
        load_robot(d)
    raw["arms"]["arm"]["posture"] = {"shoulder": "joint2", "elbow": "joint3", "wrist": "joint5", "band": {"tilt": 1}}
    (d / "robot.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="unknown posture band"):
        load_robot(d)
    raw["arms"]["arm"]["posture"] = {"shoulder": "joint2", "elbow": "joint3", "wrist": "joint5"}
    raw["coupled_limits"] = [{"joints": ["joint5", "joint6"], "table": [[30, 10], [0, 20]]}]
    (d / "robot.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="coupled_limits"):
        load_robot(d)
