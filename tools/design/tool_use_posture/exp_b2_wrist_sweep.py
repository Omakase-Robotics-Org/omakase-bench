"""EXP-B2: how far the D1 arm can turn a tool about the tool's own axis in one stroke (kinematics only).

    uv run python tools/design/tool_use_posture/exp_b2_wrist_sweep.py <out.json>

Four layouts of a screwdriver in the right hand. theta is the grasp family angle of the design: 0 = the
tool across the hand (pad-width axis along the tool), 90 = the tool along the approach axis.

  V0   screw axis vertical (into a horizontal surface), theta 0: hand level, it orbits the tool
  V90  screw axis vertical, theta 90: hand straight down, it rolls about its approach axis
  H0   screw axis horizontal (into a panel facing the robot), theta 0: hand across the tool, it orbits
  H90  screw axis horizontal, theta 90: hand level and forward, it rolls about its approach axis

A stroke is a continuous sweep of the tool angle with the TCP fixed: 5 deg steps, each solved from the
previous joints, no joint moving more than 0.35 rad per step, joint limits of the URDF and the measured
coupled wrist limit |J7| <= f(|J6|) (90 deg at 0, 65 at 30, 39 at 55; less 10 deg margin).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from posture_proto import PostureSolver  # noqa: E402

from omakase_bench.harness.kinematics.model import Kinematics  # noqa: E402
from omakase_bench.robots.spec import load_robot  # noqa: E402

ARM = "right"
STEP = 5.0


def coupled_ok(q6: float, q7: float, margin_deg: float = 10.0) -> bool:
    lim = np.interp(abs(math.degrees(q6)), [0.0, 30.0, 55.0, 60.0], [90.0, 65.0, 39.0, 33.8]) - margin_deg
    return abs(math.degrees(q7)) <= lim


def frame(layout: str, alpha: float):
    """(approach, closing) of the hand at tool angle ``alpha`` (rad)."""
    c, s = math.cos(alpha), math.sin(alpha)
    if layout == "V0":
        return np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    if layout == "V90":
        return np.array([0.0, 0.0, -1.0]), np.array([c, s, 0.0])
    if layout == "H0":
        return np.array([0.0, c, s]), np.array([0.0, -s, c])
    return np.array([1.0, 0.0, 0.0]), np.array([0.0, c, s])


def sweep(solver, kin, q0, pos, layout, alpha0_deg):
    """Largest continuous sweep through ``alpha0_deg``: (range deg, share in band, J1 excursion deg, lo, hi)."""
    joints = kin.spec.arms[ARM].joints
    a, c = frame(layout, math.radians(alpha0_deg))
    start = solver.solve_ik(ARM, pos, kin.target_rotation(ARM, a, c), q0)
    if not start.ok or not coupled_ok(start.q[5], start.q[6]):
        return None
    visited = [(alpha0_deg, np.array(start.q))]
    ends = []
    for direction in (1.0, -1.0):
        q, alpha = np.array(start.q), alpha0_deg
        while abs(alpha - alpha0_deg) < 360.0:
            alpha += direction * STEP
            a, c = frame(layout, math.radians(alpha))
            seed = {**q0, **dict(zip(joints, q))}
            res = solver.base.solve_ik(ARM, pos, kin.target_rotation(ARM, a, c), seed, restarts=0, iters=100)
            if not res.ok or float(np.max(np.abs(np.array(res.q) - q))) > 0.35 or not coupled_ok(res.q[5], res.q[6]):
                alpha -= direction * STEP
                break
            q = np.array(res.q)
            visited.append((alpha, q))
        ends.append(alpha)
    band = np.mean([solver.posture.in_band(solver.posture.metrics(ARM, {**q0, **dict(zip(joints, q))})) for _, q in visited])
    j1 = [q[0] for _, q in visited]
    return {"range": ends[0] - ends[1], "band": float(band), "j1": float(np.degrees(max(j1) - min(j1))), "lo": ends[1], "hi": ends[0]}


def main() -> None:
    spec = load_robot("d1")
    kin = Kinematics(spec)
    solver = PostureSolver(kin)
    home = {j: v for arm in spec.arms.values() for j, v in zip(arm.joints, arm.home)}
    grids = {
        "V0": [(x, y, 0.90) for x in (0.36, 0.44, 0.52) for y in (-0.12, -0.22, -0.32)],
        "V90": [(x, y, 1.00) for x in (0.36, 0.44, 0.52) for y in (-0.12, -0.22, -0.32)],
        "H0": [(x, y, z) for x in (0.40, 0.48) for y in (-0.12, -0.22, -0.32) for z in (0.95, 1.10)],
        "H90": [(x, y, z) for x in (0.32, 0.40) for y in (-0.12, -0.22, -0.32) for z in (0.95, 1.10)],
    }
    out = []
    for layout, grid in grids.items():
        for lift in (0.10, 0.20, 0.30):
            q0 = {**home, spec.lift_joint: lift}
            best = []
            for pos in grid:
                top = None
                for alpha0 in range(-180, 180, 30):
                    r = sweep(solver, kin, q0, np.array(pos), layout, float(alpha0))
                    if r and (top is None or r["range"] > top["range"]):
                        top = r
                best.append(top or {"range": 0.0, "band": 0.0, "j1": 0.0, "lo": 0.0, "hi": 0.0})
            rng = np.array([b["range"] for b in best])
            line = {"layout": layout, "lift": lift, "positions": len(grid), "reachable": int((rng > 0).sum()),
                    "range_median": float(np.median(rng)), "range_min": float(rng.min()), "range_max": float(rng.max()),
                    "band_share_mean": float(np.mean([b["band"] for b in best])),
                    "j1_swing_median": float(np.median([b["j1"] for b in best])),
                    "best": max(best, key=lambda b: b["range"])}
            out.append(line)
            print(line, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
