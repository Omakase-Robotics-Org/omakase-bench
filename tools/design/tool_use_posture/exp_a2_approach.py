"""EXP-A2: the approach and lift layers on two published tasks.

    uv run python tools/design/tool_use_posture/exp_a2_approach.py <out.json>

core/cube_to_tray and core/touch_cube solved with the hand tilted away from straight down, coming from the
robot's side, at several torso lifts, through the posture solver. Same scenes, seeds and success checks as
the published tasks; only the reference program differs.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import exp_a1_suites as a1  # noqa: E402
from posture_proto import PostureSolver  # noqa: E402

from omakase_bench.core.backend import make_backend  # noqa: E402
from omakase_bench.core.runner import RunConfig, run_episode  # noqa: E402
from omakase_bench.core.suite import load_suite  # noqa: E402
from omakase_bench.harness.kinematics import ik as ik_mod  # noqa: E402
from omakase_bench.subjects.scripted import object_pose, tip_reach  # noqa: E402


def side_rotation(api, arm, p, yaw, tilt_deg):
    """Approach tilted ``tilt_deg`` from straight down, heading away from the arm's shoulder, turned to the
    nearest heading at which the jaws close across a pair of the object's faces."""
    shoulder_y = 0.21 if arm == "left" else -0.21
    heading = math.atan2(p[1] - shoulder_y, p[0])
    k = round((heading - yaw) / (math.pi / 2))
    phi = yaw + k * math.pi / 2
    t = math.radians(tilt_deg)
    a = np.array([math.sin(t) * math.cos(phi), math.sin(t) * math.sin(phi), -math.cos(t)])
    c = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return a, api.kin.target_rotation(arm, a, c)


def program(task_id: str, tilt_deg: float, lift: float):
    def cube_to_tray(api, session):
        api.set_lift(lift)
        p, yaw, size = object_pose(session, "cube")
        t, tyaw, tsize = object_pose(session, "tray")
        arm = api.spec.arm_for(p[1])
        a, rot = side_rotation(api, arm, p, yaw, tilt_deg)
        api.open_gripper(arm)
        grasp = p - a * 0.010      # fingertip centre near the cube centre (4 mm, the top-down value, missed 3 of 20)
        api._cartesian(arm, grasp - a * 0.10, [rot])
        api._cartesian(arm, grasp, [rot])
        api.close_gripper(arm)
        api.move_ee_by(arm, dz=0.12)
        rim = t[2] + tsize[2] / 2
        a2, rot2 = side_rotation(api, arm, t, tyaw, tilt_deg)
        api._cartesian(arm, np.array([t[0], t[1], rim + 0.10]) - a2 * 0.02, [rot2])
        api._cartesian(arm, np.array([t[0], t[1], rim + 0.04]) - a2 * 0.02, [rot2])
        api.open_gripper(arm)
        api.move_ee_by(arm, dz=0.10)

    def touch_cube(api, session):
        api.set_lift(lift)
        p, yaw, size = object_pose(session, "cube")
        arm = api.spec.arm_for(p[1])
        a, rot = side_rotation(api, arm, p, yaw, tilt_deg)
        top = np.array([p[0], p[1], p[2] + size[2] / 2])
        api.close_gripper(arm)
        api._cartesian(arm, top - a * 0.10, [rot])
        api._cartesian(arm, top - a * (tip_reach(api, arm) - 0.004), [rot])
        api._cartesian(arm, top - a * 0.12, [rot])

    return {"core/cube_to_tray": cube_to_tray, "core/touch_cube": touch_cube}[task_id]


class Subject:
    kind = interface = "scripted"

    def __init__(self, tilt_deg, lift):
        self.name, self.tilt_deg, self.lift = f"scripted/tilt{tilt_deg:.0f}_lift{lift:.2f}", tilt_deg, lift

    def run(self, session):
        program(session.task.id, self.tilt_deg, self.lift)(session.api, session)
        session.advance(0.5)
        return "finished"


def main() -> None:
    out = Path(sys.argv[1])
    ik_mod.IK_SOLVERS["dls"] = PostureSolver
    a1.install_probe()
    backend = make_backend("mujoco")
    suite = load_suite("core@1")
    tasks = [t for t in suite.tasks if t.id in ("core/cube_to_tray", "core/touch_cube")]
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        cfg = RunConfig(out_dir=Path(tmp), video=False)
        for tilt in (45.0, 60.0):
            for lift in (0.10, 0.20, 0.30):
                for task in tasks:
                    rows = []
                    for seed in suite.seeds:
                        res = run_episode(task, seed, Subject(tilt, lift), backend, cfg, Path(tmp) / "e")
                        arms = {arm: {"n": s["n"], "band": int(s["band"]), "above": int(s["above"]),
                                      "j1_deg": float(np.degrees(s["j1"]))} for arm, s in a1.SAMPLES.items() if s["n"]}
                        rows.append({"seed": seed, "success": bool(res["success"]), "exit": res["exit_reason"],
                                     "detail": res["exit_detail"][:200], "arms": arms, "sim_s": res["sim_seconds"]})
                    n = sum(v["n"] for r in rows for v in r["arms"].values())
                    band = sum(v["band"] for r in rows for v in r["arms"].values())
                    above = sum(v["above"] for r in rows for v in r["arms"].values())
                    j1 = [v["j1_deg"] for r in rows for v in r["arms"].values()] or [0.0]
                    line = {"tilt_deg": tilt, "lift": lift, "task": task.id, "success": sum(r["success"] for r in rows),
                            "episodes": len(rows), "in_band_pct": round(100 * band / max(n, 1), 1),
                            "elbow_above_pct": round(100 * above / max(n, 1), 1), "j1_median_deg": round(float(np.median(j1)), 1),
                            "j1_max_deg": round(float(np.max(j1)), 1), "sim_s": round(float(np.mean([r["sim_s"] for r in rows])), 1),
                            "failures": [(r["seed"], r["exit"], r["detail"]) for r in rows if not r["success"]][:5]}
                    report.append(line)
                    print(line, flush=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
