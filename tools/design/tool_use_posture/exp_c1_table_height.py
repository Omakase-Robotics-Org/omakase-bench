"""EXP-C1: is raising the torso lift needed, and does the arm flare its elbow and still work at a high table?

    uv run python tools/design/tool_use_posture/exp_c1_table_height.py <task> <free|fixed> <out.json> [seeds]

``task`` is ``touch_cube``, ``cube_to_tray`` or ``press_button`` (``core@1``) with ``posture: prefer``. The
work surface (table top, or the button band on the wall) is moved to each height of ``HEIGHTS`` with every
object on it. ``free``: the scripted reference raises the lift by the posture lift rule (``posture_lift``);
``fixed``: the lift stays at the task's 0.10 m. The ``press_button`` reference has no lift rule of its own; with
``free`` the rule is applied for a level hand (tilt 90 deg) at the button's height before the press. Every episode runs with the every-frame gate
(``harness.frame_gate``); per episode: success, guard minimum clearances and refused frames, share of arm
frames in the posture band, share with the elbow above the shoulder, largest lateral elbow flare and
its angle, and the lift used.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

import yaml

from omakase_bench.core.backend import make_backend
from omakase_bench.core.suite import load_suite
from omakase_bench.core.task import load_task
from omakase_bench.harness.frame_gate import FrameCheck, gate
from omakase_bench.harness.session import Recorder, Session, StopEpisode
from omakase_bench.robots.spec import load_robot
from omakase_bench.tasks import scripted_program

#: work-surface heights (m): the published table top is 0.75 m
HEIGHTS = (0.65, 0.7625, 0.875, 0.9875, 1.10)
TABLE_TOP = 0.75
BUTTON_BAND = (0.95, 1.15)


def scene_at(task: str, height: float, tmp: Path) -> Path:
    raw = yaml.safe_load((load_suite("core@1").path / f"{task}.yaml").read_text())
    raw["posture"] = "prefer"
    dz = height - TABLE_TOP
    sc = raw["scene"]
    if task == "press_button":
        # the button band moves with the "surface"; the wall stays
        lo, hi = BUTTON_BAND
        raw["variation"]["button.z"] = {"uniform": [lo + dz, hi + dz]}
        for a in sc.get("articulated", []):
            a["pos"][2] += dz
    else:
        for fx in sc["fixtures"]:
            if fx["name"] == "table":
                fx["size"][2] = height
                fx["pos"][2] = height / 2
            else:
                fx["pos"][2] += dz
        for o in sc.get("objects", []):
            o["pos"][2] += dz
    for cam in sc.get("cameras", {}).values():
        cam["pos"][2] += dz
        cam["lookat"][2] += dz
    path = tmp / f"{task}_{round(height * 1e4)}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def episode(task_path: Path, seed: int, robot) -> dict:
    task = load_task(task_path)
    task = dataclasses.replace(task, budget=dataclasses.replace(task.budget, sim_seconds=600, api_calls=1000))
    ep = task.resolve(seed)
    b = make_backend("mujoco")
    rb = robot.with_home(ep.scene.home_pose)
    b.load(rb, ep.scene)
    b.reset(ep.scene, seed=seed)
    rec = Recorder(camera="showcase", fps=10.0, size=(32, 24), check=FrameCheck(rb, (), posture=True))
    s = Session(ep, b, rb, recorder=rec)
    err = ""
    try:
        scripted_program(s.task.id)(s.api, s)
    except StopEpisode:
        pass
    except Exception as e:      # a refusal is a failed episode, recorded with its reason
        err = repr(e)[:200]
    rec.maybe_capture(b, b.sim_time(), force=True)
    g = gate(rec.extra.get("check", []))
    post = g.get("posture", {})
    n = max(1, post.get("arm_frames", 0))
    return {"seed": seed, "success": bool(s.success().ok), "error": err,
            "lift_m": round(float(b.joint_positions().get(rb.lift_joint, 0.0)), 3) if rb.lift_joint else None,
            "gate_ok": g["ok"], "gate_failures": g["failures"], "guard": g.get("guard"),
            "in_band_share": round(1 - post.get("out_of_band", 0) / n, 3),
            "elbow_above_share": round(post.get("elbow_above_shoulder", 0) / n, 3),
            "max_lateral_mm": post.get("max_lateral_mm"),
            "max_flare_deg": post.get("max_flare_deg"),
            "max_jump_deg": g.get("max_jump_deg")}


def main() -> None:
    task, mode, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    seeds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1, 2, 3]
    import importlib
    mod = importlib.import_module(f"omakase_bench.tasks.manipulation.{task}")
    if mode == "fixed" and hasattr(mod, "posture_lift"):
        mod.posture_lift = lambda *a, **k: None
    if mode == "free" and task == "press_button":
        from omakase_bench.subjects.scripted import posture_lift
        from omakase_bench.tasks import packages
        press = mod.press

        def lifted(api, session, name="button"):
            item = next(o for o in api.list_objects() if o["name"] == name)
            posture_lift(api, session, api.spec.arm_for(item["position"][1]), item["position"][2], 90.0)
            return press(api, session, name)
        for p in packages():
            if "core/press_button" in p.scripted:
                p.scripted["core/press_button"] = lifted
    robot = load_robot("d1")
    report = {"task": task, "mode": mode, "heights": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for h in HEIGHTS:
            path = scene_at(task, h, Path(tmp))
            t0 = time.monotonic()
            eps = [episode(path, s, robot) for s in seeds]
            report["heights"][f"{h:.4g}"] = {"episodes": eps, "wall_s": round(time.monotonic() - t0, 1)}
            print(task, mode, h, sum(e["success"] for e in eps), "/", len(eps), flush=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
