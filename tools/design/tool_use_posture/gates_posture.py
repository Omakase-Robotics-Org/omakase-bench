"""Posture gates GP2, GP3 and GP7 of ``docs/design/tool_use_posture.md`` on the implementation (CPU).

    uv run python tools/design/tool_use_posture/gates_posture.py <stock|posture> <out.json> [suite ...]

``posture`` registers ``dls_posture`` (coupled limits not enforced) under the name ``dls`` for the whole
run, so every published task and reference program is unchanged except for the solver; ``stock`` runs
as published. Per suite: scripted successes on the suite's own seeds, per-task posture metrics from the
results, and the wall time. Suites run one after another in one process so that wall times compare.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from omakase_bench.core.runner import RunConfig, run
from omakase_bench.core.suite import load_suite
from omakase_bench.harness.kinematics import ik as ik_mod
from omakase_bench.harness.kinematics.posture_ik import PostureSolver
from omakase_bench.subjects.scripted import ScriptedSubject

SUITES = ("core@1", "manip@1", "grip@1", "team@1", "drafts@0", "games@1")


def main() -> None:
    mode, out = sys.argv[1], Path(sys.argv[2])
    suites = sys.argv[3:] or list(SUITES)
    solvers: list[PostureSolver] = []
    if mode == "posture":
        def factory(kin):
            solvers.append(PostureSolver(kin))
            return solvers[-1]
        ik_mod.IK_SOLVERS["dls"] = factory
    report = {"mode": mode, "suites": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for ref in suites:
            suite = load_suite(ref)
            cfg = RunConfig(out_dir=Path(tmp) / ref, video=False, suite=suite)
            t0 = time.monotonic()
            res = run([ScriptedSubject()], list(suite.tasks), list(suite.seeds), cfg, progress=lambda _: None)
            wall = time.monotonic() - t0
            eps = res["episodes"]
            report["suites"][ref] = {
                "wall_s": round(wall, 1), "episodes": len(eps), "successes": sum(bool(e["success"]) for e in eps),
                "failures": [(e["task"], e["seed"], e["exit_reason"], e["exit_detail"][:200]) for e in eps if not e["success"]],
                "tasks": {s["task"]: {"successes": s["successes"], "n": s["n"], "posture": s.get("posture")}
                          for s in res["summary"]},
                "travel_deg": {f"{e['task']}#{e['seed']}": round(sum(v["travel_deg"] for v in e["joint_travel"].values()), 1)
                               for e in eps if e.get("joint_travel")},
                "swings_over_90": {f"{e['task']}#{e['seed']}": sum(v["swings_over_90"] for v in e["joint_travel"].values())
                                   for e in eps if e.get("joint_travel")},
            }
            print(ref, report["suites"][ref]["successes"], "/", len(eps), f"{wall:.1f} s", flush=True)
    if solvers:
        report["solver"] = {k: sum(s.stats[k] for s in solvers) for k in solvers[0].stats}
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
