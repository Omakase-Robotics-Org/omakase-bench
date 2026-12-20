"""EXP-A1: scripted reference solutions of the published suites, stock IK against the posture solver.

    uv run python tools/design/tool_use_posture/exp_a1_suites.py <before|after> <out.json> [suite ...]

Per episode: success, and per arm that left its home pose the share of 0.1 s samples inside the posture
band, the share with the elbow above the shoulder, the largest excursion of joint 1 from home, and the share
outside the measured coupled wrist limit of the D1 (|J7| against |J6|: 90 deg at 0, 65 at 30, 39 at 55), which
the bench does not model today.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from posture_proto import Posture, PostureSolver  # noqa: E402

from omakase_bench.core.backend import make_backend  # noqa: E402
from omakase_bench.core.runner import RunConfig, run_episode  # noqa: E402
from omakase_bench.core.suite import find_task, load_suite  # noqa: E402
from omakase_bench.harness import session as session_mod  # noqa: E402
from omakase_bench.harness.kinematics import ik as ik_mod  # noqa: E402
from omakase_bench.harness.kinematics.model import Kinematics  # noqa: E402
from omakase_bench.subjects.scripted import ScriptedSubject  # noqa: E402

SAMPLES: dict = {}
SOLVERS: list = []


def install_probe() -> None:
    original = session_mod.Session.advance

    def advance(self, seconds, on_tick=None):
        probe = getattr(self, "_posture_probe", None)
        if probe is None:
            kin = Kinematics(self.robot)
            probe = self._posture_probe = {"posture": Posture(kin), "next": 0.0}
            SAMPLES.clear()
            for arm, a in self.robot.arms.items():
                SAMPLES[arm] = {"n": 0, "band": 0, "above": 0, "wrist": 0, "j1": 0.0, "home": np.array(a.home), "joints": a.joints}

        def tick(t):
            if on_tick is not None:
                on_tick(t)
            now = self.backend.sim_time()
            if now + 1e-9 < probe["next"]:
                return
            probe["next"] = now + 0.1
            q = self.backend.joint_positions()
            for arm, s in SAMPLES.items():
                cur = np.array([q[j] for j in s["joints"]])
                if float(np.max(np.abs(cur - s["home"]))) < 0.05:
                    continue
                mt = probe["posture"].metrics(arm, q)
                s["n"] += 1
                s["band"] += probe["posture"].in_band(mt)
                s["above"] += mt["h_e"] > 0.0
                s["wrist"] += abs(np.degrees(cur[6])) > np.interp(abs(np.degrees(cur[5])), [0, 30, 55, 60], [90, 65, 39, 33.8])
                s["j1"] = max(s["j1"], abs(float(cur[0] - s["home"][0])))
        return original(self, seconds, tick)

    session_mod.Session.advance = advance


def main() -> None:
    mode, out = sys.argv[1], Path(sys.argv[2])
    suites = sys.argv[3:] or ["core@1", "manip@1", "grip@1"]
    if mode == "after":
        def factory(kin):
            SOLVERS.append(PostureSolver(kin))
            return SOLVERS[-1]
        ik_mod.IK_SOLVERS["dls"] = factory
    install_probe()
    backend = make_backend("mujoco")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        cfg = RunConfig(out_dir=Path(tmp), video=False)
        for ref in suites:
            if "@" in ref:
                suite = load_suite(ref)
                tasks, seeds = suite.tasks, suite.seeds
            else:
                tasks, seeds = [find_task(ref)], range(10)
            for task in tasks:
                if task.team is not None:
                    continue
                for seed in seeds:
                    t0 = time.monotonic()
                    res = run_episode(task, seed, ScriptedSubject(), backend, cfg, Path(tmp) / f"{task.id}/{seed}")
                    arms = {arm: {"n": s["n"], "band": int(s["band"]), "above": int(s["above"]), "wrist": int(s["wrist"]), "j1_deg": float(np.degrees(s["j1"]))}
                            for arm, s in SAMPLES.items() if s["n"]}
                    travel = {j: v["travel_deg"] for j, v in res["joint_travel"].items()}
                    rows.append({"suite": ref, "task": task.id, "seed": seed, "success": bool(res["success"]),
                                 "exit": res["exit_reason"], "sim_s": res["sim_seconds"], "arms": arms,
                                 "travel_deg": float(sum(travel.values())), "wall": round(time.monotonic() - t0, 1)})
                    print(mode, task.id, seed, res["success"], res["exit_reason"],
                          {a: (v["band"], v["n"], round(v["j1_deg"])) for a, v in arms.items()}, flush=True)
    stats = [s.stats for s in SOLVERS]
    total = {k: sum(s[k] for s in stats) for k in (stats[0] if stats else {})}
    out.write_text(json.dumps({"mode": mode, "episodes": rows, "solver": total}, indent=1))
    summarise(rows)
    print("solver", total)


def summarise(rows) -> None:
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        n = sum(v["n"] for r in rs for v in r["arms"].values())
        band = sum(v["band"] for r in rs for v in r["arms"].values())
        above = sum(v["above"] for r in rs for v in r["arms"].values())
        wrist = sum(v["wrist"] for r in rs for v in r["arms"].values())
        j1 = [v["j1_deg"] for r in rs for v in r["arms"].values()]
        print(f"{task:24s} success {sum(r['success'] for r in rs)}/{len(rs)}  in band {100 * band / max(n, 1):5.1f} %  "
              f"elbow above shoulder {100 * above / max(n, 1):5.1f} %  outside wrist limit {100 * wrist / max(n, 1):5.1f} %  J1 excursion median {np.median(j1):5.1f} "
              f"max {np.max(j1):5.1f} deg  travel {np.mean([r['travel_deg'] for r in rs]):6.0f} deg  "
              f"sim {np.mean([r['sim_s'] for r in rs]):5.1f} s")


if __name__ == "__main__":
    main()
