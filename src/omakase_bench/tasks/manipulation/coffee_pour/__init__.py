"""Pour coffee from a glass server held by its handle into a paper cup, and set the server back down.

Definition: ``task.yaml``. ``scene.py`` builds the cell and checks each layout's reach, ``plan.py`` holds the
pour geometry both use, ``judge.py`` the episode monitor that scores the stages.

The reference solution reads the server's and the cup's poses from ground truth and acts as a model on the
ee interface does: end-effector rows to the handle and over the cup, the pour as one pre-planned motion
(:meth:`EEController.tilt_and_return`, the ``pour:`` line), rows to set the server down. The step limit,
the IK and the grip under load are part of what it exercises.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ....harness.ee_control import ArmTarget, EEController, EELimits, arm_keys
from ....harness.session import Session
from ....objects.vessels import Cup, Jug
from ...base import TaskPackage
from .plan import PourParams, PourPlan, pour_plan

TASK_ID = "manip/coffee_pour"


def reference_plan(session: Session) -> PourPlan:
    """The pour plan for this episode's ground truth, in the robot's base frame."""
    snap = session.oracle()
    params = session.task.raw.get("params", {})
    s, c = snap.objects[params.get("server_name", "server")], snap.objects[params.get("cup_name", "cup")]
    api = session.api
    w, x, y, z = s.quat
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) - api._base_pose()[2]
    quat = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    return pour_plan(api.world_to_base(s.pos), quat, Jug.of(s.size), api.world_to_base(c.pos), Cup.of(c.size),
                     PourParams(**(params.get("pour") or {})))


def waypoint_row(controller: EEController, arm: str, wp) -> dict:
    """The end-effector row that sends ``arm`` to a waypoint, the other arms holding."""
    target = ArmTarget(tuple(int(v) for v in np.round(wp.tip * 1000)), int(round(wp.yaw)), wp.grip,
                       tilt_deg=int(round(wp.tilt)))
    return {a: (target if a == arm else None) for a in controller.arms}


def pour_line(controller: EEController, arm: str, pour) -> str:
    """The reply line of the ee interface that runs the pour."""
    x, y, z = (int(v) for v in np.round(pour.tip * 1000))
    return f"pour: {arm_keys(controller.arms)[arm]} {x} {y} {z} {int(round(pour.tilt))} {pour.hold_s:g}"


def solve(api, session: Session) -> None:
    cfg = session.task.raw.get("ee", {})
    arm = str(session.task.raw["params"]["arm"])
    controller = EEController(session, EELimits.from_mapping(cfg.get("limits")))
    controller.max_tilt_deg = float((cfg.get("tilt") or {}).get("max_deg", 0.0))
    controller.move_to_start(cfg.get("start", {}) or {}, cfg.get("start_path", "joint") == "staged")
    plan = reference_plan(session)

    def follow(wps):
        for wp in wps:
            row = waypoint_row(controller, arm, wp)
            controller.step_until(row, 16)
            for _ in range(wp.hold_steps):
                controller.step(row)

    follow(plan.before)
    p = plan.pour
    controller.tilt_and_return(arm, p.tip * 1000, p.tilt, p.hold_s,
                               float((cfg.get("pour") or {}).get("max_hold_s", 5.0)))
    follow(plan.after)


PACKAGE = TaskPackage(
    name="manipulation/coffee_pour",
    summary="pick a coffee server up by its handle, pour into a paper cup, set the server down",
    scripted={TASK_ID: solve},
    directory=Path(__file__).parent,
)
