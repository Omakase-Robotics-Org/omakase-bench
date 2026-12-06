"""Pour coffee from a glass server held by its handle into a paper cup, and set the server back down.

Definition: ``task.yaml``. ``scene.py`` builds the cell and checks each layout's reach, ``plan.py`` holds the
pour geometry both use, ``judge.py`` the episode monitor that scores the stages.

The reference solution reads the server's and the cup's poses from ground truth and follows the waypoints
of :func:`plan.pour_plan` through end-effector rows with a tilt, the interface a model uses, so the step
limit, the IK and the grip under load are part of what it exercises.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ....harness.ee_control import ArmTarget, EEController, EELimits
from ....harness.session import Session
from ....objects.vessels import Cup, Jug
from ...base import TaskPackage
from .plan import PourParams, pour_plan

TASK_ID = "manip/coffee_pour"


def reference_waypoints(session: Session):
    """The pour plan for this episode's ground truth, in the robot's base frame."""
    snap = session.oracle()
    params = session.task.raw.get("params", {})
    s, c = snap.objects[params.get("server_name", "server")], snap.objects[params.get("cup_name", "cup")]
    api = session.api
    base_yaw = api._base_pose()[2]
    w, x, y, z = s.quat
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) - base_yaw
    quat = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    return pour_plan(api.world_to_base(s.pos), quat, Jug.of(s.size), api.world_to_base(c.pos), Cup.of(c.size),
                     PourParams(**(params.get("pour") or {})))


def waypoint_row(controller: EEController, arm: str, wp) -> dict:
    """The end-effector row that sends ``arm`` to a waypoint, the other arms holding."""
    target = ArmTarget(tuple(int(v) for v in np.round(wp.tip * 1000)), int(round(wp.yaw)), wp.grip,
                       tilt_deg=int(round(wp.tilt)))
    return {a: (target if a == arm else None) for a in controller.arms}


def solve(api, session: Session) -> None:
    cfg = session.task.raw.get("ee", {})
    arm = str(session.task.raw["params"]["arm"])
    controller = EEController(session, EELimits.from_mapping(cfg.get("limits")))
    controller.max_tilt_deg = float((cfg.get("tilt") or {}).get("max_deg", 0.0))
    controller.move_to_start(cfg.get("start", {}), cfg.get("start_path", "joint") == "staged")
    for wp in reference_waypoints(session):
        row = waypoint_row(controller, arm, wp)
        controller.step_until(row, 16)
        for _ in range(wp.hold_steps):
            controller.step(row)


PACKAGE = TaskPackage(
    name="manipulation/coffee_pour",
    summary="pick a coffee server up by its handle, pour into a paper cup, set the server down",
    scripted={TASK_ID: solve},
    directory=Path(__file__).parent,
)
