"""Touch the cube on the table with a closed gripper.

Definition: ``suites/core/v1/touch_cube.yaml`` (published in ``core@1``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ....harness.api import RobotAPI
from ....harness.session import Session
from ....subjects.scripted import TILTS, grasp_wrist, object_pose, posture_lift, side_grasp, tilted_plan, tip_reach
from ...base import TaskPackage


def solve(api: RobotAPI, session: Session) -> None:
    if session.posture_mode != "off":
        return solve_tilted(api, session)
    p, yaw, size = object_pose(session, "cube")
    arm = api.spec.arm_for(p[1])
    top = p[2] + size[2] / 2
    api.close_gripper(arm)
    api.move_ee(arm, p[0], p[1], top + 0.10, "down", grasp_wrist(yaw))
    api.move_ee(arm, p[0], p[1], top + tip_reach(api, arm) - 0.004, "down", grasp_wrist(yaw))
    api.move_ee_by(arm, dz=0.15)


def solve_tilted(api: RobotAPI, session: Session, tilts=TILTS) -> None:
    """The closed gripper comes from the robot's side, tilted from straight down; the tilt and side are the
    first whose waypoints the task's IK reaches."""
    p, yaw, size = object_pose(session, "cube")
    arm = api.spec.arm_for(p[1])
    top = np.array([p[0], p[1], p[2] + size[2] / 2])
    reach = tip_reach(api, arm) - 0.004
    posture_lift(api, session, arm, top[2], tilts[0])
    plan = tilted_plan(api, arm, p, yaw, lambda a: (top - a * 0.10, top - a * reach), tilts)
    tilt, wrist, a = plan if plan is not None else (0.0, *side_grasp(api, arm, p, yaw, 0.0))
    api.close_gripper(arm)
    api.move_ee(arm, *(top - a * 0.10), "down", wrist, tilt)
    api.move_ee(arm, *(top - a * reach), "down", wrist, tilt)
    api.move_ee(arm, *(top - a * 0.12), "down", wrist, tilt)


PACKAGE = TaskPackage(
    name="manipulation/touch_cube",
    summary="touch a cube with a closed gripper",
    scripted={"core/touch_cube": solve},
    directory=Path(__file__).parent,
)
