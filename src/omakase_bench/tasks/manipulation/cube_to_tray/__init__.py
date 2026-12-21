"""Pick the cube from the table and put it into the tray: the template for a new task.

One robot, one subject. The pieces of the task and where they are:

    definition          suites/core/v1/cube_to_tray.yaml (published in ``core@1``): the scene (table, tray,
                        cube), what varies per seed (cube pose and colour, tray pose), the instruction,
                        ``success`` (the cube is inside the tray and released) and three weighted sub-goals
    reference solution  ``solve`` below, run by ``--model scripted/oracle``; it reads ground truth and
                        calls the same robot API a model does
    registration        ``PACKAGE`` at the end of this file

``docs/new_task.md`` walks through writing a task like this one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ....harness.api import Refused, RobotAPI
from ....harness.session import Session
from ....subjects.scripted import EIGHTH_TURNS, TILTS, grasp_wrist, object_pose, posture_lift, side_grasp, tilted_plan
from ...base import TaskPackage


def solve(api: RobotAPI, session: Session) -> None:
    if session.posture_mode != "off":
        return solve_tilted(api, session)
    p, yaw, size = object_pose(session, "cube")
    t, tyaw, tsize = object_pose(session, "tray")
    arm = api.spec.arm_for(p[1])
    wrist = grasp_wrist(yaw)
    api.open_gripper(arm)
    try:
        api.move_ee(arm, p[0], p[1], p[2] + 0.12, "down", wrist)
    except Refused:
        wrist += 90.0    # a cube can be gripped across either pair of faces
        api.move_ee(arm, p[0], p[1], p[2] + 0.12, "down", wrist)
    api.move_ee(arm, p[0], p[1], p[2] + 0.006, "down", wrist)
    api.close_gripper(arm)
    api.move_ee_by(arm, dz=0.12)
    rim = t[2] + tsize[2] / 2
    api.move_ee(arm, t[0], t[1], rim + 0.10, "down", grasp_wrist(tyaw))
    api.move_ee(arm, t[0], t[1], rim + 0.035, "down", grasp_wrist(tyaw))
    api.open_gripper(arm)
    api.move_ee_by(arm, dz=0.10)


def solve_tilted(api: RobotAPI, session: Session, tilts=TILTS) -> None:
    """The hand comes from the robot's side, tilted from straight down, so the elbow can stay below the
    shoulder; the fingertip centre closes near the cube centre (the jaws-down depth missed 3 of 20 when tilted).
    The tilt and face pair are the first whose straight paths the task's IK solves."""
    p, yaw, size = object_pose(session, "cube")
    t, tyaw, tsize = object_pose(session, "tray")
    arm = api.spec.arm_for(p[1])
    posture_lift(api, session, arm, p[2], tilts[0])
    # the closed fingertips stop 4 mm short of the cube centre: a cube leaning 45 deg to the pads spans 28 mm of
    # them on either side of its centre, and they hold within 31 mm of their tips
    back = 0.004 + api.spec.hand_of(arm).fingertip_offset[1]
    grasp = lambda a: p - a * back
    above, lifted = np.array([0, 0, 0.10]), np.array([0, 0, 0.12])
    pick = tilted_plan(api, arm, p, yaw, lambda a: (grasp(a) + above, grasp(a), grasp(a) + lifted), tilts)
    tilt, wrist, a = pick if pick is not None else (0.0, *side_grasp(api, arm, p, yaw, 0.0))
    # the cube is let go 15 mm above the tray's underside, 7 mm above its 8 mm floor
    low = np.array([t[0], t[1], t[2] - tsize[2] / 2 + 0.015 + size[2] / 2])
    over = lambda a2: (low + [0, 0, tsize[2] + 0.04] - a2 * back, low - a2 * back)
    api.open_gripper(arm)
    api.move_ee(arm, *(grasp(a) + above), "down", wrist, tilt)
    api.move_ee(arm, *grasp(a), "down", wrist, tilt)
    api.close_gripper(arm)
    api.move_ee_by(arm, dz=float(lifted[2]))
    # planned from the joints that hold the cube; a cube a quarter or an eighth turned still fits the tray
    place = tilted_plan(api, arm, t, tyaw, over, tilts, EIGHTH_TURNS)
    tilt2, wrist2, a2 = place if place is not None else (0.0, *side_grasp(api, arm, t, tyaw, 0.0))
    for pt in over(a2):
        api.move_ee(arm, *pt, "down", wrist2, tilt2)
    api.open_gripper(arm)
    api.move_ee_by(arm, dz=0.10)


PACKAGE = TaskPackage(
    name="manipulation/cube_to_tray",
    summary="pick a cube and place it in a tray",
    scripted={"core/cube_to_tray": solve},
    directory=Path(__file__).parent,
)
