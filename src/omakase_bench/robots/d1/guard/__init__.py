"""The D1 motion guard (``guard.py``) behind the bench's :class:`~omakase_bench.robots.guard.Guard` interface."""
from __future__ import annotations

import math
from collections.abc import Mapping

from ...guard import Clearance
from .guard import ARM_SIDES, MotionGuard

_SIDE = {arm: side for side, arm in ARM_SIDES.items()}


class D1Guard:
    """The guard the D1 firmware enforces, on the bench's joint names (radians)."""

    def __init__(self):
        self._g = MotionGuard()

    def check(self, q: Mapping[str, float], arms=("left", "right")) -> Clearance:
        vec = {}
        for arm in arms:
            names = self._g.joint_names[_SIDE[arm]]
            vec[_SIDE[arm]] = [math.degrees(q[n]) for n in names]
        rep = self._g.check(vec.get("A"), vec.get("B"))
        inf = float("inf")
        fix = lambda v: inf if v >= 1e8 else float(v)
        return Clearance(ok=rep.ok, body=min(fix(rep.min_body_clearance), fix(rep.min_chest_clearance)),
                         arm_arm=min(fix(rep.min_arm_arm), fix(rep.min_hand_arm)),
                         self_=fix(rep.min_self_clearance), violations=tuple(rep.violations))


def make() -> D1Guard:
    return D1Guard()
