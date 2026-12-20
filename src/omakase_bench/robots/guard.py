"""The motion guard interface: which joint configurations a robot's own controller refuses because an arm
would touch the body, the other arm or itself.

A robot names its guard in ``robot.yaml`` (``guard: <module>``, a module of this package with a ``make()``
returning a :class:`Guard`); a robot without one has no guard. The bench uses the guard where the robot would:
IK solutions it refuses are rejected, commanded joint targets and the joint paths to them are checked, and
every control tick's configuration is measured for the episode record and the video gate.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Clearance:
    """A guard verdict and its minimum clearances (m; ``inf`` where nothing was checked)."""
    ok: bool
    body: float
    arm_arm: float
    self_: float
    violations: tuple[str, ...] = ()


class Guard(Protocol):
    def check(self, q: Mapping[str, float], arms: Sequence[str] = ...) -> Clearance:
        """Verdict for the joint positions ``q`` (rad, by joint name) of the named arms."""


def load_guard(name: str | None) -> Guard | None:
    if not name:
        return None
    return importlib.import_module(f"omakase_bench.robots.{name}").make()
