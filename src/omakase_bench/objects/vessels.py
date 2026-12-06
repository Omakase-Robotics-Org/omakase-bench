"""Vessels for pouring tasks: a jug with a loop handle and a spout, and a tapered cup.

Both are described by a few catalogue dimensions and built from primitives (the cup from one convex
frustum mesh). The frame of each is at the centre of its bounding cylinder, z up, which is what the
scene places and the oracle reports.

Jug, ``size = (body_radius, height, handle_reach, spout_reach, handle_thickness)``:

- a cylindrical glass body (radius ``body_radius``) with a lid ring on top, overall ``height``;
- a loop handle on the -x side: a top bar, an outer vertical bar and a bottom bar, ``handle_thickness``
  across (along y), reaching ``handle_reach`` past the body wall;
- a spout on the +x side reaching ``spout_reach`` past the wall, its lip at the top of the body.

The overall width is ``2 body_radius + handle_reach + spout_reach``.

Cup, ``size = (rim_radius, height, base_radius)``: a solid frustum (it is never filled), with a visual
dark disc just below the rim so that it reads as an open cup from above.

Every collision geom of a jug is named ``<name>.<part>[.<k>]`` with part ``body``, ``handle`` or ``spout``:
a backend records contacts per part as ``<name>.<part>`` beside the object's own name, so a check can tell a
grasp on the handle from one on the body. Nothing here depends on a simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Contact of the handle's collision geoms: torsional friction (m) and a stiff impedance. A simulator resolves
#: the pinch of two flat pads on the handle's grip band as about one contact point per pad, so the torque the
#: pinch holds about the jaw axis is the torsional coefficient times the normal force; these values stand in
#: for the pads' contact area. Measured in MuJoCo with the D1 (13 N pinch on the 13 mm band, filled 600 ml
#: server, about 0.9 N m about the grip): with the pads' own 0.02 the server turns about 40 deg in the jaws
#: as it is lifted; with 0.06 and this impedance it turns about 3 deg through the lift and a 3 s pour.
HANDLE_TORSION = 0.06
HANDLE_SOLIMP = (0.99, 0.999, 0.001)


@dataclass(frozen=True)
class Prim:
    """One primitive in the object frame: ``type`` box (half extents) | cylinder (radius, half height)
    | mesh (vertices); ``part`` names the collision part, '' for a visual-only geom."""
    name: str
    type: str
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    part: str = ""
    rgba: tuple[float, float, float, float] | None = None
    #: torsional friction (m) and solver impedance of the part's contacts, None for the scene's defaults
    torsion: float | None = None
    solimp: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Jug:
    body_radius: float
    height: float
    handle_reach: float
    spout_reach: float
    handle_thickness: float
    #: height of the lid ring above the glass body
    lid: float = 0.015
    #: the vertical extent of the handle's top and bottom bars and the depth of the outer bar
    bar: float = 0.013

    @classmethod
    def of(cls, size) -> "Jug":
        r, h, reach, spout, thick = (float(v) for v in size[:5])
        return cls(r, h, reach, spout, thick)

    @property
    def body_height(self) -> float:
        return self.height - self.lid

    @property
    def width(self) -> float:
        return 2 * self.body_radius + self.handle_reach + self.spout_reach

    # --- key points in the object frame (origin at mid-height on the axis) ---------------------------
    def bottom_z(self) -> float:
        return -self.height / 2

    def handle_top_z(self) -> float:
        return self.bottom_z() + self.body_height - 0.003

    def handle_span(self) -> tuple[float, float]:
        """x range of the handle's top bar, from the body wall outwards (negative x)."""
        return -(self.body_radius - 0.004), -(self.body_radius + self.handle_reach)

    def outer_bar(self) -> tuple[float, float, float]:
        """The handle's outer vertical bar: x of its outer face, z of its bottom and of its top."""
        return -(self.body_radius + self.handle_reach), self.bottom_z() + 0.03, self.handle_top_z()

    def grip_point(self, depth: float = 0.012) -> np.ndarray:
        """The fingertip centre of a pinch across the handle's outer bar from outside, the gripper pointing
        at the body: ``depth`` past the bar's outer face, at the bar's mid-height."""
        x, lo, hi = self.outer_bar()
        return np.array([x + depth, 0.0, (lo + hi) / 2])

    def spout_lip(self) -> np.ndarray:
        """The outermost point of the spout's lip."""
        return np.array([self.body_radius + self.spout_reach, 0.0, self.bottom_z() + self.body_height])

    def prims(self, name: str) -> list[Prim]:
        r, t, bar = self.body_radius, self.handle_thickness, self.bar
        z0, zb = self.bottom_z(), self.bottom_z() + self.body_height
        top = self.handle_top_z()
        x_in, x_out = self.handle_span()
        x_bar = x_out + bar / 2
        low = z0 + 0.03
        out = [
            Prim(f"{name}.body", "cylinder", (r, self.body_height / 2), (0.0, 0.0, (z0 + zb) / 2), "body"),
            Prim(f"{name}.body.1", "cylinder", (r * 0.8, self.lid / 2), (0.0, 0.0, zb + self.lid / 2), "body",
                 (0.12, 0.12, 0.13, 1.0)),
            Prim(f"{name}.handle", "box", ((x_in - x_out) / 2, t / 2, bar / 2), ((x_in + x_out) / 2, 0.0, top - bar / 2),
                 "handle", torsion=HANDLE_TORSION, solimp=HANDLE_SOLIMP),
            Prim(f"{name}.handle.1", "box", (bar / 2, t / 2, (top - low) / 2), (x_bar, 0.0, (top + low) / 2), "handle",
                 torsion=HANDLE_TORSION, solimp=HANDLE_SOLIMP),
            Prim(f"{name}.handle.2", "box", ((x_in - x_bar) / 2, t / 2, bar / 2), ((x_in + x_bar) / 2, 0.0, low + bar / 2),
                 "handle", torsion=HANDLE_TORSION, solimp=HANDLE_SOLIMP),
            Prim(f"{name}.spout", "box", ((self.spout_reach + 0.006) / 2, 0.014, 0.006),
                 (r + (self.spout_reach - 0.006) / 2, 0.0, zb - 0.006), "spout"),
        ]
        # what is in the glass: visual only, a little inside the wall
        fill = 0.62 * self.body_height
        out.append(Prim(f"{name}_coffee", "cylinder", (r - 0.003, fill / 2), (0.0, 0.0, z0 + 0.003 + fill / 2), "",
                        (0.23, 0.12, 0.05, 1.0)))
        return out

    def mass_properties(self, mass: float) -> tuple[np.ndarray, np.ndarray]:
        """Centre of mass and diagonal inertia of a jug filled to about 60 %: the contents dominate."""
        r = self.body_radius
        com = np.array([0.0, 0.0, self.bottom_z() + 0.35 * self.body_height])
        h = 0.62 * self.body_height
        ixx = mass * (3 * r * r + h * h) / 12
        return com, np.array([ixx, ixx, mass * r * r / 2])


@dataclass(frozen=True)
class Cup:
    rim_radius: float
    height: float
    base_radius: float

    @classmethod
    def of(cls, size) -> "Cup":
        rim, h, base = (float(v) for v in size[:3])
        return cls(rim, h, base)

    def rim_z(self) -> float:
        return self.height / 2

    def frustum(self, segments: int = 24) -> np.ndarray:
        """Vertices of the cup's convex frustum in the object frame."""
        ring = [(math.cos(2 * math.pi * k / segments), math.sin(2 * math.pi * k / segments)) for k in range(segments)]
        lo = [(self.base_radius * c, self.base_radius * s, -self.height / 2) for c, s in ring]
        hi = [(self.rim_radius * c, self.rim_radius * s, self.height / 2) for c, s in ring]
        return np.array(lo + hi)

    def prims(self, name: str) -> list[Prim]:
        return [
            Prim(f"{name}.body", "mesh", tuple(self.frustum().ravel()), (0.0, 0.0, 0.0), "body"),
            Prim(f"{name}_inside", "cylinder", (self.rim_radius - 0.004, 0.0005), (0.0, 0.0, self.height / 2 + 0.0002),
                 "", (0.30, 0.20, 0.13, 1.0)),
        ]


def rotation(quat) -> np.ndarray:
    """Rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = (float(v) for v in quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def tilt_deg(quat) -> float:
    """Angle between an object's z axis and the vertical."""
    return math.degrees(math.acos(max(-1.0, min(1.0, rotation(quat)[2, 2]))))


def to_world(pos, quat, local) -> np.ndarray:
    return np.asarray(pos, float) + rotation(quat) @ np.asarray(local, float)
