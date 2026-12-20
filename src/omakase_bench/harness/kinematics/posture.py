"""The posture band of a human-like arm: pure geometry on three points and two lengths.

Per arm, with S, E, W the shoulder, elbow and wrist points in the base frame (x forward, y left, z up):

    h_E    E_z - S_z            at most max(-elbow_below_shoulder_m, tall_slope * (W_z - S_z))
    psi    swivel of the plane S-E-W about the line S-W; 0 with the elbow straight below that line,
           positive outboard                                       within swivel_deg
    lat    E - S along the outboard direction                      within lateral_m

The elbow therefore hangs at least 50 mm below the shoulder, except for a tall target (the wrist above the
shoulder), where it may rise to the middle of the shoulder-wrist line. Nothing here imports a simulator:
a project with its own kinematics passes the three points and the two lengths
(``docs/design/tool_use_posture.md`` section 2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

DOWN = np.array([0.0, 0.0, -1.0])


@dataclass(frozen=True)
class PostureBand:
    elbow_below_shoulder_m: float = 0.05
    tall_slope: float = 0.5
    swivel_deg: tuple[float, float] = (-15.0, 75.0)
    swivel_preferred_deg: float = 30.0
    #: swivel candidates of a full IK solve, in the order they are tried
    swivel_order_deg: tuple[float, ...] = (30.0, 15.0, 45.0, 60.0, 0.0, 75.0)
    lateral_m: tuple[float, float] = (-0.03, 0.25)

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any] | None) -> "PostureBand":
        d = dict(d or {})
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown posture band field(s) {sorted(unknown)}; known: {sorted(known)}")
        out = {}
        for k, v in d.items():
            out[k] = tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v)
        return cls(**out)


@dataclass(frozen=True)
class PostureMetrics:
    h_e: float            # m, elbow height above the shoulder
    lat: float            # m, elbow outboard of the shoulder
    psi_deg: float        # swivel
    w_rel: float          # m, wrist height above the shoulder

    def to_json(self) -> dict[str, float]:
        return {"h_e_m": round(self.h_e, 4), "lat_m": round(self.lat, 4), "psi_deg": round(self.psi_deg, 1),
                "w_rel_m": round(self.w_rel, 4)}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def swivel_basis(S, W, outboard) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, r, o): ``a`` along S to W, ``r`` the direction of swivel 0 (down, across ``a``), ``o`` the
    direction of swivel +90 (outboard). With the wrist straight below the shoulder "down" is along ``a``;
    the horizontal direction away from the outboard side then stands in for it."""
    S, W, outboard = (np.asarray(v, float) for v in (S, W, outboard))
    a = _unit(W - S)
    r = DOWN - np.dot(DOWN, a) * a
    if np.linalg.norm(r) < 1e-6:
        r = -outboard - np.dot(-outboard, a) * a
    r = _unit(r)
    o = np.cross(a, r)
    if np.dot(o, outboard) < 0:
        o = -o
    return a, r, o


def posture_metrics(S, E, W, outboard) -> PostureMetrics:
    """Band quantities of one arm; ``outboard`` is the unit direction away from the body on the arm's side."""
    S, E, W, outboard = (np.asarray(v, float) for v in (S, E, W, outboard))
    a, r, o = swivel_basis(S, W, outboard)
    d = E - S
    d = d - np.dot(d, a) * a
    return PostureMetrics(h_e=float(E[2] - S[2]), lat=float(np.dot(E - S, outboard)),
                          psi_deg=float(math.degrees(math.atan2(np.dot(d, o), np.dot(d, r)))),
                          w_rel=float(W[2] - S[2]))


def elbow_ceiling(m: PostureMetrics, band: PostureBand) -> float:
    """Highest allowed ``h_e`` for this wrist height."""
    return max(-band.elbow_below_shoulder_m, band.tall_slope * m.w_rel)


def violations(m: PostureMetrics, band: PostureBand) -> list[str]:
    """What puts a posture outside the band, in words; empty inside it."""
    out = []
    ceiling = elbow_ceiling(m, band)
    if m.h_e > ceiling + 1e-9:
        out.append("elbow above shoulder" if m.h_e > 0 else
                   f"elbow {round(1000 * (m.h_e - ceiling))} mm too high")
    lo, hi = band.swivel_deg
    if not lo - 1e-9 <= m.psi_deg <= hi + 1e-9:
        out.append(f"swivel {m.psi_deg:.0f} deg outside {lo:g} to {hi:g}")
    lo, hi = band.lateral_m
    if not lo - 1e-9 <= m.lat <= hi + 1e-9:
        out.append(f"elbow {m.lat * 1000:.0f} mm {'outboard' if m.lat > 0 else 'inboard'} of the shoulder")
    return out


def in_band(m: PostureMetrics, band: PostureBand) -> bool:
    return not violations(m, band)


def elbow_target(S, W, upper_len: float, fore_len: float, psi_deg: float, outboard) -> np.ndarray:
    """The elbow point at swivel ``psi_deg`` on the circle the elbow can take for a shoulder S and wrist W."""
    S, W = np.asarray(S, float), np.asarray(W, float)
    a, r, o = swivel_basis(S, W, outboard)
    d = float(np.linalg.norm(W - S))
    x = (d * d + upper_len * upper_len - fore_len * fore_len) / (2 * max(d, 1e-9))
    rho = math.sqrt(max(upper_len * upper_len - x * x, 0.0))
    psi = math.radians(psi_deg)
    return S + a * x + rho * (math.cos(psi) * r + math.sin(psi) * o)


def elbow_floor(approach_deg: float, wrist_len: float, fore_len: float, bend_deg: float,
                wrist_margin_deg: float = 20.0) -> float:
    """``c(alpha)``: height of the lowest elbow above the TCP for a hand tilted ``approach_deg`` from straight
    down. ``wrist_len``: TCP to wrist point along the approach axis; ``bend_deg``: the largest angle the
    wrist allows between forearm and approach axis; ``wrist_margin_deg`` is kept off that stop."""
    alpha = math.radians(approach_deg)
    gamma = math.radians(max(bend_deg - wrist_margin_deg, 0.0))
    return wrist_len * math.cos(alpha) + fore_len * math.cos(alpha + gamma)


def min_lift(z_tcp: float, floor: float, shoulder_z_at_zero_lift: float, band: PostureBand = PostureBand()) -> float:
    """Smallest torso lift with ``S_z - elbow_below_shoulder_m >= z_tcp + floor`` (``floor`` = ``c(alpha)``):
    necessary for an in-band posture, not sufficient (reach also binds). Not clipped to the lift range."""
    return z_tcp + floor + band.elbow_below_shoulder_m - shoulder_z_at_zero_lift


@dataclass(frozen=True)
class ArmGeometry:
    """What the band needs of one arm, measured on a robot model: lengths, wrist offset, wrist bend."""
    upper_len: float
    fore_len: float
    #: TCP to wrist point along the approach axis (m)
    wrist_len: float
    #: largest forearm-to-approach angle the wrist allows within its (coupled) limits and their margins
    bend_deg: float
    #: shoulder height at zero torso lift (m, base frame)
    shoulder_z0: float
    outboard: tuple[float, float, float]

    def elbow_floor(self, approach_deg: float, wrist_margin_deg: float = 20.0) -> float:
        return elbow_floor(approach_deg, self.wrist_len, self.fore_len, self.bend_deg, wrist_margin_deg)

    def min_lift(self, z_tcp: float, approach_deg: float, band: PostureBand = PostureBand(),
                 wrist_margin_deg: float = 20.0) -> float:
        return min_lift(z_tcp, self.elbow_floor(approach_deg, wrist_margin_deg), self.shoulder_z0, band)


# --- coupled joint limits ----------------------------------------------------------------------

def coupled_bound_deg(table: Sequence[Sequence[float]], first_deg: float) -> float:
    """``|second| <= table(|first|)``: piecewise linear in degrees, held flat past the last row."""
    xs = [float(r[0]) for r in table]
    ys = [float(r[1]) for r in table]
    return float(np.interp(abs(first_deg), xs, ys))


def coupled_excess_deg(table: Sequence[Sequence[float]], first_rad: float, second_rad: float,
                       margin_deg: float = 0.0) -> float:
    """How far (deg) ``second`` is past its bound at ``first`` with the margin kept; <= 0 inside."""
    return abs(math.degrees(second_rad)) - (coupled_bound_deg(table, math.degrees(first_rad)) - margin_deg)


def project_coupled(table: Sequence[Sequence[float]], first_rad: float, second_rad: float,
                    margin_deg: float = 0.0) -> float:
    """``second`` clipped to its bound at ``first``."""
    bound = math.radians(max(coupled_bound_deg(table, math.degrees(first_rad)) - margin_deg, 0.0))
    return float(np.clip(second_rad, -bound, bound))
