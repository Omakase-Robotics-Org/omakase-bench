"""Layouts and reference moves of the tabletop tasks whose YAML opts into posture.

    clutter_pick_angled   the ``clutter_pick`` row turned about its centre (``params.row_turn_deg``): with the
                          elbow below the shoulder the wrist limits leave no quarter turn of the hand, so
                          jaws that must close across the row need the row turned instead
    sort (moves)          ``params.pick_order: nearest_first`` takes the cylinder nearest the robot first, so a
                          tilted hand never leans over one that still stands

Kept apart from :mod:`.generators`, whose file is part of the hash of ``manip@1``. The success checks are those of
:mod:`.generators`.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from ....core.backend import OracleSnapshot
from ....core.task import SceneSpec
from . import generators
from .generators import Values

_ROW = "in a row parallel to the y axis"


def clutter_pick_angled(scene: SceneSpec, rng: np.random.Generator, p: Mapping[str, Any]) -> tuple[SceneSpec, Values]:
    """``clutter_pick`` with its row turned by ``row_turn_deg``, the outer end towards the robot."""
    scene, values = generators.clutter_pick(scene, rng, p)
    pts = np.array([o.pos[:2] for o in scene.objects])
    centre = np.array([float(np.mean(p["x"])), math.copysign(float(p["y_abs"]), pts[:, 1].sum())])
    turn = math.radians(float(p["row_turn_deg"])) * np.sign(centre[1])
    rot = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    objects = tuple(replace(o, pos=(*(float(v) for v in centre + rot @ (xy - centre)), o.pos[2]))
                    for o, xy in zip(scene.objects, pts))
    layout = values["layout"]
    if _ROW not in layout:
        raise ValueError("the clutter_pick layout text no longer describes its row")
    x = f"at x {generators._mm(p['x'][0])}..{generators._mm(p['x'][1])}, centred near "
    layout = layout.replace(_ROW, f"in a row turned {float(p['row_turn_deg']):.0f} deg from the y axis, its outer end "
                                  "nearer the robot").replace(x, f"centred near x={generators._mm(centre[0])}, ")
    return replace(scene, objects=objects), {**values, "layout": layout}


def clutter_pick_moves(snap: OracleSnapshot, v: Mapping[str, Any], p: Mapping[str, Any]) -> list[dict]:
    """The published move, its quarter turn reduced by the row's turn."""
    moves = generators.clutter_pick_moves(snap, v, p)
    if "row_turn_deg" not in p:
        return moves
    turn = float(p["row_turn_deg"])
    return [{**m, "yaw": m["yaw"] - math.copysign(turn, m["yaw"])} for m in moves]


def sort_moves(snap: OracleSnapshot, v: Mapping[str, Any], p: Mapping[str, Any]) -> list[dict]:
    order = p.get("pick_order", "listed")
    if order == "listed":
        return generators.sort_moves(snap, v, p)
    if order != "nearest_first":
        raise ValueError(f"params.pick_order must be listed or nearest_first, not {order!r}")
    names = sorted(v["colours"], key=lambda k: snap.initial[k][0])
    return generators.sort_moves(snap, {**v, "colours": {k: v["colours"][k] for k in names}}, p)


#: task id -> pick-and-place moves for the scripted solver
MOVES = {**generators.MOVES, "manip/sort": sort_moves, "manip/clutter_pick": clutter_pick_moves}
