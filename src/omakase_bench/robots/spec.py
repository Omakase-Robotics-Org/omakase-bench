"""A robot preset: a URDF plus a small ``robot.yaml`` naming its joint groups.

Every backend and every subject sees a robot through this description, so a
new robot (or a new revision of one) is a new preset directory, not new code.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

PRESETS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Finger:
    joint: str
    open: float
    closed: float


@dataclass(frozen=True)
class EndEffector:
    name: str
    type: str
    link: str
    tcp_link: str
    approach_axis: tuple[float, float, float]
    fingers: tuple[Finger, ...]
    pad_links: tuple[str, ...]
    max_opening: float
    force: float
    #: fingertip pads: length along the jaw from its tip, and the part of it a grasp may touch (m);
    #: 0 when the preset does not declare pads
    pad_length: float = 0.0
    pad_band: float = 0.0
    #: distance of the fingertip centre past the TCP along the approach axis, jaws (open, closed)
    fingertip_offset: tuple[float, float] = (0.0, 0.0)
    #: wrist angle of the "down" orientation that end-effector rows call yaw 0 (deg)
    yaw_zero_deg: float = 0.0
    #: fingertip distance past the TCP along the approach axis that scripted programs plan with (m)
    tip_reach: float = 0.0


@dataclass(frozen=True)
class PosturePoint:
    """A point of the arm the posture band reads: the anchor of ``joint``, or ``offset`` (m) in ``link``."""
    joint: str = ""
    link: str = ""
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ArmPosture:
    """``arms.<arm>.posture``: the shoulder, elbow and wrist points of the arm and its posture band
    (:mod:`omakase_bench.harness.kinematics.posture`). Lengths and the wrist offset are measured on the model."""
    shoulder: PosturePoint
    elbow: PosturePoint
    wrist: PosturePoint
    #: named poses a full IK solve starts from after the current joints
    seeds: tuple[str, ...] = ("home",)
    #: the band's fields (``PostureBand``); empty: the defaults
    band: Mapping[str, Any] = field(default_factory=dict)
    #: unit direction away from the body on the arm's side; default from ``side`` (left +y, right -y)
    outboard: tuple[float, float, float] = (0.0, 1.0, 0.0)
    #: the working posture IK stays near: home plus these joint offsets (deg)
    ready_offset_deg: Mapping[str, float] = field(default_factory=dict)
    #: per-joint weight of the distance from the working posture and of the travel from the current joints
    weights: tuple[float, ...] = ()
    #: a joint kept near the working posture (``PostureExcursion``); None: none
    excursion: "PostureExcursion | None" = None
    #: named alternative working postures, each a ``ready_offset_deg`` mapping; chosen with
    #: ``PostureSolver(ready=<name>)``
    ready_postures: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    #: the posture solver refuses answers with the elbow point above the shoulder point
    elbow_below_shoulder: bool = False


@dataclass(frozen=True)
class PostureExcursion:
    """``posture.excursion``: ``joint`` costs ``weight`` per rad^2 beyond ``deadband_deg`` from the working
    posture, and no IK answer goes past ``cap_deg``."""
    joint: str
    deadband_deg: float
    cap_deg: float
    weight: float
    #: the reference is home plus this offset (deg); None: the working posture
    ref_offset_deg: float | None = None
    #: "both", or "below": only the joint below the reference is limited
    side: str = "both"


@dataclass(frozen=True)
class CoupledLimit:
    """``|second joint| <= table(|first joint|) - margin_deg``: piecewise linear in degrees."""
    joints: tuple[str, str]
    table: tuple[tuple[float, float], ...]
    margin_deg: float = 0.0


@dataclass(frozen=True)
class Arm:
    name: str
    joints: tuple[str, ...]
    end_effector: str
    home: tuple[float, ...]
    max_joint_speed: float
    #: joints that reach their targets first when the arm leaves its home in stages
    leave_home_first: tuple[str, ...] = ()
    #: "left" or "right" of the base frame (+y is left); '' for an arm that serves both sides
    side: str = ""
    #: first joint of the chain whose links are checked against the robot's own body; the links
    #: before it sit at the arm's mount and touch the body by construction
    self_collision_from: str = ""
    #: shoulder, elbow and wrist points and the posture band; None: no posture prior or metrics
    posture: ArmPosture | None = None
    #: the preset's own home while ``home`` is another pose (:meth:`RobotSpec.with_home`); empty: ``home``
    preset_home: tuple[float, ...] = ()

    @property
    def posture_home(self) -> tuple[float, ...]:
        """The home the posture offsets count from: a task that starts the arm elsewhere keeps the working posture."""
        return self.preset_home or self.home


@dataclass(frozen=True)
class Camera:
    name: str
    link: str
    fovy: float
    width: int
    height: int
    #: working range of the camera's depth stream along the optical axis (m); None = no depth
    depth_range: tuple[float, float] | None = None
    description: str = ""                 # the sensor, as stated to models


DRIVES = ("holonomic", "differential")
SIDES = ("left", "right")


@dataclass(frozen=True)
class Actuation:
    """Position servos of the simulated joints, per joint group: (kp, force limit)."""
    base_linear: tuple[float, float] = (60000.0, 6000.0)
    base_yaw: tuple[float, float] = (30000.0, 3000.0)
    lift: tuple[float, float] = (40000.0, 4000.0)
    #: the first ``arm_proximal_joints`` joints of an arm carry the rest of it
    arm_proximal: tuple[float, float] = (800.0, 150.0)
    arm_distal: tuple[float, float] = (200.0, 40.0)
    arm_proximal_joints: int = 4
    #: kp of the fingers; their force limit is the end effector's ``force``
    finger_kp: float = 3000.0
    other: tuple[float, float] = (50.0, 10.0)
    #: servo lag of each planar joint of a differential base (s)
    base_lag_s: float = 0.095


@dataclass(frozen=True)
class MobileBase:
    x: str
    y: str
    yaw: str
    max_speed: float
    max_yaw_rate: float
    footprint: tuple[tuple[float, float], ...]   # polygon in the base frame
    #: "holonomic" moves in any planar direction; "differential" (two driven wheels)
    #: only moves along its heading while turning, so it has no lateral velocity
    drive: str = "holonomic"

    @property
    def differential(self) -> bool:
        return self.drive == "differential"


@dataclass(frozen=True)
class RobotSpec:
    name: str
    version: int
    urdf_path: Path
    base_link: str
    arms: Mapping[str, Arm]
    end_effectors: Mapping[str, EndEffector]
    cameras: Mapping[str, Camera]
    mobile_base: MobileBase | None
    lift_joint: str | None
    lift_range: tuple[float, float]
    lift_speed: float
    neck: Mapping[str, str]
    defaults: Mapping[str, Any] = field(default_factory=dict)
    preset_dir: Path = Path(".")
    visuals: Mapping[str, Path] = field(default_factory=dict)
    default_visual: str = ""
    #: named joint poses of the preset (``spec.json`` ``poses`` and ``robot.yaml`` ``poses``):
    #: pose -> joint -> value; a pose may also set the torso lift (its joint is then in the map)
    poses: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    actuation: Actuation = Actuation()
    #: name pattern of collision geoms left out of the robot's self-clearance check
    exempt_geoms: str = "*_exempt"
    #: registered name of the robot's IK solver (``harness/kinematics/ik.py``)
    ik_solver: str = "dls"
    #: the robot's own command API (``api`` block), read by its adapter (``harness/command_api.py``)
    api: Mapping[str, Any] = field(default_factory=dict)
    #: on-robot defaults of the real backend (``real`` block): camera devices and topics, the calibration
    #: file, the lease
    real: Mapping[str, Any] = field(default_factory=dict)
    #: joint limits that depend on another joint (``coupled_limits``), which the URDF cannot state
    coupled_limits: tuple[CoupledLimit, ...] = ()
    #: the robot's motion guard (:mod:`omakase_bench.robots.guard`): a module of ``omakase_bench.robots``
    guard: str | None = None

    def motion_guard(self):
        """The robot's :class:`~omakase_bench.robots.guard.Guard`, or None (built once)."""
        if not self.guard:
            return None
        cache = _GUARDS.get(self.guard)
        if cache is None:
            from .guard import load_guard
            cache = _GUARDS[self.guard] = load_guard(self.guard)
        return cache

    def arm_for(self, y: float) -> str:
        """The arm on the side of a point at ``y`` in the base frame; the first arm when none is on that side."""
        side = "left" if y >= 0 else "right"
        return next((n for n, a in self.arms.items() if a.side == side), next(iter(self.arms)))

    def pose_lift(self, pose: str) -> float | None:
        """The torso lift a named pose sets, or None when it sets arm joints only."""
        if not pose or not self.lift_joint:
            return None
        v = self.pose(pose).get(self.lift_joint)
        return None if v is None else float(v)

    def pose(self, name: str) -> Mapping[str, float]:
        if name not in self.poses:
            raise ValueError(f"robot {self.name} has no pose {name!r}; poses: {sorted(self.poses)}")
        return self.poses[name]

    def pose_arm_targets(self, name: str) -> dict[str, float]:
        """Arm joint values of a named pose (every arm joint of the preset)."""
        named = self.pose(name)
        return {j: float(named[j]) for a in self.arms.values() for j in a.joints}

    def with_home(self, pose: str) -> "RobotSpec":
        """This preset with every arm's home replaced by the named pose ('' keeps the preset's home)."""
        if not pose:
            return self
        from dataclasses import replace
        named = self.pose(pose)
        arms = {n: replace(a, home=tuple(float(named[j]) for j in a.joints), preset_home=a.posture_home) for n, a in self.arms.items()}
        return replace(self, arms=arms)

    def visual_urdf(self, variant: str | None = None) -> Path:
        """The URDF to build a simulation model from: same kinematics and collisions,
        visuals per ``variant`` (``OMAKASE_BENCH_VISUAL`` or the preset default)."""
        import os
        variant = variant or os.environ.get("OMAKASE_BENCH_VISUAL") or self.default_visual
        if not variant or variant not in self.visuals:
            return self.urdf_path
        path = self.visuals[variant]
        return path if path.exists() else self.urdf_path

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.urdf_path.read_bytes())
        for extra in ("robot.yaml", "spec.json"):
            if (self.preset_dir / extra).exists():
                h.update((self.preset_dir / extra).read_bytes())
        return h.hexdigest()

    def hand_of(self, arm: str) -> EndEffector:
        return self.end_effectors[self.arms[arm].end_effector]

    def default_joint_positions(self) -> dict[str, float]:
        q: dict[str, float] = {}
        for arm in self.arms.values():
            q.update(zip(arm.joints, arm.home))
        for ee in self.end_effectors.values():
            for f in ee.fingers:
                q[f.joint] = f.open
        if self.lift_joint:
            q[self.lift_joint] = float(self.defaults.get("lift", 0.0))
        neck = self.defaults.get("neck", {})
        for key, joint in self.neck.items():
            q[joint] = float(neck.get(key, 0.0))
        return q


_GUARDS: dict = {}


def load_robot(name_or_dir: str | Path) -> RobotSpec:
    """``d1`` (a shipped preset) or a path to a directory holding ``robot.yaml``."""
    d = Path(name_or_dir)
    if not (d / "robot.yaml").exists():
        d = PRESETS_DIR / str(name_or_dir)
    if not (d / "robot.yaml").exists():
        known = sorted(p.name for p in PRESETS_DIR.iterdir() if (p / "robot.yaml").exists())
        raise FileNotFoundError(f"no robot preset {name_or_dir!r}; known: {known}")
    raw = yaml.safe_load((d / "robot.yaml").read_text())
    ees = {
        n: EndEffector(n, e["type"], e["link"], e["tcp_link"], tuple(e["approach_axis"]),
                       tuple(Finger(f["joint"], f["open"], f["closed"]) for f in e.get("fingers", [])),
                       tuple(e.get("pad_links", ())), float(e.get("max_opening", 0.0)),
                       float(e.get("force", 20.0)), float(e.get("pad_length", 0.0)),
                       float(e.get("pad_band", 0.0)),
                       (float((e.get("fingertip_offset") or {}).get("open", 0.0)),
                        float((e.get("fingertip_offset") or {}).get("closed", 0.0))),
                       float(e.get("yaw_zero_deg", 0.0)),
                       float(e.get("tip_reach", (e.get("fingertip_offset") or {}).get("open", 0.0))))
        for n, e in raw.get("end_effectors", {}).items()}
    poses = {}
    if (d / "spec.json").exists():
        poses = json.loads((d / "spec.json").read_text()).get("poses", {})
    lift_joint = (raw.get("torso_lift") or {}).get("joint")
    for name, p in (raw.get("poses") or {}).items():
        joints = {k: float(v) for k, v in (p.get("joints") or {}).items()}
        if "lift" in p:
            if not lift_joint:
                raise ValueError(f"{d / 'robot.yaml'}: pose {name} sets a lift, but the robot has no torso lift")
            joints[lift_joint] = float(p["lift"])
        poses[name] = joints

    def home(a) -> tuple[float, ...]:
        if isinstance(a["home"], str):
            pose = poses[a["home"]]
            return tuple(float(pose[j]) for j in a["joints"])
        return tuple(float(v) for v in a["home"])

    def arm(n: str, a) -> Arm:
        joints = tuple(a["joints"])
        side = a.get("side", n if n in SIDES else "")
        first = a.get("self_collision_from", joints[min(2, len(joints) - 1)])
        if side not in ("", *SIDES):
            raise ValueError(f"{d / 'robot.yaml'}: arms.{n}.side must be one of {SIDES}, got {side!r}")
        if first not in joints:
            raise ValueError(f"{d / 'robot.yaml'}: arms.{n}.self_collision_from {first!r} is not a joint of the arm")
        return Arm(n, joints, a["end_effector"], home(a), float(a.get("max_joint_speed", 1.0)),
                   tuple(a.get("leave_home_first", ())), side, first, _posture(n, a.get("posture"), side, d))

    arms = {n: arm(n, a) for n, a in raw.get("arms", {}).items()}
    act = raw.get("actuation") or {}
    unknown = set(act) - {f.name for f in dataclasses.fields(Actuation)}
    if unknown:
        raise ValueError(f"{d / 'robot.yaml'}: actuation has unknown field(s) {sorted(unknown)}")
    actuation = Actuation(**{k: (tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v) for k, v in act.items()})
    cams = {n: Camera(n, c["link"], float(c.get("fovy", 60.0)), int(c.get("width", 640)),
                      int(c.get("height", 480)),
                      tuple(float(v) for v in c["depth_range"]) if c.get("depth_range") else None,
                      str(c.get("description", "")))
            for n, c in raw.get("cameras", {}).items()}
    mb = raw.get("mobile_base")
    base = None
    if mb:
        drive = mb.get("drive", "holonomic")
        if drive not in DRIVES:
            raise ValueError(f"{d / 'robot.yaml'}: mobile_base.drive must be one of {DRIVES}, got {drive!r}")
        base = MobileBase(mb["joints"]["x"], mb["joints"]["y"], mb["joints"]["yaw"],
                          float(mb.get("max_speed", 0.5)), float(mb.get("max_yaw_rate", 1.0)),
                          tuple(tuple(float(v) for v in p) for p in mb["footprint"]), drive)
    lift = raw.get("torso_lift") or {}
    return RobotSpec(
        name=raw["name"], version=int(raw.get("version", 1)), urdf_path=d / raw["urdf"],
        base_link=raw.get("base_link", ""), arms=arms, end_effectors=ees, cameras=cams,
        mobile_base=base, lift_joint=lift.get("joint"),
        lift_range=tuple(lift.get("range", (0.0, 0.0))), lift_speed=float(lift.get("speed", 0.05)),
        neck=dict(raw.get("neck") or {}), defaults=raw.get("defaults") or {}, preset_dir=d,
        visuals={k: d / v for k, v in (raw.get("visuals") or {}).items()},
        default_visual=raw.get("default_visual", ""), poses=poses, actuation=actuation,
        exempt_geoms=str((raw.get("collision") or {}).get("exempt_geoms", "*_exempt")),
        ik_solver=str((raw.get("ik") or {}).get("solver", "dls")), api=raw.get("api") or {}, real=raw.get("real") or {},
        coupled_limits=tuple(_coupled(c, d) for c in raw.get("coupled_limits") or ()),
        guard=raw.get("guard"))


def _point(v: Any, where: str) -> PosturePoint:
    if isinstance(v, str):
        return PosturePoint(joint=v)
    if isinstance(v, Mapping) and "link" in v:
        return PosturePoint(link=str(v["link"]), offset=tuple(float(x) for x in v.get("offset", (0, 0, 0))))
    raise ValueError(f"{where}: a posture point is a joint name or {{link, offset}}, got {v!r}")


def _posture(arm: str, p: Any, side: str, d: Path) -> ArmPosture | None:
    if not p:
        return None
    where = f"{d / 'robot.yaml'}: arms.{arm}.posture"
    missing = {"shoulder", "elbow", "wrist"} - set(p)
    if missing:
        raise ValueError(f"{where}: missing {sorted(missing)}")
    unknown = set(p) - {"shoulder", "elbow", "wrist", "seeds", "band", "outboard", "ready_offset_deg", "weights",
                        "excursion", "ready_postures", "elbow_below_shoulder"}
    if unknown:
        raise ValueError(f"{where}: unknown field(s) {sorted(unknown)}")
    from ..harness.kinematics.posture import PostureBand
    PostureBand.from_mapping(p.get("band"))          # reject a malformed band at load
    outboard = p.get("outboard") or ((0.0, -1.0, 0.0) if side == "right" else (0.0, 1.0, 0.0))
    return ArmPosture(_point(p["shoulder"], where), _point(p["elbow"], where), _point(p["wrist"], where),
                      tuple(p.get("seeds", ("home",))), dict(p.get("band") or {}),
                      tuple(float(v) for v in outboard),
                      {str(k): float(v) for k, v in (p.get("ready_offset_deg") or {}).items()},
                      tuple(float(w) for w in p.get("weights") or ()), _excursion(p.get("excursion"), where),
                      {str(n): {str(k): float(v) for k, v in (o or {}).items()}
                       for n, o in (p.get("ready_postures") or {}).items()},
                      bool(p.get("elbow_below_shoulder", False)))


def _excursion(e: Any, where: str) -> PostureExcursion | None:
    if not e:
        return None
    need = {"joint", "deadband_deg", "cap_deg", "weight"}
    if not need <= set(e) or set(e) - need - {"ref_offset_deg", "side"}:
        raise ValueError(f"{where}.excursion: needs joint, deadband_deg, cap_deg and weight (optional ref_offset_deg, "
                         f"side), got {sorted(e)}")
    side = str(e.get("side", "both"))
    if side not in ("both", "below"):
        raise ValueError(f"{where}.excursion.side: 'both' or 'below', got {side!r}")
    ref = e.get("ref_offset_deg")
    return PostureExcursion(str(e["joint"]), float(e["deadband_deg"]), float(e["cap_deg"]), float(e["weight"]),
                            None if ref is None else float(ref), side)


def _coupled(c: Mapping[str, Any], d: Path) -> CoupledLimit:
    joints = tuple(c["joints"])
    table = tuple((float(a), float(b)) for a, b in c["table"])
    if len(joints) != 2 or len(table) < 2 or any(b[0] <= a[0] for a, b in zip(table, table[1:])):
        raise ValueError(f"{d / 'robot.yaml'}: coupled_limits: two joints and a table with rising first values, got {dict(c)}")
    return CoupledLimit(joints, table, float(c.get("margin_deg", 0.0)))
