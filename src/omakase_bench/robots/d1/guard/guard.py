"""The D1 motion guard: joint limits, arm against body, arm against arm and same-arm self collision for a
pair of joint vectors.

This is the guard the D1 firmware enforces on every commanded motion (a 5 mm body margin, 45 mm between the
arms' structure), ported unchanged from its Python implementation (Apache-2.0, Omakase Robotics) so that a
motion the bench accepts is one the robot accepts. The model (``d1-guard.urdf``) is the real arm (tubes at
the links' radii, the 97 mm J2/J4 housings, the hand envelope) against the measured torso (boxes and vertical
cylinders), rooted at ``torso_link``; a margin is shell-to-shell air except at the housing cover-plate rims
and tube ends, which stand out of the capsules by up to about 24 mm.

Conventions: angles in degrees, J1..J7; side ``A`` is the left arm (``left_arm_*``, +y), side ``B`` the right.

Checks of :meth:`MotionGuard.check`:
  1. per-joint limits from the URDF, clamped or rejected;
  2. every arm capsule, the hand envelope included, against the torso, head and chassis keep-out shapes;
  3. the two arms' structure capsules at least ``arm_arm_margin_m`` apart, a hand envelope against the other
     arm's structure at the body margin, hand against hand not checked;
  4. same-arm self collision of non-adjacent capsules, skipping pairs bridged by a short link.

The guard protects the arm structure (shoulder to wrist, up to link7) from the torso and the other arm. The
flange and the end effector are the working surfaces and are excluded, except for the hand envelope
(``<side>_ee_hand_envelope_link``): capsules for the gripper, its jaws over their whole travel, its linkage and
the wrist camera, checked against the body, the chest keep-out and the other arm's structure, never against
its own arm or the other hand, so that bimanual contact stays allowed.
"""
from __future__ import annotations

import math

from . import geometry as g
from .urdf_model import UrdfModel, prim_to_world, DEFAULT_URDF

ARM_SIDES = {"A": "left", "B": "right"}
JOINTS_PER_ARM = 7

# Links that sit at/inside the shoulder mount by construction — never
# checked against the body.
DEFAULT_BODY_EXEMPT_LINKS = ("left_arm_base", "right_arm_base",
                             "left_arm_link1", "right_arm_link1")

# --- end-effector / tool exclusion (collision policy, see module docstring) --
# Everything DISTAL of the tool mounting flange (<side>_arm_flange_joint:
# link7 -> flange). These bodies are the working surfaces and are excluded
# from every collision check so bimanual tasks (hands touching the world and
# each other) are not blocked.  link7 and everything proximal is arm
# STRUCTURE and stays checked.
EE_LINK_PREFIXES = ("left_arm_flange", "right_arm_flange", "left_ee_", "right_ee_")


#: The guard model's HAND ENVELOPE links (``<side>_ee_hand_envelope_link``, on
#: the flange; the ``envelope`` model of the end-effector module): the tool's
#: protrusion as capsules. Unlike the excluded EE bodies they ARE checked
#: against the body boxes, the chest keep-out and the other arm's structure,
#: so a jaw tip or the wrist camera cannot be driven into the torso. They are
#: never checked against the same arm (the hand is where its wrist is) or
#: against the other hand (bimanual contact is intended).
HAND_ENVELOPE_SUFFIX = "_hand_envelope_link"


def is_hand_envelope(link: str) -> bool:
    """True if ``link`` is a hand-envelope link (body / other-arm checks only)."""
    return link.endswith(HAND_ENVELOPE_SUFFIX)


def body_name(part: str) -> str:
    """The logical body a collision part belongs to: the text before ``__``.

    A body the URDF cannot give as one primitive is a union of parts named
    ``<body>``, ``<body>__<part>`` (the rounded belly band is three boxes and
    four vertical cylinders); every reason names the body, not the part."""
    return part.split("__", 1)[0]


def is_ee_body(link: str) -> bool:
    """True if `link` is an end-effector / tool body distal of the mounting
    flange (the flange or any end-effector part other than the hand
    envelope).  Such bodies are excluded from ALL guard collision checks; see
    the module docstring."""
    return (any(link.startswith(p) for p in EE_LINK_PREFIXES)
            and not is_hand_envelope(link))

# Body boxes the arms legitimately pass through / live next to.
# ("*_exempt" collision names are also skipped automatically.)
DEFAULT_DISABLED_BODY_BOXES = (
    # chassis geometry is only valid at the lift extension captured in the
    # CAD; enable explicitly when the lift is at that pose.
    "chassis_cover",
    "chassis_body",
    "lift_pole",
)

# --- upper-chest keep-out: an elbow driven into the torso at chest height -----
# The measured torso AABBs of the guard model leave a coverage NOTCH at the upper
# chest / shoulder band (z 0.45..0.56 m): there the only real body is the
# CAD shoulder shell, which is tagged "..._exempt" in the URDF (the shoulder
# mount barrels pass through it) and so contributes no keep-out.  The chest
# boxes that remain there — torso_frame (y +-0.088) / torso_core (y +-0.055)
# — are far NARROWER than the real trunk (CAD shell y +-0.15), so an elbow /
# forearm driven across the chest at working height slipped through.
#
# We close the notch WITHOUT loosening anything: an explicit per-arm chest
# keep-out box that fills the band at the real trunk width, but is offset to
# the CENTRE + FAR half so each arm may still occupy its OWN-SIDE shoulder
# space (where its Base/Link1 barrels legitimately live) at HOME.  The
# dangerous configuration — the elbow/forearm crossing the midline or
# pressing into the sternum — is what this catches.  Radii + margin absorb
# the split.
#
# lo/hi are root-frame (torso_link) AABBs (metres).  Arm 'A' = physical LEFT (+y): it may
# keep its +y shoulder space, so its box covers y in [-0.13, +0.06].  Arm
# 'B' = physical RIGHT (-y): mirror, y in [-0.06, +0.13].
DEFAULT_CHEST_KEEPOUT = {
    "A": ((-0.1245, -0.13, 0.44), (0.1245, 0.06, 0.60)),
    "B": ((-0.1245, -0.06, 0.44), (0.1245, 0.13, 0.60)),
}
# Shoulder-mount links whose barrels live inside the chest band at HOME and
# so are exempt from the chest keep-out (base is already globally body-exempt;
# link1 is the rigid shoulder barrel at y ~ 0.196).  link2 (upper arm) onward
# is NOT exempt: that is the elbow/forearm structure we must protect.
DEFAULT_CHEST_EXEMPT_LINKS = ("left_arm_base", "right_arm_base",
                              "left_arm_link1", "right_arm_link1")


class GuardViolation(Exception):
    """Raised (in mode='raise') when a commanded pose is rejected."""

    def __init__(self, report):
        self.report = report
        super().__init__(str(report))


def _vertical_cylinder(prim, link, tf):
    """``(name, cx, cy, r, z0, z1)`` of a body cylinder whose axis is vertical
    in the root frame; anything else is refused (the guard has no general
    cylinder distance)."""
    w = tf.mul(prim.origin)
    axis = (w.R[0][2], w.R[1][2], w.R[2][2])
    if abs(abs(axis[2]) - 1.0) > 1e-6:
        raise ValueError(f"body link {link} cylinder {prim.name} is not "
                         f"vertical (axis {axis}); only vertical body "
                         "cylinders are supported")
    r, length = prim.size
    return (prim.name, w.t[0], w.t[1], r,
            w.t[2] - length / 2.0, w.t[2] + length / 2.0)


def _exposed_bbox(cyl, boxes):
    """The boxes that make up the part of cylinder ``cyl``'s bounding box
    that none of ``boxes`` (its own body's) covers: box subtraction, one box
    at a time. Everything of the cylinder outside those boxes lies inside
    them."""
    _, cx, cy, r, z0, z1 = cyl
    pieces = [((cx - r, cy - r, z0), (cx + r, cy + r, z1))]
    for blo, bhi in boxes:
        nxt = []
        for lo, hi in pieces:
            if any(bhi[k] <= lo[k] or blo[k] >= hi[k] for k in range(3)):
                nxt.append((lo, hi))
                continue
            lo, hi = list(lo), list(hi)
            for k in range(3):
                if lo[k] < blo[k]:
                    cut = list(hi); cut[k] = blo[k]
                    nxt.append((tuple(lo), tuple(cut)))
                    lo[k] = blo[k]
                if hi[k] > bhi[k]:
                    cut = list(lo); cut[k] = bhi[k]
                    nxt.append((tuple(cut), tuple(hi)))
                    hi[k] = bhi[k]
        pieces = [(lo, hi) for lo, hi in nxt
                  if all(hi[k] - lo[k] > 1e-12 for k in range(3))]
    return pieces or [((cx, cy, z0), (cx, cy, z0))]


class GuardReport:
    """Outcome of a check.  ok == True means safe to send."""

    __slots__ = ("ok", "violations", "clamped", "min_body_clearance",
                 "min_arm_arm", "min_self_clearance", "min_chest_clearance",
                 "min_hand_arm")

    def __init__(self):
        self.ok = True
        self.violations = []      # human-readable strings
        self.clamped = False      # limits were clamped (only in clamp mode)
        self.min_body_clearance = 1e9
        self.min_arm_arm = 1e9
        self.min_self_clearance = 1e9
        self.min_chest_clearance = 1e9
        #: a hand envelope against the OTHER arm's structure (body margin)
        self.min_hand_arm = 1e9

    def add(self, msg):
        self.ok = False
        self.violations.append(msg)

    def __str__(self):
        if self.ok:
            return ("guard: OK (body %.3f m, chest %.3f m, arm-arm %.3f m, "
                    "self %.3f m)"
                    % (self.min_body_clearance, self.min_chest_clearance,
                       self.min_arm_arm, self.min_self_clearance))
        return "guard: REJECT — " + "; ".join(self.violations)


class MotionGuard:
    """URDF-driven joint-limit + self-collision guard for the D1 arms.

    Parameters
    ----------
    urdf_path : str
        Full-body primitives URDF (default: ``d1-guard.urdf`` next to this module).
    body_margin_m : float
        Required clearance between any arm capsule and the torso/head
        keep-out boxes (default 0.005: real air, the model being the shell).
    arm_arm_margin_m : float
        Minimum distance between the two arms' STRUCTURE capsules (default
        0.045: keeps two grippers side by side passing from ~140 mm apart).
        A hand envelope against the other arm's structure is held to
        ``body_margin_m`` instead (real air, like a hand against the body),
        and two hand envelopes are not checked against each other.
    self_margin_m : float
        Extra margin for same-arm non-adjacent pairs (default 0.0, as in
        the firmware).
    clamp_limits : bool
        True (default): out-of-limit joints are clamped to the limit and
        the check continues on the clamped pose.  False: out-of-limit is a
        violation.
    check_body / check_arm_arm / check_self : bool
        Enable/disable individual check classes.
    disabled_body_boxes : iterable of str
        Names of body collision boxes to skip (default: the chassis/lift
        boxes, whose position depends on the lift extension).
    box_pad_m : dict {box_name: pad_metres} or None
        Per-box size correction applied to the body AABBs built from the
        URDF, in metres and on every face: a POSITIVE pad inflates the box
        (lo - pad, hi + pad), a NEGATIVE one shrinks it.  Use it where the
        measured hardware differs from the CAD primitive (e.g. a shell that
        bulges beyond its box) without editing the URDF, which the firmware
        shares.  Unlike `body_margin_m` — one clearance applied to every box
        — this changes the geometry of ONE named box, so a single tight
        region can be padded without widening the whole body keep-out.  An
        unknown box name raises ValueError (a typo must not silently pad
        nothing).
    chest_keepout : dict {side: (lo, hi)} or None
        Per-arm upper-chest keep-out AABBs (root frame) that close the
        shoulder-band coverage notch left by the exempt CAD shoulder shell
        (see DEFAULT_CHEST_KEEPOUT).  None disables the chest keep-out.
    finger_angles_rad : dict
        Optional finger joint angles (default all 0.0 = fingers straight).
    """

    def __init__(self, urdf_path: str = DEFAULT_URDF, *,
                 body_margin_m: float = 0.005,
                 arm_arm_margin_m: float = 0.045,
                 self_margin_m: float = 0.0,
                 clamp_limits: bool = True,
                 check_body: bool = True,
                 check_arm_arm: bool = True,
                 check_self: bool = True,
                 body_exempt_links=DEFAULT_BODY_EXEMPT_LINKS,
                 disabled_body_boxes=DEFAULT_DISABLED_BODY_BOXES,
                 box_pad_m=None,
                 chest_keepout=DEFAULT_CHEST_KEEPOUT,
                 chest_exempt_links=DEFAULT_CHEST_EXEMPT_LINKS,
                 finger_angles_rad=None):
        self.model = UrdfModel(urdf_path)
        self.body_margin_m = body_margin_m
        self.arm_arm_margin_m = arm_arm_margin_m
        self.self_margin_m = self_margin_m
        self.clamp_limits = clamp_limits
        self.check_body = check_body
        self.check_arm_arm = check_arm_arm
        self.check_self = check_self
        self.body_exempt_links = set(body_exempt_links)
        self.disabled_body_boxes = set(disabled_body_boxes)
        self.box_pad_m = dict(box_pad_m or {})
        self.chest_keepout = dict(chest_keepout) if chest_keepout else {}
        self.chest_exempt_links = set(chest_exempt_links)
        self.finger_angles_rad = dict(finger_angles_rad or {})

        m = self.model
        self.joint_names = {
            side: [f"{arm}_arm_joint{i}" for i in range(1, 8)]
            for side, arm in ARM_SIDES.items()}
        self.limits_deg = {
            side: m.limits_deg(names)
            for side, names in self.joint_names.items()}

        # Arm link sets (everything below each mount), ordered by tree depth
        # so the "bridged" rule can measure chain length between links.
        self.arm_links = {
            side: [l for l in m.descendants(f"{arm}_arm_base")]
            for side, arm in ARM_SIDES.items()}
        for side in self.arm_links:
            self.arm_links[side].sort(key=m.chain_depth)
        arm_link_all = {l for ls in self.arm_links.values() for l in ls}

        # Static body AABBs (root frame; computed once).
        tf0 = m.link_transforms({})
        #: ``[(part_name, lo, hi)]`` axis-aligned body boxes and
        #: ``[(part_name, cx, cy, r, z0, z1)]`` vertical body cylinders, in
        #: the root frame; a part belongs to the body ``body_name(part)``.
        self.body_aabbs = []
        self.body_cylinders = []
        for link in m.links:
            if link in arm_link_all:
                continue
            for prim in m.collisions[link]:
                if prim.name.endswith("_exempt"):
                    continue
                if prim.kind == "cylinder":
                    self.body_cylinders.append(
                        _vertical_cylinder(prim, link, tf0[link]))
                    continue
                kind, shape = prim_to_world(prim, link, tf0[link],
                                            prefer_aabb=True)
                if kind != "aabb":
                    raise ValueError(
                        f"body link {link} collision {prim.name} is not an "
                        "axis-aligned box or a vertical cylinder; the guard "
                        "expects static body geometry as those")
                self.body_aabbs.append(shape)

        self._cylinder_exposed = [
            _exposed_bbox(cyl, [(lo, hi) for n, lo, hi in self.body_aabbs
                                if body_name(n) == body_name(cyl[0])])
            for cyl in self.body_cylinders]

        # Per-box size correction (box_pad_m).  Applied AFTER the URDF boxes
        # are built, because the pad is keyed by the primitive name the URDF
        # supplies.  Validate first: a name that matches no box would pad
        # nothing at all, which is a configuration error, not a no-op.
        if self.box_pad_m:
            known = {name for name, _, _ in self.body_aabbs}
            for name in self.box_pad_m:
                if name not in known:
                    raise ValueError(
                        f"box_pad_m names unknown body box {name!r}; known "
                        f"boxes: {sorted(known)}")
            self.body_aabbs = [
                (name,
                 tuple(v - self.box_pad_m.get(name, 0.0) for v in lo),
                 tuple(v + self.box_pad_m.get(name, 0.0) for v in hi))
                for name, lo, hi in self.body_aabbs]

    # ------------------------------------------------------------------ #
    def _body_distances(self, c):
        """``{body: clearance}`` of capsule ``c`` against every enabled body,
        a body's clearance being its nearest part's (exact; the cylinders'
        search is skipped when their bounding box is already no nearer)."""
        out = {}
        for name, lo, hi in self.body_aabbs:
            key = body_name(name)
            if key in self.disabled_body_boxes or name in self.disabled_body_boxes:
                continue
            d = g.seg_aabb_distance(c.a, c.b, lo, hi) - c.r
            if d < out.get(key, math.inf):
                out[key] = d
        for (name, cx, cy, r, z0, z1), exposed in zip(self.body_cylinders,
                                                      self._cylinder_exposed):
            key = body_name(name)
            if key in self.disabled_body_boxes or name in self.disabled_body_boxes:
                continue
            best = out.get(key, math.inf)
            # Only the part of the cylinder its body's boxes leave uncovered
            # can be nearer than they are, and it lies inside the ``exposed``
            # boxes: a lower bound that skips the search for most capsules.
            lower = min(g.seg_aabb_distance(c.a, c.b, elo, ehi)
                        for elo, ehi in exposed) - c.r
            if lower >= best:
                continue
            d = g.seg_vcyl_distance(c.a, c.b, cx, cy, r, z0, z1) - c.r
            if d < best:
                out[key] = d
        return out

    # ------------------------------------------------------------------ #
    def clamp(self, side: str, joints_deg):
        """Per-joint limit clamp.  Returns (clamped_list, was_clamped)."""
        if side not in ARM_SIDES:
            raise ValueError(f"arm must be 'A' or 'B', got {side!r}")
        if len(joints_deg) != JOINTS_PER_ARM:
            raise ValueError(f"expected {JOINTS_PER_ARM} joints, got "
                             f"{len(joints_deg)}")
        out, changed = [], False
        for q, (lo, hi) in zip(joints_deg, self.limits_deg[side]):
            c = min(max(float(q), lo), hi)
            if c != float(q):
                changed = True
            out.append(c)
        return out, changed

    # ------------------------------------------------------------------ #
    def _arm_capsules(self, side: str, joints_deg):
        """Checked world capsules of one arm at the given joint vector (deg).

        End-effector / tool bodies (is_ee_body: the flange and the end
        effector) are NOT returned: they are excluded from every collision
        check by the guard's collision policy (module docstring).  `tfs` still holds the
        FK of every link (including the EE) for callers that need it."""
        m = self.model
        q = {n: math.radians(v)
             for n, v in zip(self.joint_names[side], joints_deg)}
        q.update(self.finger_angles_rad)
        tfs = m.link_transforms(q)
        caps = []
        for link in self.arm_links[side]:
            if is_ee_body(link):              # tool side: excluded from checks
                continue
            for prim in m.collisions[link]:
                if "_cap_" in prim.name:      # capsule end-sphere duplicates
                    continue
                kind, shape = prim_to_world(prim, link, tfs[link],
                                            prefer_aabb=False)
                assert kind == "capsule"
                caps.append(shape)
        return caps, tfs

    def _chain_points(self, side, tfs):
        """Joint origin positions along the arm's serial chain (for the
        bridged-short-link rule), ordered root -> tip."""
        pts = {}
        for link in self.arm_links[side]:
            pts[link] = tfs[link].t
        return pts

    def _bridged(self, side, cap_i, cap_j, tfs):
        """True if the chain STRICTLY BETWEEN the two capsules' links is
        shorter in total than the two radii (the capsules then overlap by
        construction -> skip the pair), as the firmware does: for its
        pair (i, j) it sums |pts[k+1]-pts[k]| for k in i+1..j-1, i.e. the
        segments of the intermediate links only."""
        m = self.model
        order = {l: i for i, l in enumerate(self.arm_links[side])}
        li, lj = cap_i.link, cap_j.link
        if order[li] > order[lj]:
            li, lj = lj, li
        # walk parents from lj toward li; each hop l->p contributes the
        # length of p's link segment EXCEPT the final hop into li itself
        # (that segment belongs to capsule i, not to the gap between them).
        total = 0.0
        l = lj
        while l in m.parent_link:
            p = m.parent_link[l]
            if p == li:
                return total < cap_i.r + cap_j.r
            if p not in order:      # left the arm subtree: not the same chain
                return False
            total += g.norm(g.sub(tfs[l].t, tfs[p].t))
            l = p
        return False

    def _adjacent(self, la, lb):
        return self.model.parent_link.get(la) == lb or \
            self.model.parent_link.get(lb) == la

    # ------------------------------------------------------------------ #
    def check(self, joints_a_deg=None, joints_b_deg=None) -> GuardReport:
        """Full check of one or both arms' commanded joint vectors (deg,
        J1..J7).  Pass one arm as None to skip it (its checks — and the
        arm-arm check — are then skipped)."""
        rep = GuardReport()
        arms = {}
        for side, joints in (("A", joints_a_deg), ("B", joints_b_deg)):
            if joints is None:
                continue
            clamped, changed = self.clamp(side, joints)
            if changed:
                if self.clamp_limits:
                    rep.clamped = True
                else:
                    for i, (q, c) in enumerate(zip(joints, clamped)):
                        if float(q) != c:
                            lo, hi = self.limits_deg[side][i]
                            rep.add(f"arm {side} J{i + 1}={float(q):.1f} deg "
                                    f"outside [{lo:.0f}, {hi:.0f}]")
            arms[side] = clamped
        if not rep.ok:
            return rep

        caps, tfs = {}, {}
        for side, joints in arms.items():
            caps[side], tfs[side] = self._arm_capsules(side, joints)

        if self.check_body:
            for side in arms:
                for c in caps[side]:
                    if c.link in self.body_exempt_links:
                        continue
                    for name, d in self._body_distances(c).items():
                        rep.min_body_clearance = min(rep.min_body_clearance, d)
                        if d < self.body_margin_m:
                            rep.add(f"arm {side} link {c.link} within "
                                    f"{max(d, 0):.3f} m of body box {name} "
                                    f"(margin {self.body_margin_m:.3f})")
                # per-arm upper-chest keep-out (closes the shoulder-band notch
                # where only the exempt CAD shell exists — see DEFAULT_CHEST_
                # KEEPOUT): the elbow / forearm crossing into the chest.
                kbox = self.chest_keepout.get(side)
                if kbox is not None:
                    lo, hi = kbox
                    for c in caps[side]:
                        if c.link in self.chest_exempt_links:
                            continue
                        d = g.seg_aabb_distance(c.a, c.b, lo, hi) - c.r
                        rep.min_chest_clearance = min(rep.min_chest_clearance, d)
                        if d < self.body_margin_m:
                            rep.add(f"arm {side} link {c.link} within "
                                    f"{max(d, 0):.3f} m of chest keep-out "
                                    f"(margin {self.body_margin_m:.3f})")
        if self.check_arm_arm and "A" in arms and "B" in arms:
            for ca in caps["A"]:
                if ca.link in self.body_exempt_links:
                    continue
                for cb in caps["B"]:
                    if cb.link in self.body_exempt_links:
                        continue
                    hand = is_hand_envelope(ca.link) or is_hand_envelope(cb.link)
                    if is_hand_envelope(ca.link) and is_hand_envelope(cb.link):
                        continue          # hand-hand contact is intended
                    d = g.seg_seg_distance(ca.a, ca.b, cb.a, cb.b) - ca.r - cb.r
                    # A hand against the other arm's structure is real
                    # shell-to-shell air, like a hand against the body; the
                    # wider arm-arm margin stands in for arm links only.
                    margin = self.body_margin_m if hand else self.arm_arm_margin_m
                    if hand:
                        rep.min_hand_arm = min(rep.min_hand_arm, d)
                    else:
                        rep.min_arm_arm = min(rep.min_arm_arm, d)
                    if d < margin:
                        rep.add(f"arm A {ca.link} vs arm B {cb.link}: "
                                f"{max(d, 0):.3f} m < {margin:.3f}")
        if self.check_self:
            for side in arms:
                cs = [c for c in caps[side]
                      if c.link not in self.body_exempt_links
                      and not is_hand_envelope(c.link)]
                for i in range(len(cs)):
                    for j in range(i + 1, len(cs)):
                        ci, cj = cs[i], cs[j]
                        if ci.link == cj.link:
                            continue
                        if self._adjacent(ci.link, cj.link):
                            continue
                        if self._bridged(side, ci, cj, tfs[side]):
                            continue
                        d = (g.seg_seg_distance(ci.a, ci.b, cj.a, cj.b)
                             - ci.r - cj.r - self.self_margin_m)
                        rep.min_self_clearance = min(rep.min_self_clearance, d)
                        if d < 0.0:
                            rep.add(f"arm {side} self: {ci.link} vs "
                                    f"{cj.link} penetrating {-d:.3f} m")
        return rep

    # convenience -------------------------------------------------------- #
    def guard(self, joints_a_deg=None, joints_b_deg=None):
        """check() and raise GuardViolation on rejection.  Returns the
        (possibly limit-clamped) joint vectors."""
        rep = self.check(joints_a_deg, joints_b_deg)
        if not rep.ok:
            raise GuardViolation(rep)
        out = []
        for side, joints in (("A", joints_a_deg), ("B", joints_b_deg)):
            out.append(None if joints is None else self.clamp(side, joints)[0])
        return out[0], out[1]
