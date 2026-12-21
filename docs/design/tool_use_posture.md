# Human-like arm posture in the IK, tool grasps, and a tool-use suite (`tools@1`)

Status: design. Nothing in `src/` changes on this branch. Every number comes from CPU prototypes in
`tools/design/tool_use_posture/` (MuJoCo and numpy, no GPU, no model calls; about 20 minutes in total), whose
summaries are in `tools/design/tool_use_posture/results/`. The prototypes are previews; the gates of section 9
decide.

Two additions:

1. The bench's IK returns elbow-up arm postures for most targets, because the published tasks grasp with the
   jaws straight down. Part A adds a posture prior shared by the robot API, the `ee` interface and the scripted
   solutions, declared per robot in `robot.yaml`, and conventions for grasping tools.
2. Part B adds a suite of tasks in which the robot has to do something *with* a tool. The headline task is
   tightening a screw with a screwdriver.

## 0. Decisions

| # | Decision | Basis |
| --- | --- | --- |
| A1 | The posture prior lives in this repository: pure geometry in `harness/kinematics/posture.py`, the solver in `harness/kinematics/posture_ik.py`, registered as IK solver `dls_posture`. The modules depend on nothing outside the bench, so a motion library can carry the same algorithm as a pluggable solver by copying them with their tests. | The bench is public, robot-agnostic and already has the plug point (`IKSolver`, `robot.yaml`); section 2.1 |
| A2 | A robot declares three joints per arm whose anchors are the shoulder, elbow and wrist points, and the band, in `robot.yaml` (`arms.<arm>.posture`). No block: no prior, no posture metrics, behaviour as today. | Section 2.2; the prototype derives lengths and the wrist offset from those three names |
| A3 | Three layers: a swivel-targeted elbow task in the IK, a tilted approach from the robot's side, and a torso-lift rule. The IK layer alone does not fix a jaws-down grasp. | EXP-A1: jaws-down tasks stay at 4 to 10 % in band with the IK layer; EXP-A2: 63 to 78 % with all three |
| A4 | Published suites do not change. The prior is opt-in per task (`posture:` in the task YAML); `core@2` and `manip@2` adopt it once their reference solutions pass with it. Posture is measured in every run and never part of success. | Suites are frozen by hash (D25); EXP-A2 changes the reference programs |
| A5 | The coupled wrist limit of the D1 (joint 7 against joint 6) is declared in `robot.yaml` (`coupled_limits`) and enforced by the IK and the joint command path for tasks that opt in. | EXP-A1: the published reference solutions are outside the measured limit in 8 to 61 % of samples |
| A6 | Tool grasp frames are object metadata (`tool:` on a scene object): tool axis, working end, handle. A grasp is `G(theta)` computed by the harness from that and the gripper's pad geometry. The robot API gains a general orientation and a grasp helper; `ee` rows already carry yaw and tilt. | Section 4 |
| A7 | Continuation solves stay on the arm's branch: one descent from the seed, its null-space reference at most 2 deg per joint from the seed toward the working posture; full solves drop candidates that swing a joint 35 deg further than the current-joint candidate; equivalent hand orientations are tried until one has a straight line. | Section 2.4: `manip/sort` 16/20 to 20/20, `core/press_button` seed 14 fixed; screw strokes' maximum flare 56.4 to 22.2 deg |
| A8 | The working posture agrees with teleoperation: its home pose is the bench's home, and its stick turns joint 7 positive on the right arm and negative on the left (45 deg/s). Its READY pose is found by IK at run time, with no fixed joint offset, so the bench's `ready_offset_deg` is not copied from it; only the sign convention is. | Comparison of the stick mapping with section 2.4 |
| B1 | A screw is two joints (turn, advance) coupled through a fixed tendon held at zero length by a tendon equality. A joint equality is not usable. | EXP-B1: joint equality 146 mm off under 30 N; tendon 0.037 mm |
| B2 | Thread torque is the friction loss of the turn joint, set before every physics step from the turn angle: running torque, then a linear rise past snug, then stripped. The result of a tightening is the *equivalent tightening torque* at the final angle. | Section 6.2; creep 2.3 deg in 20 s at 80 % of the thread torque, back-drive 0.006 deg under 60 N |
| B3 | The tip engages through torsional friction of one contact in a round recess: largest torque = `r_eff` x axial force. The geometric blade-in-slot model is rejected. | EXP-B1: torsion 40/40 seated, cam-out torque linear in force (slope 0.0250 m for `r_eff` 0.025 m); slot 19/40, seats a screw with the tip 6 mm off and at 4 N |
| B4 | With the power grip (theta 0) on a vertical screw one stroke turns the tool by 85 to 115 deg, so the headline task uses a ratchet driver. A screw in a panel facing the robot, tool along the forearm (theta 90), turns 295 to 460 deg per stroke and gets a plain driver. | EXP-B2 |
| B5 | Success is physical evidence accumulated over the episode: torque window, not stripped, cam-out slip, share of the turn made under valid engagement, a contact whitelist, the tool put back. | Section 7 |
| B6 | Robot state gains the wrench at each TCP (`wrist_wrench` backend capability). Without it no model can stop inside a torque window whose stiffness varies per seed. | Section 6.5 |
| B7 | `tools@1` = `poke_button`, `screw_ratchet` (headline), `screw_panel`, `screw_held_part`, `hammer_peg`; hex key, knife slicing and spatula are deferred to `tools@2`. | Section 8 |
| B8 | A fingertip-held handle walked out of the pads by about 5 mm per stroke. Two causes, both in the simulation: the URDF mimic equalities at MuJoCo's default stiffness (solref 0.02) let a jaw finger turn 1.9 deg under the 22 N clamp, so the pads stood in a V that squeezed the handle out; and stroke trajectories in 2.5 deg steps per 0.05 s loaded the grasp in impulses (1.3 mm of walk per stroke with the tool in the air). Tool scenes use stiff mimic equalities (solref 0.004 1, solimp 0.99 0.999 0.001); strokes turn in 0.5 deg steps per 0.02 s; the grasp sits 32 mm toward the working end (shorter lever). | 0.12 mm per stroke over 10 strokes (0.28 mm at the handle centre); a 2.64-turn seat in one grasp in 100 s simulated. A jaw-coupling equality, pad no-slip, side-load compliance and hand-frame following had no measurable effect and are not used |
| B9 | `screw_ratchet` layout: screw at (0.50, -0.26) and torso lift 0.15 m. Moving the screw closer to the body raised the flare (the arm folds outward): 44 to 51 deg over four strokes at 0.40 to 0.44 m, against 39 deg at 0.46 m and 27.5 deg at 0.50 m with lift 0.15. | Reference run: 0 out-of-band frames, maximum flare 21.8 deg, elbow 239 mm or more below the shoulder in every frame, guard minimum 18.8 mm, 0 refused |

## Part A. Posture and grasp conventions

### 1. What is wrong today

Measured on the scripted reference solutions of the published single-robot suites, stock IK
(`exp_a1_suites.py before`; samples every 0.1 s of every arm that has left its home pose):

| Task (episodes) | Success | In band | Elbow above shoulder | Outside coupled wrist limit | J1 excursion from home, median / p95 / max |
| --- | --- | --- | --- | --- | --- |
| `core/cube_to_tray` (20) | 20/20 | 6.4 % | 83.2 % | 7.7 % | 28.0 / 36.1 / 36.3 deg |
| `core/touch_cube` (20) | 20/20 | 10.5 % | 69.3 % | 24.7 % | 37.4 / 42.5 / 42.9 deg |
| `core/press_button` (20) | 20/20 | 50.7 % | 0.0 % | 0.9 % | 89.3 / 99.8 / 105.6 deg |
| `manip/chess_move` (5) | 5/5 | 6.1 % | 78.4 % | 61.4 % | 40.7 / 61.3 / 62.0 deg |
| `manip/stack` (5) | 5/5 | 5.6 % | 82.2 % | 52.7 % | 34.8 / 61.6 / 62.6 deg |
| `manip/sort` (5) | 5/5 | 3.8 % | 82.7 % | 57.2 % | 53.3 / 62.5 / 62.8 deg |
| `manip/clutter_pick` (5) | 5/5 | 7.3 % | 81.1 % | 47.1 % | 32.3 / 56.1 / 56.2 deg |
| `grip/packed_grid_pick` (5) | 5/5 | 7.3 % | 81.3 % | 46.7 % | 32.1 / 57.2 / 58.0 deg |

"In band" is the posture band of section 2.3. Three readings:

- Every jaws-down task holds the elbow above the shoulder for 69 to 83 % of the time. The forward-reaching
  task never does, yet half of its samples are outside the band.
- This is geometry, not solver choice. The D1 wrist cannot fold the hand back: with `f` the unit vector from
  elbow to wrist and `z_T` the approach axis, `f . z_T = cos(J6) cos(J7) > 0`. A hand pointing straight down
  therefore has its elbow above its wrist, and the wrist is 0.2475 m above the TCP. For a hand tilted by
  `alpha` from straight down the lowest elbow is
  `c(alpha) = 0.2475 cos(alpha) + 0.2646 cos(alpha + gamma)` above the TCP (upper arm and forearm 0.2646 m
  each; `gamma` 80 deg at the wrist stop, 60 deg with 20 deg of wrist margin):

  | Approach against straight down | `c` at the wrist stop | `c` with 20 deg wrist margin |
  | --- | --- | --- |
  | 0 deg (jaws down) | 0.29 m | 0.38 m |
  | 30 deg | 0.12 m | 0.21 m |
  | 45 deg | 0.02 m | 0.11 m |
  | 90 deg (forward) | below the TCP | below the TCP |

- The bench does not model the coupled wrist limit of the D1 (`spec.json` has an empty `coupled_limits`).
  Measured stops on the robot are |J7| 65 deg at |J6| 30 deg and 39 deg at 55 deg (90 deg at 0). The ee tasks,
  which hold the jaws down throughout, are outside that envelope in 47 to 61 % of samples: on the real robot
  these postures do not exist.

### 2. The posture prior

#### 2.1 Where it lives

In this repository, in two modules:

- `harness/kinematics/posture.py`: no simulator import. `PostureBand`, `posture_metrics(S, E, W, outboard)`,
  `in_band`, `violations`, `elbow_target(S, W, upper_len, fore_len, psi)`, `elbow_floor(approach,
  wrist_margin)` (the `c(alpha)` above, from the declared lengths) and `min_lift(z_tcp, approach)`. Inputs are
  three points and two lengths, so a project with its own kinematics calls it directly.
- `harness/kinematics/posture_ik.py`: `PostureSolver`, an `IKSolver` on the bench's backend-neutral
  `Kinematics`, registered as `dls_posture`.

Why here:

- The question "does this model move the arm like an arm" is a benchmark question for any robot, and the bench
  is public and robot-agnostic.
- The plug points exist: `IKSolver` and `register_ik_solver`, `robot.yaml`, one joint-command path
  (`Session.command_joints`), `JointTravel` beside which the posture metrics are recorded.
- The two modules and the motion guard (section 2.7) import nothing outside the bench and sit behind the
  robot-agnostic interfaces (`IKSolver`, `robots/guard.py`). A motion library that wants the same solver
  copies them with their tests (`tests/harness/kinematics/test_posture*.py`, `tests/robots/d1/test_guard.py`)
  rather than importing the bench; the bench does not depend on any motion library.
- Teleoperation IK gets natural postures from continuity: every tick starts at the current joints, a
  null-space pull goes to one fixed READY posture, and a tick moves a joint by a bounded step. That works for
  an operator whose hand is rarely jaws-down. A planner that asks for one far pose has no continuity to lean
  on. The prior keeps the mechanism (null-space task, current-joint seeding, step bound, home and a working
  posture as seeds) and adds a cost that selects among the solutions of a far target (section 2.4).

#### 2.2 `robot.yaml`

```yaml
guard: d1.guard                       # motion guard module (section 2.7); omit for none
arms:
  right:
    joints: [...]
    side: right
    posture:
      # joints whose anchors are the three points; wrist must be rigid to the TCP (checked on load)
      shoulder: right_arm_joint2
      elbow: right_arm_joint4
      wrist: right_arm_joint7
      seeds: [home]                   # named poses the solver starts from, after the current joints
      ready_offset_deg: {right_arm_joint2: -10, right_arm_joint7: 60}   # working posture = home + offset
      weights: [4, 1, 1, 1, 4, 0.3, 0.3]                             # per joint, pull and travel cost
      band:                           # optional; these are the defaults
        elbow_below_shoulder_m: 0.05
        tall_slope: 0.5
        swivel_deg: [-15, 75]
        swivel_preferred_deg: 30
        swivel_order_deg: [30, 15, 45, 60, 0, 75]
        lateral_m: [-0.03, 0.25]
coupled_limits:
  # |second joint| <= table(|first joint|) - margin; piecewise linear, degrees
  - {joints: [right_arm_joint6, right_arm_joint7], table: [[0, 90], [30, 65], [55, 39], [60, 33.8]], margin_deg: 10}
  - {joints: [left_arm_joint6, left_arm_joint7], table: [[0, 90], [30, 65], [55, 39], [60, 33.8]], margin_deg: 10}
```

- **Points from joints.** The shoulder, elbow and wrist points are joint anchors on the robot-only model, read
  after forward kinematics. For the D1: joint 2 (its anchor coincides with joint 1's: measured 0 mm; joint 3
  runs along the upper arm through it), joint 4, joint 7 (coincides with joint 6: 0 mm; fixed in the TCP frame
  to 1e-15 m over 50 random postures).
  Upper-arm and forearm lengths (0.2646 m each) and the wrist offset in the TCP frame are measured at load, so
  no length is written in the YAML. A robot whose points are not joint anchors names `{link, offset}` instead.
- **Outboard direction** comes from `side` (left = +y). The band is expressed in the base frame with z up.
- **Robots with six joints** (the `arm6` preset) have no swivel freedom: the elbow task has an empty null space
  and the solver chooses among discrete branches by the band. Metrics are reported the same way.
- **No block**: `dls_posture` falls back to `dls` for that arm, no posture metrics are recorded, and a task
  that sets `posture: require` is refused at load with the reason.
- `robots/check.py` gains checks: the three joints exist and are ordered along the chain, the wrist anchor is
  rigid to the TCP (deviation under 1 mm over random postures), the home pose is inside the band, every named
  pose satisfies the coupled limits.

#### 2.3 Band and metrics

Per arm, with S, E, W the shoulder, elbow and wrist points in the base frame:

| Quantity | Definition | Allowed |
| --- | --- | --- |
| `h_E` | `E_z - S_z` | at most `max(-0.05 m, 0.5 (W_z - S_z))`: the elbow at least 50 mm below the shoulder; when the wrist is above the shoulder (a tall target) the elbow may rise to the middle of the shoulder-wrist line |
| swivel `psi` | angle of the plane S-E-W about the line S to W; 0 with the elbow hanging straight below that line, positive outboard | -15 to +75 deg, preferred 30 deg |
| `lat` | elbow outboard of the shoulder | -0.03 to +0.25 m |

The D1 home pose measures `h_E` -0.220 m, `lat` 0.013 m, `psi` 9.3 deg on the bench model: inside the band.

Recorded per episode beside `joint_travel`, for every arm that has left its home pose, sampled every 0.1 s of
simulated time: `posture: {in_band_share, elbow_above_shoulder_share, j1_excursion_deg, coupled_limit_share}`.
The report shows them per task. They never enter `success` or `credit`.

#### 2.4 Layer 1: the IK

The prototype pulled the elbow toward a swivel circle point per target (EXP-A1). The implementation replaces
that with a ready-anchored least-travel prior, because the swivel pull let the elbow sit at the lower edge of
the lateral band where the upper arm passes through the torso, and let a joint turn through most of its range
between two nearby targets. The algorithm, `PostureSolver` in `harness/kinematics/posture_ik.py`:

- **Working posture.** Per arm, `ready = home + ready_offset_deg` (`arms.<arm>.posture.ready_offset_deg` in
  `robot.yaml`). For the D1: joint 2 -10 deg (the elbow out by about 46 mm) and joint 7 +60 deg on the right,
  -60 deg on the left (the jaws pitched down), from the wrist-forward home pose. The home pose is the one
  teleoperation uses, and its stick convention turns joint 7 the same way (right +, left -).
- **Weights.** Per joint, `weights` (D1 `[4, 1, 1, 1, 4, 0.3, 0.3]`): joint 1 (shoulder yaw) and joint 5
  (forearm roll) move least, the wrist most.
- **Descent.** Damped least squares on the TCP pose with the null-space pull `pull_gain * w * (ready - q)`,
  then iterations without the pull until the pose converges.
- **Candidates.** One descent from each of: the current joints (continuity), the working posture, and the
  named seeds. A candidate that turns a joint more than `branch_margin` (35 deg) further than the
  current-joint candidate does is dropped: it is another branch of the arm, reached through a large swing.
- **Continuation.** A continuation solve (`restarts=0` or explicit seeds: the samples of a straight move, an
  `ee` step) is one descent from its seed, with the null-space reference moved at most `cont_ready_step`
  (2 deg) per joint from the seed toward the working posture. Many small steps so drift back toward it, and
  no single step leaves the arm's branch. With the full working posture as reference the descent of an `ee`
  step converged on the other branch of joint 5 (a 63 deg turn in one step, refused; 4 of 5 `manip/sort`
  seeds failed). Without an acceptable result the stock solver's answer is returned, refused when the guard
  or the coupled limits refuse it.
- **Refusal.** A candidate is rejected when it breaks a coupled limit (section 2.6) or when the robot's
  motion guard refuses it (section 2.7).
- **Selection.** Among the remaining candidates, the least
  `cost = sum(w * (q - ready)^2) + 0.5 * sum(w * (q - q_now)^2)`: near the working posture, with little
  travel from where the arm is.
- **Orientation choice.** Where the API may choose among equivalent hand orientations (the jaws are alike, so
  `wrist_deg` and `wrist_deg + 180` close on the same faces), every reachable one is a candidate: in order of
  cost (in band first under `require`) in a task that uses the prior, in the given order otherwise. The move
  follows the first that has a straight line from the current joints, and falls back to a joint-space move to
  the first only when none has. Taking the first reachable one made joint 5 sweep 239 deg in one
  `cube_to_tray` episode; taking it without the straight-line test sent `core/press_button` seed 14 through a
  joint-space move into the wall, where the other jaw order presses in a straight line (the stock reference
  of that seed passes 48.5 mm into the torso shell; with the prior the minimum body clearance is 40.3 mm).
- **Swept check.** A straight move is checked by solving every 10 mm sample from the previous one: each sample
  passes the guard and the coupled limits inside the solver, and no joint may move more than 0.35 rad
  between two samples. On the command path the guard also checks the joint-space segment to every target
  (section 2.7).
- The band stays an acceptance test and a reported metric. `IKResult` carries `posture` and `in_band`.

#### 2.5 Layers 2 and 3: approach and lift

- **Approach.** `c(alpha)` ranks the hand orientations a grasp allows. The harness offers the tilted approach;
  the task decides whether it is required:
  - Robot API: `move_ee(..., tilt_deg=0.0)` (additive). With `approach="down"`, `tilt_deg` leans the jaws away
    from straight down in the horizontal direction that points from the arm's shoulder through the target, so
    the hand comes from the robot's side. `tilt_deg=0` is today's call. `move_ee_pose(arm, x, y, z, approach_xyz,
    closing_xyz)` takes any orientation (section 4).
  - `ee` rows already have `t<deg>` where a task allows it (`ee.tilt.max_deg`).
  - The result of a move reports `posture: {in_band, elbow_above_shoulder_mm}`.
- **Lift.** `min_lift(z_tcp, approach)` is the smallest torso lift with `S_z - 0.05 >= z_tcp + c(alpha)` at
  20 deg wrist margin. The condition is necessary, not sufficient (reach also binds, EXP-A2). The D1 lift moves
  at 18 mm/s, so a task sets it in `scene.robot.lift` or the subject calls `set_lift` first.
- **Task modes** (`posture:` in the task YAML):

  | Mode | IK | An out-of-band solution |
  | --- | --- | --- |
  | absent or `off` | `dls` | unchanged behaviour; metrics still recorded when the robot declares a block |
  | `prefer` | `dls_posture` | used; the API result and the next `ee` row say `posture: out of band (elbow above shoulder)` |
  | `require` | `dls_posture` | refused before anything moves, with the reason and the hint "tilt the approach or raise the lift" |

  The prompt of a task with `prefer` or `require` states the band in one paragraph generated from the preset.

#### 2.6 Coupled joint limits

`robot.yaml` `coupled_limits` (section 2.2). With `posture` set on a task, the IK projects onto them, and
`Session.command_joints`, the one enforcement point of D21, refuses a target outside them (the `ee` row then
reads `ikR: wrist limit`, a chunk result carries the note). Without `posture` nothing changes, so published
suites keep their behaviour; the report still shows `coupled_limit_share` so that the gap to the real robot is
visible.

#### 2.7 Motion guard

The robot's controller refuses arm configurations in which a link comes within a margin of the body, the
other arm or itself. The bench applies the same check, behind a robot-agnostic interface:

- `robots/guard.py`: `Guard.check(q, arms) -> Clearance(ok, body, arm_arm, self_, violations)`; a robot
  names its guard in `robot.yaml` (`guard: <module>`); a robot without one has none.
- The D1 guard (`robots/d1/guard/`) is the firmware's: capsule links fitted to the meshes, rooted at the
  torso, 5 mm margin to the body and the chest keep-out boxes, 45 mm between the two arms, self clearance
  from joint 3 on, the hand envelope checked against the body. It is a port, with attribution, of the
  robot controller's Apache-2.0 guard (Omakase Robotics); the bench depends on no other package for it. Its forward
  kinematics agree with the bench's D1 model to 0.001 mm per link origin and its joint
  limits are the URDF's (`tests/robots/d1/test_guard.py`). One check of both arms takes about 6 ms.
- **In the IK**: a solution the guard refuses is rejected (section 2.4).
- **On the command path**: in a task with `posture` other than `off`, or with the `tools` feature,
  `Session.command_joints` checks the target and the straight joint-space path to it every 2 deg and drops
  the arm's targets on a refusal, with the reason in the result, as the controller does.
- **Measured everywhere**: every control tick of every episode is checked (re-evaluated once a joint has moved
  0.002 rad); the episode records the minimum clearances and the refused ticks (`guard` in the episode row;
  never scored). Published tasks only measure.
- The published `core@1` reference for `cube_to_tray` drives the left arm's joint-3 link into the head shell:
  3.2 mm on seed 0 and -5.7 mm (penetration) on seed 1, refused for 19 and 42 ticks. The same task with the
  prior keeps 46.4 mm (seeds 0 and 1) and 21.9 mm (seed 2) with no refused tick.

#### 2.8 The every-frame gate

`harness/frame_gate.py` checks every recorded frame of an episode (`FrameCheck` as the recorder's `check`)
and decides whether a video may be published:

- the motion guard on the frame's configuration;
- no arm joint beyond +-180 deg, no joint moving more than 30 deg between two frames, no joint sweeping more
  than 180 deg over the episode;
- with `posture=True`: the arms away from home inside the band; reported: elbow above the shoulder, lateral
  elbow flare (m) and the flare angle, `atan2(lat, S_z - E_z)`: the upper arm's outward angle from hanging,
  in the plane across the body (the angle from vertical alone also counts a forward reach as flare);
- held tools: never in free flight (lifted, touching nothing), never touched by the robot off the pads.

### 3. Prototype: before and after on the published suites

Verifier, fixed before the runs: per task the scripted success on the suite's own seeds, the share of samples
in band, the share with the elbow above the shoulder, and the J1 excursion from home.

**EXP-A1, IK layer only** (`exp_a1_suites.py after`: `dls` replaced by the prototype `PostureSolver`
everywhere, tasks and reference programs unchanged):

| Task | Success before / after | In band before / after | Elbow above shoulder | J1 excursion median, before / after |
| --- | --- | --- | --- | --- |
| `core/press_button` | 20/20 / 20/20 | 50.7 % / **99.7 %** | 0.0 % / 0.0 % | 89.3 / 92.4 deg |
| `core/cube_to_tray` | 20/20 / 20/20 | 6.4 % / 6.4 % | 83.2 % / 83.2 % | 28.0 / 28.0 deg |
| `core/touch_cube` | 20/20 / 20/20 | 10.5 % / 10.5 % | 69.3 % / 69.3 % | 37.4 / 37.4 deg |
| `manip/*`, `grip/*` (25 episodes) | 25/25 / 25/25 | unchanged | unchanged | unchanged |

85/85 episodes succeed before and after. Of 200 full solves, 40 returned an in-band solution (the forward
targets of `press_button`) and 160 fell back to the stock solution (jaws-down targets have no in-band
posture); 3331 continuation solves. Wall time of the 85 episodes 69.8 s before, 78.7 s after (+13 %). The
multi-robot suites (`team@1`, `games@1`) were not run in the prototype; gate GP2 covers them.

The IK layer does what it can and no more: where a human-like posture exists it finds it (50.7 to 99.7 %),
where the hand orientation excludes it nothing changes. J1 on `press_button` rises by 3 deg in the median and
4 deg at the maximum.

**EXP-A2, approach and lift layers** (`exp_a2_approach.py`): `core/cube_to_tray` and `core/touch_cube`, same
scenes, seeds and success checks, reference programs rewritten to come from the robot's side with the hand
tilted, through the prototype solver. 20 seeds per cell:

| Tilt from straight down | Lift | `touch_cube`: success, in band, elbow above shoulder | `cube_to_tray`: success, in band, elbow above shoulder | J1 excursion median / max (`cube_to_tray`) |
| --- | --- | --- | --- | --- |
| 0 deg (published) | 0.10 m | 20/20, 10.5 %, 69.3 % | 20/20, 6.4 %, 83.2 % | 28.0 / 36.3 deg |
| 45 deg | 0.10 m | 13/20, 40.5 %, 23.9 % | 14/20, 44.8 %, 42.0 % | 49.9 / 79.9 deg |
| **45 deg** | **0.20 m** | **20/20, 62.8 %, 9.6 %** | **20/20, 78.0 %, 0.0 %** | 62.7 / 70.4 deg |
| 45 deg | 0.30 m | 20/20, 73.6 %, 0.0 % | 16/20, 84.6 %, 0.0 % | 55.9 / 64.8 deg |
| 60 deg | 0.10 m | 12/20, 52.9 %, 17.6 % | 19/20, 73.8 %, 0.0 % | 62.2 / 70.6 deg |
| 60 deg | 0.20 m | 13/20, 76.4 %, 0.0 % | 16/20, 82.9 %, 0.0 % | 53.3 / 62.0 deg |
| 60 deg | 0.30 m | 6/20, 74.9 %, 0.0 % | 12/20, 77.6 %, 0.6 % | 51.5 / 72.2 deg |

Reading:

- 45 deg at lift 0.20 m keeps 40/40 and moves the band share from 6 to 10 % to 63 to 78 %, with the elbow
  above the shoulder in 0 to 10 % of samples instead of 69 to 83 %. That cell is the proposal for `core@2`.
- Success is not free. At lift 0.10 m some tilted targets are out of reach (refusals); at 60 deg the closed
  jaws miss the cube top or the grasp slips. The first version of the tilted `cube_to_tray` program kept the
  jaws-down grasp depth (TCP 4 mm short of the cube centre) and missed 3 of 20 at 45 deg, lift 0.20; with the
  fingertip centre at the cube centre (10 mm) it is 20/20. A tilted reference program is a new program that has
  to be tuned and gated like any other.
- J1 excursion from home roughly doubles for the tabletop tasks (28 to 63 deg in the median) and stays under
  71 deg. The elbow-low posture needs more shoulder pitch from a home pose whose jaws point forward. The
  bench's J1 excursions were moderate to begin with (at most 63 deg on jaws-down tasks, 106 deg on
  `press_button`); the half-turn swings with branch flips reported for another solver do not occur here. The
  gate on J1 is therefore a ceiling, not an improvement target.

#### 3.1 EXP-C1: table height and the torso lift

Pre-registered question: does the posture prior need the torso lift, and does the arm still work, flaring its
elbow, at a high table? `tools/design/tool_use_posture/exp_c1_table_height.py` moves the work surface of
three `core@1` tasks (with `posture: prefer`) to five heights from 0.65 to 1.10 m (the published table top is
0.75 m; for `press_button` the button band moves by the same amount), seeds 0 to 3. `fixed` keeps the task's
lift of 0.10 m; `free` lets the reference raise it by the lift rule (`min_lift`; for `press_button`, which
has no rule of its own, applied for a level hand). Every episode runs with the every-frame gate. Columns:
success; episodes whose every frame passes the gate; the smallest guard clearance to the body and the frames
the guard refuses; the share of arm frames in the band and with the elbow above the shoulder (means over the
episodes); the largest lateral flare and flare angle (section 2.8; above 90 deg the elbow is above the
shoulder, and 264 mm is the upper-arm length, the elbow level with the shoulder); the lift used.

| Task | Lift | Surface (m) | Success | Gate ok | Guard min body (mm) | Refused frames | In band (%) | Elbow above (%) | Max flare (mm) | Max flare angle (deg) | Lift used (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `touch_cube` | fixed | 0.650 | 4/4 | 1/4 | 46.4 | 0 | 46 | 33.4 | 264 | 177.9 | 0.10 |
| `touch_cube` | fixed | 0.762 | 4/4 | 1/4 | 46.4 | 0 | 36 | 51.5 | 264 | 179.8 | 0.10 |
| `touch_cube` | fixed | 0.875 | 2/4 | 0/4 | 39.0 | 0 | 61 | 31.1 | 264 | 179.5 | 0.10 |
| `touch_cube` | fixed | 0.988 | 2/4 | 0/4 | 1.1 | 1 | 63 | 30.9 | 264 | 179.8 | 0.10 |
| `touch_cube` | fixed | 1.100 | 0/4 | 2/4 | 35.0 | 0 | 81 | 16.4 | 264 | 180.0 | 0.10 to 0.10 |
| `touch_cube` | free | 0.650 | 4/4 | 1/4 | 46.4 | 0 | 46 | 33.4 | 264 | 177.9 | 0.10 |
| `touch_cube` | free | 0.762 | 4/4 | 1/4 | 46.4 | 0 | 45 | 34.4 | 264 | 177.4 | 0.21 |
| `touch_cube` | free | 0.875 | 4/4 | 0/4 | 46.3 | 0 | 87 | 9.6 | 264 | 176.2 | 0.30 |
| `touch_cube` | free | 0.988 | 1/4 | 0/4 | 23.1 | 0 | 87 | 8.9 | 264 | 179.9 | 0.30 |
| `touch_cube` | free | 1.100 | 2/4 | 0/4 | 25.2 | 0 | 87 | 10.9 | 264 | 179.6 | 0.30 |
| `cube_to_tray` | fixed | 0.650 | 4/4 | 2/4 | 6.8 | 0 | 85 | 9.3 | 264 | 176.6 | 0.10 |
| `cube_to_tray` | fixed | 0.762 | 3/4 | 1/4 | 13.3 | 0 | 30 | 62.5 | 264 | 179.7 | 0.10 |
| `cube_to_tray` | fixed | 0.875 | 1/4 | 0/4 | 6.4 | 0 | 56 | 38.1 | 264 | 179.8 | 0.10 |
| `cube_to_tray` | fixed | 0.988 | 1/4 | 0/4 | 30.6 | 0 | 58 | 34.7 | 264 | 177.1 | 0.10 to 0.10 |
| `cube_to_tray` | fixed | 1.100 | 0/4 | 1/4 | 16.5 | 0 | 71 | 23.9 | 264 | 179.7 | 0.10 |
| `cube_to_tray` | free | 0.650 | 4/4 | 2/4 | 6.8 | 0 | 85 | 9.3 | 264 | 176.6 | 0.10 |
| `cube_to_tray` | free | 0.762 | 3/4 | 2/4 | 21.9 | 0 | 82 | 9.6 | 264 | 170.3 | 0.19 |
| `cube_to_tray` | free | 0.875 | 3/4 | 2/4 | 21.7 | 0 | 95 | 2.9 | 264 | 170.4 | 0.30 |
| `cube_to_tray` | free | 0.988 | 3/4 | 0/4 | 27.0 | 0 | 87 | 11.1 | 264 | 180.0 | 0.30 |
| `cube_to_tray` | free | 1.100 | 1/4 | 0/4 | 7.3 | 0 | 79 | 19.2 | 264 | 179.8 | 0.30 |
| `press_button` | fixed | 0.650 | 4/4 | 3/4 | 34.7 | 0 | 97 | 0.0 | 96 | 24.6 | 0.10 |
| `press_button` | fixed | 0.762 | 4/4 | 4/4 | 35.8 | 0 | 100 | 0.0 | 100 | 31.0 | 0.10 |
| `press_button` | fixed | 0.875 | 3/4 | 3/4 | 12.1 | 0 | 89 | 0.0 | 99 | 49.9 | 0.10 |
| `press_button` | fixed | 0.988 | 0/4 | 3/4 | 5.2 | 0 | 87 | 10.9 | 264 | 179.5 | 0.10 |
| `press_button` | fixed | 1.100 | 2/4 | 0/4 | 46.4 | 0 | 18 | 60.2 | 264 | 179.3 | 0.10 |
| `press_button` | free | 0.650 | 4/4 | 3/4 | 34.7 | 0 | 97 | 0.0 | 96 | 24.6 | 0.10 |
| `press_button` | free | 0.762 | 4/4 | 4/4 | 35.8 | 0 | 100 | 0.0 | 100 | 31.0 | 0.10 |
| `press_button` | free | 0.875 | 3/4 | 3/4 | 12.1 | 0 | 89 | 0.0 | 99 | 49.9 | 0.10 |
| `press_button` | free | 0.988 | 0/4 | 3/4 | 5.2 | 0 | 87 | 10.9 | 264 | 179.5 | 0.10 |
| `press_button` | free | 1.100 | 0/4 | 3/4 | 6.9 | 0 | 82 | 10.8 | 264 | 179.1 | 0.15 to 0.19 |

Findings:

- **The lift is needed.** At 0.875 m, raising the lift to 0.30 m takes `touch_cube` from 2/4 to 4/4 and from
  61 to 87 % in band, `cube_to_tray` from 1/4 to 3/4 and from 56 to 95 %. At the published height a lift of
  0.19 to 0.21 m takes `cube_to_tray` from 30 to 82 % in band (elbow above the shoulder 62.5 to 9.6 %).
- **Above about 1 m the lift runs out.** The D1's lift stops at 0.30 m; from a 0.99 m surface on, success
  drops to 0 to 3 of 4 and the refusals are wrist limits and unreachable poses. `press_button` with the button
  band at 1.19 m or higher fails with either lift: a level hand's lift rule asks for no more lift there, and
  the reach is the limit.
- **The guard holds.** No refused frame except one (`touch_cube`, fixed, 0.99 m, 1.1 mm to the body).
- **Few of these episodes are clean enough to publish.** Most gate failures are out-of-band frames while the
  arm swings between home and a low, near-centre target with the elbow over the top. The tilted reference
  now ranks plans by out-of-band waypoints first (`subjects/scripted.py`, `_assess`), which halved the
  out-of-band frames where an in-band plan exists (42 to 16 frames on `touch_cube` seed 2 at 0.65 m); where
  none exists at lift 0.10 m the episode stays out of band. The highest surface with an episode that
  succeeds and passes every frame is 0.875 m (`cube_to_tray` seed 1, lift 0.30 m, flare 44.7 deg / 154 mm, in
  band throughout, guard minimum 46.3 mm).

### 4. Tool grasp conventions

#### 4.1 Frames

- Gripper (TCP frame): `z_T` approach, out of the palm; `x_T` closing axis; `y_T` pad width (the "thumb"
  side). For the D1, J7 is parallel to `x_T` and J6 to `y_T`.
- Elongated tool (body frame of the scene object): `x` along the tool toward its working end, `z` the working
  "up" (from a knife's edge to its spine; any direction across a screwdriver), `y` completing the frame.
- A grasp is a hand pose in the tool frame, one family per tool: `G(theta)` has the closing axis fixed across
  the handle and the approach axis rotated by `theta` in the plane of the tool axis,
  `z_T = sin(theta) x - cos(theta) z`.
  - `theta = 0`, the power-grip analogue: the tool lies across the hand, the pad-width axis points toward the
    working end, as a screwdriver held in a fist.
  - `theta = 90`: the approach axis runs along the handle toward the working end; the tool is an extension of
    the hand.
- The planner takes the member whose approach is closest to horizontal from the robot at the working pose
  (lowest `c(alpha)`): a tool that works vertically takes `theta = 0` (the hand is then level), a tool that
  works horizontally away from the robot takes `theta = 90`.

#### 4.2 Pad rule

The fingertip-only rule of D20 applies to tools as to objects: contact on the pads within the preset's pad
band (D1: pad length 34 mm, band 31 mm, that is 3 mm keep-out at the pad root; the pad centre sits 8 to 30 mm
behind the fingertip). Consequences for `G(theta)`:

- `theta = 0`: the handle crosses the pads; any position along the handle is legal as long as the handle's
  depth along the approach axis stays inside the band.
- `theta >= 60`: the handle would run along the approach axis into the jaw root, so the hand takes the butt
  end, with the deepest corner of the handle 30 mm behind the fingertip. The pad centre is then
  `a(theta) = (0.013 - (h / 2) cos(theta)) / sin(theta)` ahead of the butt (`h` the handle height): 13 mm at
  90 deg, 8 mm at 60 deg. A grasp in the middle of the handle is pad-legal only up to about 30 to 35 deg.

Tool handles in this suite have flat sides (square or hexagonal section), so that the two pads hold them by
form and several contact points, not by the torsional friction of one contact point per pad (D26 reports a
round handle turning 40 deg in the jaws).

#### 4.3 Object metadata

```yaml
objects:
  - name: driver
    type: tool
    pos: [...]
    tool:
      kind: screwdriver
      working_end: [0.135, 0, 0]          # tool frame, m
      handle: {from: -0.045, to: 0.045, section: [0.024, 0.024]}    # along x; flats across y and z
      parts: {handle: [driver.handle], shaft: [driver.shaft], tip: [driver.tip]}
      grasps:
        power: {theta_deg: 0}
        along: {theta_deg: 90, at: butt}
```

- Collision geoms are named `<object>.<part>` (the mechanism of D26), so "held on the handle" and "the screw
  was touched by the tip only" are contact records.
- What a model sees depends on the track, as today:
  - `tools` and `code` (state track): `list_objects` returns for a tool its pose and
    `tool: {working_end, axis, handle: {centre, length, section}}` in the base frame. `tool_grasp(name,
    theta_deg=0, roll_deg=0)` returns the TCP pose of `G(theta)` for the tool where it is now (position,
    approach, closing), whether it obeys the pad rule, and whether an in-band posture exists at the present
    lift. `move_ee_pose` takes that pose.
  - `ee` (vision track): the prompt states the tool's dimensions and the convention in words, as it states
    object dimensions today, never where the tool is. Rows command yaw and tilt; a level hand is `t90`.
- The metadata belongs to the object, not to the task: any task that puts a `tool` in its scene gets the same
  frames, and a robot with another gripper gets grasps computed from its own pad geometry.

## Part B. The tool-use suite

### 5. Wrist range and what it means for turning a tool

D1 limits in the URDF: J5 +-173 deg (forearm roll), J6 +-60 deg, J7 +-90 deg, effort 5.5 N m each; J7
coupled with J6 as in section 2.6 (not in the URDF). With a tool across the hand (theta 0) the tool axis is
`y_T`, 0.2475 m from the wrist: no single joint spins the tool in place, the whole hand has to orbit the tool
axis. With the tool along the hand (theta 90) the tool axis is the approach axis, which the forearm roll
turns when the wrist is straight.

**EXP-B2** (`exp_b2_wrist_sweep.py`, kinematics only): right arm, TCP fixed, the tool angle swept in 5 deg
steps by IK continuation, no joint moving more than 0.35 rad per step, URDF limits and the coupled wrist limit
with 10 deg margin; the largest continuous sweep over 12 start angles, per TCP position:

| Layout | Lift | Positions with a sweep | Sweep median (min to max) | In band along the sweep | J1 swing median |
| --- | --- | --- | --- | --- | --- |
| **V0**: screw vertical, theta 0, hand level | 0.10 m | 9/9 | **110 deg** (95 to 115) | 66 % | 31 deg |
| | 0.20 m | 9/9 | 95 deg (85 to 95) | 64 % | 26 deg |
| | 0.30 m | 9/9 | 70 deg (50 to 70) | 63 % | 16 deg |
| V90: screw vertical, theta 90, hand straight down | 0.10 m | 3/9 | 0 deg (0 to 55) | 0 % | 0 deg |
| | 0.30 m | 6/9 | 350 deg (0 to 360) | 0 % | 6 deg |
| H0: screw horizontal, theta 0 | 0.30 m | 8/12 | 25 deg (0 to 70) | 0 % | 7 deg |
| **H90**: screw horizontal toward the robot, theta 90, hand level | 0.10 m | 6/12 | 195 deg (0 to 445) | 23 % | 9 deg |
| | 0.20 m | 9/12 | 390 deg (0 to 460) | 39 % | 32 deg |
| | 0.30 m | 12/12 | **408 deg** (295 to 460) | 66 % | 34 deg |

- The power grip on a vertical screw (V0) reaches everywhere, stays about two thirds in band and gives 85 to
  115 deg per stroke. Seating a screw 4 turns proud needs 15 or more strokes: ratcheting is not optional.
- Rolling a jaws-down hand (V90) can make a full turn at lift 0.30 m but is never in band and has no sweep at
  a third of the positions: rejected.
- A screw in a panel facing the robot with the tool along the forearm (H90) turns more than a full turn per
  stroke at lift 0.30 m, at every position, and the result depends strongly on the lift: at 0.10 m half the
  positions have no sweep. That makes the lift a decision the model has to get right.

Strategies the tasks have to admit, and which one the reference uses:

| Strategy | Physics needed | Reference |
| --- | --- | --- |
| Ratchet driver: turn on, turn back, the handle runs free on the way back | a one-way pawl between handle and shaft | `screw_ratchet`, `screw_held_part` |
| One long stroke with the forearm roll (theta 90) | none beyond the plain driver | `screw_panel` |
| Rotate, release, return, re-grip, the other hand steadying the shaft | contacts on `driver.shaft` allowed for the other gripper | allowed in every screw task, not the reference |

### 6. Screw physics in MuJoCo

All of it was prototyped on a test stand (`screw_proto.py`): the driver hangs from a stand with lateral
springs (1500 N/m, standing in for arm compliance), a force-controlled axial slide and a torque-limited spin.
Physics options are the bench's (2 ms, implicitfast, elliptic cones, impratio 5).

#### 6.1 The helical joint

The screw body has a hinge `turn` and a slide `advance` on the screw axis, coupled by
`advance = pitch / (2 pi) * turn`.

- **A joint equality does not work.** With `polycoef = [0, pitch / 2 pi]` and a pitch of 1 mm the screw fell
  through under a 15 N push as if uncoupled: the constraint force was 0.0007 N. MuJoCo sizes the
  regularisation of a joint equality from the inverse inertias of both joints without the polynomial
  coefficient, so the light hinge (1e-5 kg m2) dominates: R was 11015 in a test whose constraint-space
  inverse inertia is about 0.5.
- **A fixed tendon does.** `L = advance - (pitch / 2 pi) turn` as a fixed tendon, held at 0 by a tendon
  equality with `solref 0.004 1`, `solimp 0.99 0.999 0.0001`: residual 0.117 mm under 30 N with a 4 g screw,
  0.037 mm in the stand runs at 15 N, 0.0001 mm at rest after seating. With the default solver parameters the
  same tendon is 146 mm off under 30 N, so the stiff parameters are part of the design.
- Slide armature 0.05 kg, hinge armature 2e-4 kg m2 (0.3 N m accelerates the free screw at 1500 rad/s2).
- Isaac (later): PhysX has a rack-and-pinion joint for the same coupling. `tools@1` is MuJoCo first; tasks
  declare `requires: [process_joints, wrist_wrench]` and other backends refuse them until they offer both.

#### 6.2 Thread friction, seating, stripping

The thread torque is the friction loss of `turn`, written before every physics step:

```
T(turn) = T_run                              turn <  snug                (free thread)
        = T_run + k_t (turn - snug)          snug <= turn, not stripped  (head seated, joint clamps)
        = T_run                              stripped (latched once T > T_strip)
```

Prototype values: pitch 1 mm, screw 4 turns proud, `T_run` 0.03 N m, `k_t` 0.30 N m per 60 deg, window
0.20 to 0.35 N m, `T_strip` 0.50 N m.

- **What is judged.** The *equivalent tightening torque* `k_t (turn_final - snug)`. It is a function of the
  final angle, and the only way to that angle is to have applied that torque through the thread: the law is
  dissipative in both directions, so there is nothing to coast through. It is a tightening law (torque against
  angle past snug, the nut-factor picture), not a preload model: no elastic spring-back, no difference between
  tightening and loosening torque. The document and the reports use the term "equivalent tightening torque".
- **Per physics step, not per control tick.** At 4 rad/s a 20 ms update is 4.6 deg or 0.023 N m stale.
  The backend calls the law from its substep loop (section 6.6).
- **Creep.** MuJoCo's friction loss is a soft constraint, and a light hinge creeps under a torque below it:
  27.9 deg in 20 s at 80 % of the thread torque with `solimpfriction 0.99 0.999 0.0001`. With
  `solreffriction 0.004 1`, `solimpfriction 0.9999 0.9999 0.0001` and the armature above: 2.3 deg in 20 s
  (about 0.01 N m of equivalent torque), and 0.006 deg in 10 s under a 60 N axial push alone (ideal
  back-driving of this thread would need 2 pi T_run / pitch = 188 N).
- **Time step.** Equivalent torque of the same scripted run at 2 ms, 1 ms, 0.5 ms: 0.274, 0.275, 0.275 N m.

#### 6.3 Tip engagement and cam-out: two models, one kept

| | Torsion (kept) | Slot (rejected) |
| --- | --- | --- |
| Geometry | ball tip (radius 2.5 mm) in a round recess (radius 3.4 mm, 3 mm deep, eight wall boxes) | flat blade 7 x 1.2 mm in a V slot, flanks at 14 deg |
| Torque path | torsional friction (`condim 4`) of the one contact on the recess floor, coefficient `r_eff` = 25 mm | flank contacts |
| Cam-out law | `T_max = r_eff F_axial` | `T_max = F_axial r / tan(beta - atan mu)` in theory |
| Cam-out torque at 5 / 10 / 15 / 20 N | 0.16 / 0.30 / 0.41 / 0.54 N m; fit 0.0250 m x F + 0.04 N m | none: the blade holds 1.0 N m at every force |
| Scripted seating, 40 starts (lateral error +-1 mm, random blade phase, 13 to 17 N) | **40/40**, 0.272 to 0.275 N m, 0 cam-outs, 8.9 s | 19/40 |
| 4 N axial force | not seated (0.136 N m), 9 cam-outs | seated |
| Tip 6 mm beside the recess | screw does not turn | seated (the blade catches a flank from outside) |
| Keeps turning | stripped at 0.50 N m | stripped |
| Simulated seconds per wall second, stand only | 425 | 264 |

Selection criteria, fixed before the comparison: a cam-out torque that follows a closed form, a scripted
seating rate of at least 95 % under perturbed starts, both negative controls failing, stable at the bench's
time step. The torsion model meets all four; the slot model meets none of the first three. Contact geometry
at 1 to 2 mm cannot carry a rule the predicate depends on.

`r_eff` is a virtual contact patch: 25 mm corresponds to a recess with about 7 deg flanks at a 3 mm radius
(a low-cam-out drive). A Phillips-like recess (26 deg) would be 6 mm and need 45 N for 0.275 N m, more than
the arm delivers comfortably (section 6.4). `r_eff` is a difficulty knob of the task, stated in its YAML.

Not modelled: a tilted driver does not lose engagement in the physics (the contact normal of a ball on the
recess floor is the screw axis whatever the tilt). The monitor therefore bounds the tilt (section 7).

Cam-out for the predicate: slip in the driving direction between the tip body and the screw about the screw
axis while the tip touches the recess floor, accumulated over the whole episode, interruptions included.

#### 6.4 The arm in the loop

**EXP-B3** (`exp_b3_arm_screw.py`): the bench's own MuJoCo scene (D1, table, servo gains, 2 ms), the screw
of the stand in a block on the table, a ratchet driver fixed in the right hand in the theta-0 pose (hand
level, tool down). The grasp is left out; the arm, its position servos and the tip contact are simulated.
The pawl is a hinge between handle and shaft whose lower stop follows the shaft in 5 deg teeth (a unilateral
joint limit moved in whole teeth, never a teleport). The reference orbits the tool axis over the arm's
continuous sweep at that point, presses by lowering the commanded TCP until the tip force is near 15 N, and
stops when the thread torque reaches 0.275 N m (ground truth). 20 episodes, screw position uniform in
x 0.40 to 0.48 m, y -0.28 to -0.16 m, lift 0.10 or 0.20 m:

| Quantity | Result |
| --- | --- |
| Seated in the window | **20/20** |
| Equivalent tightening torque | 0.275 to 0.283 N m (window 0.20 to 0.35) |
| Turns | 4.15 to 4.16 |
| Strokes, sweep per stroke | 17 to 22 strokes of 85 to 105 deg |
| Time for the tightening | 55 to 60 s simulated |
| Tip force | mean 15.9 to 16.8 N; median 5th to 95th percentile 8.5 to 26.1 N |
| Commanded press depth for that force | 4.7 to 6.3 mm (the servo arm is about 3 N/mm at the tool tip) |
| Cam-outs | 0; accumulated slip 25 to 63 deg in both directions, 1.5 to 3 deg per stroke, from the free pawl dragging the shaft back |
| In band during the strokes | lift 0.10 m: 67 to 86 % (median 82 %); lift 0.20 m: 61 to 67 % (median 64 %) |
| J1 swing | 18 to 33 deg |

One harness fault found on the way is worth recording for the implementation: process state (the pawl's stop)
that survives a reset drove the new episode's shaft to the old stop during the reset settle and made the
simulation unstable. Process joints own their state per episode and are reset with the scene.

What this does not yet show: the grasp (handle held by the pads under 0.3 N m and 15 N), picking the driver
up and putting it back, and the monitor. Those are steps 6 to 8 of section 10 with gates GT8 to GT10.

#### 6.5 What the model can sense

- The window is two-sided and over-torque is irreversible, and `k_t` varies per seed (section 8), so the
  angle past snug at which to stop is not known in advance. A subject needs the torque it is applying.
- `get_state()` gains per arm `wrench: {force: [fx, fy, fz], torque: [tx, ty, tz]}` at the TCP in the base
  frame, and `ee` rows gain `wL:` / `wR:` with the same six numbers, for tasks that list `wrist_wrench` in
  `requires`. Backend capability `wrist_wrench`: MuJoCo reads a force-torque sensor between the last arm link
  and the end-effector base; the real backend estimates it from joint torques where the robot reports them and
  otherwise refuses the task.
- Axial force is commanded indirectly: the arm is position-controlled, so pressing is a commanded height
  below the contact (about 3 N/mm on the D1 model). The wrench closes that loop for the model as the ground
  truth did for the reference.

#### 6.6 Where it goes in the code

- `Articulated` type `screw` (`backends/mujoco/scene_mjcf.py`): the two joints, tendon, equality, recess
  geoms `<name>.recess`, head; parameters `pitch`, `turns_proud`, `t_run`, `k_t`, `window`, `t_strip`,
  `r_eff`, `axis`.
- Object type `tool` (section 4.3) with kinds `rod`, `screwdriver` (`ratchet: true` adds the pawl),
  `hammer`.
- `core/process.py`: `ProcessLaw` protocol (`reset()`, `substep(model_view) -> None`, `state() -> dict`),
  with `ThreadLaw` and `PawlLaw`. The MuJoCo backend calls every law before each `mj_step` and accumulates
  per substep what a 20 ms snapshot would miss: slip, engaged turn, tip torsional work, impact speeds. New
  backend capability `process_joints`.
- `OracleSnapshot.articulated[name]` gains `extra: Mapping[str, float]` (additive): `turn`, `advance`,
  `equivalent_torque`, `stripped`, `drive_slip`, `engaged_turn`, `tip_work`.
- `suite_hash` adds `core/process.py` and the law modules a task names, only for suites that use them, as it
  does for generators, goals and monitors: published hashes stay as they are.

### 7. Success: physical evidence

`tools/screw_ratchet`, judged by `ScrewMonitor` (an episode monitor, D26) from the snapshot after every
control tick and the per-substep accumulations of section 6.6. All of:

| # | Condition | Closes |
| --- | --- | --- |
| 1 | equivalent tightening torque inside the window at the end and unchanged over the last second | not tight; still being turned |
| 2 | never stripped (latched) | over-torque |
| 3 | driving-direction slip of the tip against the screw, accumulated over the episode, at most 60 deg (one "cam-out" = 30 deg) | grinding the recess, pressing too lightly |
| 4 | at least 95 % of the screw's turn was made while the tip touched the recess floor, the driver axis was within 15 deg of the screw axis, the driver was held on `driver.handle` by fingertip pads, and the driver's shaft was turning in the world frame | flicking and coasting, spinning the part under a still driver, an eccentric or tilted tip, a turn made with the driver braced on something |
| 5 | contact whitelist: the screw was touched by `driver.tip` only; the driver by pads on `driver.handle`, by the other gripper's pads on `driver.shaft`, and by its rack; no off-pad gripper contact on the driver | turning the screw with the jaws, pushing with the palm, bracing against the table |
| 6 | the part did not move: yaw within 3 deg and position within 3 mm of the start (fixed parts), or the held-part rule of `screw_held_part` | reaction torque taken by a sliding part |
| 7 | at the end the driver stands in its rack, upright within 10 deg, not held, both grippers open, for 0.5 s | dropping or throwing the tool |
| 8 | inside the simulated-time budget | time |

"N turns" is implied by 1: the screw starts a stated number of turns proud and cannot reach the window
otherwise; the turn count is reported.

Sub-goals (partial credit): driver held on the handle by the pads (0.15), tip engaged for 1 s (0.15), snug
reached (0.20), seated in the window (0.30), driver back in the rack (0.20).

Negative controls, each a test that must fail the predicate (gate GT7): 4 N axial force; turning on to the
strip limit; tip 6 mm beside the recess; screw turned by the closed jaws; axial push only; the part free and
spinning; a flick followed by release; driver dropped after seating; handle gripped off the pads.

### 8. The suite

`tools@1`, family `tasks/tool_use/`, task ids `tools/<task>`. Interfaces `tools`, `code`, `ee`, `scripted`.
Each task: a `generator` (tool pose in its rack, fixture pose, per-seed process parameters), a monitor, a
scripted reference through the robot API, and the negative controls as tests.

| Task | What | Grasp | Per seed | Success evidence beyond section 7's contact whitelist and tool return |
| --- | --- | --- | --- | --- |
| `tools/poke_button` | press a button at the bottom of a pocket 16 mm wide and 60 mm deep with a rod 8 mm thick | theta 90, butt end | button position and height, rod pose | `pressed` latched; the button cap touched by `rod.tip` only; rod on the pads at the moment of the press |
| `tools/screw_ratchet` (headline) | seat a vertical screw with a ratchet driver | theta 0 | screw position, turns proud 2.0 to 3.0, `k_t` 0.20 to 0.45 N m per 60 deg | section 7 |
| `tools/screw_panel` | seat a screw in a panel facing the robot with a plain driver, 1.0 to 1.3 turns to the window | theta 90 | panel distance and height, turns, `k_t` | section 7 with a horizontal axis; the lift is the subject's choice |
| `tools/screw_held_part` | the screw is in a loose block; one hand holds the block, the other drives | theta 0 + a pad grasp of the block | block pose, turns, `k_t` | section 7; block yaw within 10 deg and position within 15 mm; while more than 0.1 N m passes the tip the block is held on the pads of the other gripper and touches nothing but the table |
| `tools/hammer_peg` | drive a peg flush with a hammer | theta 0 near the handle end | peg position, depth to drive 15 to 25 mm, peg friction | final depth flush within +-2 mm (deeper is a crushed part, latched); at least 90 % of the advance happened within 60 ms after an impact of `hammer.face` on the peg at 0.25 m/s or more; peg touched by `hammer.face` only |

Why these four beside the headline: `poke_button` is the entry task (reach with a tool, existing button
physics) and separates "cannot use a tool at all" from the rest; `screw_panel` reuses the screw with the
other grasp and makes the lift a decision; `screw_held_part` is the two-hand case of the request and reuses
everything; `hammer_peg` is the one impact task and needs only a slide joint with a friction law and the
substep accumulation the screw already needs.

Deferred to `tools@2`, with the reason:

- **Hex key or wrench on a bolt.** Torque through form closure of millimetre-scale faces is what the slot
  model failed at; it needs its own stand prototype (larger faces, 13 mm across flats) before a task.
- **Knife slicing.** Needs a cut-resistance law on a process joint (kerf depth against press force and draw
  speed). An internal knife-cutting experiment gives the force budget such a law has to fit: with the
  fingertip-only pad rule and the hand behind the handle (theta 60 to 90) the lever from pad centre to cut
  point is 152 to 157 mm and the press force is capped at 2.4 to 2.5 N by the moment the pads hold (0.381 N m),
  against 4.5 N at 85 mm for the grasp from the spine, which is a jaws-down hand; the blade has to land
  heel-first or at no more than 1.5 N. A cutting task is feasible only if the cut law works at about 2 N.
- **Spatula, stirring.** Flipping is rigid-body feasible but its evidence (object turned over, by the spatula
  only) is close to pick-and-place; stirring needs granular or fluid state the bench does not have.

**Budgets** (prototype-based): `screw_ratchet` at 2.0 to 3.0 turns is 9 to 16 strokes of 85 to 105 deg,
about 25 to 45 s of tightening by the reference, plus pick and return: `sim_seconds: 180`. A stroke is two
robot API calls, so `api_calls: 120`, `model_calls: 120`; the `code` interface needs far fewer.

**Seeds**: 0 to 5 per task (30 episodes), like `manip@1`'s scale; reference results are also recorded on
seeds 0 to 29.

**Versioning** follows D25 and `docs/new_task.md`: tasks are developed in their packages
(`tasks/tool_use/<task>/task.yaml`, `status: draft`), then
`omakase-bench suite freeze tools@1 --tasks ... --seeds 0-5` copies the YAML and records the hash, which
covers the YAML, the predicate vocabulary and the generator, monitor and process-law modules. A change after
that is `tools@2`. The posture suites `core@2`, `manip@2`, `grip@2` and `team@2` are separate freezes
(`docs/decisions.md`, D28).

**Saturation.** D17 records the frontier solving the first suite almost always. What makes `tools@1` harder
without making the reference flaky:

- stopping is force-sensitive: `k_t` and the turns proud vary per seed and are not told, the window is
  two-sided, stripping is irreversible, so one episode is one attempt;
- pressing is indirect (a commanded depth, about 3 N/mm) and too little press is punished by slip;
- the wrist forces a loop: strokes, refusals at the end of the sweep, a pawl;
- two tasks need a decision outside the hand: the torso lift (`screw_panel`), the second arm
  (`screw_held_part`);
- `ee` gives no object list at all.

Knobs, in the order they are applied if a pilot shows saturation (gate GT11), none of which changes a
numerical tolerance of the reference: `r_eff` 25 to 15 mm (more press needed); window 0.20 to 0.35 down to
0.24 to 0.32 N m; turns proud up to 4; screw yaw removed from `list_objects`; lateral clutter around the
screw that excludes part of the sweep.

### 9. Gates (pre-registered)

Fixed here, before implementation. A failed gate is reported with its number; thresholds are not re-tuned
on the seeds they are evaluated on.

Posture:

| Gate | Threshold | Prototype |
| --- | --- | --- |
| GP1 | with no `posture` in a task, every published suite keeps its hash and its scripted results (100 % on its own seeds, identical joint travel) | by construction |
| GP2 | `dls_posture` in place of `dls`, tasks unchanged: scripted 100 % on the own seeds of `core@1`, `manip@1`, `grip@1`, `team@1`, `drafts@0`, and the scripted chess game completes | 85/85 on the three single-robot suites |
| GP3 | `core/press_button` with the prior: in band at least 95 % | 99.7 % (50.7 % before) |
| GP4 | `core@2`, `manip@2` candidates (tilted approach, lift from the rule): scripted 100 % on the suite's seeds and on seeds 0 to 29 where `@1` records them; per task in band at least 60 % and elbow above shoulder at most 10 % | `touch_cube` 20/20, 62.8 %, 9.6 %; `cube_to_tray` 20/20, 78.0 %, 0.0 % |
| GP5 | J1 excursion from home on tabletop tasks: median at most 70 deg, maximum at most 110 deg; no increase in `swings_over_90` | 62.7 / 70.4 deg |
| GP6 | with coupled limits enforced on the `@2` candidates: `coupled_limit_share` 0 and gate GP4 still met | not prototyped |
| GP7 | wall time of the scripted suites at most 1.5 times the stock solver | 1.13 times |
| GP8 | robot-agnostic: no D1 name or number in `posture.py` or `posture_ik.py`; `arm6` loads and runs `core@1` with and without a `posture` block; `omakase-bench robot check` reports the new checks | prototype reads three joint names only |

Tools:

| Gate | Threshold | Prototype |
| --- | --- | --- |
| GT1 | helix residual at most 0.1 mm under 30 N axial and during a run-down | 0.037 mm at 15 N |
| GT2 | 60 N axial for 10 s turns the screw by at most 0.1 deg | 0.006 deg |
| GT3 | 80 % of the thread torque for 20 s creeps at most 3 deg | 2.3 deg |
| GT4 | cam-out torque at 5, 10, 15, 20 N: slope of the linear fit within 10 % of `r_eff`, intercept at most 0.05 N m | slope 0.0250 m, intercept 0.04 N m |
| GT5 | equivalent torque of the reference at 2, 1 and 0.5 ms within 2 % of each other | 0.274, 0.275, 0.275 N m |
| GT6 | stand reference at least 99 % over 200 perturbed starts | 40/40 |
| GT7 | every negative control of section 7 fails the predicate, and each has a test | 3 of 9 shown on the stand (low press, over-torque, misplaced tip) |
| GT8 | each task: reference 100 % on seeds 0 to 5 and at least 29/30 on seeds 0 to 29; screw tasks end at least 0.05 N m inside both window edges; time at most 60 % of the budget | arm in the loop without the grasp: 20/20, 0.275 to 0.283 N m |
| GT9 | grasp: under 0.35 N m and 20 N the handle turns in the pads by at most 5 deg and slides by at most 2 mm; no off-pad contact in the reference | not prototyped |
| GT10 | reference driving-direction slip at most 20 deg per episode, 0 cam-outs | 0 cam-outs; slip measured in both directions 25 to 63 deg |
| GT11 | posture during the strokes of `screw_ratchet` at the task's lift: in band at least 70 % | lift 0.10 m: median 82 %, minimum 67 % |
| GT12 | same seed, same start state and same reference trace; process state is reset with the scene | fault found and fixed in the prototype (section 6.4) |
| GT13 | saturation pilot before the freeze, when model runs are approved: two frontier models through `code` and `tools`; if either exceeds 80 % over the 30 episodes, apply the knobs of section 8 in order and re-run GT8 after each | not run (no model calls in this work) |
| GT14 | `hammer_peg` stand prototype: a sustained push of 100 N advances the peg by less than 1 mm; reference blows advance it 2 to 6 mm each; reference 99 % over 200 starts. If it fails, the task is dropped from `tools@1` and not replaced | not prototyped |

GT11's prototype minimum (67 %) is below the threshold at one of six lift-0.10 episodes: the task's lift and
reach box are chosen in step 8 on development seeds so that the gate holds, or the gate is reported failed.

### 10. Implementation brief

Ordered; each step is one pull request with its acceptance check. Steps 1 to 4 are Part A, 5 to 11 Part B.
Published suites must stay intact after every step (`omakase-bench list suites`, the suite tests).

1. **Posture geometry and metrics.** `harness/kinematics/posture.py`; `arms.<arm>.posture` and
   `coupled_limits` in `robots/spec.py`; the D1 block; `robots/check.py` checks; per-episode `posture`
   metrics in the session beside `joint_travel` and in the report.
   *Accept:* unit tests for the band on hand-built points (tall-target exception, each band edge, both arm
   sides); the home pose is in band; the table of section 1 is reproduced by
   `run --model scripted/oracle --suite <suite>` within 1 point; GP1; GP8 (grep).
2. **`dls_posture`.** `harness/kinematics/posture_ik.py`, registered; `IKResult.posture`, `in_band`;
   coupled-limit projection. Task YAML `posture: off | prefer | require`, wired in the robot API and the `ee`
   controller; refusal text.
   *Accept:* GP2, GP3, GP7; a test that a `require` task refuses a jaws-down target at lift 0.10 with the
   stated reason and moves nothing; `arm6` runs with a block (GP8).
3. **Approach and lift.** `move_ee(..., tilt_deg=)`, `move_ee_pose`, `min_lift`; docgen; prompt paragraph;
   `posture` in API results and `ee` rows.
   *Accept:* tool docs regenerate; existing calls give identical traces (GP1); the tilted `cube_to_tray` and
   `touch_cube` programs of EXP-A2 pass 20/20 through the public API.
4. **`core@2` and `manip@2` candidates.** Tilted reference programs and `ee` start poses, `posture: prefer`,
   lift from the rule, coupled limits on.
   *Accept:* GP4, GP5, GP6 on development seeds first, then on the suite seeds once; then
   `suite freeze`. If GP4 fails for a task, that task stays at `@1` behaviour in the new suite and the
   failure is recorded in `docs/decisions.md`.
5. **Process joints.** `core/process.py`, `Articulated` type `screw`, `ThreadLaw`, substep hook and
   accumulations in the MuJoCo backend, `extra` in the snapshot, capability `process_joints`, `suite_hash`.
   *Accept:* the stand of `screw_proto.py` rebuilt as tests on the backend's own scene builder: GT1 to GT6,
   GT12; published hashes unchanged.
6. **Tools as objects.** Object type `tool`, kinds `rod`, `screwdriver` (+ `ratchet`), `hammer`; part-named
   geoms; `PawlLaw`; `tool:` metadata in `list_objects`; `tool_grasp`.
   *Accept:* a test per kind that `G(0)` and `G(90)` obey the pad rule on the D1 and that a grasp off the
   handle is recorded as such; pawl: 200 strokes transmit 0.35 N m on, less than 0.005 N m back, no energy
   gain; GT9.
7. **`wrist_wrench`.** Sensor in the MuJoCo robot model, capability, `get_state` and `ee` rows for tasks that
   require it, refusal on backends without it.
   *Accept:* static check against a known weight within 5 %; the torque about the tool axis during the stand
   run-down matches the thread torque within 15 %; rows of tasks that do not require it are unchanged.
8. **`tools/screw_ratchet`.** Package, generator, `ScrewMonitor`, reference (pick from the rack, strokes with
   the wrench in the loop instead of ground truth, return), negative-control tests.
   *Accept:* GT7, GT8, GT10, GT11; a stand-in model that replays the reference rows through `ee` succeeds.
9. **`tools/poke_button`, `tools/screw_panel`, `tools/screw_held_part`.** Same pattern, reusing 5 to 8.
   *Accept:* GT7 and GT8 per task; for `screw_panel` a test that the reference at lift 0.10 fails for the
   stated reason (no sweep) and at the task's lift passes.
10. **`tools/hammer_peg`.** Stand prototype first, then the task.
    *Accept:* GT14, then GT7 and GT8.
11. **Freeze.** GT13 when model runs are approved; `suite freeze tools@1`; `docs/reference.md`,
    `docs/new_task.md` (process laws, tools), `docs/decisions.md` entries D27 (posture) and D28 (tool use),
    `docs/results/README.md` reference table.
    *Accept:* `list suites` shows every suite intact; the full test suite passes.

### 11. Risks and open items

| Risk | Effect | Handling |
| --- | --- | --- |
| The grasp is not prototyped: a flat-sided handle held by two pads under 0.3 N m and 15 N | the headline reference may slip in the hand | GT9 before step 8; fallbacks in order: larger handle section, pad torsional friction as in D26, lower window |
| Friction-loss creep (2.3 deg per 20 s at 80 %) lets a patient subject gain torque below the thread torque | at most about 0.01 N m per 20 s near the window | bounded by the time budget; GT3; reported in the task notes |
| The thread law has no spring-back and equal on and off torque | "loosen then retighten" behaves unlike a real joint | stated as an equivalent-torque model; loosening is not part of any `@1` task |
| `r_eff` 25 mm is kinder than a real cross recess | cam-out is rarer than in reality | a declared knob; GT13 tightens it first |
| A tilted driver keeps engagement in the physics | misalignment is judged by the monitor (15 deg), not by contact | condition 4; revisit with a tilt-dependent `r_eff` in `tools@2` |
| Band share during strokes at lift 0.20 m is 61 to 67 % | GT11 holds only at low lift | the task fixes the lift on development seeds |
| Tilted approaches cost reach and reference tuning (EXP-A2: 13/20 to 20/20 across cells) | `@2` candidates may fail GP4 for some tasks, in particular packed scenes (`grip`, `chess_move`) where a tilted jaw sweeps a neighbour | per-task fallback in step 4; posture stays a reported metric there |
| J1 excursion doubles with the elbow-low approach | more joint travel per episode | GP5 ceiling; reported |
| The coupled wrist limit removes postures the `@1` tasks use | `@2` reach boxes shrink | GP6; the `@1` suites keep their behaviour and now report the share |
| The band constants come from one robot's home, READY posture and a reference photo | may reject postures that look fine on another robot | the band is per robot in `robot.yaml`; a change is a new suite version |
| `wrist_wrench` on the real robot depends on joint-torque sensing | tool tasks may be simulation-only at first | capability check refuses cleanly |
| No frontier pilot was run | difficulty is unverified | GT13 before the freeze |

Open items for the maintainers:

1. Whether posture stays a reported metric (this design) or becomes part of `credit` in `@2`.
2. Whether `list_objects` reports the screw's yaw in the state track (it lets a `code` subject count turns
   without the wrench; `k_t` per seed still hides the stopping angle).
3. Approval of model runs for GT13.

### 12. Reproducing the prototypes

```sh
cd tools/design/tool_use_posture
uv run python exp_a1_suites.py before results/a1_before.json        # 70 s
uv run python exp_a1_suites.py after  results/a1_after.json         # 80 s
uv run python exp_a2_approach.py      results/a2.json               # 4 min
uv run python screw_proto.py          results/b1.json               # 1 min
uv run python exp_b2_wrist_sweep.py   results/b2.json               # 3 min
uv run python exp_b3_arm_screw.py     results/b3.json 20            # 5 min
```
