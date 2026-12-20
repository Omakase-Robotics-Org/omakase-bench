# Prototypes for `docs/design/tool_use_posture.md` (CPU)

Scripts behind the numbers of the design document. MuJoCo and numpy only: no GPU, no model calls. They are
prototypes of the design, not its implementation; nothing in `src/` imports them.

| Script | What | Command (from this directory) |
| --- | --- | --- |
| `posture_proto.py` | posture band, metrics, elbow target and the swivel-targeted IK solver on the bench's kinematics | imported by the others |
| `exp_a1_suites.py` | EXP-A1: scripted reference solutions of `core@1`, `manip@1`, `grip@1` with the stock IK and with the posture solver | `uv run python exp_a1_suites.py <before\|after> out.json` |
| `exp_a2_approach.py` | EXP-A2: tilted approach from the robot's side and torso lift on two published tasks | `uv run python exp_a2_approach.py out.json` |
| `screw_proto.py` | EXP-B1: helical joint, thread law, two tip-engagement models on a test stand | `uv run python screw_proto.py out.json` |
| `exp_b2_wrist_sweep.py` | EXP-B2: how far the arm turns a tool about its own axis in one stroke, four layouts | `uv run python exp_b2_wrist_sweep.py out.json` |
| `exp_b3_arm_screw.py` | EXP-B3: the D1 arm seats the screw with a ratchet driver in the bench's own scene (grasp left out) | `uv run python exp_b3_arm_screw.py out.json 20` |

`results/` holds the outputs quoted in the document.
