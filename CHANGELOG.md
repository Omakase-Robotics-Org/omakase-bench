# Changelog

## Unreleased

### Added

- Suites `core@2`, `manip@2`, `grip@2` and `team@2`: the tasks of `@1` with the robot's elbows kept below its
  shoulders, laid out for that posture. Scores of `@1` and `@2` are not comparable. There is no `games@2`
  (`docs/decisions.md`, D28).
- Task references that name a suite version: `core@2/cube_to_tray`.
- `defaults` in `suites/frozen.yaml`: the version a reference without one names. It is `@1` for `core`, `manip`, `grip`,
  `team` and `games`, so existing commands run the tasks they ran before.
- The price of `anthropic/claude-opus-5-6` (that of Claude Opus 5.5), so its runs are costed and capped at list price.
- `ee.start` takes a tilt; `posture_reference` names the working posture of a task; `omakase-bench suite freeze` accepts
  task YAML paths.

### Changed

- A bare id resolves to its suite's default version instead of the newest one that holds it.
- `omakase-bench run` and `core.runner.run` refuse the same task named twice, and `omakase-bench compare` refuses runs of different versions
  of a task. The leaderboard keeps task versions apart.
- In a task with `posture: prefer` or `require`, joint commands (the `chunks` interface included) that would take the
  D1's elbow above its shoulder are dropped with a reason, as the IK already refuses such answers.

### Fixed

- The posture reference and the joint 2 limit count from the robot preset's home when a task starts the arms in another
  pose.
