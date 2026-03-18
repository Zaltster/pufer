# Pufer Humanoid

MuJoCo-first humanoid locomotion scaffold for macOS development, with a full-body humanoid model built from scratch for unsupported standing and the next steps toward balance and walking.

## Simulator Stack

Recommended stack: MuJoCo first, Isaac later if and when you need large-scale GPU RL or richer photoreal scene tooling.

Why:

- MuJoCo runs locally on macOS and supports fast model/control iteration.
- Isaac Sim and Isaac Lab remain tied to Ubuntu or Windows with NVIDIA RTX-class hardware, which makes them a poor first loop for Apple Silicon development.
- A MuJoCo-first stack is not a dead end if the robot description, actuator limits, sensor semantics, and task APIs are kept simulator-agnostic.

Migration plan:

- Keep robot morphology and low-level control assumptions in Python spec tables.
- Keep the RL API task-oriented (`reset`, `step`, observation/action contracts) instead of MuJoCo-specific.
- When you later move to Isaac, port the same joint list, limits, mass targets, actuator envelopes, and sensor contract into USD/Isaac Lab tasks.

## Robot Spec

Robot name: `Aster-25`

Frame convention:

- World `+x` forward, `+y` left, `+z` up.
- Pitch joints use axis `(0, -1, 0)` so positive values flex forward.
- Roll joints use axis `(1, 0, 0)` so positive values roll toward world-left.
- Yaw joints use axis `(0, 0, 1)` so positive values yaw counter-clockwise from above.

Mass and geometry:

- Total mass: about `24.6 kg`
- Hip lateral spacing: `0.28 m`
- Shoulder lateral spacing: `0.34 m`
- Thigh length: `0.34 m`
- Shank length: `0.34 m`
- Upper arm length: `0.24 m`
- Forearm length: `0.22 m`
- Foot size: `0.28 x 0.16 x 0.055 m`
- Standing height to pelvis origin: about `0.730 m`

Joint table:

| Joint family | Count | Notes |
| --- | --- | --- | --- |
| Waist | `3` | `waist_yaw`, `waist_roll`, `waist_pitch` |
| Neck | `2` | `neck_yaw`, `neck_pitch` |
| Left arm | `4` | shoulder pitch/roll/yaw + elbow pitch |
| Right arm | `4` | shoulder pitch/roll/yaw + elbow pitch |
| Left leg | `6` | hip yaw/roll/pitch, knee pitch, ankle pitch/roll |
| Right leg | `6` | hip yaw/roll/pitch, knee pitch, ankle pitch/roll |

Total actuated joints: `25`

The torso includes `chest_mount`, `left_shoulder_mount`, `right_shoulder_mount`, `head_camera_mount`, and `head_range_mount` sites so navigation/manipulation sensors can be added later without redoing the base frame layout.

## Sensor Spec

| Sensor | Type | Purpose |
| --- | --- | --- |
| `imu_accel` | Accelerometer | Upper-torso linear acceleration for balance estimation |
| `imu_gyro` | Gyro | Upper-torso angular velocity for standing and walking stabilization |
| `*_qpos` | Joint position | Joint state feedback |
| `*_qvel` | Joint velocity | Joint state feedback |
| `*_actuator_torque` | Actuator force estimate | Torque/current proxy from motor model |
| `left_foot_load`, `right_foot_load` | Derived contact-wrench estimate | Robust per-foot load estimate for balance logic and RL observations |
| `left/right_{heel,toe}_{inner,outer}_contact` | Foot touch sensor | Pressure-like sole contact approximation |

## Actuator Spec

Controller model:

- MuJoCo motors are torque-controlled.
- Low-level controller applies gravity compensation, joint-space PD, and small torso stabilization at the target pose level.
- Torque is clipped by a simple speed-torque envelope to avoid unrealistically high torque at high joint speed.

| Joint family | Peak torque (Nm) | Continuous torque (Nm) | Max speed (rad/s) | PD gains `(kp, kd)` | Transmission assumption |
| --- | --- | --- | --- | --- | --- |
| Waist | `120-160` | `50-70` | `6.0` | `(180-260, 16-24)` | 48V BLDC with low-backlash reduction |
| Neck | `15-18` | `6-8` | `6.5` | `(36-40, 3.8-4.0)` | Compact servo reduction |
| Shoulder | `30-45` | `15-20` | `6.5-7.0` | `(45-60, 4.5-6.0)` | Compact servo reduction |
| Elbow | `35` | `16` | `7.0` | `(50, 5)` | Compact servo reduction |
| Hip yaw | `90` | `40` | `8.0` | `(120, 12)` | 48V BLDC with low-backlash reduction |
| Hip roll | `110` | `50` | `7.5` | `(160, 16)` | 48V BLDC with low-backlash reduction |
| Hip pitch | `140` | `60` | `7.0` | `(220, 20)` | 48V BLDC with low-backlash reduction |
| Knee pitch | `160` | `70` | `7.0` | `(260, 24)` | 48V BLDC with low-backlash reduction |
| Ankle pitch | `140` | `60` | `8.0` | `(220, 20)` | 48V BLDC with low-backlash reduction |
| Ankle roll | `100` | `45` | `8.0` | `(150, 14)` | 48V BLDC with low-backlash reduction |

## Environment Plan

Current implementation:

- `flat_floor`: simple locomotion floor for stand and balance work
- `clinic_corridor`: basic hallway shell to keep the world API ready for later navigation tasks

Task progression:

1. Stand in place with unsupported upright initialization.
2. Survive balance perturbations and weight shifts.
3. Step in place without loss of balance.
4. Walk straight.
5. Turn in place and on the move.
6. Follow waypoints in corridor or room layouts.
7. Add upper body and manipulation once locomotion is repeatable.

## Project Layout

| Path | Purpose |
| --- | --- |
| `src/pufer_humanoid/specs.py` | Robot, actuator, and sensor definitions |
| `src/pufer_humanoid/mjcf.py` | Procedural MJCF builder |
| `src/pufer_humanoid/model.py` | MuJoCo model/data creation and name indexing |
| `src/pufer_humanoid/controller.py` | Standing controller |
| `src/pufer_humanoid/env.py` | Gymnasium RL wrapper |
| `src/pufer_humanoid/regression.py` | Standing regression rollout |
| `src/pufer_humanoid/cli.py` | Local viewer and regression entrypoints |
| `tests/test_standing_regression.py` | Automated unsupported-standing test |

## Usage

Create a local environment with `uv`:

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Run the standing viewer:

```bash
./scripts/view_stand_macos.sh --seconds 20
```

macOS note:

- MuJoCo's viewer must be launched under `mjpython`, so `pufer-view-stand` alone will raise a runtime error on macOS.
- The wrapper script above handles that for you.

Run the regression:

```bash
pufer-stand-regression --steps 3000
pytest
```
