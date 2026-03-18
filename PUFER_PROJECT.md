# Pufer Humanoid — Project Documentation

## What Is This

Pufer is a humanoid robot project with an LLM brain (high-level planner) and RL-trained locomotion controller (low-level). The robot, named **Aster-25**, is simulated in MuJoCo and designed to be buildable in real life.

The architecture:
```
LLM Planner  -->  Task Policy (RL)  -->  Joint Torques  -->  Robot
"walk to room 3"    velocity cmd         PD + gravity comp     35 DOF
```

---

## What We Have Built

### The Robot (Aster-25)

A 35-DOF humanoid with real-world sensor coverage:

| Body Part | Joints | Details |
|-----------|--------|---------|
| Waist | 3 | yaw, roll, pitch |
| Neck | 2 | yaw, pitch |
| Each arm | 7 | shoulder(3) + elbow(1) + wrist(3) |
| Each leg | 6 | hip(3) + knee(1) + ankle(2) |
| Each hand | 2 | 2-finger gripper (open/close) |
| **Total** | **35** | 31 locomotion + 4 gripper |

Physical specs:
- Total mass: ~24.6 kg
- Standing height (pelvis): 0.730 m
- Foot size: 28 x 16 x 5.5 cm
- Leg length: 68 cm (thigh 34 + shank 34)

### Sensors (130+ channels)

| Sensor | Count | Notes |
|--------|-------|-------|
| Torso IMU | accel(3) + gyro(3) + magnetometer(3) | Upper body orientation |
| Pelvis IMU | accel(3) + gyro(3) | Lower body orientation |
| Joint encoders | 35 position + 35 velocity + 35 torque | Every joint |
| Foot pressure pads | 8 (4 per foot: heel/toe x inner/outer) | Ground contact |
| 6-axis F/T sensors | 4 (wrist L/R, ankle L/R) x 6 = 24 | Force/torque at connections |
| Fingertip touch | 4 (one per finger pad) | Grasping feedback |
| Cameras | 3 (head RGB, head depth, chest depth) | Vision |

### Environments

1. **`HumanoidStandEnv`** — Standing balance environment (161-dim obs, 35-dim action)
2. **`HumanoidWalkEnv`** — Velocity-command walking environment (104-dim obs, 31-dim action)

### Controllers

- **`StandingController`** — Hand-tuned PD controller with gravity compensation and balance feedback (gains at 10% to prevent oscillation with the extended arm chain). This is a placeholder until the RL policy takes over.

---

## Project Structure

```
pufer/
  pyproject.toml                         # Package config + dependencies
  src/pufer_humanoid/
    __init__.py                          # Exports: HumanoidStandEnv, HumanoidWalkEnv, etc.
    specs.py                             # Robot definition: joints, sensors, cameras, constants
    mjcf.py                              # Procedural MJCF XML builder
    model.py                             # MuJoCo model creation + ID resolution
    controller.py                        # Standing PD controller with gravity compensation
    env.py                               # HumanoidStandEnv (Gymnasium)
    env_walk.py                          # HumanoidWalkEnv (Gymnasium, velocity tracking)
    regression.py                        # Standing regression rollout
    cli.py                               # CLI entry points (viewer, regression)
  scripts/
    view_stand.py                        # Launch standing viewer (use with mjpython on macOS)
    diagnose_robot.py                    # Full robot diagnostic (tests every joint/sensor/camera)
    train_walk.py                        # PPO training script (stable-baselines3)
  tests/
    test_standing_regression.py          # Automated standing stability test
```

---

## How to Set Up

### Prerequisites
- macOS with Apple Silicon (tested on M-series)
- Python 3.13

### Create Environment
```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
```

### Install for Development
```bash
python -m ensurepip --upgrade
python -m pip install -e ".[dev]"
```

### Install for Training
```bash
python -m pip install -e ".[train]"
```

This adds: `stable-baselines3`, `torch`, `tensorboard`

---

## How to Run Everything

### View the Robot Standing
```bash
mjpython scripts/view_stand.py --world flat_floor --seconds 30
```
You **must** use `mjpython` on macOS. Regular `python` will crash with `RuntimeError: launch_passive requires that the Python script be run under mjpython`.

### Run Full Robot Diagnostic
```bash
python scripts/diagnose_robot.py
```
Tests all 35 joints (range of motion), IMU sensors, joint encoders, foot contacts, F/T sensors, fingertip touch, camera rendering (RGB + depth), body masses, 5000-step standing stability, and Gymnasium environment. Takes about 30 seconds.

### Run Standing Regression Test
```bash
pytest
```
Or manually:
```bash
pufer-stand-regression --steps 3000
```

### Train Walking Policy
```bash
python scripts/train_walk.py --total-steps 10000000
```

Options:
```
--total-steps N     Total training timesteps (default: 10M)
--n-envs N          Parallel environments (default: 64)
--device DEVICE     cpu/cuda/mps/auto (default: auto)
--run-dir DIR       Output directory (default: runs/walk_ppo)
--resume PATH       Resume from checkpoint zip
```

### Monitor Training
```bash
tensorboard --logdir runs/walk_ppo/logs
```
Open http://localhost:6006 in your browser.

### Resume Training from Checkpoint
```bash
python scripts/train_walk.py --resume runs/walk_ppo/checkpoints/walk_50000_steps.zip --total-steps 20000000
```

---

## Walking Environment Details

### Observation Space (104 dimensions)
| Component | Dims | Description |
|-----------|------|-------------|
| Base angular velocity | 3 | In body frame |
| Projected gravity | 3 | Gravity vector in body frame (better than raw roll/pitch) |
| Velocity command | 3 | (vx, vy, vyaw) — what we want the robot to do |
| Joint positions (relative) | 31 | Deviation from nominal pose |
| Joint velocities | 31 | Current joint speeds |
| Previous actions | 31 | Last action sent (for smoothness) |
| Foot contacts | 2 | Binary left/right contact |

### Action Space (31 dimensions)
Position offsets for all locomotion joints (excludes 4 gripper joints which stay at nominal). Scaled by `action_scale=0.25` and added to nominal joint positions. The PD controller converts these to torques with gravity compensation.

### Reward Function (ETH Zurich legged_gym style)
15 terms with exponential tracking kernels and quadratic penalties:

**Tracking (positive):**
- `lin_vel_x` (1.5) — forward velocity tracking
- `lin_vel_y` (0.8) — lateral velocity tracking
- `ang_vel_yaw` (0.5) — turning rate tracking
- `feet_air_time` (1.0) — encourages alternating gait

**Penalties (negative):**
- `lin_vel_z` (-2.0) — penalize vertical bouncing
- `ang_vel_xy` (-0.05) — penalize roll/pitch oscillation
- `orientation` (-5.0) — keep torso upright
- `torques` (-2e-5) — energy efficiency
- `joint_acc` (-2.5e-7) — smooth motion
- `action_rate` (-0.01) — smooth actions
- `joint_limits` (-10.0) — stay away from joint limits
- `base_height` (-30.0) — maintain standing height
- `collision` (-1.0) — penalize self-collision
- `foot_slip` (-0.1) — penalize foot sliding during contact

### Velocity Commands
- `vx`: [-0.5, 1.5] m/s (backward to forward)
- `vy`: [-0.5, 0.5] m/s (lateral)
- `vyaw`: [-1.0, 1.0] rad/s (turning)
- 40% chance of stand-still command (0, 0, 0)
- Resampled every 500 steps (10 seconds)

### Domain Randomization
- Friction: 0.5x to 2.0x
- Body masses: +/-10%
- PD gains: +/-10%
- Random pushes: 0.5% chance per step, up to 15N impulse
- Sensor noise on gyro, gravity, joint pos/vel

### Training Configuration (PPO)
- Network: MLP [512, 256, 128] with ELU activation
- Separate actor and critic networks
- Learning rate: 1e-3 (adaptive)
- Rollout: 24 steps per environment
- Batch size: 24 x 64 = 1536
- 5 epochs per update
- Gamma: 0.99, GAE lambda: 0.95
- Clip range: 0.2, entropy coefficient: 0.01
- 64 parallel environments (SubprocVecEnv)
- Observation and reward normalization (VecNormalize)

---

## Common Mistakes and Gotchas

### 1. `pip install` fails with "externally-managed-environment"
Your `pip` is pointing to the system Python, not the venv. Use:
```bash
python -m pip install -e ".[train]"
```
If pip isn't in the venv at all:
```bash
python -m ensurepip --upgrade
python -m pip install -e ".[train]"
```

### 2. `RuntimeError: launch_passive requires mjpython on macOS`
MuJoCo's viewer needs its own Python launcher on macOS. Use:
```bash
mjpython scripts/view_stand.py
```
Not `python scripts/view_stand.py`.

### 3. Robot falls over immediately
If the standing controller is unstable, the balance feedback gains are probably too high. The current `gain = 0.10` multiplier in `controller.py:79` was found via binary search — anything above ~0.15 causes oscillation with the extended arm kinematic chain. This doesn't matter for walking since the RL policy replaces this controller.

### 4. Foot contact sensors read zero
The contact pad geoms must protrude below the foot's bottom surface. Currently at `z=-0.057` (foot bottom is at ~`z=-0.055`). If you change foot geometry, update `LEFT_FOOT_CONTACT_SITES` in `specs.py`.

### 5. Training is slow
- On macOS (Apple Silicon), training runs on CPU. MuJoCo doesn't use GPU for physics.
- 64 parallel envs is a good default for M-series Macs. Reduce to 32 if memory is tight.
- 10M steps is a starting point. Real locomotion policies typically need 50-200M steps.
- Each environment step runs 10 MuJoCo substeps (frame_skip=10), so the physics dt is 0.002s and the control dt is 0.02s (50 Hz).

### 6. `ModuleNotFoundError: No module named 'stable_baselines3'`
You forgot to install training dependencies:
```bash
python -m pip install -e ".[train]"
```

### 7. TensorBoard shows no data
Make sure you're pointing to the right directory:
```bash
tensorboard --logdir runs/walk_ppo/logs
```
Data appears after the first evaluation callback fires (~100k steps).

### 8. `which pip` shows wrong path
Always verify you're using the venv:
```bash
which python   # should be .venv/bin/python
which pip      # might be wrong — use python -m pip instead
```

### 9. Checkpoint resume produces different results
VecNormalize statistics are saved separately. When resuming, make sure the `vec_normalize.pkl` file is in the run directory. The checkpoint callback saves it automatically.

### 10. Robot walks but doesn't turn
The velocity command includes `vyaw` but turning is the hardest component to learn. It typically needs more training steps than straight-line walking. If `ang_vel_yaw` reward is near zero after 10M steps, consider increasing its weight from 0.5 to 1.0.

---

## Next Steps

### Short Term
1. **Train the walking policy** — Run `train_walk.py` for 10-50M steps. Monitor reward curves in TensorBoard. The robot should learn to stand still first, then track forward velocity, then lateral and turning.

2. **Evaluate the trained policy** — Create `scripts/eval_walk.py` to load a trained model and render with MuJoCo viewer. Send velocity commands interactively (keyboard arrows).

3. **Curriculum learning** — Start with easy commands (slow forward walking), gradually increase command range as the policy improves.

### Medium Term
4. **Terrain training** — Add uneven terrain, slopes, and stairs to the MJCF builder. Train with terrain randomization for robust locomotion.

5. **Sim-to-real transfer prep** — Increase domain randomization aggressiveness. Add actuator delay simulation. Add motor model nonlinearities (backlash, friction, thermal limits).

6. **Upper body tasks** — With walking stable, train manipulation policies (pick up objects, open doors) using the wrist and gripper DOFs while walking.

### Long Term
7. **LLM integration** — Connect an LLM planner that converts natural language ("walk to room 3", "pick up the cup") into velocity commands and task primitives.

8. **Isaac Lab migration** — Port the robot spec, environments, and trained policies to NVIDIA Isaac for GPU-accelerated training and photorealistic rendering.

9. **Real robot build** — Use the joint specs, actuator envelopes, and sensor layout as the mechanical design target. The sim-trained policy should transfer with minimal fine-tuning.

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| MuJoCo first, Isaac later | Runs on macOS, fast iteration, no GPU dependency |
| Procedural MJCF (not XML files) | Parameterized robot, easy to modify joints/sensors |
| 35 DOF (not 25) | Wrist 3-DOF + 2-finger grippers needed for manipulation tasks |
| Separate loco/gripper action spaces | Walking policy doesn't need to control fingers |
| ETH-style 15-term reward | Proven formula from legged_gym, well-understood tuning |
| Projected gravity (not roll/pitch) | More robust representation, no gimbal lock issues |
| PD + gravity compensation | Standard for torque-controlled humanoids, clean action interface |
| 50 Hz control rate | Matches real servo control loops, not too fast, not too slow |
| VecNormalize | Critical for PPO — raw observations span very different scales |

---

## References

- **ETH Zurich legged_gym** — PPO reward structure and domain randomization strategy
- **SayCan (Google)** — LLM + learned affordances for robot task planning
- **ARCHIE** — LLM-generated reward functions for RL training
- **LARAP** — "what" + "how" decomposition with SAC and LLM prior annealing
