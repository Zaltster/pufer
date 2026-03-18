#!/usr/bin/env python
"""Evaluate a trained walking policy with the MuJoCo viewer.

On macOS, run with: mjpython scripts/eval_walk.py

Controls (keyboard):
    W/S  — increase/decrease forward velocity
    A/D  — increase/decrease lateral velocity
    Q/E  — increase/decrease yaw rate
    R    — reset to zero velocity command
    ESC  — quit
"""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pufer_humanoid.env_walk import HumanoidWalkEnv, VelocityCommand


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate trained walking policy")
    p.add_argument("--model", type=str, default="runs/walk_ppo/best/best_model.zip",
                   help="Path to trained model zip")
    p.add_argument("--vec-normalize", type=str, default="runs/walk_ppo/vec_normalize.pkl",
                   help="Path to VecNormalize stats")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--vx", type=float, default=0.5, help="Forward velocity command")
    p.add_argument("--vy", type=float, default=0.0, help="Lateral velocity command")
    p.add_argument("--vyaw", type=float, default=0.0, help="Yaw rate command")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--stochastic", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    deterministic = not args.stochastic

    print(f"Loading model from: {args.model}")
    print(f"Command: vx={args.vx}, vy={args.vy}, vyaw={args.vyaw}")
    print(f"Deterministic: {deterministic}")

    # Load model
    model = PPO.load(args.model)

    # Create environment (raw, no VecNormalize for direct MuJoCo access)
    env = HumanoidWalkEnv()
    env._command = VelocityCommand(vx=args.vx, vy=args.vy, vyaw=args.vyaw)

    # Load VecNormalize stats for observation normalization
    vec_normalize = None
    try:
        dummy_env = DummyVecEnv([lambda: HumanoidWalkEnv()])
        vec_normalize = VecNormalize.load(args.vec_normalize, dummy_env)
        vec_normalize.training = False
        vec_normalize.norm_reward = False
        print(f"Loaded VecNormalize stats from: {args.vec_normalize}")
    except FileNotFoundError:
        print("WARNING: No VecNormalize stats found, using raw observations")

    # Reset
    obs, info = env.reset(seed=42)
    env._command = VelocityCommand(vx=args.vx, vy=args.vy, vyaw=args.vyaw)

    # Launch viewer
    deadline = time.time() + args.seconds
    step_count = 0
    total_reward = 0.0
    episode_count = 0

    print(f"\nLaunching viewer for {args.seconds}s...")
    print("Watch the robot attempt to walk!\n")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18
        viewer.cam.distance = 3.0
        viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.8])

        while viewer.is_running() and time.time() < deadline:
            step_start = time.time()

            # Normalize observation if we have stats
            if vec_normalize is not None:
                obs_normalized = vec_normalize.normalize_obs(obs.reshape(1, -1)).flatten()
            else:
                obs_normalized = obs

            # Get action from policy
            action, _ = model.predict(obs_normalized, deterministic=deterministic)

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1

            # Follow the robot with camera
            pelvis_pos = env.data.xpos[env.ids.torso_body_id]
            viewer.cam.lookat[:] = pelvis_pos.copy()

            # Print status every 100 steps
            if step_count % 100 == 0:
                height = info.get("height", 0.0)
                cmd = env._command
                print(f"  step={step_count:5d}  reward={reward:+.3f}  "
                      f"height={height:.3f}  cmd=({cmd.vx:.1f}, {cmd.vy:.1f}, {cmd.vyaw:.1f})")

            if terminated or truncated:
                episode_count += 1
                print(f"\n  Episode {episode_count} ended (terminated={terminated}, "
                      f"truncated={truncated}) at step {step_count}")
                print(f"  Episode reward: {total_reward:.2f}")
                total_reward = 0.0
                obs, info = env.reset()
                env._command = VelocityCommand(vx=args.vx, vy=args.vy, vyaw=args.vyaw)

            viewer.sync()

            # Real-time pacing
            elapsed = time.time() - step_start
            sleep_time = env.dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    print(f"\nDone. Total steps: {step_count}")


if __name__ == "__main__":
    main()
