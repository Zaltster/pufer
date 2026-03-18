#!/usr/bin/env python
"""Train a walking policy with PPO (stable-baselines3).

Usage:
    python scripts/train_walk.py                         # default: 10M steps
    python scripts/train_walk.py --total-steps 50_000_000
    python scripts/train_walk.py --n-envs 32 --device cpu
    tensorboard --logdir runs/                           # monitor training
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


def make_env(seed: int) -> gym.Env:
    """Factory that creates a single walk environment."""
    from pufer_humanoid.env_walk import HumanoidWalkEnv
    env = HumanoidWalkEnv()
    env.reset(seed=seed)
    return env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train walking policy with PPO")
    p.add_argument("--total-steps", type=int, default=10_000_000)
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--run-dir", type=str, default="runs/walk_ppo")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint zip to resume from")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    print(f"Training config:")
    print(f"  total_steps:  {args.total_steps:,}")
    print(f"  n_envs:       {args.n_envs}")
    print(f"  device:       {args.device}")
    print(f"  run_dir:      {run_dir}")

    # ---- Vectorized environments ----
    env_fns = [lambda seed=i: make_env(seed) for i in range(args.n_envs)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    # ---- Eval environment (single, no domain randomization) ----
    eval_fns = [lambda: make_env(seed=9999)]
    eval_env = SubprocVecEnv(eval_fns)
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
        training=False,
    )

    # ---- PPO agent ----
    policy_kwargs = dict(
        net_arch=dict(pi=[512, 256, 128], vf=[512, 256, 128]),
        activation_fn=__import__("torch").nn.ELU,
    )

    if args.resume:
        print(f"  Resuming from: {args.resume}")
        model = PPO.load(
            args.resume,
            env=vec_env,
            device=args.device,
            tensorboard_log=str(log_dir),
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=3e-4,
            n_steps=4096 // args.n_envs,
            batch_size=4096,
            n_epochs=5,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=1.0,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(log_dir),
            verbose=1,
            device=args.device,
        )

    # ---- Callbacks ----
    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="walk",
        save_vecnormalize=True,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir / "best"),
        log_path=str(log_dir),
        eval_freq=max(100_000 // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
    )

    # ---- Train ----
    print("\nStarting training...\n")
    model.learn(
        total_timesteps=args.total_steps,
        callback=[checkpoint_cb, eval_cb],
        progress_bar=True,
    )

    # ---- Save final model ----
    final_path = run_dir / "final_model"
    model.save(str(final_path))
    vec_env.save(str(run_dir / "vec_normalize.pkl"))
    print(f"\nTraining complete. Final model saved to {final_path}")


if __name__ == "__main__":
    main()
