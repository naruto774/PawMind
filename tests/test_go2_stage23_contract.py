"""End-to-end CUDA contract test for Go2 Stage 1 -> Stage 2 -> Stage 3 -> EGL Render."""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2.render import (
  eval_and_render_stage1,
  eval_and_render_stage2,
  eval_and_render_stage3,
)
from super_gpc.go2.stage1 import Go2Stage1Cfg, Go2Stage1Trainer
from super_gpc.go2.stage2 import Go2Stage2Cfg, Go2Stage2Trainer
from super_gpc.go2.stage3 import Go2ColaTrainer, Go2SteeringCfg


def _make_synthetic_motions(root):
  root.mkdir(parents=True, exist_ok=True)
  n = 110
  qp = np.zeros((n, 19), np.float32)
  qv = np.zeros((n, 18), np.float32)
  qp[:, 2] = 0.29
  qp[:, 3] = 1.0
  qp[:, 7:] = go2.HOME
  qp[:, 0] = np.arange(n) * 0.002
  qv[:, 0] = 0.1
  np.save(root / "qpos.npy", qp)
  np.save(root / "qvel.npy", qv)
  (root / "clips.json").write_text(
    json.dumps([{"name": "synth_stand", "offset": 0, "frames": n, "split": "train"}])
  )
  (root / "manifest.json").write_text(json.dumps({"policy_hz": 50, "policyRate": 50}))
  return root


def test_full_stage1_stage2_stage3_render_pipeline(tmp_path):
  dev = "cuda:0"
  motions = _make_synthetic_motions(tmp_path / "motions")

  # 1) Stage 1 smoke (3 iters)
  s1_dir = tmp_path / "s1"
  s1_cfg = Go2Stage1Cfg(
    num_envs=4,
    replay_capacity=32,
    initial_fill_steps=12,
    model_window=3,
    model_batches=1,
    model_batch_size=8,
    actor_batch=4,
    horizon=16,
    critic_epochs=1,
    critic_minibatches=2,
    eval_envs=1,
    eval_steps=10,
    checkpoint_interval=3,
    eval_interval=3,
  )
  s1 = Go2Stage1Trainer(s1_cfg, motions, dev)
  try:
    s1.train(s1_dir, 3)
  finally:
    s1.close()
  s1_ckpt = s1_dir / "checkpoints" / "latest.pt"
  assert s1_ckpt.is_file()

  # 2) Stage 2 smoke (2 iters + quality eval + resume)
  s2_dir = tmp_path / "s2"
  s2_cfg = Go2Stage2Cfg(
    num_envs=8,
    batch_size=16,
    rollout_steps=8,
    eval_interval=2,
    eval_envs=2,
    eval_steps=15,
    quality_interval=2,
    quality_steps=20,
    quality_rollouts_per_start=2,
    push_step=10,
    push_impulses_mps=(0.0, 1.5),
    checkpoint_interval=2,
  )
  s2 = Go2Stage2Trainer(s2_cfg, motions, s1_ckpt, dev, run_dir=s2_dir)
  try:
    m2 = s2.train(2)
    assert math.isfinite(m2["train/ce_loss"])
    assert "eval/closed_loop_survival_rate" in m2
    assert "quality/push_1p5_survival_rate" in m2
    s2.load_resume(s2_dir / "resume.pt")
    assert s2.iteration == 2
  finally:
    s2.close()
  s2_ckpt = s2_dir / "checkpoints" / "latest.pt"
  assert s2_ckpt.is_file()

  # 3) Stage 3 CoLA Joystick Steering smoke (2 iters + resume)
  s3_dir = tmp_path / "s3"
  s3_cfg = Go2SteeringCfg(
    num_envs=8,
    rollout_steps=8,
    minibatch_size=32,
    mini_epochs=1,
    eval_interval=2,
    eval_envs=4,
    eval_steps=15,
    checkpoint_interval=2,
  )
  s3 = Go2ColaTrainer(s3_cfg, s2_ckpt, dev, run_dir=s3_dir, motions=motions)
  try:
    m3 = s3.train(2)
    assert math.isfinite(m3["rollout/task_reward"])
    assert math.isfinite(m3["ppo/pi_loss"])
    assert "eval/mean_reward" in m3
    s3.load_resume(s3_dir / "resume.pt")
    assert s3.iteration == 2
  finally:
    s3.close()
  s3_ckpt = s3_dir / "checkpoints" / "latest.pt"
  assert s3_ckpt.is_file()

  # 4) Offscreen EGL video render smoke for Stage 1, 2, 3
  r1 = eval_and_render_stage1(s1_ckpt, motions, tmp_path / "s1.mp4", device=dev)
  r2 = eval_and_render_stage2(s2_ckpt, motions, tmp_path / "s2.mp4", steps=20, push_step=10, device=dev)
  r3 = eval_and_render_stage3(s3_ckpt, tmp_path / "s3.mp4", device=dev)
  for mp4, res in [(tmp_path / "s1.mp4", r1), (tmp_path / "s2.mp4", r2), (tmp_path / "s3.mp4", r3)]:
    assert mp4.is_file() and mp4.stat().st_size > 1000, res
