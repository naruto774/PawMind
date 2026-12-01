"""Interactive real-time MuJoCo (native) or Viser play CLI for Unitree Go2."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


def _default_ckpt(stage: int) -> Path:
  v2 = Path(f"runs/go2_v2_s{stage}/checkpoints/latest.pt")
  return v2 if v2.exists() else Path(f"runs/go2_full_s{stage}/checkpoints/latest.pt")


def _default_motions() -> Path:
  v2 = Path("data/go2_quadmotion_v2")
  return v2 if v2.exists() else Path("data/go2_quadmotion")


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--stage", type=int, choices=(1, 2, 3), default=3)
  p.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path (defaults to runs/go2_v2_s{stage} or go2_full_s{stage})")
  p.add_argument("--motions", type=Path, default=None, help="Motion dataset dir (defaults to data/go2_quadmotion_v2)")
  p.add_argument("--viewer", choices=("native", "viser"), default="native", help="native: MuJoCo GUI (mouse drag + keyboard); viser: browser 3D viewer")
  p.add_argument("--clip", type=str, default=None, help="Starting clip name (Stage 1)")
  p.add_argument("--push", type=float, default=1.5, help="Impulse magnitude (m/s) for K key / Push button")
  p.add_argument("--goal-speed", type=float, default=0.9, help="Max walking speed (m/s) for click-to-goal navigation")
  p.add_argument("--idle-timeout", type=float, default=3.0, help="Seconds of standing still before triggering auto-idle behavior (Stage 3)")
  p.add_argument("--no-auto-idle", action="store_true", help="Disable automatic game-like idle behaviors in Stage 3")
  p.add_argument("--randomized", action="store_true", help="Enable domain randomization instead of nominal physics")
  p.add_argument("--auto-reset", dest="auto_reset", action="store_true", default=None, help="Auto-reset on fall/termination")
  p.add_argument("--no-auto-reset", dest="auto_reset", action="store_false", help="Keep running after fall (default for Stage 2 & 3)")
  p.add_argument("--host", type=str, default="0.0.0.0", help="Viser bind host")
  p.add_argument("--port", type=int, default=8080, help="Viser port")
  p.add_argument("--seed", type=int, default=7)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = p.parse_args()

  if args.viewer == "native" and os.environ.get("MUJOCO_GL") == "egl":
    # Native MuJoCo GUI requires GLFW desktop OpenGL, not headless EGL.
    os.environ.pop("MUJOCO_GL", None)

  ckpt = args.ckpt if args.ckpt is not None else _default_ckpt(args.stage)
  motions_path = args.motions if args.motions is not None else _default_motions()
  motions = motions_path if motions_path.exists() else None

  from super_gpc.go2.play import run_go2_play

  run_go2_play(
    stage=args.stage,
    ckpt=ckpt,
    motions=motions,
    viewer=args.viewer,
    clip=args.clip,
    push_impulse=args.push,
    goal_max_speed=args.goal_speed,
    auto_idle=not args.no_auto_idle,
    idle_timeout_s=args.idle_timeout,
    nominal_physics=not args.randomized,
    auto_reset=args.auto_reset,
    host=args.host,
    port=args.port,
    device=args.device,
    seed=args.seed,
  )


if __name__ == "__main__":
  main()
