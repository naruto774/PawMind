"""CLI to evaluate and render MP4 videos for Go2 Stage 1, Stage 2, or Stage 3 checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from super_gpc.go2.render import (
  eval_and_render_stage1,
  eval_and_render_stage2,
  eval_and_render_stage3,
)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
  p.add_argument("--ckpt", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--motions", type=Path, default=None, help="Required for Stage 1 and Stage 2")
  p.add_argument("--clip", type=str, default=None, help="Specific clip name for Stage 1")
  p.add_argument("--push", type=float, default=1.5, help="Push impulse (m/s) for Stage 2")
  p.add_argument("--steps", type=int, default=350, help="Rollout steps for Stage 2")
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = p.parse_args()

  if args.stage == 1:
    if args.motions is None:
      raise SystemExit("--motions is required for --stage 1")
    res = eval_and_render_stage1(args.ckpt, args.motions, args.output, args.clip, args.device)
  elif args.stage == 2:
    if args.motions is None:
      raise SystemExit("--motions is required for --stage 2")
    res = eval_and_render_stage2(
      args.ckpt, args.motions, args.output, steps=args.steps, push_impulse=args.push, device=args.device
    )
  else:
    res = eval_and_render_stage3(args.ckpt, args.output, device=args.device)

  out_json = args.output.with_suffix(".json")
  out_json.write_text(json.dumps(res, indent=2) + "\n")
  print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
  main()
