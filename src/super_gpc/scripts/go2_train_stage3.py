"""CLI entrypoint to train or resume Go2 Stage 3 CoLA Joystick Steering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from super_gpc.go2.stage3 import Go2ColaTrainer, Go2SteeringCfg


def _parse_overrides(items: list[str]) -> dict:
  out = {}
  for item in items:
    if "=" not in item:
      raise SystemExit(f"Expected key=value override, got {item!r}")
    k, v = item.split("=", 1)
    try:
      out[k] = json.loads(v)
    except json.JSONDecodeError:
      out[k] = v
  return out


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
  p.add_argument("--prior", type=Path, required=True, help="Go2 Stage 2 prior checkpoint .pt")
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--iterations", type=int, required=True)
  p.add_argument("--motions", type=Path, default=None, help="Optional 50 Hz motions for 50% RSI starts")
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument("--resume", action="store_true")
  p.add_argument("--init-from", type=Path, default=None, help="Warm-start adapter & critic weights from a Stage 3 checkpoint")
  p.add_argument("--set", nargs="*", action="extend", default=[], help="Go2SteeringCfg overrides, key=json")
  p.add_argument("--print-config", action="store_true", help="Print resolved settings and exit before allocating a GPU")
  args = p.parse_args()
  if args.resume and args.init_from:
    raise SystemExit("Cannot combine --resume and --init-from")

  overrides = _parse_overrides(args.set)
  cfg_path = args.run_dir / "config.json"
  resume_pt = args.run_dir / "resume.pt"
  if args.resume:
    if not resume_pt.exists():
      raise SystemExit(f"--resume requested but {resume_pt} does not exist")
    cfg = Go2SteeringCfg.from_dict(json.loads(cfg_path.read_text())) if cfg_path.exists() else Go2SteeringCfg.from_dict(overrides)
  else:
    cfg = Go2SteeringCfg.from_dict(overrides)

  if args.print_config:
    print(json.dumps(cfg.to_dict(), indent=2))
    return
  trainer = Go2ColaTrainer(
    cfg, args.prior, args.device, run_dir=args.run_dir, motions=args.motions
  )
  try:
    if args.resume:
      trainer.load_resume(resume_pt)
      print(f"Resumed Go2 Stage 3 from {resume_pt} at iter {trainer.iteration}", flush=True)
    elif args.init_from:
      trainer.init_from(args.init_from)
      print(f"Warm-started Go2 Stage 3 adapters & critic from {args.init_from}", flush=True)
    summary = trainer.train(args.iterations)
    print(json.dumps(summary, indent=2), flush=True)
  finally:
    trainer.close()


if __name__ == "__main__":
  main()
