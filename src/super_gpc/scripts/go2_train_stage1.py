"""Train or resume a Go2 FSQ tracker."""

import argparse
import ast
import json
from pathlib import Path

import torch

from super_gpc.go2.stage1 import Go2Stage1Cfg, Go2Stage1Trainer


def main():
  p = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
  p.add_argument("--motions", required=True, type=Path)
  p.add_argument("--run-dir", required=True, type=Path)
  p.add_argument("--iterations", type=int, required=True)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE")
  p.add_argument("--resume", nargs="?", const=True, type=Path)
  p.add_argument("--init-from", type=Path, default=None, help="Warm-start model weights from a Stage 1 checkpoint")
  p.add_argument("--print-config", action="store_true", help="Print resolved settings and exit before allocating a GPU")
  args = p.parse_args()
  if args.resume and args.init_from:
    p.error("Cannot combine --resume and --init-from")
  cfg = Go2Stage1Cfg()
  resume_path = args.run_dir / "resume.pt" if args.resume is True else args.resume
  if resume_path:
    saved = torch.load(resume_path, map_location="cpu", mmap=True)["cfg"]
    cfg = Go2Stage1Cfg(**{key: saved[key] for key in cfg.to_dict() if key in saved})
  for pair in args.set:
    key, _, raw = pair.partition("=")
    if key not in cfg.to_dict() or not raw:
      p.error(f"Unknown or incomplete override {pair!r}")
    if raw.lower() in ("true", "false"):
      value = raw.lower() == "true"
    else:
      try:
        value = ast.literal_eval(raw)
      except (ValueError, SyntaxError):
        p.error(f"Expected a literal configuration value for {key}, got {raw!r}")
    setattr(cfg, key, value)
  if args.iterations < 1:
    p.error("--iterations must be positive")
  if not args.resume and (args.run_dir / "metrics.jsonl").exists():
    p.error("Use --resume to continue this run or choose a fresh directory")
  if args.print_config:
    print(json.dumps(cfg.to_dict(), indent=2))
    return
  trainer = Go2Stage1Trainer(cfg, args.motions, args.device)
  try:
    if resume_path:
      trainer.load(resume_path)
    elif args.init_from:
      trainer.init_from(args.init_from)
      print(f"Warm-started Go2 Stage 1 weights from {args.init_from}", flush=True)
    trainer.train(args.run_dir, args.iterations)
  finally:
    trainer.close()


if __name__ == "__main__":
  main()
