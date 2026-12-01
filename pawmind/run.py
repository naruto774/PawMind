"""CLI launcher for PawMind (LLM Brain + Super-GPC Go2 Cerebellum in Viser)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running either via `python pawmind/run.py` or `python -m pawmind`.
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

import mujoco  # noqa: E402
import torch  # noqa: E402

from pawmind.brain import PawMindBrain  # noqa: E402
from pawmind.cerebellum import PawMindEnv, make_pawmind_policy  # noqa: E402
from pawmind.config import (  # noqa: E402
  DEFAULT_CONFIG_PATH,
  STAGE3_CHECKPOINT,
  STAGE3_SHA256,
  load_config,
)
from pawmind.viewer import PawMindViserViewer  # noqa: E402
from pawmind.world import PawMindWorld  # noqa: E402
from super_gpc.tasks.tracking.rl.stage2 import file_sha256  # noqa: E402


def _default_stage3_ckpt() -> Path:
  return STAGE3_CHECKPOINT


def _default_motions(ckpt: Path | None = None) -> Path:
  if ckpt is None or ckpt.resolve() == STAGE3_CHECKPOINT or file_sha256(ckpt) == STAGE3_SHA256:
    full = REPO_ROOT / "data/go2_quadmotion_v4"
    return full if full.exists() else REPO_ROOT / "data/go2_rollover_expert"
  for rel in ("data/go2_quadmotion_v2", "data/go2_quadmotion"):
    cand = REPO_ROOT / rel
    if cand.exists():
      return cand
  return REPO_ROOT / "data/go2_quadmotion_v2"


def build_arg_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(
    prog="pawmind",
    description="PawMind: OpenAI-compatible LLM Brain + Super-GPC Go2 Stage 3 Cerebellum in Viser.",
  )
  p.add_argument("--ckpt", type=Path, default=None, help="Stage 3 checkpoint path")
  p.add_argument(
    "--motions", type=Path, default=None, help="Motion library directory for emotes & sit/lie hold"
  )
  p.add_argument(
    "--config",
    type=Path,
    default=None,
    help="Path to JSON config (default: pawmind/config.local.json)",
  )
  p.add_argument(
    "--base-url", type=str, default=None, help="Override OpenAI-compatible relay Base URL"
  )
  p.add_argument("--api-key", type=str, default=None, help="Override API key")
  p.add_argument(
    "--model",
    type=str,
    default=None,
    help="Override model name (e.g. glm-4-flash, qwen-plus, deepseek-chat)",
  )
  p.add_argument("--dog-name", type=str, default=None, help="Custom dog name (default: 小爪)")
  p.add_argument("--host", type=str, default="0.0.0.0", help="Viser bind host")
  p.add_argument("--port", type=int, default=8080, help="Viser port")
  p.add_argument(
    "--house",
    type=Path,
    default=Path(__file__).resolve().parent / "assets/home/house.xml",
    help="MuJoCo house XML to display in Viser (default: bundled PawMind home)",
  )
  p.add_argument("--push", type=float, default=1.5, help="Push impulse magnitude (m/s)")
  p.add_argument("--randomized", action="store_true", help="Enable domain randomization physics")
  p.add_argument("--seed", type=int, default=7)
  p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
  return p


def main(argv: list[str] | None = None) -> None:
  args = build_arg_parser().parse_args(argv)
  house = mujoco.MjModel.from_xml_path(str(args.house.resolve())) if args.house else None

  cfg_path = args.config if args.config is not None else DEFAULT_CONFIG_PATH
  cfg = load_config(cfg_path)
  if args.base_url:
    cfg.base_url = args.base_url.strip()
  if args.api_key:
    cfg.api_key = args.api_key.strip()
  if args.model:
    cfg.model = args.model.strip()
  if args.dog_name:
    cfg.dog_name = args.dog_name.strip()

  ckpt = args.ckpt if args.ckpt is not None else _default_stage3_ckpt()
  if not ckpt.exists():
    raise FileNotFoundError(
      f"Stage 3 checkpoint not found at {ckpt}. Pass --ckpt /path/to/latest.pt."
    )
  motions_path = args.motions if args.motions is not None else _default_motions(ckpt)
  motions = motions_path if motions_path.exists() else None

  world = PawMindWorld(dog_name=cfg.dog_name, seed=args.seed)
  brain = PawMindBrain(cfg)
  play_env = PawMindEnv(
    ckpt=ckpt,
    motions=motions,
    world=world,
    device=args.device,
    nominal_physics=not args.randomized,
    auto_reset=False,
    push_impulse=args.push,
    seed=args.seed,
  )
  policy = make_pawmind_policy(play_env)

  print(
    "\n============================================================\n"
    f"  PawMind ({cfg.dog_name}) — Local Qwen Brain + Super-GPC Go2 Cerebellum\n"
    "============================================================\n"
    f"  Viser 3D UI : http://localhost:{args.port}\n"
    f"  Stage 3 Ckpt: {ckpt}\n"
    f"  Motion Lib  : {motions or '(none)'}\n"
    f"  House       : {args.house}\n"
    f"  Brain URL   : {cfg.base_url}\n"
    f"  Model       : {cfg.model}\n"
    "============================================================\n",
    flush=True,
  )

  viewer = PawMindViserViewer(
    play_env=play_env,
    policy=policy,
    brain=brain,
    host=args.host,
    port=args.port,
    frame_rate=50.0,
    house=house,
  )
  try:
    viewer.run()
  finally:
    brain.close()
    play_env.close()


if __name__ == "__main__":
  main()
