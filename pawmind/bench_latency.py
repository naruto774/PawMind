"""Latency breakdown benchmark for PawMind's local Ollama brain.

Usage: .venv/bin/python pawmind/bench_latency.py [model ...]
Measures cold-load, prompt prefill, decode, and compares verbose vs. compact JSON output.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pawmind.brain import PawMindBrain, _Request  # noqa: E402
from pawmind.config import PawMindConfig  # noqa: E402
from pawmind.protocol import DogStateSnapshot  # noqa: E402
from pawmind.world import PawMindWorld  # noqa: E402

URL = "http://127.0.0.1:11434/api/chat"
CASES = [("过来坐好！", (0.0, 0.0)), ("去追小球！", (1.2, 0.3)), ("转个圈撒娇", (0.5, -0.5))]


def run(model: str, messages: list[dict], keep_alive: str = "30m") -> tuple[float, dict]:
  body = {
    "model": model,
    "messages": messages,
    "stream": False,
    "keep_alive": keep_alive,
    "options": {"temperature": 0.6, "num_predict": 320},
  }
  t0 = time.monotonic()
  r = httpx.post(URL, json=body, timeout=120, trust_env=False).json()
  return (time.monotonic() - t0) * 1000, r


def fmt(tag: str, wall: float, r: dict) -> None:
  n, ev = r.get("eval_count", 0), r.get("eval_duration", 0) / 1e6
  print(
    f"{tag:30s} wall={wall:5.0f}ms load={r.get('load_duration', 0) / 1e6:5.0f} "
    f"prefill={r.get('prompt_eval_count', 0):4d}tok/"
    f"{r.get('prompt_eval_duration', 0) / 1e6:4.0f}ms "
    f"decode={n:3d}tok/{ev:5.0f}ms ({n / (ev / 1000) if ev else 0:5.1f} tok/s)"
  )


def main() -> None:
  models = sys.argv[1:] or ["qwen2.5:7b"]
  cfg = PawMindConfig()
  brain = PawMindBrain(cfg)
  world = PawMindWorld("小爪")

  def build(txt: str, xy: tuple[float, float]) -> list[dict]:
    snap = DogStateSnapshot(base_xy=xy, landmarks=world.describe_landmarks_for_dog(xy, 0.0))
    return brain._messages(_Request(1, txt, snap, cfg, False, 0))

  for model in models:
    print(f"\n=== {model} ===")
    w, r = run(model, build("预热", (0, 0)))
    fmt("warmup (maybe cold)", w, r)
    for txt, xy in CASES:
      w, r = run(model, build(txt, xy))
      fmt(txt, w, r)
      print("    ->", r["message"]["content"][:160].replace("\n", " "))
  brain.close()


if __name__ == "__main__":
  main()
