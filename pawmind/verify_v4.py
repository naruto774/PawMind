"""Reproduce v4 registry, 50 Hz physics, and live Ollama acceptance checks.

Run from repository root: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pawmind.verify_v4
Raw outputs stay in pawmind/verification_v4; no viewer/server is started.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .actions import ACTION_REGISTRY
from .brain import PawMindBrain, _Request, parse_plan_json
from .config import STAGE3_CHECKPOINT, PawMindConfig
from .protocol import VALID_EMOTES, BrainPlan, DogStateSnapshot, SkillStep
from .world import PawMindWorld

OUT = Path(__file__).resolve().parent / "verification_v4"
ROOT = OUT.parent.parent


def check_llm() -> None:
  cfg = PawMindConfig()
  brain = PawMindBrain(cfg)
  world = PawMindWorld()
  snap = DogStateSnapshot(landmarks=world.describe_landmarks_for_dog((0, 0), 0))
  results = []
  try:
    brain._chat(cfg, brain._messages(_Request(0, "你好", snap, cfg, False, 0)))
    for cue in ["表演个后空翻", "打个滚", "过来和我击个掌", "抖抖毛", "去食盆闻一闻"]:
      messages = brain._messages(_Request(1, cue, snap, cfg, False, 0))
      start = time.perf_counter()
      raw = brain._chat(cfg, messages)
      plan = parse_plan_json(raw, snap)
      result = {
        "cue": cue,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "system_chars": len(messages[0]["content"]),
        "raw": raw,
        "steps": [step.to_dict() for step in plan.steps],
      }
      expected = {
        "表演个后空翻": "backflip",
        "打个滚": "roll_over",
        "过来和我击个掌": "highfive",
        "抖抖毛": "shake_fur",
        "去食盆闻一闻": "sniff_turn",
      }[cue]
      result["passed"] = any(step.name == expected for step in plan.steps)
      results.append(result)
      print(json.dumps(result, ensure_ascii=False), flush=True)
  finally:
    brain.close()
    (OUT / "ollama.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
  assert len(results) == 5 and all(r["passed"] for r in results), "LLM action missing"


def check_physics() -> None:
  import torch

  from .cerebellum import PawMindEnv, make_pawmind_policy

  env = PawMindEnv(STAGE3_CHECKPOINT, ROOT / "data/go2_quadmotion_v4", PawMindWorld())
  policy = make_pawmind_policy(env)
  summary = {"registered": list(env.emotes), "auto_idle_pool": env._auto_idle_pool, "cases": []}
  assert set(env.emotes) == set(ACTION_REGISTRY)
  assert len(VALID_EMOTES) == 18
  assert set(env._auto_idle_pool) == {
    s.id for s in ACTION_REGISTRY.values() if "spontaneous" in s.triggers
  }
  try:
    with torch.inference_mode():
      for name in ["backflip", "roll_over", "highfive", "shake_fur", "touch_nose", "sniff_turn"]:
        obs = env.reset()
        env.state.auto_idle = False
        for _ in range(50):
          obs, *_ = env.step(policy(obs))
        env.poll_events()
        env.enqueue_plan(BrainPlan("", steps=[SkillStep("emote", name=name)]))
        rows, events = [], []
        limit = env.emotes[name][2]
        for i in range(limit + 101):
          before = env.state.active_emote
          frame = env.state.emote_step
          obs, *_ = env.step(policy(obs))
          st = env.state
          rows.append(
            {
              "step": i,
              "time_s": i * 0.02,
              "active_before": before,
              "frame_before": frame,
              "active": st.active_emote,
              "frame": st.emote_step,
              "uprightness": st.uprightness,
              "height": st.base_height,
              "qpos": env.unwrapped.sim.data.qpos[0].tolist(),
            }
          )
          events.extend({"step": i, "kind": e.kind} for e in env.poll_events())
        active_rows = [r for r in rows if r["active_before"] == name]
        premature = [
          r for r in active_rows if r["active"] != name and r["frame_before"] < limit - 1
        ]
        result = {
          "name": name,
          "max_steps": limit,
          "active_steps": len(active_rows),
          "premature_ends": premature,
          "events": events,
          "min_uprightness": min(r["uprightness"] for r in rows),
          "min_height": min(r["height"] for r in rows),
          "final_uprightness": rows[-1]["uprightness"],
          "final_height": rows[-1]["height"],
          "passed": bool(active_rows)
          and not premature
          and rows[-1]["uprightness"] > 0.78
          and rows[-1]["height"] > 0.22
          and not any(e["kind"] == "FALLEN" for e in events),
        }
        (OUT / f"{name}.json").write_text(json.dumps(rows))
        summary["cases"].append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
  finally:
    env.close()
    (OUT / "physics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
  assert all(case["passed"] for case in summary["cases"]), "Physics acceptance failed"


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--llm-only", action="store_true")
  parser.add_argument("--physics-only", action="store_true")
  args = parser.parse_args()
  OUT.mkdir(exist_ok=True)
  if not args.physics_only:
    check_llm()
  if not args.llm_only:
    check_physics()
