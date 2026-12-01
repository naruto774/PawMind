"""GPU fall-reflex verification from recorded supine/side starting poses."""

from __future__ import annotations

import json

import torch

from .cerebellum import PawMindEnv, make_pawmind_policy
from .config import STAGE3_CHECKPOINT
from .verify_v4 import OUT, ROOT
from .world import PawMindWorld


def main():
  env = PawMindEnv(STAGE3_CHECKPOINT, ROOT / "data/go2_quadmotion_v4", PawMindWorld())
  policy = make_pawmind_policy(env)
  results = []
  try:
    with torch.inference_mode():
      for name, held_start in (
        ("recover_supine", False),
        ("recover_side", False),
        ("recover_side", True),
      ):
        env.reset()
        env.state.auto_idle = False
        env._last_fall_event_t = 0
        idx = env.emotes[name][1]
        ref = env.lib.state(
          torch.tensor([idx], device=env.device), torch.tensor([0], device=env.device)
        )
        robot = env.go2_env.robot
        robot.write_root_link_pose_to_sim(ref[:, :7])
        robot.write_root_link_velocity_to_sim(torch.zeros((1, 6), device=env.device))
        joints = torch.empty((1, 12), device=env.device)
        joints[:, env.go2_env.a2t] = ref[:, 13:25]
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
        env.unwrapped.sim.forward()
        env._update_diagnostics()
        state = env.go2_env.state()
        zero = torch.zeros_like(env.go2_env.prev_action)
        env.go2_env.history[:] = env.go2_env._frame(state, zero)[:, None]
        env.go2_env.prev_action[:] = 0
        env.poll_events()
        obs = env.get_observations()
        rows, events = [], []
        for i in range(env.emotes[name][2] + 150):
          # A separate sustained-side-fall case: constrain the initial pose for the
          # 15-step debounce window, then release it for unassisted recovery.
          if held_start and i < 15:
            robot.write_root_link_pose_to_sim(ref[:, :7])
            robot.write_root_link_velocity_to_sim(torch.zeros((1, 6), device=env.device))
            robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
            env.unwrapped.sim.forward()
          obs, *_ = env.step(policy(obs))
          st = env.state
          rows.append(
            {
              "step": i,
              "uprightness": st.uprightness,
              "height": st.base_height,
              "active": st.active_emote,
              "frame": st.emote_step,
              "qpos": env.unwrapped.sim.data.qpos[0].tolist(),
            }
          )
          events.extend({"step": i, "kind": e.kind} for e in env.poll_events())
        result = {
          "name": name,
          "held_start_steps": 15 if held_start else 0,
          "triggered": any(r["active"] == name for r in rows),
          "events": events,
          "final_uprightness": rows[-1]["uprightness"],
          "final_height": rows[-1]["height"],
        }
        result["passed"] = (
          (result["triggered"] or (name == "recover_side" and not held_start))
          and result["final_uprightness"] > 0.78
          and result["final_height"] > 0.22
        )
        results.append(result)
        print(json.dumps(result), flush=True)
        (OUT / f"{name}{'_held' if held_start else ''}.json").write_text(json.dumps(rows))
  finally:
    env.close()
    (OUT / "reflex.json").write_text(json.dumps(results, indent=2))
  assert all(r["passed"] for r in results), "Reflex acceptance failed"


if __name__ == "__main__":
  main()
