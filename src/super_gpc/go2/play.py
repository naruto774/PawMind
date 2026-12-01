"""Interactive real-time MuJoCo (native) and Viser play harness for Unitree Go2."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import viser
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import VerbosityLevel

from super_gpc.go2 import env as E
from super_gpc.go2 import mdp as M
from super_gpc.go2.stage2 import Go2Stage2Cfg, load_go2_teacher
from super_gpc.go2.stage3 import Go2SteeringCfg, Go2SteeringEnv, load_go2_prior
from super_gpc.rl import prior as P
from super_gpc.rl.cola import ColaPolicy
from super_gpc.rl.networks import FSQ_HALF_LEVELS, Tracker
from super_gpc.tasks.steering.mdp import uprightness_wxyz, yaw_wxyz

# GLFW key codes (ASCII uppercase for letters, standard codes for digits/arrows/brackets).
KEY_0 = 48
KEY_1 = 49
KEY_2 = 50
KEY_3 = 51
KEY_4 = 52
KEY_5 = 53
KEY_6 = 54
KEY_7 = 55
KEY_8 = 56
KEY_A = 65
KEY_B = 66
KEY_C = 67
KEY_D = 68
KEY_E = 69
KEY_G = 71
KEY_I = 73
KEY_K = 75
KEY_M = 77
KEY_N = 78
KEY_Q = 81
KEY_S = 83
KEY_W = 87
KEY_X = 88
KEY_LBRACKET = 91
KEY_RBRACKET = 93
KEY_UP = 265
KEY_DOWN = 264

# Curated game-like idle / emote behaviors drawn from the motion library + Stage 2 free-roam.
# Each tuple: (id, label, clip_name_or_None_for_prior, max_steps, allow_auto_idle)
EMOTE_SPECS: tuple[tuple[str, str, str | None, int, bool], ...] = (
  ("stretch", "Stretch", "cd2_bodystretch", 210, True),
  ("hip_swing", "Hip Swing", "cd2_swing_hip_posCtrl", 220, True),
  ("head_swing", "Head Swing", "cd2_swing_head_posCtrl", 220, True),
  ("sit", "Sit Down", "ai4_stand_sit_stand_008", 381, True),
  ("lie_rest", "Lie Rest", "ai4_stand_lie_rise_013", 494, True),
  ("sit_lie", "Sit & Lie", "ai4_stand_sit_lie_rise_013", 1100, False),
  ("play_jump", "Play Jump", "tencent_dog_play_001_s4", 145, False),
  ("dog_idle", "Natural Idle", "ai4a_D1_001_KAN01_001_s0", 250, True),
  ("free_roam", "Prior Relax", None, 200, True),
)


def _wrap_pi(angle: float) -> float:
  return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Go2PlayState:
  stage: int
  # Stage 3 joystick targets
  vx: float = 0.0
  vy: float = 0.0
  target_yaw: float = 0.0
  use_base: bool = False
  # Stage 3 click-to-goal waypoint navigation
  goal_xy: tuple[float, float] | None = None
  goal_arrived: bool = False
  goal_dist: float = 0.0
  goal_max_speed: float = 0.90
  goal_arrive_radius: float = 0.25
  goal_resume_radius: float = 0.45
  click_goal_enabled: bool = True
  # Stage 3 game-like idle FSM & emotes
  auto_idle: bool = True
  idle_timeout_s: float = 3.0
  idle_steps: int = 0
  next_idle_steps: int = 150
  active_emote: str | None = None
  active_emote_label: str = ""
  emote_clip_idx: int | None = None
  emote_step: int = 0
  emote_max_steps: int = 0
  pending_emote: str | None = None
  last_auto_emote: str | None = None
  behavior_status: str = "STAND"
  # Stage 2 / 3 push impulse
  push_impulse: float = 1.5
  pending_push: tuple[float, float] | None = None
  # Sampling parameters (Stage 2)
  temperature: float = 1.0
  top_p: float = 0.99
  # Stage 1 clip navigation
  clip_idx: int = 0
  clip_name: str = ""
  clip_step: int = 0
  clip_length: int = 0
  pending_clip_idx: int | None = None
  # Live diagnostics
  base_xy: tuple[float, float] = (0.0, 0.0)
  base_yaw: float = 0.0
  base_height: float = 0.30
  uprightness: float = 1.0
  speed_xy: float = 0.0


class Go2PlayEnv:
  """Thin adapter exposing Go2RealEnv / Go2SteeringEnv via mjlab's EnvProtocol."""

  def __init__(
    self,
    stage: int,
    ckpt: Path,
    motions: Path | None,
    device: str = "cuda:0",
    clip_name: str | None = None,
    nominal_physics: bool = True,
    auto_reset: bool | None = None,
    push_impulse: float = 1.5,
    seed: int = 7,
    *,
    configure_steering_env: Callable[[ManagerBasedRlEnvCfg], None] | None = None,
  ) -> None:
    self.stage = stage
    self.device = device
    self.num_envs = 1
    self.auto_reset = (stage == 1) if auto_reset is None else auto_reset
    self.gen = torch.Generator(device=device).manual_seed(seed)
    self.state = Go2PlayState(stage=stage, push_impulse=push_impulse)
    self.clip_names: list[str] = []

    if stage == 1:
      if motions is None:
        raise ValueError("--motions is required for Stage 1")
      tracker, info = load_go2_teacher(ckpt)
      self.tracker = tracker.to(device).eval()
      self.prior = None
      self.cola = None
      self.action_clip = float(info["action_clip"])
      self.lib = M.Go2MotionLibrary(motions, device)
      self.clip_names = [c["name"] for c in self.lib.clips]
      if clip_name is not None:
        if clip_name not in self.clip_names:
          raise KeyError(f"Clip '{clip_name}' not found in {motions}")
        self.state.clip_idx = self.clip_names.index(clip_name)
      kin, kin_base = M.build_go2_kinematics(device)
      max_len = int(self.lib.lengths.max().item()) + 10
      self.go2_env = E.Go2RealEnv(
        1,
        device,
        self.lib,
        None,
        kin,
        kin_base,
        0.99,
        max_len,
        reset_perturbation=False,
        nominal_physics=nominal_physics,
        cuda_graphs=False,
        reference_offsets=info["reference_offsets"],
        sensor_noise=False,
      )
      self._unwrapped = self.go2_env.env

    elif stage == 2:
      if motions is None:
        raise ValueError("--motions is required for Stage 2")
      prior, tracker, info = load_go2_prior(ckpt)
      self.prior = prior.to(device).eval()
      self.tracker = tracker.to(device).eval()
      self.cola = None
      self.action_clip = float(info["action_clip"])
      s2_cfg = Go2Stage2Cfg.from_dict(
        torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"]
      )
      self.state.temperature = float(s2_cfg.temperature)
      self.state.top_p = float(s2_cfg.top_p)
      self.lib = M.Go2MotionLibrary(motions, device)
      self.clip_names = [c["name"] for c in self.lib.clips]
      if clip_name is not None and clip_name in self.clip_names:
        self.state.clip_idx = self.clip_names.index(clip_name)
      kin, kin_base = M.build_go2_kinematics(device)
      self.go2_env = E.Go2RealEnv(
        1,
        device,
        self.lib,
        None,
        kin,
        kin_base,
        0.99,
        10_000_000,
        reset_perturbation=False,
        nominal_physics=nominal_physics,
        cuda_graphs=False,
        sensor_noise=False,
      )
      self._unwrapped = self.go2_env.env

    elif stage == 3:
      raw = torch.load(ckpt, map_location="cpu", weights_only=False)
      cfg = Go2SteeringCfg.from_dict(raw["cfg"])
      pcfg = raw.get("prior_info", {}).get("prior_cfg", {})
      prior = P.CodePrior(
        M.OBS_DIM,
        int(pcfg.get("d_model", P.D_MODEL)),
        int(pcfg.get("num_layers", 3)),
        int(pcfg.get("num_heads", 8)),
        float(pcfg.get("dropout", 0.1)),
        float(pcfg.get("norm_ema_decay", 0.999)),
        float(pcfg.get("norm_clamp", 5.0)),
      )
      prior.load_state_dict(raw["prior"])
      tracker = Tracker(M.ENCODER_DIM, M.HISTORY_DIM, M.ACTION_DIM)
      tracker.load_state_dict(raw["tracker"])
      self.cola = ColaPolicy(
        prior, tracker, cfg.action_clip, cfg.rank, cfg.alpha, cfg.command_dim
      ).to(device)
      self.cola.adapters.load_state_dict(raw["adapters"])
      self.cola.eval()
      self.prior = prior.to(device).eval()
      self.tracker = tracker.to(device).eval()
      self.action_clip = float(cfg.action_clip)
      teacher_info = raw.get("prior_info", {}).get("teacher", {})
      offsets = teacher_info.get("reference_offsets", M.DEFAULT_REFERENCE_OFFSETS)
      self.reference_offsets = M.validate_reference_offsets(offsets)
      self.kin, self.kin_base = M.build_go2_kinematics(device)
      self.lib = (
        M.Go2MotionLibrary(motions, device)
        if motions is not None and Path(motions).exists()
        else None
      )
      self.emotes: dict[str, tuple[str, int | None, int, bool]] = {}
      self._auto_idle_pool: list[str] = []
      self._rng = random.Random(seed)
      by_name = {c["name"]: i for i, c in enumerate(self.lib.clips)} if self.lib is not None else {}
      for eid, label, cname, max_steps, allow_auto in EMOTE_SPECS:
        if cname is None:
          self.emotes[eid] = (label, None, max_steps, allow_auto)
          if allow_auto:
            self._auto_idle_pool.append(eid)
        elif cname in by_name and self.lib is not None:
          cidx = by_name[cname]
          clen = max(1, int(self.lib.lengths[cidx].item()) - 1)
          self.emotes[eid] = (label, cidx, min(max_steps, clen), allow_auto)
          if allow_auto:
            self._auto_idle_pool.append(eid)
      self.go2_env = Go2SteeringEnv(
        cfg, 1, device, seed, nominal_physics=nominal_physics, configure_env=configure_steering_env
      )
      self._unwrapped = self.go2_env.env
    else:
      raise ValueError(f"Unsupported stage: {stage}")

    # Configure comfortable tracking camera centered on Go2 base.
    vcfg = self._unwrapped.cfg.viewer
    vcfg.body_name = "base"
    vcfg.distance = 1.85
    vcfg.elevation = -20.0
    vcfg.azimuth = 135.0
    self.reset()

  @property
  def cfg(self) -> Any:
    return self._unwrapped.cfg

  @property
  def unwrapped(self) -> Any:
    return self._unwrapped

  def apply_push(self, dvx: float, dvy: float) -> None:
    """Queue an instantaneous planar velocity impulse (applied on next sim step)."""
    self.state.pending_push = (float(dvx), float(dvy))

  def trigger_emote(self, emote_id: str) -> None:
    """Queue a seamless Stage 3 emote / idle behavior (no reset)."""
    if self.stage != 3 or emote_id not in getattr(self, "emotes", {}):
      return
    self.state.pending_emote = emote_id

  def stop_emote(self, sync_yaw: bool = True) -> None:
    """Immediately interrupt any playing emote and hand control back."""
    st = self.state
    if st.active_emote is not None:
      st.active_emote = None
      st.active_emote_label = ""
      st.emote_clip_idx = None
      st.emote_step = 0
      st.emote_max_steps = 0
      if sync_yaw:
        st.target_yaw = st.base_yaw
    st.pending_emote = None
    st.idle_steps = 0

  def _start_emote(self, emote_id: str, auto: bool = False) -> None:
    if self.stage != 3 or emote_id not in getattr(self, "emotes", {}):
      return
    label, cidx, max_steps, _ = self.emotes[emote_id]
    st = self.state
    st.active_emote = emote_id
    st.active_emote_label = label
    st.emote_clip_idx = cidx
    st.emote_step = 0
    st.emote_max_steps = max_steps
    st.pending_emote = None
    st.idle_steps = 0
    st.vx = 0.0
    st.vy = 0.0
    if auto:
      st.last_auto_emote = emote_id
    tag = "Auto-Idle" if auto else "Emote"
    print(f"[Go2 {tag}] Playing '{label}' ({max_steps / 50.0:.1f}s)", flush=True)

  def _emote_encoder_inputs(self) -> torch.Tensor | None:
    st = self.state
    if self.stage != 3 or st.emote_clip_idx is None or self.lib is None:
      return None
    s = self.go2_env.state()
    clip_t = torch.tensor([st.emote_clip_idx], device=self.device, dtype=torch.long)
    frame_t = torch.tensor([st.emote_step], device=self.device, dtype=torch.long)
    ref_now, ref_future = M.reference_window(self.lib, clip_t, frame_t, self.reference_offsets)
    return M.encoder_features(self.kin_base, s, ref_now, ref_future)

  def _advance_stage3_fsm(self) -> None:
    st = self.state
    if self.stage != 3:
      return
    # Safety guard: allow deep sit/lie (z down to ~0.10m), only abort if flipped/rolled over.
    if st.active_emote is not None and (st.base_height < 0.08 or st.uprightness < 0.35):
      print("[Go2 Emote] Aborted for balance recovery", flush=True)
      self.stop_emote(sync_yaw=True)

    if st.active_emote is not None:
      st.emote_step += 1
      st.behavior_status = (
        f"EMOTE: {st.active_emote_label} ({st.emote_step / 50.0:.1f}/{st.emote_max_steps / 50.0:.1f}s)"
      )
      if st.emote_step >= st.emote_max_steps:
        finished = st.active_emote_label
        self.stop_emote(sync_yaw=True)
        st.next_idle_steps = max(50, int(st.idle_timeout_s * 50.0 * self._rng.uniform(0.9, 1.5)))
        st.behavior_status = "STAND"
        print(f"[Go2 Emote] Finished '{finished}' -> STAND", flush=True)
      return

    moving = (
      abs(st.vx) > 0.05
      or abs(st.vy) > 0.05
      or (st.goal_xy is not None and not st.goal_arrived)
    )
    if moving:
      st.idle_steps = 0
      st.behavior_status = "WALKING (Goal)" if st.goal_xy is not None else "WALKING (Manual)"
      return

    if st.use_base:
      st.idle_steps = 0
      st.behavior_status = "FREE-ROAM (Base Prior)"
      return

    if st.auto_idle and st.base_height >= 0.20 and self._auto_idle_pool:
      st.idle_steps += 1
      rem = max(0.0, (st.next_idle_steps - st.idle_steps) / 50.0)
      st.behavior_status = f"IDLE (next in {rem:.1f}s)"
      if st.idle_steps >= st.next_idle_steps:
        candidates = [e for e in self._auto_idle_pool if e != st.last_auto_emote] or self._auto_idle_pool
        choice = self._rng.choice(candidates)
        self._start_emote(choice, auto=True)
    else:
      st.idle_steps = 0
      st.behavior_status = "STAND"

  def set_goal(self, x: float, y: float) -> None:
    """Set a 2-D world target (x, y) for Go2 Stage 3 to walk to."""
    if self.stage != 3 or not (math.isfinite(x) and math.isfinite(y)):
      return
    self.stop_emote(sync_yaw=False)
    self.state.goal_xy = (float(x), float(y))
    self.state.goal_arrived = False
    rx, ry = self.state.base_xy
    self.state.goal_dist = math.hypot(x - rx, y - ry)
    print(f"[Go2 Goal] Walking to ({x:+.2f}, {y:+.2f}) m (dist={self.state.goal_dist:.2f} m)", flush=True)

  def clear_goal(self, stop: bool = True) -> None:
    """Cancel active waypoint navigation."""
    self.state.goal_xy = None
    self.state.goal_arrived = False
    self.state.goal_dist = 0.0
    if stop:
      self.state.vx = 0.0
      self.state.vy = 0.0

  def set_clip(self, clip_idx: int) -> None:
    """Queue a clip switch (Stage 1 / Stage 2)."""
    if not self.clip_names:
      return
    self.state.pending_clip_idx = clip_idx % len(self.clip_names)

  def _sync_stage3_command(self) -> None:
    if self.stage != 3:
      return
    st = self.state
    if st.pending_emote is not None:
      # Manual emote trigger cancels any walking goal and starts immediately.
      self.clear_goal(stop=True)
      self._start_emote(st.pending_emote, auto=False)

    if st.goal_xy is not None:
      s = self.go2_env.state()[0]
      rx, ry = float(s[0].item()), float(s[1].item())
      gx, gy = st.goal_xy
      dx, dy = gx - rx, gy - ry
      dist = math.hypot(dx, dy)
      st.goal_dist = dist
      if st.goal_arrived:
        if dist > st.goal_resume_radius:
          st.goal_arrived = False
          self.stop_emote(sync_yaw=False)
        else:
          st.vx = 0.0
          st.vy = 0.0
      if not st.goal_arrived:
        if dist <= st.goal_arrive_radius:
          st.goal_arrived = True
          st.vx = 0.0
          st.vy = 0.0
          st.idle_steps = 0
          st.next_idle_steps = max(50, int(st.idle_timeout_s * 50.0))
          print(f"[Go2 Goal] Arrived at ({gx:+.2f}, {gy:+.2f}) m!", flush=True)
        else:
          self.stop_emote(sync_yaw=False)
          st.target_yaw = math.atan2(dy, dx)
          st.vx = min(st.goal_max_speed, max(0.35, 1.2 * dist))
          st.vy = 0.0

    env: Go2SteeringEnv = self.go2_env
    env.commands.anchor[:] = 0.0
    env.commands.facing[:] = st.target_yaw
    env.commands.velocity[:] = torch.tensor(
      [[st.vx, st.vy]], device=self.device, dtype=torch.float32
    )
    env.commands.remaining[:] = 100

  def _update_diagnostics(self) -> None:
    s = self.go2_env.state()
    self.state.base_xy = (float(s[0, 0].item()), float(s[0, 1].item()))
    self.state.base_yaw = float(yaw_wxyz(s[:, 3:7])[0].item())
    self.state.base_height = float(s[0, 2].item())
    self.state.uprightness = float(uprightness_wxyz(s[:, 3:7])[0].item())
    self.state.speed_xy = float(s[0, 7:9].norm().item())

  def reset(self) -> Any:
    if self.state.pending_clip_idx is not None:
      self.state.clip_idx = self.state.pending_clip_idx
      self.state.pending_clip_idx = None

    if self.stage in (1, 2):
      idx = self.state.clip_idx
      self.state.clip_name = self.clip_names[idx]
      self.state.clip_length = int(self.lib.lengths[idx].item())
      self.state.clip_step = 0
      self.go2_env.reset(
        assignment=(
          torch.tensor([idx], device=self.device, dtype=torch.long),
          torch.tensor([0], device=self.device, dtype=torch.long),
        )
      )
      self._update_diagnostics()
    else:
      self.clear_goal(stop=True)
      self.stop_emote(sync_yaw=False)
      self.go2_env.reset()
      self._update_diagnostics()
      self.state.target_yaw = self.state.base_yaw
      self.state.next_idle_steps = max(50, int(self.state.idle_timeout_s * 50.0))
      self.state.behavior_status = "STAND"
      self._sync_stage3_command()
    return self.get_observations()

  def get_observations(self) -> dict[str, Any]:
    if self.stage == 1:
      return {
        "enc": self.go2_env.encoder_inputs(),
        "history": self.go2_env.history.reshape(1, -1),
      }
    if self.stage == 2:
      return {
        "obs": self.go2_env.history[:, -1],
        "history": self.go2_env.history.reshape(1, -1),
      }
    self._sync_stage3_command()
    obs = self.go2_env.inputs()
    enc = self._emote_encoder_inputs()
    if enc is not None:
      obs["emote_enc"] = enc
    return obs

  def step(self, actions: torch.Tensor) -> tuple[Any, Any, torch.Tensor, Any]:
    if self.state.pending_clip_idx is not None:
      obs = self.reset()
      return obs, torch.zeros(1, device=self.device), torch.ones(1, dtype=torch.bool, device=self.device), {}

    if self.state.pending_push is not None:
      dvx, dvy = self.state.pending_push
      self.state.pending_push = None
      v_adr = self.go2_env.robot.indexing.free_joint_v_adr
      self._unwrapped.sim.data.qvel[:, v_adr[0]] += dvx
      self._unwrapped.sim.data.qvel[:, v_adr[1]] += dvy

    if self.stage == 1:
      out = self.go2_env.step(actions)
      self.state.clip_step += 1
      done = out["done"]
      if bool(done[0].item()) and self.auto_reset:
        self.reset()
      else:
        self._update_diagnostics()
      return self.get_observations(), out["reward"], done, {}

    if self.stage == 2:
      out = self.go2_env.step(actions)
      self._update_diagnostics()
      done = torch.zeros(1, dtype=torch.bool, device=self.device)
      if self.auto_reset and bool(out["failure"][0].item()):
        self.reset()
        done[:] = True
      return self.get_observations(), out["reward"], done, {}

    # Stage 3
    self._sync_stage3_command()
    out = self.go2_env.step(actions)
    self._update_diagnostics()
    self._advance_stage3_fsm()
    done = torch.zeros(1, dtype=torch.bool, device=self.device)
    if self.auto_reset and bool(out["terminated"][0].item()):
      self.reset()
      done[:] = True
    return self.get_observations(), out["reward"], done, out["info"]

  def close(self) -> None:
    self._unwrapped.close()


class Go2PlayPolicy:
  """PolicyProtocol callable for Go2 Stage 1, 2, or 3 (with seamless emote & prior handoff)."""

  def __init__(self, play_env: Go2PlayEnv) -> None:
    self.play_env = play_env

  @torch.no_grad()
  def __call__(self, obs: dict[str, Any]) -> torch.Tensor:
    env = self.play_env
    st = env.state
    if env.stage == 1:
      latent, _, _ = env.tracker.encode(obs["enc"])
      return env.tracker.decode(latent, obs["history"]).clamp(-env.action_clip, env.action_clip)

    if env.stage == 2:
      u = torch.rand(1, P.NUM_TOKENS, device=env.device, generator=env.gen)
      tok, _ = env.prior.generate(obs["obs"], u, st.top_p, st.temperature)
      codes = P.tokens_to_codes(tok)
      return env.tracker.decode(codes / FSQ_HALF_LEVELS, obs["history"]).clamp(
        -env.action_clip, env.action_clip
      )

    # Stage 3 unified decoder: seamless handoff between Emote (Stage 1), Free-Roam (Stage 2), and CoLA (Stage 3).
    emote_enc = obs.get("emote_enc")
    if emote_enc is not None:
      latent, _, _ = env.tracker.encode(emote_enc)
      return env.tracker.decode(latent, obs["history"]).clamp(-env.action_clip, env.action_clip)

    use_base = st.use_base or (st.active_emote == "free_roam")
    u = torch.rand(1, P.NUM_TOKENS, device=env.device, generator=env.gen)
    tok, _ = env.cola.sample(obs["obs"], obs["command"], u, base=use_base)
    return env.cola.decode(tok, obs["history"])


class Go2NativeViewer(NativeMujocoViewer):
  """Native MuJoCo viewer with Go2 HUD overlay, keyboard control, mouse drag push, and click-to-goal."""

  def __init__(self, play_env: Go2PlayEnv, policy: Go2PlayPolicy, frame_rate: float = 50.0) -> None:
    self.play_env = play_env
    self._track_body_id: int = -1
    super().__init__(
      play_env,
      policy,
      frame_rate=frame_rate,
      key_callback=self._on_key,
      enable_perturbations=True,
      verbosity=VerbosityLevel.INFO,
    )

  def setup(self) -> None:
    super().setup()
    if self.viewer is not None:
      self._track_body_id = int(self.viewer.cam.trackbodyid)

  def sync_env_to_viewer(self) -> None:
    v = self.viewer
    st = self.play_env.state
    if (
      v is not None
      and v.is_running()
      and st.stage == 3
      and st.click_goal_enabled
      and self._track_body_id >= 0
      and v.cam.type == mujoco.mjtCamera.mjCAMERA_FREE.value
    ):
      # MuJoCo double-right-click raycasts the clicked 3-D point into cam.lookat
      # and switches cam.type from TRACKING -> FREE. Capture it as the walk goal
      # and immediately restore the tracking camera.
      gx, gy = float(v.cam.lookat[0]), float(v.cam.lookat[1])
      if math.isfinite(gx) and math.isfinite(gy):
        self.play_env.set_goal(gx, gy)
      v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING.value
      v.cam.trackbodyid = self._track_body_id
    super().sync_env_to_viewer()

  def _update_debug_visualizers(self, viewer: mujoco.viewer.Handle) -> None:
    super()._update_debug_visualizers(viewer)
    st = self.play_env.state
    if st.stage != 3 or st.goal_xy is None:
      return
    gx, gy = st.goal_xy
    rx, ry = st.base_xy
    scn = viewer.user_scn
    rgba = np.array(
      [0.15, 0.85, 1.0, 0.85] if st.goal_arrived else [0.15, 0.95, 0.35, 0.85],
      dtype=np.float32,
    )
    # 1) Ground target disc
    if scn.ngeom < scn.maxgeom:
      geom = scn.geoms[scn.ngeom]
      scn.ngeom += 1
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
      mujoco.mjv_initGeom(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_CYLINDER.value,
        size=np.array([0.18, 0.01, 0.0], dtype=np.float64),
        pos=np.array([gx, gy, 0.012], dtype=np.float64),
        mat=np.eye(3, dtype=np.float64).ravel(),
        rgba=rgba,
      )
    # 2) Downward beacon arrow above goal
    if scn.ngeom < scn.maxgeom:
      geom = scn.geoms[scn.ngeom]
      scn.ngeom += 1
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
      mujoco.mjv_initGeom(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
        size=np.zeros(3, dtype=np.float64),
        pos=np.zeros(3, dtype=np.float64),
        mat=np.zeros(9, dtype=np.float64),
        rgba=rgba,
      )
      mujoco.mjv_connector(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
        width=0.025,
        from_=np.array([gx, gy, 0.55], dtype=np.float64),
        to=np.array([gx, gy, 0.08], dtype=np.float64),
      )
    # 3) Ground path arrow from Go2 to goal
    if not st.goal_arrived and st.goal_dist > 0.25 and scn.ngeom < scn.maxgeom:
      geom = scn.geoms[scn.ngeom]
      scn.ngeom += 1
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
      mujoco.mjv_initGeom(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
        size=np.zeros(3, dtype=np.float64),
        pos=np.zeros(3, dtype=np.float64),
        mat=np.zeros(9, dtype=np.float64),
        rgba=np.array([0.95, 0.85, 0.2, 0.75], dtype=np.float32),
      )
      mujoco.mjv_connector(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
        width=0.015,
        from_=np.array([rx, ry, 0.05], dtype=np.float64),
        to=np.array([gx, gy, 0.05], dtype=np.float64),
      )

  def _on_key(self, key: int) -> None:
    st = self.play_env.state
    if st.stage == 3:
      if key in (KEY_W, KEY_UP):
        self.play_env.stop_emote(sync_yaw=False)
        self.play_env.clear_goal(stop=False)
        st.vx = min(1.6, round(st.vx + 0.25, 2))
      elif key in (KEY_S, KEY_DOWN):
        self.play_env.stop_emote(sync_yaw=False)
        self.play_env.clear_goal(stop=False)
        st.vx = max(-0.6, round(st.vx - 0.25, 2))
      elif key == KEY_A:
        self.play_env.stop_emote(sync_yaw=False)
        self.play_env.clear_goal(stop=False)
        st.vy = min(0.8, round(st.vy + 0.25, 2))
      elif key == KEY_D:
        self.play_env.stop_emote(sync_yaw=False)
        self.play_env.clear_goal(stop=False)
        st.vy = max(-0.8, round(st.vy - 0.25, 2))
      elif key == KEY_Q:
        self.play_env.stop_emote(sync_yaw=False)
        self.play_env.clear_goal(stop=False)
        st.target_yaw = _wrap_pi(st.target_yaw + 0.35)
      elif key == KEY_E:
        self.play_env.stop_emote(sync_yaw=False)
        self.play_env.clear_goal(stop=False)
        st.target_yaw = _wrap_pi(st.target_yaw - 0.35)
      elif key in (KEY_X, KEY_0, KEY_C):
        self.play_env.stop_emote(sync_yaw=True)
        self.play_env.clear_goal(stop=True)
      elif key == KEY_G and self.viewer is not None:
        self.play_env.set_goal(float(self.viewer.cam.lookat[0]), float(self.viewer.cam.lookat[1]))
      elif key == KEY_I:
        st.auto_idle = not st.auto_idle
        st.idle_steps = 0
        print(f"[Go2 Idle] Auto-idle {'ON' if st.auto_idle else 'OFF'}", flush=True)
      elif key == KEY_B:
        self.play_env.stop_emote(sync_yaw=True)
        st.use_base = not st.use_base
      elif key == KEY_1:
        self.play_env.trigger_emote("stretch")
      elif key == KEY_2:
        self.play_env.trigger_emote("hip_swing")
      elif key == KEY_3:
        self.play_env.trigger_emote("head_swing")
      elif key == KEY_4:
        self.play_env.trigger_emote("sit")
      elif key == KEY_5:
        self.play_env.trigger_emote("lie_rest")
      elif key == KEY_6:
        self.play_env.trigger_emote("sit_lie")
      elif key == KEY_7:
        self.play_env.trigger_emote("play_jump")
      elif key == KEY_8:
        self.play_env.trigger_emote("dog_idle")

    if st.stage in (2, 3) and key == KEY_K:
      self.play_env.apply_push(0.0, st.push_impulse)

    if st.stage == 1:
      if key in (KEY_N, KEY_RBRACKET):
        self.play_env.set_clip(st.clip_idx + 1)
      elif key in (KEY_M, KEY_LBRACKET):
        self.play_env.set_clip(st.clip_idx - 1)

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    status = self.get_status()
    st = self.play_env.state
    labels = ["Stage", "Status", "Speed", "FPS", "Base Z", "Speed XY"]
    values = [
      f"Go2 Stage {st.stage}",
      "PAUSED" if status.paused else "RUNNING",
      status.speed_label,
      f"{status.smoothed_fps:.0f}",
      f"{st.base_height:.2f} m",
      f"{st.speed_xy:.2f} m/s",
    ]
    if st.stage == 1:
      labels += ["Clip", "Frame", "Keys"]
      values += [
        st.clip_name[:28],
        f"{st.clip_step}/{st.clip_length}",
        "N/M: clip | Enter: reset | Space: pause",
      ]
    elif st.stage == 2:
      labels += ["Push", "Mouse", "Keys"]
      values += [
        f"{st.push_impulse:.1f} m/s (press K)",
        "Dbl-LeftClick body + Ctrl+RightDrag",
        "K: push | Enter: reset | Space: pause",
      ]
    else:
      if st.goal_xy is not None:
        tag = "ARRIVED" if st.goal_arrived else "WALKING"
        goal_str = f"({st.goal_xy[0]:+.2f}, {st.goal_xy[1]:+.2f}) m | d={st.goal_dist:.2f}m [{tag}]"
      else:
        goal_str = "None (Dbl-RightClick floor to walk)"
      labels += ["Behavior", "Auto-Idle", "Goal", "Cmd (vx,vy)", "Mouse", "Emotes", "Keys"]
      values += [
        st.behavior_status,
        f"{'ON' if st.auto_idle else 'OFF'} (press I)",
        goal_str,
        f"({st.vx:+.2f}, {st.vy:+.2f}) m/s | yaw {math.degrees(st.target_yaw):+.0f} deg",
        "Dbl-RClick floor: walk | Dbl-LClick body+Ctrl+RDrag: push",
        "1:Stretch 2:Hip 3:Head 4:Sit 5:Lie 6:Sit&Lie 7:Jump 8:Idle",
        "W/S/A/D: vel | Q/E: yaw | C/X: stop | B: base | K: push",
      ]
    viewer.set_texts(
      (
        mujoco.mjtFontScale.mjFONTSCALE_150.value,
        mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
        "\n".join(labels),
        "\n".join(values),
      )
    )


class Go2ViserViewer(ViserPlayViewer):
  """Viser browser 3D viewer with interactive Go2 controls, click-to-goal, and idle emotes."""

  def __init__(
    self,
    play_env: Go2PlayEnv,
    policy: Go2PlayPolicy,
    host: str = "0.0.0.0",
    port: int = 8080,
    frame_rate: float = 50.0,
  ) -> None:
    self.play_env = play_env
    self._goal_handles: list[Any] = []
    self._goal_text: Any = None
    self._behavior_text: Any = None
    self._last_goal_visual: tuple[tuple[float, float] | None, bool, tuple[float, float]] = (
      None,
      False,
      (0.0, 0.0),
    )
    server = viser.ViserServer(host=host, port=port, label=f"Go2 Stage {play_env.stage}")
    super().__init__(
      play_env,
      policy,
      frame_rate=frame_rate,
      verbosity=VerbosityLevel.INFO,
      viser_server=server,
    )

  def _update_goal_visuals(self) -> None:
    st = self.play_env.state
    if st.stage != 3:
      return
    rx, ry = st.base_xy
    if self._behavior_text is not None:
      self._behavior_text.value = st.behavior_status
    if self._goal_text is not None:
      if st.goal_xy is None:
        self._goal_text.value = "None (click floor to set goal)"
      else:
        tag = "ARRIVED" if st.goal_arrived else "WALKING"
        self._goal_text.value = (
          f"({st.goal_xy[0]:+.2f}, {st.goal_xy[1]:+.2f}) m | d={st.goal_dist:.2f}m [{tag}]"
        )

    if st.goal_xy is None:
      if self._goal_handles:
        for h in self._goal_handles:
          h.remove()
        self._goal_handles.clear()
      return

    gx, gy = st.goal_xy
    color = (40, 220, 255) if st.goal_arrived else (40, 240, 90)
    if not self._goal_handles:
      sphere = self._server.scene.add_icosphere(
        "/go2_goal/sphere", radius=0.10, color=color, position=(gx, gy, 0.10)
      )
      pin = self._server.scene.add_line_segments(
        "/go2_goal/pin",
        points=np.array([[[gx, gy, 0.0], [gx, gy, 0.55]]], dtype=np.float32),
        colors=np.array([[color, color]], dtype=np.uint8),
        line_width=4.0,
      )
      path = self._server.scene.add_line_segments(
        "/go2_goal/path",
        points=np.array([[[rx, ry, 0.06], [gx, gy, 0.06]]], dtype=np.float32),
        colors=np.array([[(245, 220, 50), (245, 220, 50)]], dtype=np.uint8),
        line_width=3.0,
      )
      self._goal_handles = [sphere, pin, path]
    else:
      sphere, pin, path = self._goal_handles
      sphere.position = (gx, gy, 0.10)
      sphere.color = color
      pin.points = np.array([[[gx, gy, 0.0], [gx, gy, 0.55]]], dtype=np.float32)
      pin.colors = np.array([[color, color]], dtype=np.uint8)
      path.points = np.array([[[rx, ry, 0.06], [gx, gy, 0.06]]], dtype=np.float32)
      path.visible = not st.goal_arrived and st.goal_dist > 0.25

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    self._update_goal_visuals()

  def setup(self) -> None:
    super().setup()
    st = self.play_env.state

    if st.stage == 3:
      @self._server.scene.on_click()
      def _(event: viser.SceneClickEvent) -> None:
        if not st.click_goal_enabled:
          return
        oz = float(event.ray_origin[2])
        dz = float(event.ray_direction[2])
        if abs(dz) < 1e-5:
          return
        t = -oz / dz
        if t <= 0.0 or t > 200.0:
          return
        gx = float(event.ray_origin[0]) + t * float(event.ray_direction[0])
        gy = float(event.ray_origin[1]) + t * float(event.ray_direction[1])
        rx, ry = st.base_xy
        # Clamp horizon clicks to a reasonable 25 m radius around Go2.
        dx, dy = gx - rx, gy - ry
        dist = math.hypot(dx, dy)
        if dist > 25.0:
          gx = rx + dx * (25.0 / dist)
          gy = ry + dy * (25.0 / dist)
        self.play_env.set_goal(gx, gy)

    with self._server.gui.add_folder(f"Go2 Stage {st.stage} Controls"):
      if st.stage == 1:
        options = self.play_env.clip_names[:200]
        if st.clip_name not in options:
          options = [st.clip_name, *options]
        dd = self._server.gui.add_dropdown("Motion Clip", options=options, initial_value=st.clip_name)

        @dd.on_update
        def _(_) -> None:
          if dd.value in self.play_env.clip_names:
            self.play_env.set_clip(self.play_env.clip_names.index(dd.value))

        btn_next = self._server.gui.add_button("Next Clip")

        @btn_next.on_click
        def _(_) -> None:
          self.play_env.set_clip(st.clip_idx + 1)

      if st.stage == 3:
        self._behavior_text = self._server.gui.add_text(
          "Behavior", initial_value=st.behavior_status, disabled=True
        )
        cb_idle = self._server.gui.add_checkbox("Auto Idle Behaviors", initial_value=st.auto_idle)
        s_idle = self._server.gui.add_slider(
          "Idle Wait (s)", min=1.5, max=10.0, step=0.5, initial_value=st.idle_timeout_s
        )

        @cb_idle.on_update
        def _(_) -> None:
          st.auto_idle = bool(cb_idle.value)
          st.idle_steps = 0

        @s_idle.on_update
        def _(_) -> None:
          st.idle_timeout_s = float(s_idle.value)
          st.next_idle_steps = max(50, int(st.idle_timeout_s * 50.0))

        available_emotes = [
          (eid, info[0]) for eid, info in self.play_env.emotes.items()
        ]
        if available_emotes:
          label_to_id = {label: eid for eid, label in available_emotes}
          row1 = [lbl for _, lbl in available_emotes[:4]]
          emote_btns1 = self._server.gui.add_button_group("Emotes", options=row1)

          @emote_btns1.on_click
          def _(event) -> None:
            eid = label_to_id.get(event.target.value)
            if eid:
              self.play_env.trigger_emote(eid)

          if len(available_emotes) > 4:
            row2 = [lbl for _, lbl in available_emotes[4:]]
            emote_btns2 = self._server.gui.add_button_group("More", options=row2)

            @emote_btns2.on_click
            def _(event) -> None:
              eid = label_to_id.get(event.target.value)
              if eid:
                self.play_env.trigger_emote(eid)

        cb_click = self._server.gui.add_checkbox(
          "Click Floor to Walk", initial_value=st.click_goal_enabled
        )
        self._goal_text = self._server.gui.add_text(
          "Goal", initial_value="None (click floor to set goal)", disabled=True
        )
        s_gspd = self._server.gui.add_slider(
          "Goal Max Speed (m/s)", min=0.4, max=1.4, step=0.05, initial_value=st.goal_max_speed
        )
        btn_clear = self._server.gui.add_button("Clear Goal / Stop Emote")

        @cb_click.on_update
        def _(_) -> None:
          st.click_goal_enabled = bool(cb_click.value)

        @s_gspd.on_update
        def _(_) -> None:
          st.goal_max_speed = float(s_gspd.value)

        @btn_clear.on_click
        def _(_) -> None:
          self.play_env.stop_emote(sync_yaw=True)
          self.play_env.clear_goal(stop=True)

        s_vx = self._server.gui.add_slider("vx (m/s)", min=-0.6, max=1.6, step=0.05, initial_value=st.vx)
        s_vy = self._server.gui.add_slider("vy (m/s)", min=-0.8, max=0.8, step=0.05, initial_value=st.vy)
        s_yaw = self._server.gui.add_slider(
          "target_yaw (deg)", min=-180.0, max=180.0, step=5.0, initial_value=0.0
        )
        cb_base = self._server.gui.add_checkbox("Use Base Prior (Stage 2)", initial_value=st.use_base)

        @s_vx.on_update
        def _(_) -> None:
          self.play_env.stop_emote(sync_yaw=False)
          self.play_env.clear_goal(stop=False)
          st.vx = float(s_vx.value)

        @s_vy.on_update
        def _(_) -> None:
          self.play_env.stop_emote(sync_yaw=False)
          self.play_env.clear_goal(stop=False)
          st.vy = float(s_vy.value)

        @s_yaw.on_update
        def _(_) -> None:
          self.play_env.stop_emote(sync_yaw=False)
          self.play_env.clear_goal(stop=False)
          st.target_yaw = math.radians(float(s_yaw.value))

        @cb_base.on_update
        def _(_) -> None:
          self.play_env.stop_emote(sync_yaw=True)
          st.use_base = bool(cb_base.value)

        presets = self._server.gui.add_button_group(
          "Quick Cmd", options=["Stop", "Walk", "Trot", "Turn L", "Turn R"]
        )

        @presets.on_click
        def _(event) -> None:
          self.play_env.stop_emote(sync_yaw=False)
          self.play_env.clear_goal(stop=False)
          val = event.target.value
          if val == "Stop":
            s_vx.value, s_vy.value = 0.0, 0.0
          elif val == "Walk":
            s_vx.value, s_vy.value = 0.6, 0.0
          elif val == "Trot":
            s_vx.value, s_vy.value = 1.0, 0.0
          elif val == "Turn L":
            s_yaw.value = round(math.degrees(_wrap_pi(math.radians(s_yaw.value) + 0.6)), 1)
          elif val == "Turn R":
            s_yaw.value = round(math.degrees(_wrap_pi(math.radians(s_yaw.value) - 0.6)), 1)

      if st.stage in (2, 3):
        s_push = self._server.gui.add_slider(
          "Push Impulse (m/s)", min=0.5, max=3.5, step=0.25, initial_value=st.push_impulse
        )

        @s_push.on_update
        def _(_) -> None:
          st.push_impulse = float(s_push.value)

        push_btns = self._server.gui.add_button_group(
          "Push Go2", options=["+Y (Left)", "-Y (Right)", "+X (Fwd)", "-X (Back)"]
        )

        @push_btns.on_click
        def _(event) -> None:
          mag = float(s_push.value)
          val = event.target.value
          if val.startswith("+Y"):
            self.play_env.apply_push(0.0, mag)
          elif val.startswith("-Y"):
            self.play_env.apply_push(0.0, -mag)
          elif val.startswith("+X"):
            self.play_env.apply_push(mag, 0.0)
          else:
            self.play_env.apply_push(-mag, 0.0)


def run_go2_play(
  stage: int,
  ckpt: Path,
  motions: Path | None = None,
  viewer: str = "native",
  clip: str | None = None,
  push_impulse: float = 1.5,
  goal_max_speed: float = 0.90,
  auto_idle: bool = True,
  idle_timeout_s: float = 3.0,
  nominal_physics: bool = True,
  auto_reset: bool | None = None,
  host: str = "0.0.0.0",
  port: int = 8080,
  device: str = "cuda:0",
  seed: int = 7,
) -> None:
  play_env = Go2PlayEnv(
    stage=stage,
    ckpt=ckpt,
    motions=motions,
    device=device,
    clip_name=clip,
    nominal_physics=nominal_physics,
    auto_reset=auto_reset,
    push_impulse=push_impulse,
    seed=seed,
  )
  play_env.state.goal_max_speed = float(goal_max_speed)
  play_env.state.auto_idle = bool(auto_idle)
  play_env.state.idle_timeout_s = float(idle_timeout_s)
  play_env.state.next_idle_steps = max(50, int(idle_timeout_s * 50.0))
  policy = Go2PlayPolicy(play_env)

  if viewer == "native":
    print(
      "\n[Go2 Native MuJoCo Viewer]\n"
      "  Goal  : Double-Right-Click anywhere on the floor to walk there (C to clear)\n"
      "  Idle  : Stand still for ~3s -> automatic idle behaviors (press I to toggle)\n"
      "  Emotes: 1:Stretch  2:HipSwing  3:HeadSwing  4:Sit  5:PlayJump  6:NaturalIdle\n"
      "  Push  : Double-Left-Click any link/body, then Ctrl + Right-Drag to push/pull\n"
      "  Keys  : W/S/A/D (vel), Q/E (yaw), X/0/C (stop), B (Base vs CoLA), K (impulse push)\n"
      "  Sim   : Space (pause), Enter (reset), -/= (speed)\n",
      flush=True,
    )
    v = Go2NativeViewer(play_env, policy, frame_rate=50.0)
  elif viewer == "viser":
    print(
      f"\n[Go2 Viser 3D Viewer] Open http://localhost:{port} in your browser.\n"
      "  Goal  : Left-Click anywhere on the floor to walk there!\n"
      "  Idle  : Auto-idle behaviors + Emotes buttons in the right sidebar.\n",
      flush=True,
    )
    v = Go2ViserViewer(play_env, policy, host=host, port=port, frame_rate=50.0)
  else:
    raise ValueError(f"Unsupported viewer: {viewer} (expected 'native' or 'viser')")

  try:
    v.run()
  finally:
    play_env.close()
