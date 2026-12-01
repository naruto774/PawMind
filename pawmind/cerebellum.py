"""PawMind Cerebellum Bridge: Skill Queue Executor + Zero-Retrain Phase Hold over Go2PlayEnv."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch

from super_gpc.go2.play import Go2PlayEnv, Go2PlayPolicy
from super_gpc.tasks.steering.rl.cola import tf32
from super_gpc.tasks.tracking.rl.stage2 import file_sha256

from .actions import ACTION_REGISTRY
from .config import STAGE3_CHECKPOINT, STAGE3_SHA256
from .protocol import (
  VALID_EMOTES,
  BrainPlan,
  DogStateSnapshot,
  SkillStep,
  WorldEvent,
)
from .v2_physics import V2_CHECKPOINTS, configure_v2_physics
from .world import PawMindWorld

# Steady-state plateau windows (50 Hz frame indices) measured from data/go2_quadmotion_v2:
# - ai4_stand_sit_stand_008 (382 frames): sit plateau ~76..266, rise 280..381
# - ai4_stand_lie_rise_013 (495 frames): lie plateau ~144..312, rise 312..494
# Looping gently inside [hold_start, hold_end] keeps future reference windows strictly inside
# the stable seated/lying pose while preserving natural micro-breathing, and jumping to
# release_frame plays the genuine mocap stand-up transition smoothly!
HOLD_EMOTE_SPECS: dict[str, dict[str, Any]] = {
  "sit_hold": {
    "emote_id": "sit",
    "label": "Sit (Hold)",
    "hold_start": 125,
    "hold_end": 215,
    "release_frame": 276,
    "posture": "sitting",
  },
  "lie_hold": {
    "emote_id": "lie_rest",
    "label": "Lie (Hold)",
    "hold_start": 165,
    "hold_end": 275,
    "release_frame": 312,
    "posture": "lying",
  },
}


def _wrap_pi(angle: float) -> float:
  return (angle + math.pi) % (2.0 * math.pi) - math.pi


class PawMindEnv(Go2PlayEnv):
  """Stage-3 Go2PlayEnv extended with PawMind Skill Queue, Phase Hold, and Event Detection.

  Strictly extends ``Go2PlayEnv`` in a separate folder without modifying ``super_gpc``.
  """

  def __init__(
    self,
    ckpt: Path,
    motions: Path | None,
    world: PawMindWorld,
    device: str = "cuda:0",
    nominal_physics: bool = True,
    auto_reset: bool | None = False,
    push_impulse: float = 1.5,
    seed: int = 7,
  ) -> None:
    self.world = world
    self._skill_lock = threading.RLock()
    self._skill_queue: deque[SkillStep] = deque()
    self._active_step: SkillStep | None = None
    self._step_started_at: float = 0.0
    self._step_elapsed_s: float = 0.0
    self._step_meta: dict[str, Any] = {}

    # Zero-retrain Phase Hold state for sit_hold / lie_hold
    self._hold_kind: str | None = None  # 'sit_hold' | 'lie_hold' | None
    self._hold_releasing: bool = False
    self._hold_duration_s: float | None = None
    self._hold_elapsed_s: float = 0.0
    self._hold_pingpong_dir: int = 1
    self._pending_after_stand: bool = False

    # Physical event detection (body -> brain feedback)
    self._pending_events: deque[WorldEvent] = deque(maxlen=16)
    self._prev_vel_xy: tuple[float, float] = (0.0, 0.0)
    self._was_fallen: bool = False
    self._fallen_steps: int = 0
    self._recovered_stable_steps: int = 0
    self._last_push_event_t: float = 0.0
    self._last_fall_event_t: float = 0.0
    self._sim_time_s: float = 0.0
    self._manual_push_flagged: bool = False

    # UI / speech bubble state
    self.latest_speech: str = f"汪！我是{world.personality.name}，在右侧对话框跟我聊天吧~"
    self.latest_thought: str = "竖起耳朵等待主人的指令..."
    self.latest_speech_time: float = time.time()

    checkpoint_digest = file_sha256(ckpt)
    self.constraint40 = checkpoint_digest == STAGE3_SHA256
    if Path(ckpt).resolve() == STAGE3_CHECKPOINT and not self.constraint40:
      raise ValueError(
        f"Unexpected SHA-256 for {ckpt}: {checkpoint_digest} (expected {STAGE3_SHA256})"
      )
    v2_checkpoint = checkpoint_digest in V2_CHECKPOINTS
    profile = "Go2 v4 / constraint-40" if self.constraint40 else "project default"
    if v2_checkpoint:
      profile = "Go2 v2"
    print(f"[PawMind] Checkpoint SHA-256 {checkpoint_digest}, motor profile: {profile}", flush=True)
    super().__init__(
      stage=3,
      ckpt=ckpt,
      motions=motions,
      device=device,
      nominal_physics=nominal_physics,
      auto_reset=auto_reset,
      push_impulse=push_impulse,
      seed=seed,
      configure_steering_env=configure_v2_physics if v2_checkpoint else None,
    )
    if self.constraint40:
      self.cola.set_bf16(self.go2_env.cfg.bf16_prior and torch.device(device).type == "cuda")

    self._register_actions()

    # Keep default auto_idle slightly calmer so Brain plans feel intentional.
    self.state.idle_timeout_s = 6.0
    self.state.next_idle_steps = int(self.state.idle_timeout_s * 50.0)

  def _register_actions(self) -> None:
    """Adapt the registry to the parent's viewer-compatible emote tuple contract."""
    self.emotes.clear()
    self._auto_idle_pool = []
    self._action_mirrors: dict[str, int] = {}
    by_name = {c["name"]: i for i, c in enumerate(self.lib.clips)} if self.lib else {}
    for spec in ACTION_REGISTRY.values():
      cidx = by_name.get(spec.clip_name)
      if spec.clip_name is not None and cidx is None:
        continue
      max_steps = spec.max_steps
      if cidx is not None:
        max_steps = min(max_steps, max(1, int(self.lib.lengths[cidx].item()) - 1))
      spontaneous = "spontaneous" in spec.triggers
      self.emotes[spec.id] = (spec.label, cidx, max_steps, spontaneous)
      if spontaneous:
        self._auto_idle_pool.append(spec.id)
      if spec.mirror_clip_name in by_name:
        self._action_mirrors[spec.id] = by_name[spec.mirror_clip_name]

  def _active_allows_inverted(self) -> bool:
    spec = ACTION_REGISTRY.get(self.state.active_emote)
    return spec is not None and spec.allow_inverted

  def _recovery_active(self) -> bool:
    spec = ACTION_REGISTRY.get(self.state.active_emote)
    return spec is not None and "recovery" in spec.triggers

  # ------------------------------------------------------------------
  # Thread-safe Plan & Event API (called from Viewer / Brain bridge)
  # ------------------------------------------------------------------

  def enqueue_plan(self, plan: BrainPlan) -> None:
    """Apply a BrainPlan atomically to the cerebellum skill queue."""
    with self._skill_lock:
      if plan.speech:
        self.latest_speech = plan.speech
        self.latest_speech_time = time.time()
      if plan.thought:
        self.latest_thought = plan.thought
      if plan.mood:
        self.world.apply_mood_update(mood=plan.mood)

      if not plan.steps:
        return

      # Reflex recovery owns the body until its clip completes; keep new plans queued.
      if plan.interrupt and not self._recovery_active():
        self._cancel_active_motion_locked(preserve_hold_for_stand=True)

      for step in plan.steps:
        self._skill_queue.append(step)

  def interrupt_all(self, reason: str = "手动打断") -> None:
    """Immediately stop queued skills, active walk/emote, and return to stand."""
    with self._skill_lock:
      self._skill_queue.clear()
      self._active_step = None
      self._step_meta.clear()
      if self._hold_kind is not None and not self._hold_releasing:
        self._begin_release_hold_locked()
      else:
        self._clear_hold_state_locked()
        self.stop_emote(sync_yaw=True)
      self.clear_goal(stop=True)
      self.state.use_base = False
      self.state.behavior_status = f"STOP ({reason})"

  def poll_events(self) -> list[WorldEvent]:
    """Drain newly detected physical events for the Brain & UI."""
    with self._skill_lock:
      if not self._pending_events:
        return []
      items = list(self._pending_events)
      self._pending_events.clear()
      return items

  def apply_push(self, dvx: float, dvy: float) -> None:
    """Override push so we can flag user-triggered pushes reliably for event feedback."""
    with self._skill_lock:
      self._manual_push_flagged = True
    super().apply_push(dvx, dvy)

  def current_posture(self) -> str:
    st = self.state
    if self._active_allows_inverted():
      return "emote"
    if st.uprightness < 0.48 or st.base_height < 0.11:
      return "fallen"
    if self._hold_kind == "sit_hold":
      return "sitting"
    if self._hold_kind == "lie_hold":
      return "lying"
    if st.active_emote is not None:
      return "emote"
    if st.speed_xy > 0.18 or abs(st.vx) > 0.05 or abs(st.vy) > 0.05:
      return "moving"
    return "standing"

  def snapshot(self) -> DogStateSnapshot:
    """Build a thread-safe snapshot of Go2's body, skills, world, and mood."""
    with self._skill_lock:
      st = self.state
      posture = self.current_posture()
      active_desc = self._active_step.describe() if self._active_step is not None else ""
      queued_desc = [s.describe() for s in self._skill_queue]
      lm_desc = self.world.describe_landmarks_for_dog(st.base_xy, st.base_yaw)
      p = self.world.personality
      return DogStateSnapshot(
        base_xy=st.base_xy,
        base_yaw=st.base_yaw,
        base_height=st.base_height,
        uprightness=st.uprightness,
        speed_xy=st.speed_xy,
        posture=posture,
        behavior_status=st.behavior_status,
        active_step=active_desc,
        queued_steps=queued_desc,
        mood=p.mood,
        energy=p.energy,
        bond=p.bond,
        landmarks=lm_desc,
        recent_events=self.world.recent_event_summaries(limit=5),
      )

  # ------------------------------------------------------------------
  # Phase Hold helpers (zero-retrain persistent sit / lie + smooth rise)
  # ------------------------------------------------------------------

  def _clear_hold_state_locked(self) -> None:
    self._hold_kind = None
    self._hold_releasing = False
    self._hold_duration_s = None
    self._hold_elapsed_s = 0.0
    self._hold_pingpong_dir = 1
    self._pending_after_stand = False

  def _start_hold_emote_locked(self, hold_kind: str, duration_s: float | None) -> bool:
    spec = HOLD_EMOTE_SPECS.get(hold_kind)
    if spec is None:
      return False
    emote_id = spec["emote_id"]
    if emote_id not in getattr(self, "emotes", {}):
      return False
    self.clear_goal(stop=True)
    self.state.use_base = False
    self._start_emote(emote_id, auto=False)
    self.state.active_emote_label = spec["label"]
    self._hold_kind = hold_kind
    self._hold_releasing = False
    self._hold_duration_s = duration_s
    self._hold_elapsed_s = 0.0
    self._hold_pingpong_dir = 1
    return True

  def _begin_release_hold_locked(self) -> bool:
    """Jump smoothly to the mocap rise segment of the held sit/lie clip."""
    if self._hold_kind is None:
      return False
    spec = HOLD_EMOTE_SPECS[self._hold_kind]
    if self.state.active_emote == spec["emote_id"] and self.state.emote_clip_idx is not None:
      self._hold_releasing = True
      release_frame = int(spec["release_frame"])
      if self.state.emote_step < release_frame:
        self.state.emote_step = release_frame
      self.state.active_emote_label = "Standing Up"
      return True
    self._clear_hold_state_locked()
    return False

  def _cancel_active_motion_locked(self, preserve_hold_for_stand: bool = False) -> None:
    self._skill_queue.clear()
    self._active_step = None
    self._step_meta.clear()
    self.clear_goal(stop=True)
    self.state.use_base = False
    if preserve_hold_for_stand and self._hold_kind is not None:
      # Keep held sit/lie intact so the next step can either stay seated or rise smoothly.
      return
    self._clear_hold_state_locked()
    self.stop_emote(sync_yaw=True)

  # ------------------------------------------------------------------
  # Skill Execution Engine (runs inside 50 Hz step loop)
  # ------------------------------------------------------------------

  def _step_requires_standing(self, step: SkillStep) -> bool:
    return step.kind in (
      "walk_to",
      "walk_to_landmark",
      "move_relative",
      "face",
      "spin",
      "emote",
      "free_roam",
    )

  def _begin_step_locked(self, step: SkillStep) -> None:
    st = self.state
    # If Go2 is currently in a held sit/lie and the incoming step needs standing,
    # automatically prepend a smooth stand_up transition first!
    if self._hold_kind is not None and self._step_requires_standing(step):
      if not (step.kind == "emote" and step.name in ("sit", "lie_rest")):
        self._skill_queue.appendleft(step)
        step = SkillStep(kind="stand_up", note="auto-rise before action")

    self._active_step = step
    self._step_started_at = self._sim_time_s
    self._step_elapsed_s = 0.0
    self._step_meta = {}
    st.idle_steps = 0

    kind = step.kind
    if kind == "stop":
      self.clear_goal(stop=True)
      st.use_base = False
      if self._hold_kind is not None and not self._hold_releasing:
        self._begin_release_hold_locked()
      else:
        self.stop_emote(sync_yaw=True)
      self._active_step = None
      st.behavior_status = "STAND"
      return

    if kind == "stand_up":
      self.clear_goal(stop=True)
      st.use_base = False
      if self._hold_kind is not None:
        if not self._hold_releasing:
          self._begin_release_hold_locked()
        return
      # Already standing; finish immediately.
      self.stop_emote(sync_yaw=True)
      self._active_step = None
      return

    if kind in ("sit_hold", "lie_hold"):
      # If already holding the exact same posture, just update its duration.
      if self._hold_kind == kind and not self._hold_releasing:
        self._hold_duration_s = step.duration_s
        self._hold_elapsed_s = 0.0
        if step.duration_s is None:
          self._active_step = None
        return
      if not self._start_hold_emote_locked(kind, step.duration_s):
        self._active_step = None
      return

    if kind == "emote":
      ename = step.name or "dog_idle"
      if ename not in VALID_EMOTES or ename not in getattr(self, "emotes", {}):
        self._active_step = None
        return
      self.clear_goal(stop=True)
      st.use_base = False
      self._clear_hold_state_locked()
      self._start_emote(ename, auto=False)
      return

    if kind == "walk_to_landmark":
      lm = self.world.get_landmark(step.target or "")
      if lm is None:
        self._active_step = None
        return
      rx, ry = st.base_xy
      dx, dy = lm.x - rx, lm.y - ry
      dist = math.hypot(dx, dy)
      stop_dist = float(step.stop_distance) if step.stop_distance is not None else 0.45
      stop_dist = max(0.20, min(1.20, stop_dist))
      if dist <= stop_dist + 0.12:
        # Already close enough — just face the landmark smoothly.
        st.target_yaw = math.atan2(dy, dx) if dist > 1e-3 else st.base_yaw
        self.clear_goal(stop=True)
        self._step_meta = {"mode": "already_near", "target_yaw": st.target_yaw, "timeout_s": 1.2}
        return
      tx = lm.x - (dx / dist) * stop_dist
      ty = lm.y - (dy / dist) * stop_dist
      st.goal_max_speed = float(step.speed) if step.speed is not None else 0.85
      st.goal_max_speed = max(0.35, min(1.35, st.goal_max_speed))
      self.set_goal(tx, ty)
      self._step_meta = {
        "mode": "goal",
        "goal_xy": (tx, ty),
        "landmark_xy": (lm.x, lm.y),
        "timeout_s": max(6.0, dist / max(0.35, st.goal_max_speed) * 2.5 + 4.0),
      }
      return

    if kind == "walk_to":
      if step.x is None or step.y is None:
        self._active_step = None
        return
      rx, ry = st.base_xy
      tx, ty = float(step.x), float(step.y)
      dist = math.hypot(tx - rx, ty - ry)
      st.goal_max_speed = float(step.speed) if step.speed is not None else 0.85
      st.goal_max_speed = max(0.35, min(1.35, st.goal_max_speed))
      self.set_goal(tx, ty)
      self._step_meta = {
        "mode": "goal",
        "goal_xy": (tx, ty),
        "timeout_s": max(6.0, dist / max(0.35, st.goal_max_speed) * 2.5 + 4.0),
      }
      return

    if kind == "move_relative":
      self.stop_emote(sync_yaw=False)
      self.clear_goal(stop=False)
      st.use_base = False
      vx = float(step.vx) if step.vx is not None else 0.65
      vy = float(step.vy) if step.vy is not None else 0.0
      dur = float(step.duration_s) if step.duration_s is not None else 1.5
      vx = max(-0.5, min(1.3, vx))
      vy = max(-0.6, min(0.6, vy))
      dur = max(0.25, min(8.0, dur))
      yaw_delta = math.radians(float(step.yaw_delta_deg or 0.0))
      st.target_yaw = _wrap_pi(st.base_yaw + yaw_delta)
      st.vx = vx
      st.vy = vy
      self._step_meta = {"vx": vx, "vy": vy, "duration_s": dur}
      return

    if kind == "face":
      self.stop_emote(sync_yaw=False)
      self.clear_goal(stop=True)
      st.use_base = False
      if step.target:
        lm = self.world.get_landmark(step.target)
        if lm is not None:
          rx, ry = st.base_xy
          target_yaw = math.atan2(lm.y - ry, lm.x - rx)
        else:
          target_yaw = st.base_yaw
      else:
        target_yaw = _wrap_pi(st.base_yaw + math.radians(float(step.yaw_delta_deg or 0.0)))
      st.target_yaw = target_yaw
      self._step_meta = {"target_yaw": target_yaw, "timeout_s": 2.6}
      return

    if kind == "spin":
      self.stop_emote(sync_yaw=False)
      self.clear_goal(stop=True)
      st.use_base = False
      turns = float(step.turns) if step.turns is not None else 1.0
      turns = max(0.5, min(3.0, turns))
      sign = -1.0 if (step.direction or "left").lower() == "right" else 1.0
      mirror_idx = self._action_mirrors.get("spin_trick")
      if turns <= 1.25 and "spin_trick" in self.emotes and (sign > 0 or mirror_idx is not None):
        self._start_emote("spin_trick", auto=False)
        if sign < 0:
          st.emote_clip_idx = mirror_idx
          st.emote_max_steps = min(
            ACTION_REGISTRY["spin_trick"].max_steps, int(self.lib.lengths[mirror_idx].item()) - 1
          )
        self._step_meta = {"mode": "mocap"}
        return
      total_rad = turns * 2.0 * math.pi
      self._step_meta = {
        "sign": sign,
        "total_rad": total_rad,
        "accum_rad": 0.0,
        "last_yaw": st.base_yaw,
        "timeout_s": turns * 4.5 + 2.5,
      }
      return

    if kind == "free_roam":
      self.stop_emote(sync_yaw=True)
      self.clear_goal(stop=True)
      st.use_base = True
      dur = float(step.duration_s) if step.duration_s is not None else 4.0
      dur = max(1.0, min(15.0, dur))
      self._step_meta = {"duration_s": dur}
      return

    if kind == "wait":
      self.clear_goal(stop=True)
      st.use_base = False
      dur = float(step.duration_s) if step.duration_s is not None else 1.0
      dur = max(0.2, min(10.0, dur))
      self._step_meta = {"duration_s": dur}
      return

    # Unknown kind fallback
    self._active_step = None

  def _tick_skill_executor_locked(self, dt: float) -> None:
    """Advance active skill or start next queued skill at 50 Hz."""
    st = self.state

    if self._recovery_active():
      return

    # Start next skill if idle and queue non-empty.
    while self._active_step is None and self._skill_queue:
      next_step = self._skill_queue.popleft()
      self._begin_step_locked(next_step)

    step = self._active_step
    if step is None:
      return

    self._step_elapsed_s += dt
    kind = step.kind

    if kind == "stand_up":
      if self._hold_kind is None and st.active_emote is None:
        self._active_step = None
      elif self._step_elapsed_s > 4.5:
        self._clear_hold_state_locked()
        self.stop_emote(sync_yaw=True)
        self._active_step = None
      return

    if kind in ("sit_hold", "lie_hold"):
      spec = HOLD_EMOTE_SPECS[kind]
      if self._hold_kind != kind:
        # Hold aborted (e.g. balance recovery)
        self._active_step = None
        return
      if self._hold_duration_s is None:
        # Indefinite hold: mark step complete once we enter the steady plateau so queue can proceed
        # (or remain in steady hold if queue is empty).
        if st.emote_step >= int(spec["hold_start"]):
          self._active_step = None
      else:
        if self._hold_releasing:
          if st.active_emote is None:
            self._active_step = None
        elif st.emote_step >= int(spec["hold_start"]):
          self._hold_elapsed_s += dt
          if self._hold_elapsed_s >= self._hold_duration_s:
            self._begin_release_hold_locked()
      return

    if kind == "emote":
      if st.active_emote is None or self._step_elapsed_s > 25.0:
        self._active_step = None
      return

    if kind in ("walk_to", "walk_to_landmark"):
      mode = self._step_meta.get("mode", "goal")
      timeout_s = float(self._step_meta.get("timeout_s", 10.0))
      if mode == "already_near":
        err = abs(_wrap_pi(float(self._step_meta.get("target_yaw", st.base_yaw)) - st.base_yaw))
        if err < 0.22 or self._step_elapsed_s >= timeout_s:
          self._active_step = None
        return
      if st.goal_xy is None or st.goal_arrived or self._step_elapsed_s >= timeout_s:
        if st.goal_xy is not None:
          self.clear_goal(stop=True)
        lm_xy = self._step_meta.get("landmark_xy")
        if lm_xy is not None:
          rx, ry = st.base_xy
          st.target_yaw = math.atan2(lm_xy[1] - ry, lm_xy[0] - rx)
        self._active_step = None
      return

    if kind == "move_relative":
      dur = float(self._step_meta.get("duration_s", 1.5))
      st.vx = float(self._step_meta.get("vx", 0.0))
      st.vy = float(self._step_meta.get("vy", 0.0))
      if self._step_elapsed_s >= dur:
        st.vx = 0.0
        st.vy = 0.0
        st.target_yaw = st.base_yaw
        self._active_step = None
      return

    if kind == "face":
      target_yaw = float(self._step_meta.get("target_yaw", st.base_yaw))
      timeout_s = float(self._step_meta.get("timeout_s", 2.6))
      st.target_yaw = target_yaw
      st.vx = 0.0
      st.vy = 0.0
      err = abs(_wrap_pi(target_yaw - st.base_yaw))
      if err < 0.18 or self._step_elapsed_s >= timeout_s:
        self._active_step = None
      return

    if kind == "spin":
      if self._step_meta.get("mode") == "mocap":
        if st.active_emote is None:
          self._active_step = None
        return
      sign = float(self._step_meta.get("sign", 1.0))
      total_rad = float(self._step_meta.get("total_rad", 2.0 * math.pi))
      timeout_s = float(self._step_meta.get("timeout_s", 6.0))
      last_yaw = float(self._step_meta.get("last_yaw", st.base_yaw))
      dyaw = _wrap_pi(st.base_yaw - last_yaw)
      # Accumulate progress in the commanded turn direction
      if dyaw * sign > 0.0:
        self._step_meta["accum_rad"] = float(self._step_meta.get("accum_rad", 0.0)) + abs(dyaw)
      self._step_meta["last_yaw"] = st.base_yaw
      # Lead target_yaw ahead of current base_yaw by ~75 deg so CoLA pivots crisply in place
      st.target_yaw = _wrap_pi(st.base_yaw + sign * 1.30)
      st.vx = 0.04
      st.vy = 0.0
      if (
        float(self._step_meta.get("accum_rad", 0.0)) >= total_rad - 0.30
        or self._step_elapsed_s >= timeout_s
      ):
        st.vx = 0.0
        st.vy = 0.0
        st.target_yaw = st.base_yaw
        self._active_step = None
      return

    if kind == "free_roam":
      dur = float(self._step_meta.get("duration_s", 4.0))
      st.use_base = True
      if self._step_elapsed_s >= dur:
        st.use_base = False
        st.target_yaw = st.base_yaw
        self._active_step = None
      return

    if kind == "wait":
      dur = float(self._step_meta.get("duration_s", 1.0))
      if self._step_elapsed_s >= dur:
        self._active_step = None
      return

  # ------------------------------------------------------------------
  # Override Stage 3 FSM to support Phase Hold + Brain-aware status
  # ------------------------------------------------------------------

  def _advance_stage3_fsm(self) -> None:
    st = self.state
    with self._skill_lock:
      # Safety guard: abort emote/hold if tipped over
      if (
        st.active_emote is not None
        and not self._active_allows_inverted()
        and (st.base_height < 0.08 or st.uprightness < 0.35)
      ):
        self._clear_hold_state_locked()
        self.stop_emote(sync_yaw=True)

      # Custom Phase Hold frame progression for sit_hold / lie_hold
      if self._hold_kind is not None and st.active_emote is not None:
        spec = HOLD_EMOTE_SPECS[self._hold_kind]
        if not self._hold_releasing:
          h_start = int(spec["hold_start"])
          h_end = int(spec["hold_end"])
          if st.emote_step < h_start:
            st.emote_step += 1
            st.behavior_status = f"BRAIN: {spec['label']} (lowering...)"
          else:
            # Gentle ping-pong inside the steady plateau so reference_offsets remain valid & smooth
            st.emote_step += self._hold_pingpong_dir
            if st.emote_step >= h_end:
              st.emote_step = h_end
              self._hold_pingpong_dir = -1
            elif st.emote_step <= h_start:
              st.emote_step = h_start
              self._hold_pingpong_dir = 1
            if self._hold_duration_s is not None:
              rem = max(0.0, self._hold_duration_s - self._hold_elapsed_s)
              st.behavior_status = f"BRAIN: {spec['label']} (holding {rem:.1f}s)"
            else:
              st.behavior_status = f"BRAIN: {spec['label']} (holding)"
          return
        else:
          # Releasing hold -> play genuine rise frames until end of clip
          st.emote_step += 1
          st.behavior_status = "BRAIN: Rising to stand"
          if st.emote_step >= st.emote_max_steps:
            self._clear_hold_state_locked()
            self.stop_emote(sync_yaw=True)
            st.behavior_status = "STAND"
          return

      # The parent repeats the balance guard unconditionally. Own active clip progression
      # here, without falsifying physical diagnostics; delegate only the idle FSM below.
      if st.active_emote is not None:
        st.emote_step += 1
        st.behavior_status = (
          f"EMOTE: {st.active_emote_label} "
          f"({st.emote_step / 50.0:.1f}/{st.emote_max_steps / 50.0:.1f}s)"
        )
        if st.emote_step >= st.emote_max_steps:
          self.stop_emote(sync_yaw=True)
          st.next_idle_steps = max(50, int(st.idle_timeout_s * 50 * self._rng.uniform(0.9, 1.5)))
          st.behavior_status = "STAND"
        return

      # While Brain has active or queued steps, disable random auto-idle so plans aren't hijacked
      saved_auto_idle = st.auto_idle
      if self._active_step is not None or self._skill_queue:
        st.auto_idle = False
      try:
        super()._advance_stage3_fsm()
      finally:
        st.auto_idle = saved_auto_idle

      if self._active_step is not None:
        q_note = f" (+{len(self._skill_queue)})" if self._skill_queue else ""
        st.behavior_status = f"BRAIN: {self._active_step.describe()}{q_note}"

  # ------------------------------------------------------------------
  # Physical Event Detector (Body -> Brain feedback)
  # ------------------------------------------------------------------

  def _detect_physical_events_locked(self) -> None:
    s = self.go2_env.state()[0]
    vx = float(s[7].item())
    vy = float(s[8].item())
    dv = math.hypot(vx - self._prev_vel_xy[0], vy - self._prev_vel_xy[1])
    self._prev_vel_xy = (vx, vy)

    now = time.time()
    # 1) Sudden external push detection (manual Push button or mouse drag impulse)
    # Tracking tricks generate large accelerations themselves; do not ask the Brain to
    # interrupt a backflip because its own takeoff looks like an external shove.
    unexpected_impulse = dv > 0.95 and self.state.active_emote is None
    if (self._manual_push_flagged or unexpected_impulse) and (now - self._last_push_event_t > 2.5):
      self._manual_push_flagged = False
      self._last_push_event_t = now
      self.world.apply_mood_update(mood="startled", energy_delta=-0.04, bond_delta=-0.02)
      ev = WorldEvent(
        kind="PUSHED",
        summary=f"突然被外力推了一把（速度突变 {dv:.2f} m/s）！",
        intensity=min(3.0, max(0.8, dv)),
        metadata={"dv": round(dv, 2), "base_xy": self.state.base_xy},
      )
      self.world.record_event(ev)
      self._pending_events.append(ev)

    # 2) Fall & self-recovery detection
    if self._active_allows_inverted():
      self._fallen_steps = 0
      self._recovered_stable_steps = 0
      return
    is_fallen = self.state.uprightness < 0.35
    if is_fallen:
      self._fallen_steps += 1
      self._recovered_stable_steps = 0
      if (
        not self._was_fallen and self._fallen_steps >= 15 and (now - self._last_fall_event_t > 4.0)
      ):
        self._was_fallen = True
        self._last_fall_event_t = now
        self.world.apply_mood_update(mood="startled", energy_delta=-0.08)
        ev = WorldEvent(
          kind="FALLEN",
          summary="不小心摔倒在地了，正在努力爬起来！",
          intensity=2.0,
        )
        self.world.record_event(ev)
        self._pending_events.append(ev)
      if self._fallen_steps >= 15:
        recovery = "recover_supine" if self.state.uprightness < -0.5 else "recover_side"
        if recovery not in self.emotes:
          recovery = "recover_side"
        if recovery in self.emotes:
          self._cancel_active_motion_locked()
          self._start_emote(recovery, auto=False)
          self._fallen_steps = 0
    else:
      self._fallen_steps = 0
      if self._was_fallen and self.state.uprightness > 0.78 and self.state.base_height > 0.22:
        self._recovered_stable_steps += 1
        if self._recovered_stable_steps >= 20:
          self._was_fallen = False
          self._recovered_stable_steps = 0
          self.world.apply_mood_update(mood="grumpy", energy_delta=-0.03)
          ev = WorldEvent(
            kind="RECOVERED",
            summary="刚刚摔倒后自己稳稳地重新站起来了！",
            intensity=1.2,
          )
          self.world.record_event(ev)
          self._pending_events.append(ev)

  def reset(self) -> Any:
    with self._skill_lock:
      self._skill_queue.clear()
      self._active_step = None
      self._step_meta.clear()
      self._clear_hold_state_locked()
      self._was_fallen = False
      self._fallen_steps = 0
      self._recovered_stable_steps = 0
      self._prev_vel_xy = (0.0, 0.0)
      self._manual_push_flagged = False
    return super().reset()

  def step(self, actions: torch.Tensor) -> tuple[Any, Any, torch.Tensor, Any]:
    dt = 0.02  # 50 Hz control loop
    self._sim_time_s += dt
    with self._skill_lock:
      self._tick_skill_executor_locked(dt)
    obs, rew, done, info = super().step(actions)
    with self._skill_lock:
      self._detect_physical_events_locked()
      self.world.tick_energy(dt, self.state.speed_xy, self.current_posture())
    return obs, rew, done, info


class _Constraint40CudaPolicy(Go2PlayPolicy):
  def __call__(self, obs: dict[str, Any]) -> torch.Tensor:
    with tf32(self.play_env.go2_env.cfg.tf32):
      return super().__call__(obs)


def make_pawmind_policy(env: PawMindEnv) -> Go2PlayPolicy:
  """Use the accepted checkpoint's training precision during CUDA inference."""
  if env.constraint40 and torch.device(env.device).type == "cuda":
    return _Constraint40CudaPolicy(env)
  return Go2PlayPolicy(env)
