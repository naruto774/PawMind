"""Focused registry/Brain/FSM contract regressions; no CUDA or server needed."""

from __future__ import annotations

import random
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from .actions import ACTION_REGISTRY
from .brain import _sanitize_step, build_offline_plan
from .cerebellum import PawMindEnv
from .protocol import VALID_EMOTES, SkillStep


class ActionsContractTests(unittest.TestCase):
  def env_stub(self):
    env = object.__new__(PawMindEnv)
    env._skill_lock = threading.RLock()
    env._hold_kind = None
    env._active_step = None
    env._skill_queue = []
    env._rng = random.Random(7)
    env.state = SimpleNamespace(
      active_emote="backflip",
      base_height=0.07,
      uprightness=-1.0,
      emote_step=20,
      emote_max_steps=150,
      active_emote_label="Backflip",
      idle_timeout_s=6,
    )
    return env

  def test_aliases_and_kind_shortcuts_exclude_recovery(self):
    for alias, expected in {
      "sit_highfive": "highfive",
      "forage_walk": "sniff_walk",
      "forage_turn": "sniff_turn",
      "roll": "roll_over",
      "flip": "backflip",
      "shake": "shake_fur",
      "spin": "spin_trick",
    }.items():
      step = _sanitize_step({"kind": "emote", "name": alias}, None)
      self.assertEqual(step.name, expected)
    for name in VALID_EMOTES:
      if name != "free_roam":
        self.assertEqual(_sanitize_step({"kind": name}, None).name, name)
    for name in ("recover_supine", "recover_side", "unknown"):
      self.assertIsNone(_sanitize_step({"kind": "emote", "name": name}, None))
      self.assertIsNone(_sanitize_step({"kind": name}, None))

  def test_old_library_skips_missing_and_never_auto_plays_tricks(self):
    env = self.env_stub()
    env.emotes = {"stale": None}
    env.lib = SimpleNamespace(
      clips=[{"name": "cd2_bodystretch"}, {"name": "tencent_dog_play_001_s4"}],
      lengths=torch.tensor([211, 146]),
    )
    env._register_actions()
    self.assertEqual(set(env.emotes), {"stretch", "play_jump", "free_roam"})
    self.assertEqual(set(env._auto_idle_pool), {"stretch", "free_roam"})
    env.lib = None
    env._register_actions()
    self.assertEqual(set(env.emotes), {"free_roam"})

  def test_inverted_actions_bypass_both_guards_without_faking_diagnostics(self):
    env = self.env_stub()
    env.stop_emote = Mock()
    for name in ("backflip", "roll_over", "recover_supine", "recover_side"):
      env.state.active_emote = name
      env._advance_stage3_fsm()
      self.assertEqual(env.state.uprightness, -1.0)
      self.assertEqual(env.state.base_height, 0.07)
    env.stop_emote.assert_not_called()
    env.state.emote_step = 149
    env._advance_stage3_fsm()
    env.stop_emote.assert_called_once_with(sync_yaw=True)

  def test_ordinary_action_still_aborts(self):
    env = self.env_stub()
    env.state.active_emote = "highfive"
    env.state.auto_idle = False
    env._clear_hold_state_locked = Mock()
    env.stop_emote = Mock(side_effect=lambda **kw: setattr(env.state, "active_emote", None))
    with patch("super_gpc.go2.play.Go2PlayEnv._advance_stage3_fsm"):
      env._advance_stage3_fsm()
    env.stop_emote.assert_called_once_with(sync_yaw=True)

  def test_short_spin_mirror_and_multiturn_fallback(self):
    env = self.env_stub()
    env._sim_time_s = 0
    env._action_mirrors = {"spin_trick": 1}
    env.lib = SimpleNamespace(lengths=torch.tensor([224, 224]))
    env.emotes = {"spin_trick": ("Dog Spin", 0, 223, False)}
    env.stage = 3
    env.state.base_yaw = 0.0
    env.stop_emote = Mock()
    env.clear_goal = Mock()
    for direction, index in (("left", 0), ("right", 1)):
      env._begin_step_locked(SkillStep("spin", turns=1, direction=direction))
      self.assertEqual(env._step_meta["mode"], "mocap")
      self.assertEqual(env.state.emote_clip_idx, index)
    env._begin_step_locked(SkillStep("spin", turns=2))
    self.assertNotIn("mode", env._step_meta)
    env._action_mirrors.clear()
    env._begin_step_locked(SkillStep("spin", turns=1, direction="right"))
    self.assertNotIn("mode", env._step_meta)

  def test_recovery_debounce_selection_and_inverted_suppression(self):
    for upright, expected in ((-0.9, "recover_supine"), (0.1, "recover_side")):
      env = self.env_stub()
      env.state.active_emote = None
      env.state.uprightness = upright
      env.go2_env = SimpleNamespace(state=lambda: torch.zeros((1, 9)))
      env._prev_vel_xy = (0, 0)
      env._manual_push_flagged = False
      env._last_push_event_t = 0
      env._last_fall_event_t = 0
      env._fallen_steps = 0
      env._was_fallen = False
      env._recovered_stable_steps = 0
      env._pending_events = []
      env.world = Mock()
      env.emotes = {"recover_supine": (), "recover_side": ()}
      env._cancel_active_motion_locked = Mock()
      env._start_emote = Mock()
      for _ in range(14):
        env._detect_physical_events_locked()
      env._start_emote.assert_not_called()
      env._detect_physical_events_locked()
      env._start_emote.assert_called_once_with(expected, auto=False)
      self.assertEqual([e.kind for e in env._pending_events], ["FALLEN"])
      env._pending_events.clear()
      env.state.active_emote = "backflip"
      for _ in range(20):
        env._detect_physical_events_locked()
      self.assertEqual(env._fallen_steps, 0)
      self.assertFalse(env._pending_events)

  def test_offline_composed_cues(self):
    for cue, expected in {
      "后空翻": "backflip",
      "打个滚": "roll_over",
      "过来坐下击掌": "highfive",
      "抖抖毛": "shake_fur",
      "蹭鼻子": "touch_nose",
      "蹦跳": "hop",
      "去食盆闻一闻": "sniff_turn",
      "边走边闻闻": "sniff_walk",
    }.items():
      self.assertEqual(build_offline_plan(cue).steps[-1].name, expected)
    self.assertEqual(len(ACTION_REGISTRY), 20)
    self.assertEqual(len(VALID_EMOTES), 18)


if __name__ == "__main__":
  unittest.main()
