"""Single source of truth for command, spontaneous, and implicit recovery actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ActionTrigger = Literal["command", "spontaneous", "recovery"]


@dataclass(frozen=True)
class ActionSpec:
  id: str
  label: str
  clip_name: str | None
  max_steps: int
  triggers: tuple[ActionTrigger, ...]
  description_zh: str
  mirror_clip_name: str | None = None
  allow_inverted: bool = False


_COMMAND = ("command",)
_SPONTANEOUS = ("spontaneous", "command")
_RECOVERY = ("recovery",)

# New tracking actions play their entire clip; existing idle durations stay unchanged.
_ACTIONS = (
  ActionSpec(
    "backflip", "Backflip", "kine2go_backflip_00", 150, _COMMAND, "后空翻", allow_inverted=True
  ),
  ActionSpec(
    "roll_over",
    "Roll Over",
    "go2_rollover_stand_right_00",
    341,
    _COMMAND,
    "翻身打滚",
    "go2_rollover_stand_left_00",
    True,
  ),
  ActionSpec("highfive", "High Five", "dison_sit_highfive", 203, _COMMAND, "坐下击掌"),
  ActionSpec("hop", "Happy Hop", "dison_hop", 79, _COMMAND, "开心蹦跳"),
  ActionSpec(
    "spin_trick", "Dog Spin", "dison_spin", 223, _COMMAND, "真狗转圈", "dison_spin_mirror"
  ),
  ActionSpec("play_jump", "Play Jump", "tencent_dog_play_001_s4", 145, _COMMAND, "开心扑跳"),
  ActionSpec("sit_lie", "Sit & Lie", "ai4_stand_sit_lie_rise_013", 1100, _COMMAND, "坐下再趴下"),
  ActionSpec("shake_fur", "Shake Fur", "dison_shake_fur", 99, _SPONTANEOUS, "抖毛甩水"),
  ActionSpec("touch_nose", "Touch Nose", "dison_touch_nose", 117, _SPONTANEOUS, "抬爪蹭鼻子"),
  ActionSpec("sniff_walk", "Sniff Walk", "dison_forage_walk", 90, _SPONTANEOUS, "低头边走边闻"),
  ActionSpec("sniff_turn", "Sniff Turn", "dison_forage_turn", 171, _SPONTANEOUS, "原地低头嗅探"),
  ActionSpec("stretch", "Stretch", "cd2_bodystretch", 210, _SPONTANEOUS, "伸懒腰"),
  ActionSpec("hip_swing", "Hip Swing", "cd2_swing_hip_posCtrl", 220, _SPONTANEOUS, "摇屁股撒娇"),
  ActionSpec("head_swing", "Head Swing", "cd2_swing_head_posCtrl", 220, _SPONTANEOUS, "晃头卖萌"),
  ActionSpec("sit", "Sit Down", "ai4_stand_sit_stand_008", 381, _SPONTANEOUS, "短坐后起身"),
  ActionSpec("lie_rest", "Lie Rest", "ai4_stand_lie_rise_013", 494, _SPONTANEOUS, "短趴后起身"),
  ActionSpec("dog_idle", "Natural Idle", "ai4a_D1_001_KAN01_001_s0", 250, _SPONTANEOUS, "自然待机"),
  ActionSpec("free_roam", "Prior Relax", None, 200, _SPONTANEOUS, "自由漫步"),
  ActionSpec(
    "recover_supine",
    "Recover Supine",
    "go2_rollover_supine_right_00",
    176,
    _RECOVERY,
    "仰卧起身",
    allow_inverted=True,
  ),
  ActionSpec(
    "recover_side",
    "Recover Side",
    "go2_rollover_side_right_00",
    194,
    _RECOVERY,
    "侧卧起身",
    allow_inverted=True,
  ),
)

ACTION_REGISTRY: dict[str, ActionSpec] = {spec.id: spec for spec in _ACTIONS}
