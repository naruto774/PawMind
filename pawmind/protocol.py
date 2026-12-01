"""Shared data contracts between PawMind Brain, World, Cerebellum, and Viser UI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from .actions import ACTION_REGISTRY

SkillKind = Literal[
  "walk_to",
  "walk_to_landmark",
  "move_relative",
  "face",
  "spin",
  "emote",
  "sit_hold",
  "lie_hold",
  "stand_up",
  "free_roam",
  "wait",
  "stop",
]

VALID_SKILL_KINDS: tuple[str, ...] = (
  "walk_to",
  "walk_to_landmark",
  "move_relative",
  "face",
  "spin",
  "emote",
  "sit_hold",
  "lie_hold",
  "stand_up",
  "free_roam",
  "wait",
  "stop",
)

# Recovery remains a private cerebellum channel.
EMOTE_DESCRIPTIONS: dict[str, str] = {
  spec.id: spec.description_zh
  for spec in ACTION_REGISTRY.values()
  if "command" in spec.triggers
}

VALID_EMOTES: tuple[str, ...] = tuple(EMOTE_DESCRIPTIONS.keys())

MOOD_EMOJIS: dict[str, str] = {
  "happy": "😄",
  "excited": "🤩",
  "curious": "🧐",
  "affectionate": "🥰",
  "calm": "😌",
  "sleepy": "😴",
  "shy": "😳",
  "startled": "😲",
  "grumpy": "😤",
  "playful": "😜",
}

DEFAULT_LANDMARKS: tuple[tuple[str, str, tuple[float, float], tuple[int, int, int], str], ...] = (
  ("owner", "主人", (2.2, 0.0), (59, 130, 246), "主人站立的位置"),
  ("ball", "小球", (1.6, 1.5), (239, 68, 68), "红色弹力玩具球"),
  ("bed", "狗窝", (-2.0, 1.6), (245, 158, 11), "温暖柔软的狗窝"),
  ("bowl", "食盆", (-1.8, -1.6), (34, 197, 94), "装着狗粮和水的食盆"),
  ("door", "门口", (3.2, -1.8), (168, 85, 247), "房间大门口"),
)


@dataclass
class Landmark:
  """Named 3D virtual landmark / prop on the floor."""

  id: str
  label: str
  x: float
  y: float
  color: tuple[int, int, int] = (59, 130, 246)
  description: str = ""

  @property
  def xy(self) -> tuple[float, float]:
    return (self.x, self.y)


@dataclass
class SkillStep:
  """One executable high-level cerebellum skill in a BrainPlan sequence.

  Field semantics by ``kind``:
  - ``walk_to``: ``x``, ``y``, optional ``speed`` (0.35..1.35 m/s), ``arrive_radius``
  - ``walk_to_landmark``: ``target`` (landmark id, e.g. 'owner', 'ball', 'bed', 'bowl', 'door'),
    optional ``speed``, ``stop_distance`` (meters before landmark center, e.g. 0.45 for owner)
  - ``move_relative``: ``vx`` (-0.5..1.3 m/s), ``vy`` (-0.6..0.6 m/s), ``duration_s`` (0.3..8.0s),
    optional ``yaw_delta_deg`` (-180..180)
  - ``face``: ``target`` (landmark id) OR ``yaw_delta_deg`` (-180..180)
  - ``spin``: ``turns`` (0.5..3.0, default 1.0), ``direction`` ('left' | 'right')
  - ``emote``: ``name`` (one of VALID_EMOTES)
  - ``sit_hold``: ``duration_s`` (None = stay seated until next command; >0 = hold for N seconds)
  - ``lie_hold``: ``duration_s`` (None = stay lying until next command; >0 = hold for N seconds)
  - ``stand_up``: smoothly rise from held sit/lie posture (no-op if already standing)
  - ``free_roam``: ``duration_s`` (1.0..15.0s) using Stage 2 generative motion prior
  - ``wait``: ``duration_s`` (0.2..10.0s) pause in current state
  - ``stop``: halt locomotion and cancel active motion
  """

  kind: str
  x: float | None = None
  y: float | None = None
  target: str | None = None
  name: str | None = None
  vx: float | None = None
  vy: float | None = None
  speed: float | None = None
  stop_distance: float | None = None
  yaw_delta_deg: float | None = None
  turns: float | None = None
  direction: str | None = None
  duration_s: float | None = None
  note: str = ""

  def describe(self) -> str:
    if self.kind == "walk_to" and self.x is not None and self.y is not None:
      return f"走到({self.x:+.1f},{self.y:+.1f})"
    if self.kind == "walk_to_landmark" and self.target:
      return f"走向[{self.target}]"
    if self.kind == "move_relative":
      vx = self.vx or 0.0
      vy = self.vy or 0.0
      dur = self.duration_s or 1.5
      return f"移动(vx={vx:+.2f},vy={vy:+.2f},{dur:.1f}s)"
    if self.kind == "face":
      if self.target:
        return f"面向[{self.target}]"
      return f"转向({(self.yaw_delta_deg or 0.0):+.0f}°)"
    if self.kind == "spin":
      turns = self.turns if self.turns is not None else 1.0
      arrow = "↺" if (self.direction or "left") == "left" else "↻"
      return f"转圈{arrow}{turns:g}圈"
    if self.kind == "emote" and self.name:
      return f"动作:{self.name}"
    if self.kind == "sit_hold":
      return f"坐下保持({self.duration_s:.1f}s)" if self.duration_s else "坐下保持"
    if self.kind == "lie_hold":
      return f"趴下保持({self.duration_s:.1f}s)" if self.duration_s else "趴下保持"
    if self.kind == "stand_up":
      return "起身站好"
    if self.kind == "free_roam":
      return f"自由溜达({self.duration_s or 4.0:.1f}s)"
    if self.kind == "wait":
      return f"停顿({self.duration_s or 1.0:.1f}s)"
    if self.kind == "stop":
      return "停下"
    return self.kind

  def to_dict(self) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": self.kind}
    for k in (
      "x",
      "y",
      "target",
      "name",
      "vx",
      "vy",
      "speed",
      "stop_distance",
      "yaw_delta_deg",
      "turns",
      "direction",
      "duration_s",
    ):
      v = getattr(self, k)
      if v is not None:
        out[k] = v
    if self.note:
      out["note"] = self.note
    return out


@dataclass
class BrainPlan:
  """Structured response produced by the LLM Brain for the Cerebellum & UI."""

  speech: str
  thought: str = ""
  mood: str = "happy"
  interrupt: bool = True
  steps: list[SkillStep] = field(default_factory=list)
  source: str = "llm"  # 'llm' | 'offline' | 'event' | 'system'
  latency_ms: float = 0.0
  raw_text: str = ""
  error: str | None = None
  generation: int = 0
  created_at: float = field(default_factory=time.time)

  def steps_summary(self) -> str:
    if not self.steps:
      return "（仅语言回应，保持当前动作）"
    return " → ".join(step.describe() for step in self.steps)


@dataclass
class DogPersonality:
  """Lightweight embodied state giving Go2 continuity and personality."""

  name: str = "小爪"
  mood: str = "happy"
  energy: float = 0.85  # 0.0 (tired) .. 1.0 (energetic)
  bond: float = 0.75  # 0.0 (wary) .. 1.0 (super affectionate)

  @property
  def mood_emoji(self) -> str:
    return MOOD_EMOJIS.get(self.mood, "🐶")


@dataclass
class WorldEvent:
  """Body-to-brain sensory/physical event."""

  kind: str  # 'PUSHED' | 'FALLEN' | 'RECOVERED' | 'BALL_THROWN' | 'GOAL_ARRIVED'
  summary: str
  intensity: float = 1.0
  timestamp: float = field(default_factory=time.time)
  metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DogStateSnapshot:
  """Thread-safe snapshot of Go2's body, cerebellum queue, world landmarks, and mood."""

  base_xy: tuple[float, float] = (0.0, 0.0)
  base_yaw: float = 0.0
  base_height: float = 0.30
  uprightness: float = 1.0
  speed_xy: float = 0.0
  posture: str = "standing"  # 'standing' | 'sitting' | 'lying' | 'fallen' | 'moving' | 'emote'
  behavior_status: str = "STAND"
  active_step: str = ""
  queued_steps: list[str] = field(default_factory=list)
  mood: str = "happy"
  energy: float = 0.85
  bond: float = 0.75
  landmarks: list[dict[str, Any]] = field(default_factory=list)
  recent_events: list[str] = field(default_factory=list)
  timestamp: float = field(default_factory=time.time)


@dataclass
class ChatEntry:
  """One entry rendered in the Viser chat history."""

  role: str  # 'user' | 'dog' | 'event' | 'system'
  text: str
  thought: str = ""
  mood: str = ""
  steps_summary: str = ""
  latency_ms: float = 0.0
  error: str | None = None
  timestamp: float = field(default_factory=time.time)
