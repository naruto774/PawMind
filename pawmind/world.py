"""Shared floor landmarks, recent experiences and the dog's embodied mood."""

from __future__ import annotations

import math
import random
import threading
from collections import deque
from dataclasses import replace
from typing import Any

from .protocol import DEFAULT_LANDMARKS, MOOD_EMOJIS, DogPersonality, Landmark, WorldEvent

_ALIASES = {
  alias: landmark_id
  for landmark_id, aliases in {
    "owner": ("owner", "主人", "我", "你", "human"),
    "ball": ("ball", "球", "小球", "红球", "玩具"),
    "bed": ("bed", "窝", "狗窝", "床", "垫子"),
    "bowl": ("bowl", "食盆", "碗", "饭盆", "水盆", "狗粮"),
    "door": ("door", "门", "门口", "大门"),
  }.items()
  for alias in aliases
}
_DIRECTIONS = ("正前方", "左前方", "左侧", "左后方", "正后方", "右后方", "右侧", "右前方")


def canonical_landmark_id(target: str | None) -> str | None:
  return _ALIASES.get(target.strip().casefold()) if isinstance(target, str) else None


class PawMindWorld:
  def __init__(self, dog_name: str = "小爪", seed: int = 7) -> None:
    self._lock = threading.RLock()
    self._random = random.Random(seed)
    self.landmarks: dict[str, Landmark] = {
      key: Landmark(key, label, *xy, color, description)
      for key, label, xy, color, description in DEFAULT_LANDMARKS
    }
    self.personality = DogPersonality(name=dog_name)
    self.recent_events: deque[WorldEvent] = deque(maxlen=8)

  def list_landmarks(self) -> list[Landmark]:
    with self._lock:
      return [replace(lm) for lm in self.landmarks.values()]

  def resolve_landmark_id(self, target: str | None) -> str | None:
    return canonical_landmark_id(target)

  def get_landmark(self, target: str) -> Landmark | None:
    with self._lock:
      lm = self.landmarks.get(self.resolve_landmark_id(target))
      return replace(lm) if lm is not None else None

  def _place(self, key: str, x: float, y: float) -> Landmark:
    lm = replace(self.landmarks[key], x=float(x), y=float(y))
    self.landmarks[key] = lm
    return replace(lm)

  def set_landmark_xy(self, landmark_id: str, x: float, y: float) -> Landmark | None:
    with self._lock:
      key = self.resolve_landmark_id(landmark_id)
      if key is None or not (math.isfinite(x) and math.isfinite(y)):
        return None
      return self._place(key, x, y)

  def throw_ball(
    self, dog_xy: tuple[float, float], dog_yaw: float, min_dist: float = 1.6, max_dist: float = 3.8
  ) -> Landmark:
    with self._lock:
      angle = dog_yaw + self._random.uniform(-math.pi / 2, math.pi / 2)
      dist = self._random.uniform(min_dist, max_dist)
      x = dog_xy[0] + dist * math.cos(angle)
      y = dog_xy[1] + dist * math.sin(angle)
      return self._place("ball", max(-6.0, min(6.0, x)), max(-6.0, min(6.0, y)))

  def move_owner_in_front(
    self, dog_xy: tuple[float, float], dog_yaw: float, dist: float = 2.0
  ) -> Landmark:
    with self._lock:
      return self._place(
        "owner", dog_xy[0] + dist * math.cos(dog_yaw), dog_xy[1] + dist * math.sin(dog_yaw)
      )

  def record_event(self, event: WorldEvent) -> None:
    with self._lock:
      self.recent_events.append(replace(event, metadata=dict(event.metadata)))

  def recent_event_summaries(self, limit: int = 5) -> list[str]:
    with self._lock:
      return [ev.summary for ev in list(self.recent_events)[-limit:]] if limit > 0 else []

  def describe_landmarks_for_dog(
    self, dog_xy: tuple[float, float], dog_yaw: float
  ) -> list[dict[str, Any]]:
    descriptions = []
    for lm in self.list_landmarks():
      dx, dy = lm.x - dog_xy[0], lm.y - dog_xy[1]
      bearing = (math.degrees(math.atan2(dy, dx) - dog_yaw) + 180) % 360 - 180
      descriptions.append(
        {
          "id": lm.id,
          "label": lm.label,
          "x": lm.x,
          "y": lm.y,
          "dist_m": math.hypot(dx, dy),
          "bearing_deg": bearing,
          "direction_zh": _DIRECTIONS[math.floor((bearing + 22.5) / 45) % 8],
          "description": lm.description,
        }
      )
    return descriptions

  def apply_mood_update(
    self, mood: str | None = None, energy_delta: float = 0.0, bond_delta: float = 0.0
  ) -> None:
    with self._lock:
      p = self.personality
      self.personality = replace(
        p,
        mood=mood if mood in MOOD_EMOJIS else p.mood,
        energy=min(1.0, max(0.0, p.energy + energy_delta)),
        bond=min(1.0, max(0.0, p.bond + bond_delta)),
      )

  def tick_energy(self, dt: float, speed_xy: float, posture: str) -> None:
    if dt <= 0 or not math.isfinite(dt):
      return
    if posture == "emote" or speed_xy > 0.15:
      rate = -0.003 * (1.0 + min(abs(speed_xy), 2.0))
    else:
      rate = {"lying": 0.005, "sitting": 0.003, "standing": 0.001}.get(posture, 0.0)
    if rate:
      self.apply_mood_update(energy_delta=rate * dt)
