"""PawMind's asynchronous relay planner and its local command vocabulary."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from queue import SimpleQueue
from typing import Any
from urllib.parse import urlparse

import httpx

from .config import PawMindConfig
from .protocol import (
  EMOTE_DESCRIPTIONS,
  MOOD_EMOJIS,
  VALID_EMOTES,
  VALID_SKILL_KINDS,
  BrainPlan,
  DogStateSnapshot,
  SkillStep,
  WorldEvent,
)
from .world import canonical_landmark_id

_EMOTE_ALIASES = {
  "sit_highfive": "highfive",
  "forage_walk": "sniff_walk",
  "forage_turn": "sniff_turn",
  "roll": "roll_over",
  "flip": "backflip",
  "shake": "shake_fur",
  "spin": "spin_trick",
}

_LIMITS = {
  "speed": (0.35, 1.35),
  "vx": (-0.5, 1.3),
  "vy": (-0.6, 0.6),
  "duration_s": (0.2, 15.0),
  "turns": (0.5, 3.0),
  "stop_distance": (0.2, 1.2),
  "yaw_delta_deg": (-180.0, 180.0),
}
_NUMERIC_FIELDS = {
  "walk_to": ("x", "y", "speed"),
  "walk_to_landmark": ("speed", "stop_distance"),
  "move_relative": ("vx", "vy", "duration_s", "yaw_delta_deg"),
  "face": ("yaw_delta_deg",),
  "spin": ("turns",),
  **{kind: ("duration_s",) for kind in ("sit_hold", "lie_hold", "free_roam", "wait")},
}


def _string(value: Any) -> str:
  return value.strip() if isinstance(value, str) else ""


def _sanitize_step(raw: Any, snapshot: DogStateSnapshot | None) -> SkillStep | None:
  if not isinstance(raw, dict):
    return None
  kind = _string(raw.get("kind")).lower()
  # Small local models sometimes put an action ID in kind. Only normalize the
  # command vocabulary; recovery IDs must never become executable LLM skills.
  action_name = _EMOTE_ALIASES.get(kind, kind)
  if kind not in VALID_SKILL_KINDS and action_name in VALID_EMOTES:
    raw = {**raw, "name": action_name}
    kind = "emote"
  if kind not in VALID_SKILL_KINDS:
    return None
  step = SkillStep(kind=kind)
  for key in _NUMERIC_FIELDS.get(kind, ()):
    value = raw.get(key)
    if value is None:
      continue
    try:
      number = float(value)
    except (TypeError, ValueError, OverflowError):
      return None
    if isinstance(value, bool) or not math.isfinite(number):
      return None
    if key in ("x", "y"):
      low, high = -12.0, 12.0
      if snapshot is not None:
        origin = snapshot.base_xy[0 if key == "x" else 1]
        low, high = max(low, origin - 8.0), min(high, origin + 8.0)
        if low > high:
          return None
    else:
      low, high = _LIMITS[key]
    setattr(step, key, max(low, min(high, number)))
  if kind == "walk_to" and (step.x is None or step.y is None):
    return None
  if kind in ("walk_to_landmark", "face"):
    raw_target = raw.get("target") if raw.get("target") is not None else raw.get("landmark")
    step.target = canonical_landmark_id(raw_target)
    if step.target is None and (kind == "walk_to_landmark" or step.yaw_delta_deg is None):
      return None
  if kind == "emote":
    raw_emote = raw.get("name") if raw.get("name") is not None else raw.get("emote")
    name = _string(raw_emote).lower()
    step.name = _EMOTE_ALIASES.get(name, name)
    if step.name not in VALID_EMOTES:
      return None
  if kind == "spin":
    step.direction = "right" if _string(raw.get("direction")).lower() in ("right", "右") else "left"
  return step


def parse_plan_json(
  raw_text: str,
  snapshot: DogStateSnapshot | None = None,
  *,
  generation: int = 0,
  source: str = "llm",
) -> BrainPlan:
  """Decode the first plan object, ignoring relay reasoning, fences and trailing commentary."""
  clean = re.sub(r"<think\b[^>]*>.*?(?:</think>|$)", "", raw_text, flags=re.I | re.S)
  start = clean.find("{")
  if start < 0:
    raise ValueError("模型回复里没有 JSON 计划")
  data, _ = json.JSONDecoder().raw_decode(clean[start:])
  if not isinstance(data, dict) or not ("speech" in data or "steps" in data):
    raise ValueError("JSON 计划缺少 speech 或 steps")
  steps = []
  raw_steps = data.get("steps", [])
  if not isinstance(raw_steps, list):
    raise ValueError("steps 应为列表")
  for raw in raw_steps:
    step = _sanitize_step(raw, snapshot)
    if step is not None:
      steps.append(step)
      if len(steps) == 6:
        break
  mood = _string(data.get("mood")).lower()
  return BrainPlan(
    speech=_string(data.get("speech")),
    thought=_string(data.get("thought")),
    mood=mood if mood in MOOD_EMOJIS else "calm",
    interrupt=data.get("interrupt", True) is True,
    steps=steps,
    raw_text=raw_text,
    generation=generation,
    source=source,
  )


def build_offline_plan(
  text: str, snapshot: DogStateSnapshot | None = None, *, generation: int = 0
) -> BrainPlan:
  """Handle familiar cues locally, including the viewer's six quick commands."""
  cue = text.strip().casefold()
  steps = []
  mood = snapshot.mood if snapshot is not None else "happy"
  if re.search(r"停下|停住|别动|不要动|^停[！!。]?$|\bstop\b", cue):
    steps = [SkillStep("stop")]
    speech = "好，我停在这里。"
  elif re.search(r"不要|别|不许|不想", cue):
    speech = "汪，我听着呢。"
  elif re.search(r"过来|来我|\bcome\b", cue):
    steps = [
      SkillStep("walk_to_landmark", target="owner", stop_distance=0.65),
      SkillStep("face", target="owner"),
    ]
    if re.search(r"击.*掌|握手", cue):
      steps.append(SkillStep("emote", name="highfive"))
    elif "坐" in cue or "sit" in cue:
      steps.append(SkillStep("sit_hold"))
    speech, mood = "来啦！我到你跟前陪你。", "affectionate"
  elif re.search(r"追.*球|捡.*球|\bfetch\b", cue):
    steps = [
      SkillStep("walk_to_landmark", target="ball", stop_distance=0.35),
      SkillStep("emote", name="play_jump"),
    ]
    speech, mood = "看见小球啦，我去追！", "excited"
  elif re.search(r"回.*窝|去.*窝", cue):
    steps = [SkillStep("walk_to_landmark", target="bed", stop_distance=0.25), SkillStep("lie_hold")]
    speech, mood = "我回窝里趴好啦。", "sleepy"
  elif re.search(r"去.*(?:食盆|饭盆|碗)", cue):
    steps = [SkillStep("walk_to_landmark", target="bowl"), SkillStep("face", target="bowl")]
    if re.search(r"闻|嗅", cue):
      steps.append(SkillStep("emote", name="sniff_turn"))
    speech, mood = "我去看看碗里有什么。", "curious"
  elif re.search(r"空翻|打.*滚|击.*掌|握手|抖.*毛|蹭.*鼻|蹦.*跳|闻|嗅探", cue):
    for pattern, name in (
      (r"空翻", "backflip"),
      (r"打.*滚", "roll_over"),
      (r"击.*掌|握手", "highfive"),
      (r"抖.*毛", "shake_fur"),
      (r"蹭.*鼻", "touch_nose"),
      (r"蹦.*跳", "hop"),
      (r"边走|走着", "sniff_walk"),
      (r"闻|嗅探", "sniff_turn"),
    ):
      if re.search(pattern, cue):
        steps = [SkillStep("emote", name=name)]
        break
    speech, mood = "看我的！", "playful"
  elif re.search(r"转.*圈|\bspin\b", cue):
    steps = [
      SkillStep("spin", turns=1.0, direction="right" if "右" in cue else "left"),
      SkillStep("emote", name="hip_swing"),
    ]
    speech, mood = "看我转个圈，再摇摇屁股！", "playful"
  elif re.search(r"伸.*懒腰|\bstretch\b", cue):
    if "起来" in cue or "起身" in cue:
      steps.append(SkillStep("stand_up"))
    steps.append(SkillStep("emote", name="stretch"))
    speech, mood = "前爪伸远一点，舒服！", "calm"
  elif re.search(r"坐下|坐好|\bsit\b", cue):
    steps, speech = [SkillStep("sit_hold")], "我坐好啦，等你！"
  elif re.search(r"趴下|趴着|躺下|\blie\b", cue):
    steps, speech = [SkillStep("lie_hold")], "我趴下来陪你。"
  elif re.search(r"站起来|站起|起身|起来|站好|\bstand\b", cue):
    steps, speech = [SkillStep("stand_up")], "我起来啦！"
  else:
    speech = "汪！我会坐下、趴下、过来和追球，你可以试试。"
  return BrainPlan(
    speech=speech + " 想和我多聊聊的话，请在右侧栏填好中转站 URL 和 API Key。",
    mood=mood,
    steps=steps,
    interrupt=bool(steps),
    source="offline",
    generation=generation,
  )


_SKILL_PROMPT = (
  "你是一只活在 3D 物理世界里的机器小狗的大脑（小脑负责 50Hz 平衡与步态）"
  "。用第一人称小狗口吻简短回应（speech 不超过 12 字，跟随主人语言），不"
  "要自称 AI；听懂潜台词和情绪，用动作+台词表达。\n"
  "\n"
  "【输入】每条消息开头给出你此刻状态（base_xy 米、base_yaw 弧度、"
  "posture、energy/bond 0~1）和地标 owner主人/ball"
  "小球/bed窝/bowl食盆/door门（dist_m 距离，bearing_d"
  "eg 正左负右）。去地标优先用 walk_to_landmark，不要手算坐标。"
  "\n"
  "\n"
  "【技能 steps（每项必含 kind，不要自造字段）】\n"
  "walk_to_landmark{target,speed?,stop_dist"
  "ance?}（找主人0.65，追球0.35，进窝0.25）；walk_to{x,"
  "y,speed?}；move_relative{vx,vy,duration_s"
  ",yaw_delta_deg?}（vx前正，vy左正）；face{target}"
  "或{yaw_delta_deg}；spin{turns,direction:le"
  "ft|right}；emote{name}；sit_hold{duration_"
  "s?}；lie_hold{duration_s?}（省略 duration_s="
  "一直保持直到下条指令；坐下/趴下用它们，不用 emote:sit）；stand_"
  "up；free_roam{duration_s}；wait{duration_s"
  "}；stop。起身/站起来/伸懒腰用 stand_up 或 stretch，绝不"
  "要 sit_hold。\n"
  "\n"
  "【行为准则】\n"
  "- 需要时串联 2–4 步（最多 6 步）；闲聊返回 steps:[] 且 in"
  "terrupt:false；“停下/别动”用 stop。\n"
  "- 被夸/开心：spin、hip_swing、play_jump。被训斥或心虚："
  "慢走(speed 0.5)、head_swing、sit_hold。energy"
  "<0.3：放慢、撒娇、stretch、lie_hold。\n"
  "- 空翻 backflip；打滚 roll_over；击掌/握手 highfiv"
  "e（过来击掌先走向 owner）；蹦跳 hop；抖毛 shake_fur；蹭鼻子"
  " touch_nose；边走边闻 sniff_walk；原地闻 sniff_tu"
  "rn。去食盆闻先走向 bowl 再 sniff_turn。均用 emote{na"
  "me}。\n"
  "- 事件：PUSHED 抗议并 face owner；FALLEN 只说话 st"
  "eps:[] interrupt:false；RECOVERED 报平安+str"
  "etch；BALL_THROWN 体力够就追球+play_jump。\n"
  "\n"
  "【输出】只输出一个 JSON 对象，不要 thought 字段，不要多余文字：\n"
  '{"speech":"来啦！","mood":"happy","interrup'
  't":true,"steps":[{"kind":"walk_to_landma'
  'rk","target":"owner","stop_distance":0.6'
  '5},{"kind":"face","target":"owner"},{"ki'
  'nd":"sit_hold"}]}\n'
  '{"speech":"汪！","mood":"excited","interru'
  'pt":true,"steps":[{"kind":"walk_to_landm'
  'ark","target":"ball","stop_distance":0.3'
  '5},{"kind":"emote","name":"play_jump"}]}'
  "\n"
  '{"speech":"谢谢你！","mood":"affectionate","'
  'interrupt":false,"steps":[]}'
)


def _compact_snapshot(snapshot: DogStateSnapshot) -> dict[str, Any]:
  """Round float noise in live telemetry so the LLM reads spatial cues cleanly."""
  data = asdict(snapshot)
  data["base_xy"] = [round(float(v), 2) for v in snapshot.base_xy]
  data["base_yaw"] = round(float(snapshot.base_yaw), 2)
  data["base_height"] = round(float(snapshot.base_height), 2)
  data["uprightness"] = round(float(snapshot.uprightness), 2)
  data["speed_xy"] = round(float(snapshot.speed_xy), 2)
  data["energy"] = round(float(snapshot.energy), 2)
  data["bond"] = round(float(snapshot.bond), 2)
  data.pop("timestamp", None)
  compact_lms = []
  for lm in snapshot.landmarks:
    compact_lms.append(
      {
        "id": lm.get("id"),
        "label": lm.get("label"),
        "x": round(float(lm.get("x", 0.0)), 2),
        "y": round(float(lm.get("y", 0.0)), 2),
        "dist_m": round(float(lm.get("dist_m", 0.0)), 2),
        "bearing_deg": round(float(lm.get("bearing_deg", 0.0)), 1),
        "direction_zh": lm.get("direction_zh", ""),
      }
    )
  data["landmarks"] = compact_lms
  return data


@dataclass
class _Request:
  generation: int
  text: str
  snapshot: DogStateSnapshot
  cfg: PawMindConfig
  event: bool
  history_epoch: int


def _host_matches_no_proxy(host: str, no_proxy: str) -> bool:
  if not host or not no_proxy:
    return False
  h = host.lower()
  for raw in no_proxy.split(","):
    pat = raw.strip().lower()
    if not pat:
      continue
    if pat == "*":
      return True
    pat_host = pat.split(":", 1)[0].lstrip(".")
    if h == pat_host or h.endswith("." + pat_host):
      return True
  return False


def _make_http_client(url: str, timeout_s: float, headers: dict[str, str]) -> httpx.Client:
  """Build an httpx.Client resilient to desktop `ALL_PROXY=socks://...` env vars.

  Ubuntu/GNOME with Clash/Mihomo commonly exports `all_proxy=socks://127.0.0.1:7897/`,
  which causes `httpx.Client(trust_env=True)` to fail immediately with
  `Unknown scheme for proxy URL` (and `socksio` is not installed by default).
  Prefer explicit `HTTP(S)_PROXY` (http/https scheme) with `trust_env=False`, or
  rewrite `socks://` -> `socks5://` when `socksio` is available, else connect directly.
  """
  parsed = urlparse(url)
  host = (parsed.hostname or "").lower()
  if host in ("127.0.0.1", "localhost", "::1"):
    return httpx.Client(timeout=timeout_s, headers=headers, trust_env=False)

  no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
  if _host_matches_no_proxy(host, no_proxy):
    return httpx.Client(timeout=timeout_s, headers=headers, trust_env=False)

  if parsed.scheme == "https":
    candidates = (
      "HTTPS_PROXY",
      "https_proxy",
      "HTTP_PROXY",
      "http_proxy",
      "ALL_PROXY",
      "all_proxy",
    )
  else:
    candidates = (
      "HTTP_PROXY",
      "http_proxy",
      "HTTPS_PROXY",
      "https_proxy",
      "ALL_PROXY",
      "all_proxy",
    )

  has_socksio = importlib.util.find_spec("socksio") is not None
  chosen_proxy: str | None = None
  for env_key in candidates:
    val = (os.environ.get(env_key) or "").strip()
    if not val:
      continue
    low = val.lower()
    if low.startswith(("http://", "https://")):
      chosen_proxy = val
      break
    if low.startswith(("socks://", "socks5://", "socks5h://")):
      if has_socksio:
        chosen_proxy = "socks5://" + val[len("socks://") :] if low.startswith("socks://") else val
        break
      # Skip unsupported socks proxy when socksio is absent; keep scanning or fall back to direct.
      continue

  return httpx.Client(timeout=timeout_s, headers=headers, proxy=chosen_proxy, trust_env=False)


class PawMindBrain:
  def __init__(self, config: PawMindConfig) -> None:
    self._lock = threading.RLock()
    self._config = replace(config)
    self._generation = 0
    self._history_epoch = 0
    self._history: deque[tuple[str, str]] = deque(maxlen=max(0, config.history_turns))
    self._requests: SimpleQueue[_Request | None] = SimpleQueue()
    self._completed: deque[BrainPlan] = deque()
    self._busy = False
    self._closed = False
    self._status = "准备好了" if config.is_configured else "离线指令可用"
    self._last_event = -math.inf
    self._no_format: set[tuple[str, str]] = set()
    self._worker = threading.Thread(target=self._work, name="PawMindBrain", daemon=True)
    self._worker.start()
    self.warm_up()

  @property
  def config(self) -> PawMindConfig:
    with self._lock:
      return replace(self._config)

  @property
  def is_thinking(self) -> bool:
    with self._lock:
      return self._busy

  @property
  def last_status(self) -> str:
    with self._lock:
      return self._status

  def update_config(self, cfg: PawMindConfig) -> None:
    with self._lock:
      self._config = replace(cfg)
      self._history = deque(self._history, maxlen=max(0, cfg.history_turns))
      if not self._busy:
        self._status = "准备好了" if cfg.is_configured else "离线指令可用"

  def clear_history(self) -> None:
    with self._lock:
      self._history.clear()
      self._history_epoch += 1

  def submit_user_message(self, text: str, snapshot: DogStateSnapshot) -> int:
    with self._lock:
      if self._closed:
        raise RuntimeError("PawMindBrain 已关闭")
      self._generation += 1
      self._busy = self._config.is_configured
      if self._busy:
        self._enqueue(text, snapshot, event=False)
      else:
        plan = build_offline_plan(text, snapshot, generation=self._generation)
        self._completed.append(plan)
        self._remember(text, plan)
        self._status = "离线指令可用"
      return self._generation

  def _enqueue(self, text: str, snapshot: DogStateSnapshot, *, event: bool) -> None:
    self._busy = True
    self._status = "正在思考…"
    self._requests.put(
      _Request(self._generation, text, snapshot, self._config, event, self._history_epoch)
    )

  def submit_world_event(self, event: WorldEvent, snapshot: DogStateSnapshot) -> int | None:
    with self._lock:
      now = time.monotonic()
      if (
        self._closed
        or self._busy
        or not self._config.is_configured
        or not self._config.react_to_events
        or now - self._last_event < self._config.event_cooldown_s
      ):
        return None
      self._last_event = now
      text = f"身体事件 {event.kind}（强度 {event.intensity:g}）：{event.summary}。请自然地反应。"
      self._enqueue(text, snapshot, event=True)
      return self._generation

  def poll_completed_plans(self) -> list[BrainPlan]:
    with self._lock:
      plans = [p for p in self._completed if p.generation == self._generation]
      self._completed.clear()
      return plans

  def _remember(self, text: str, plan: BrainPlan) -> None:
    self._history.append(
      (
        text,
        json.dumps(
          {
            "speech": plan.speech[:60],
            "mood": plan.mood,
            "steps": [x.to_dict() for x in plan.steps],
          },
          ensure_ascii=False,
          separators=(",", ":"),
        ),
      )
    )

  def _messages(self, req: _Request) -> list[dict[str, str]]:
    cfg = req.cfg
    persona = (
      f"你叫「{cfg.dog_name}」，是主人身边的 Unitree Go2 机器小狗。"
      f"你的性格设定：{cfg.persona_hint}。"
    )
    # Keep system message 100% static across turns so Ollama / cloud KV prompt caches hit!
    system = "\n\n".join(
      (
        persona,
        _SKILL_PROMPT,
        "可用心情 mood（必须从中选一）：" + " | ".join(MOOD_EMOJIS),
        "可用 emote.name 表情列表：\n" + json.dumps(EMOTE_DESCRIPTIONS, ensure_ascii=False),
      )
    )
    messages = [{"role": "system", "content": system}]
    with self._lock:
      for user, reply in self._history:
        messages.extend(
          ({"role": "user", "content": user}, {"role": "assistant", "content": reply})
        )
    live_state = json.dumps(_compact_snapshot(req.snapshot), ensure_ascii=False)
    messages.append(
      {
        "role": "user",
        "content": f"[此刻身体与环境状态]\n{live_state}\n\n[主人说 / 事件]\n{req.text}",
      }
    )
    return messages

  def _chat(
    self,
    cfg: PawMindConfig,
    messages: list[dict[str, str]],
    *,
    ping: bool = False,
    force_json_format: bool = False,
  ) -> str:
    model = cfg.model.strip()
    key = (cfg.completions_url, model)
    openai_reasoner = re.search(r"(?:^|/)(?:o1|o3)(?:-|$)", model.lower())
    reasoning = bool(openai_reasoner) or "deepseek-reasoner" in model.lower()
    body: dict[str, Any] = {"model": model, "messages": messages}
    budget = min(64, cfg.max_tokens) if ping and not reasoning else cfg.max_tokens
    body["max_completion_tokens" if openai_reasoner else "max_tokens"] = budget
    if not reasoning:
      body["temperature"] = cfg.temperature
    with self._lock:
      # Local Ollama GBNF JSON grammar over 152k Qwen vocab adds ~900ms CPU overhead per call;
      # skip it on local endpoints by default and only force it as a fallback if JSON parse fails.
      skip_local_grammar = cfg.is_local_endpoint and not force_json_format
      use_format = not reasoning and not skip_local_grammar and key not in self._no_format
    if use_format:
      body["response_format"] = {"type": "json_object"}
    api_key = cfg.api_key.strip()
    if (
      cfg.is_local_endpoint
      and "/api/" not in cfg.base_url
      and cfg.base_url.rstrip("/").endswith("/v1")
    ):
      return self._chat_ollama_native(cfg, messages, ping=ping, force_json_format=force_json_format)
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    with _make_http_client(cfg.completions_url, cfg.timeout_s, headers) as client:
      resp = client.post(cfg.completions_url, json=body)
      if use_format and resp.status_code in (400, 422):
        # Some relays return a generic bad-request error without naming the field.
        del body["response_format"]
        resp = client.post(cfg.completions_url, json=body)
        if resp.is_success:
          with self._lock:
            self._no_format.add(key)
      if not resp.is_success:
        detail = resp.text.replace(api_key, "***") if api_key else resp.text
        raise ValueError(f"HTTP {resp.status_code} {detail[:240]}")
      data = resp.json()
      try:
        content = data["choices"][0]["message"]["content"]
      except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("中转站响应缺少 choices[0].message.content") from exc
      if not isinstance(content, str) or not content.strip():
        raise ValueError("中转站返回了空回复")
      return content

  def _chat_ollama_native(
    self,
    cfg: PawMindConfig,
    messages: list[dict[str, str]],
    *,
    ping: bool = False,
    force_json_format: bool = False,
  ) -> str:
    """Resident Ollama /api/chat: pinned in VRAM (keep_alive=-1), fixed ctx, bounded output."""
    url = cfg.base_url.strip().rstrip("/")[: -len("/v1")] + "/api/chat"
    body: dict[str, Any] = {
      "model": cfg.model.strip(),
      "messages": messages,
      "stream": False,
      "keep_alive": -1,
      "options": {
        "temperature": cfg.temperature,
        "num_ctx": 4096,
        "num_predict": 48 if ping else min(cfg.max_tokens, 200),
      },
    }
    if force_json_format:
      body["format"] = "json"
    with _make_http_client(url, cfg.timeout_s, {}) as client:
      resp = client.post(url, json=body)
      if not resp.is_success:
        raise ValueError(f"HTTP {resp.status_code} {resp.text[:240]}")
      content = (resp.json().get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
      raise ValueError("Ollama 返回了空回复")
    return content

  def warm_up(self) -> None:
    """Preload the model and prime the static system-prompt KV cache in the background."""
    cfg = self.config
    if not cfg.is_configured or not cfg.is_local_endpoint:
      return

    def _run() -> None:
      try:
        snap = DogStateSnapshot()
        req = _Request(0, "你好", snap, cfg, False, 0)
        self._chat(cfg, self._messages(req))
        with self._lock:
          if not self._busy:
            self._status = "本地模型已预热"
      except Exception:
        pass

    threading.Thread(target=_run, name="PawMindWarmup", daemon=True).start()

  def _work(self) -> None:
    while (req := self._requests.get()) is not None:
      with self._lock:
        if self._closed:
          return
        if req.generation != self._generation:
          continue
      start = time.monotonic()
      try:
        msgs = self._messages(req)
        raw = self._chat(req.cfg, msgs)
        try:
          plan = parse_plan_json(
            raw, req.snapshot, source="event" if req.event else "llm", generation=req.generation
          )
        except ValueError:
          if req.cfg.is_local_endpoint:
            raw = self._chat(req.cfg, msgs, force_json_format=True)
            plan = parse_plan_json(
              raw, req.snapshot, source="event" if req.event else "llm", generation=req.generation
            )
          else:
            raise
      except Exception as exc:
        plan = BrainPlan(
          speech="汪，我没听清这次回复。",
          interrupt=False,
          mood=req.snapshot.mood,
          error=str(exc),
          source="system",
          generation=req.generation,
        )
      plan.latency_ms = (time.monotonic() - start) * 1000.0
      with self._lock:
        if self._closed:
          return
        if req.generation != self._generation:
          continue
        self._completed.append(plan)
        self._busy = False
        self._status = (
          f"请求失败：{plan.error}" if plan.error else f"已回应 ({plan.latency_ms:.0f} ms)"
        )
        if not (req.event or plan.error) and req.history_epoch == self._history_epoch:
          self._remember(req.text, plan)

  def test_connection(self, cfg: PawMindConfig | None = None) -> tuple[bool, str]:
    cfg = cfg if cfg is not None else self.config
    if not cfg.is_configured:
      return False, "连接失败: 请填写中转站 URL、API Key 和模型名称"
    start = time.monotonic()
    try:
      self._chat(cfg, [{"role": "user", "content": 'Reply with JSON {"ok":true}.'}], ping=True)
    except Exception as exc:
      return False, f"连接失败: {exc}"
    return True, f"连接成功 ({(time.monotonic() - start) * 1000:.0f} ms) {cfg.model}"

  def close(self) -> None:
    with self._lock:
      if self._closed:
        return
      self._closed = True
      self._busy = False
      self._status = "已关闭"
      self._completed.clear()
      self._requests.put(None)
    self._worker.join(timeout=0.5)
