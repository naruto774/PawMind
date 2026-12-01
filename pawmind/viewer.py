"""Viser 3D interactive viewer for PawMind (Local Qwen Brain + 3D Speech Bubble & Landmarks)."""

from __future__ import annotations

import html
import math
import time
from collections import deque
from dataclasses import replace
from typing import Any

import mujoco
from mjviser.conversions import get_body_name

from super_gpc.go2.play import Go2PlayPolicy, Go2ViserViewer

from .brain import PawMindBrain
from .cerebellum import PawMindEnv
from .config import PawMindConfig
from .house import add_house
from .protocol import BrainPlan, ChatEntry, WorldEvent

QUICK_PROMPTS: tuple[tuple[str, str], ...] = (
  ("过来坐好", "过来我这边坐好！"),
  ("去追小球", "快去追那个红色小球，开心扑一下！"),
  ("转圈撒娇", "开心的话原地转一圈然后摇摇屁股撒娇！"),
  ("回窝趴着", "回狗窝里趴下休息一会儿吧"),
  ("起身伸懒腰", "起来伸个大懒腰，活动一下！"),
  ("去食盆看看", "去食盆旁边闻闻有没有好吃的"),
  ("后空翻", "原地表演一个后空翻！"),
  ("打个滚", "在地上打个滚给我看！"),
  ("过来击掌", "过来坐下和我击个掌！"),
)


class PawMindViserViewer(Go2ViserViewer):
  """Viser browser 3D viewer with PawMind LLM Brain chat, 3D speech bubble & landmarks."""

  def __init__(
    self,
    play_env: PawMindEnv,
    policy: Go2PlayPolicy,
    brain: PawMindBrain,
    host: str = "0.0.0.0",
    port: int = 8080,
    frame_rate: float = 50.0,
    house: mujoco.MjModel | None = None,
  ) -> None:
    self.paw_env = play_env
    self.brain = brain
    self._house = house
    self._chat_log: deque[ChatEntry] = deque(maxlen=24)
    self._chat_dirty: bool = True
    self._last_ui_sync: float = 0.0

    # 3D handles
    self._speech_label: Any = None
    self._landmark_handles: dict[str, tuple[Any, Any]] = {}

    # GUI handles populated in setup()
    self._chat_input: Any = None
    self._chat_log_md: Any = None
    self._brain_status_text: Any = None
    self._mind_hud_html: Any = None
    self._events_cb: Any = None

    cfg = brain.config
    welcome = f"本地大脑已就绪：`{cfg.model}`。直接在上方输入指令跟 **{cfg.dog_name}** 对话吧！"
    self._append_chat(ChatEntry(role="system", text=welcome))

    super().__init__(
      play_env=play_env,
      policy=policy,
      host=host,
      port=port,
      frame_rate=frame_rate,
    )

  # ------------------------------------------------------------------
  # Chat & Brain Bridge Helpers
  # ------------------------------------------------------------------

  def _append_chat(self, entry: ChatEntry) -> None:
    self._chat_log.append(entry)
    self._chat_dirty = True

  def _submit_user_text(self, text: str) -> None:
    msg = text.strip()
    if not msg:
      return
    self._append_chat(ChatEntry(role="user", text=msg))
    snap = self.paw_env.snapshot()
    self.brain.submit_user_message(msg, snap)

  def _apply_plan(self, plan: BrainPlan) -> None:
    self.paw_env.enqueue_plan(plan)
    self._append_chat(
      ChatEntry(
        role="dog",
        text=plan.speech,
        thought=plan.thought,
        mood=plan.mood,
        steps_summary=plan.steps_summary(),
        latency_ms=plan.latency_ms,
        error=plan.error,
      )
    )

  def _render_chat_markdown(self) -> str:
    if not self._chat_log:
      return "_还没有对话记录_"
    blocks: list[str] = []
    dog_name = self.brain.config.dog_name or "小爪"
    for entry in reversed(list(self._chat_log)):
      if entry.role == "user":
        blocks.append(f"**🧑 你：** {entry.text}")
      elif entry.role == "dog":
        meta = f" `{entry.latency_ms:.0f}ms`" if entry.latency_ms > 0 else ""
        lines = [f"**🐶 {dog_name}**{meta}：{entry.text}"]
        if entry.thought:
          lines.append(f"> 💭 _{entry.thought}_")
        if entry.steps_summary:
          lines.append(f"> 🐾 动作：`{entry.steps_summary}`")
        if entry.error:
          lines.append(f"> ⚠️ `{entry.error}`")
        blocks.append("\n".join(lines))
      elif entry.role == "event":
        blocks.append(f"**⚡ 体感事件：** {entry.text}")
      else:
        blocks.append(f"**ℹ️ 系统：** {entry.text}")
    return "\n\n---\n\n".join(blocks)

  def _render_mind_hud_html(self) -> str:
    st = self.paw_env.state
    p = self.paw_env.world.personality
    posture = self.paw_env.current_posture()
    energy_pct = int(round(p.energy * 100))
    bond_pct = int(round(p.bond * 100))
    thought = html.escape(self.paw_env.latest_thought[:120])
    speech = html.escape(self.paw_env.latest_speech[:120])
    behavior = html.escape(st.behavior_status)
    return (
      '<div style="font-size:12px;line-height:1.45;padding:6px 8px;'
      'border-radius:6px;background:rgba(30,41,59,0.55);border:1px solid rgba(148,163,184,0.25);">'
      f"<div><strong>{p.mood_emoji} {html.escape(p.name)}</strong> "
      f"| 心情: <code>{html.escape(p.mood)}</code> "
      f"| 姿态: <code>{html.escape(posture)}</code></div>"
      f"<div>⚡ 体力: <b>{energy_pct}%</b> &nbsp;|&nbsp; ❤️ 亲密度: <b>{bond_pct}%</b></div>"
      f'<div style="margin-top:4px;color:#93c5fd;">🐾 {behavior}</div>'
      f'<div style="margin-top:4px;color:#cbd5e1;">💭 {thought}</div>'
      f'<div style="margin-top:2px;color:#fde68a;">💬 「{speech}」</div>'
      "</div>"
    )

  # ------------------------------------------------------------------
  # 3D Scene Visuals (Floating Speech Bubble + Virtual Landmarks)
  # ------------------------------------------------------------------

  def _setup_world_visuals(self) -> None:
    rx, ry = self.paw_env.state.base_xy
    p = self.paw_env.world.personality
    self._speech_label = self._server.scene.add_label(
      "/pawmind/speech_bubble",
      text=f"{p.mood_emoji} {self.paw_env.latest_speech}",
      position=(rx, ry, 0.72),
      anchor="bottom-center",
      depth_test=False,
      font_screen_scale=1.05,
    )
    for lm in self.paw_env.world.list_landmarks():
      self._create_or_update_landmark_visual(lm.id, lm.label, lm.x, lm.y, lm.color)

  def _create_or_update_landmark_visual(
    self,
    lm_id: str,
    label: str,
    x: float,
    y: float,
    color: tuple[int, int, int],
  ) -> None:
    if self._house is not None and lm_id == "door":
      return

    if lm_id in self._landmark_handles:
      mesh_h, lbl_h = self._landmark_handles[lm_id]
      z_obj = 0.12 if lm_id == "ball" else (0.04 if lm_id in ("bed", "bowl") else 0.35)
      z_lbl = 0.36 if lm_id in ("ball", "bed", "bowl") else 0.92
      mesh_h.position = (x, y, z_obj)
      lbl_h.position = (x, y, z_lbl)
      return

    if lm_id == "ball":
      mesh_h = self._server.scene.add_icosphere(
        f"/pawmind/landmarks/{lm_id}/mesh",
        radius=0.12,
        color=color,
        position=(x, y, 0.12),
      )
      z_lbl = 0.36
    elif lm_id == "bed":
      mesh_h = self._server.scene.add_box(
        f"/pawmind/landmarks/{lm_id}/mesh",
        color=color,
        dimensions=(0.85, 0.65, 0.06),
        position=(x, y, 0.03),
      )
      z_lbl = 0.36
    elif lm_id == "bowl":
      mesh_h = self._server.scene.add_cylinder(
        f"/pawmind/landmarks/{lm_id}/mesh",
        radius=0.16,
        height=0.07,
        color=color,
        position=(x, y, 0.035),
      )
      z_lbl = 0.36
    elif lm_id == "owner":
      mesh_h = self._server.scene.add_cylinder(
        f"/pawmind/landmarks/{lm_id}/mesh",
        radius=0.18,
        height=0.70,
        color=color,
        position=(x, y, 0.35),
      )
      z_lbl = 0.92
    else:
      mesh_h = self._server.scene.add_box(
        f"/pawmind/landmarks/{lm_id}/mesh",
        color=color,
        dimensions=(0.14, 0.90, 0.70),
        position=(x, y, 0.35),
      )
      z_lbl = 0.92

    icon_map = {"owner": "🧑", "ball": "🔴", "bed": "🛏️", "bowl": "🥣", "door": "🚪"}
    lbl_h = self._server.scene.add_label(
      f"/pawmind/landmarks/{lm_id}/label",
      text=f"{icon_map.get(lm_id, '📍')} {label}",
      position=(x, y, z_lbl),
      anchor="bottom-center",
      depth_test=False,
      font_screen_scale=0.9,
    )
    self._landmark_handles[lm_id] = (mesh_h, lbl_h)

  def _sync_pawmind_runtime(self) -> None:
    for plan in self.brain.poll_completed_plans():
      self._apply_plan(plan)

    for ev in self.paw_env.poll_events():
      self._append_chat(ChatEntry(role="event", text=ev.summary))
      snap = self.paw_env.snapshot()
      self.brain.submit_world_event(ev, snap)

    if self._speech_label is not None:
      rx, ry = self.paw_env.state.base_xy
      bz = max(0.20, self.paw_env.state.base_height)
      self._speech_label.position = (rx, ry, bz + 0.42)
      p = self.paw_env.world.personality
      if self.brain.is_thinking:
        self._speech_label.text = "🤔 正在动脑筋..."
      else:
        speech = self.paw_env.latest_speech
        if len(speech) > 42:
          speech = speech[:41] + "…"
        self._speech_label.text = f"{p.mood_emoji} {speech}"

    now = time.time()
    if now - self._last_ui_sync < 0.20 and not self._chat_dirty:
      return
    self._last_ui_sync = now

    if self._brain_status_text is not None:
      self._brain_status_text.value = self.brain.last_status

    if self._mind_hud_html is not None:
      self._mind_hud_html.content = self._render_mind_hud_html()

    if self._chat_dirty and self._chat_log_md is not None:
      self._chat_log_md.content = self._render_chat_markdown()
      self._chat_dirty = False

    for lm in self.paw_env.world.list_landmarks():
      self._create_or_update_landmark_visual(lm.id, lm.label, lm.x, lm.y, lm.color)

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    self._sync_pawmind_runtime()

  # ------------------------------------------------------------------
  # Viser Sidebar GUI Setup
  # ------------------------------------------------------------------

  def setup(self) -> None:
    if self._house is not None:
      # MJLab applies its viewer pose when a new browser client connects.
      self.cfg = replace(
        self.cfg, distance=1.65 * self._house.stat.extent, azimuth=120, elevation=64
      )
    super().setup()
    if self._house is not None:
      add_house(self._server, self._house)
      model = self.paw_env.unwrapped.sim.mj_model
      for i in range(model.ngeom):
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE:
          continue
        geom = model.geom(i)
        body_name = get_body_name(model, int(model.geom_bodyid[i]))
        grid = self._server.scene.get_handle_by_name(f"/fixed_bodies/{body_name}/{geom.name}")
        if grid is not None:
          grid.visible = False
    self._setup_world_visuals()
    cfg = self.brain.config

    # 1) Primary Folder: Chat & Mind
    with self._server.gui.add_folder("🐶 PawMind 对话大脑", expand_by_default=True):
      self._mind_hud_html = self._server.gui.add_html(self._render_mind_hud_html())
      self._brain_status_text = self._server.gui.add_text(
        "大脑状态", initial_value=self.brain.last_status, disabled=True
      )
      self._chat_input = self._server.gui.add_text(
        "对狗子说",
        initial_value="",
        hint="输入自然语言，例如：过来坐好 / 去追红色小球 / 开心转一圈",
      )
      send_row = self._server.gui.add_button_group(
        "指令操作", options=["发送给狗子", "打断停下", "清空记忆"]
      )

      @send_row.on_click
      def _(event) -> None:
        val = event.target.value
        if val == "发送给狗子":
          txt = self._chat_input.value
          if txt.strip():
            self._chat_input.value = ""
            self._submit_user_text(txt)
        elif val == "打断停下":
          self.paw_env.interrupt_all("用户点击打断")
          self._append_chat(ChatEntry(role="system", text="已打断当前动作，小狗停下等待。"))
        elif val == "清空记忆":
          self.brain.clear_history()
          self._chat_log.clear()
          self._append_chat(ChatEntry(role="system", text="已清空对话记忆，重新开始吧！"))

      q_map = {lbl: prompt for lbl, prompt in QUICK_PROMPTS}
      q_row1 = self._server.gui.add_button_group(
        "快捷指令", options=[lbl for lbl, _ in QUICK_PROMPTS[:3]]
      )
      q_row2 = self._server.gui.add_button_group(
        "更多指令", options=[lbl for lbl, _ in QUICK_PROMPTS[3:6]]
      )

      q_row3 = self._server.gui.add_button_group(
        "新招式", options=[lbl for lbl, _ in QUICK_PROMPTS[6:]]
      )

      def _on_quick(event) -> None:
        prompt = q_map.get(event.target.value)
        if prompt:
          self._submit_user_text(prompt)

      q_row1.on_click(_on_quick)
      q_row2.on_click(_on_quick)
      q_row3.on_click(_on_quick)

      self._chat_log_md = self._server.gui.add_markdown(self._render_chat_markdown())

    # 2) Interactive World & Props Folder
    with self._server.gui.add_folder("🎾 互动道具与场景", expand_by_default=True):
      world_btns = self._server.gui.add_button_group(
        "道具互动", options=["扔出小球", "主人走到前方", "轻轻推一下"]
      )
      self._events_cb = self._server.gui.add_checkbox(
        "被推/跌倒自动触发大脑反应", initial_value=bool(cfg.react_to_events)
      )

      @self._events_cb.on_update
      def _(_) -> None:
        cur = self.brain.config
        self.brain.update_config(
          PawMindConfig(**{**cur.to_dict(), "react_to_events": bool(self._events_cb.value)})
        )

      @world_btns.on_click
      def _(event) -> None:
        val = event.target.value
        st = self.paw_env.state
        if val == "扔出小球":
          lm = self.paw_env.world.throw_ball(st.base_xy, st.base_yaw)
          self._create_or_update_landmark_visual(lm.id, lm.label, lm.x, lm.y, lm.color)
          ev = WorldEvent(
            kind="BALL_THROWN",
            summary=f"主人把红色小球扔到了 ({lm.x:+.1f}, {lm.y:+.1f})！",
            intensity=1.0,
          )
          self.paw_env.world.record_event(ev)
          self._append_chat(ChatEntry(role="event", text=ev.summary))
          self.brain.submit_world_event(ev, self.paw_env.snapshot())
        elif val == "主人走到前方":
          lm = self.paw_env.world.move_owner_in_front(st.base_xy, st.base_yaw, dist=2.0)
          self._create_or_update_landmark_visual(lm.id, lm.label, lm.x, lm.y, lm.color)
          self._append_chat(
            ChatEntry(role="system", text=f"主人已移动到 ({lm.x:+.1f}, {lm.y:+.1f})。")
          )
        elif val == "轻轻推一下":
          angle = st.base_yaw + math.pi / 2.0
          mag = float(st.push_impulse)
          self.paw_env.apply_push(math.cos(angle) * mag, math.sin(angle) * mag)
