"""Offscreen MuJoCo EGL renderer & evaluator for Go2 Stage 1, Stage 2 and Stage 3."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2 import env as E
from super_gpc.go2 import mdp as M
from super_gpc.go2.stage2 import Go2Stage2Cfg, load_go2_teacher
from super_gpc.go2.stage3 import Go2SteeringCfg, Go2SteeringEnv, load_go2_prior
from super_gpc.rl import prior as P
from super_gpc.rl.cola import ColaPolicy
from super_gpc.rl.networks import FSQ_HALF_LEVELS, Tracker
from super_gpc.tasks.steering.mdp import rotate_xy, yaw_wxyz


def _build_render_model() -> mujoco.MjModel:
  """Compile a clean standalone Go2 + checkered floor MuJoCo model for rendering."""
  spec = go2.get_spec()
  spec.add_texture(
    name="grid_tex",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=[0.18, 0.22, 0.28],
    rgb2=[0.26, 0.30, 0.36],
    width=512,
    height=512,
  )
  mat = spec.add_material(name="grid_mat", texrepeat=[20.0, 20.0], reflectance=0.1)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
  spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 0.05],
    material="grid_mat",
  )
  spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
  return spec.compile()


def _write_mp4(frames: list[np.ndarray], output: Path, fps: int = 50) -> None:
  output.parent.mkdir(parents=True, exist_ok=True)
  h, w = frames[0].shape[:2]
  cmd = [
    "ffmpeg",
    "-y",
    "-f",
    "rawvideo",
    "-vcodec",
    "rawvideo",
    "-s",
    f"{w}x{h}",
    "-pix_fmt",
    "rgb24",
    "-r",
    str(fps),
    "-i",
    "-",
    "-an",
    "-vcodec",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-crf",
    "20",
    str(output),
  ]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
  assert proc.stdin is not None
  for f in frames:
    proc.stdin.write(np.ascontiguousarray(f).tobytes())
  proc.stdin.close()
  ret = proc.wait()
  if ret != 0:
    raise RuntimeError(f"ffmpeg failed with exit code {ret} writing {output}")


def _render_qpos_sequence(
  qpos_seq: np.ndarray,
  output: Path,
  ref_seq: np.ndarray | None = None,
  width: int = 640,
  height: int = 480,
  fps: int = 50,
) -> None:
  """Render policy qpos (T, 19) to MP4; if ``ref_seq`` is given, render side-by-side."""
  model = _build_render_model()
  data = mujoco.MjData(model)
  joint_adrs = [model.jnt_qposadr[model.joint(n).id] for n in go2.JOINT_NAMES]

  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = model.body("base").id
  cam.distance = 1.65
  cam.elevation = -20.0
  cam.azimuth = 135.0

  renderer = mujoco.Renderer(model, height=height, width=width)
  frames: list[np.ndarray] = []
  try:
    for t in range(len(qpos_seq)):
      data.qpos[:7] = qpos_seq[t, :7]
      data.qpos[joint_adrs] = qpos_seq[t, 7:19]
      mujoco.mj_forward(model, data)
      renderer.update_scene(data, camera=cam)
      img = renderer.render().copy()
      if ref_seq is not None:
        r_idx = min(t, len(ref_seq) - 1)
        data.qpos[:7] = ref_seq[r_idx, :7]
        data.qpos[joint_adrs] = ref_seq[r_idx, 7:19]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        ref_img = renderer.render().copy()
        img = np.concatenate([img, ref_img], axis=1)
      frames.append(img)
  finally:
    renderer.close()
  _write_mp4(frames, output, fps=fps)


@torch.no_grad()
def eval_and_render_stage1(
  ckpt: Path,
  motions: Path,
  output_mp4: Path,
  clip_name: str | None = None,
  device: str = "cuda:0",
) -> dict:
  tracker, info = load_go2_teacher(ckpt)
  tracker = tracker.to(device).eval()
  lib = M.Go2MotionLibrary(motions, device, clip_names=[clip_name] if clip_name else None)
  clip_idx = 0
  name = lib.clips[clip_idx]["name"]
  n_frames = int(lib.lengths[clip_idx].item())
  kin, kin_base = M.build_go2_kinematics(device)
  env = E.Go2RealEnv(
    1,
    device,
    lib,
    None,
    kin,
    kin_base,
    0.99,
    n_frames + 10,
    reset_perturbation=False,
    nominal_physics=True,
    cuda_graphs=False,
    reference_offsets=info["reference_offsets"],
    sensor_noise=False,
  )
  try:
    env.reset(
      assignment=(torch.tensor([clip_idx], device=device), torch.tensor([0], device=device))
    )
    qpos_pol, qpos_ref = [], []
    root_errs, joint_errs, rewards = [], [], []
    failed = False
    for step in range(n_frames - 1):
      s = env.state()
      ref = lib.state(torch.tensor([clip_idx], device=device), torch.tensor([step], device=device))
      qpos_pol.append(torch.cat((s[0, :7], s[0, 13 : 13 + M.NJ])).cpu().numpy())
      qpos_ref.append(torch.cat((ref[0, :7], ref[0, 13 : 13 + M.NJ])).cpu().numpy())
      enc = env.encoder_inputs()
      latent, _, _ = tracker.encode(enc)
      action = tracker.decode(latent, env.history.reshape(1, -1)).clamp(
        -info["action_clip"], info["action_clip"]
      )
      out = env.step(action)
      s_next = out["next_state"]
      ref_next = lib.state(
        torch.tensor([clip_idx], device=device), torch.tensor([step + 1], device=device)
      )
      root_errs.append(float((s_next[0, :3] - ref_next[0, :3]).norm().item()))
      joint_errs.append(
        float((s_next[0, 13 : 13 + M.NJ] - ref_next[0, 13 : 13 + M.NJ]).square().mean().sqrt())
      )
      rewards.append(float(out["diagnostic_reward"][0].item()))
      if out["failure"][0]:
        failed = True
        break
  finally:
    env.env.close()

  _render_qpos_sequence(np.stack(qpos_pol), output_mp4, ref_seq=np.stack(qpos_ref))
  return {
    "stage": 1,
    "clip": name,
    "steps": len(qpos_pol),
    "total_frames": n_frames,
    "failed": failed,
    "mean_norm_return": float(np.mean(rewards)) / 5.0 if rewards else 0.0,
    "root_pos_rmse_m": float(np.sqrt(np.mean(np.square(root_errs)))) if root_errs else 0.0,
    "joint_rmse_rad": float(np.sqrt(np.mean(np.square(joint_errs)))) if joint_errs else 0.0,
    "video": str(output_mp4),
  }


@torch.no_grad()
def eval_and_render_stage2(
  ckpt: Path,
  motions: Path,
  output_mp4: Path,
  steps: int = 350,
  push_impulse: float = 1.5,
  push_step: int = 120,
  device: str = "cuda:0",
  seed: int = 7,
) -> dict:
  prior, tracker, info = load_go2_prior(ckpt)
  prior = prior.to(device).eval()
  tracker = tracker.to(device).eval()
  s2_cfg = Go2Stage2Cfg.from_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"])
  lib = M.Go2MotionLibrary(motions, device)
  kin, kin_base = M.build_go2_kinematics(device)
  env = E.Go2RealEnv(
    1,
    device,
    lib,
    None,
    kin,
    kin_base,
    0.99,
    steps + 20,
    reset_perturbation=False,
    nominal_physics=True,
    cuda_graphs=False,
    sensor_noise=False,
  )
  gen = torch.Generator(device=device).manual_seed(seed)
  ever_fell = False
  try:
    env.reset(assignment=(torch.tensor([0], device=device), torch.tensor([0], device=device)))
    qpos_seq = []
    for step in range(steps):
      if push_impulse > 0 and step == push_step:
        v_adr = env.robot.indexing.free_joint_v_adr
        env.env.sim.data.qvel[:, v_adr[1]] += push_impulse
      s = env.state()
      qpos_seq.append(torch.cat((s[0, :7], s[0, 13 : 13 + M.NJ])).cpu().numpy())
      u = torch.rand(1, P.NUM_TOKENS, device=device, generator=gen)
      tok, _ = prior.generate(env.history[:, -1], u, s2_cfg.top_p, s2_cfg.temperature)
      codes = P.tokens_to_codes(tok)
      action = tracker.decode(codes / FSQ_HALF_LEVELS, env.history.reshape(1, -1)).clamp(
        -info["action_clip"], info["action_clip"]
      )
      out = env.step(action)
      sn = out["next_state"][0]
      if sn[2].item() < 0.14 or (1.0 - 2.0 * (sn[4] ** 2 + sn[5] ** 2)) < 0.5:
        ever_fell = True
    s_end = env.state()[0]
    end_upright = bool(
      s_end[2].item() >= 0.14 and (1.0 - 2.0 * (s_end[4] ** 2 + s_end[5] ** 2)) >= 0.5
    )
  finally:
    env.env.close()

  _render_qpos_sequence(np.stack(qpos_seq), output_mp4)
  return {
    "stage": 2,
    "steps": len(qpos_seq),
    "push_impulse_mps": push_impulse,
    "push_step": push_step,
    "end_upright": end_upright,
    "ever_fell": ever_fell,
    "no_fall": end_upright and not ever_fell,
    "final_height_m": float(s_end[2].item()),
    "video": str(output_mp4),
  }


@torch.no_grad()
def eval_and_render_stage3(
  ckpt: Path,
  output_mp4: Path,
  device: str = "cuda:0",
  seed: int = 7,
) -> dict:
  """Run a scripted joystick sequence (forward -> turn left -> turn right -> stop -> forward)."""
  state = torch.load(ckpt, map_location="cpu", weights_only=False)
  cfg = Go2SteeringCfg.from_dict(state["cfg"])
  pcfg = state.get("prior_info", {}).get("prior_cfg", {})
  prior = P.CodePrior(
    M.OBS_DIM,
    int(pcfg.get("d_model", P.D_MODEL)),
    int(pcfg.get("num_layers", 3)),
    int(pcfg.get("num_heads", 8)),
    float(pcfg.get("dropout", 0.1)),
    float(pcfg.get("norm_ema_decay", 0.999)),
    float(pcfg.get("norm_clamp", 5.0)),
  )
  prior.load_state_dict(state["prior"])
  tracker = Tracker(M.ENCODER_DIM, M.HISTORY_DIM, M.ACTION_DIM)
  tracker.load_state_dict(state["tracker"])
  policy = ColaPolicy(prior, tracker, cfg.action_clip, cfg.rank, cfg.alpha, cfg.command_dim).to(
    device
  )
  policy.adapters.load_state_dict(state["adapters"])
  policy.eval()

  # Scripted segments: (duration_steps, vx_in_facing, vy_in_facing, target_world_yaw)
  script = [
    (120, 0.8, 0.0, 0.0),
    (120, 0.8, 0.0, 0.8),
    (120, 0.8, 0.0, -0.4),
    (80, 0.0, 0.0, -0.4),
    (100, 1.0, 0.0, 0.0),
  ]
  total_steps = sum(d for d, _, _, _ in script)
  env = Go2SteeringEnv(cfg, 1, device, seed, nominal_physics=True)
  gen = torch.Generator(device=device).manual_seed(seed)
  qpos_seq, vel_errs, face_errs = [], [], []
  ever_terminated = False
  ever_fell = False
  try:
    env.reset()
    for dur, vx, vy, tyaw in script:
      for _ in range(dur):
        s = env.state()
        qpos_seq.append(torch.cat((s[0, :7], s[0, 13 : 13 + M.NJ])).cpu().numpy())
        env.commands.anchor[:] = 0.0
        env.commands.facing[:] = tyaw
        env.commands.velocity[:] = torch.tensor([[vx, vy]], device=device)
        env.commands.remaining[:] = 100
        inp = env.inputs()
        u = torch.rand(1, P.NUM_TOKENS, device=device, generator=gen)
        tok, _ = policy.sample(inp["obs"], inp["command"], u, base=False)
        action = policy.decode(tok, inp["history"])
        out = env.step(action)
        if bool(out["terminated"][0].item()):
          ever_terminated = True
        if bool(out["info"]["task/fallen"][0].item() > 0.5):
          ever_fell = True
        vel_errs.append(float(out["info"]["task/velocity_error_mps"][0].item()))
        face_errs.append(float(out["info"]["task/facing_error_rad"][0].item()))
    s_end = env.state()[0]
    end_upright = bool(
      s_end[2].item() >= cfg.fallen_height
      and (1.0 - 2.0 * (s_end[4] ** 2 + s_end[5] ** 2)) >= cfg.fallen_uprightness
    )
  finally:
    env.env.close()

  _render_qpos_sequence(np.stack(qpos_seq), output_mp4)
  return {
    "stage": 3,
    "steps": total_steps,
    "end_upright": end_upright,
    "ever_fell": ever_fell,
    "ever_terminated": ever_terminated,
    "clean_survival": end_upright and not ever_terminated,
    "mean_velocity_error_mps": float(np.mean(vel_errs)),
    "mean_facing_error_rad": float(np.mean(face_errs)),
    "video": str(output_mp4),
  }
