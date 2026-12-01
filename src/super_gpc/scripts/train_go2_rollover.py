"""Train, evaluate, render, and record the Go2 3-layer MLP PPO roll-over expert.

Uses the exact locked Go2 high-PD + real-hardware-limit physics profile from
``super_gpc.asset_zoo.robots.unitree_go2`` and ``super_gpc.go2.rollover``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch.nn as nn

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2.rollover import (
  ACT_DIM,
  ACTION_CLIP,
  Go2RolloverEnv,
  IMPACT_FORCE_BW_LIMIT,
  IMPACT_IMPULSE_BW_S_LIMIT,
  IMPACT_VEL_LIMIT,
  INIT_FOUR_KNEE,
  INIT_SIDE,
  INIT_STAND,
  INIT_SUPINE,
  MAX_PENETRATION_M_LIMIT,
  OBS_DIM,
  RolloverCfg,
  mirror_go2_qpos_qvel,
)


class RunningNorm(nn.Module):
  """Online Welford observation normalizer."""

  def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(1e-4))
    self.eps = eps
    self.clip = clip

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    batch_mean = x.mean(dim=0)
    batch_var = x.var(dim=0, unbiased=False)
    batch_count = float(x.shape[0])
    delta = batch_mean - self.mean
    tot = self.count + batch_count
    new_mean = self.mean + delta * batch_count / tot
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot
    self.mean.copy_(new_mean)
    self.var.copy_((m2 / tot).clamp(min=1e-6))
    self.count.copy_(tot)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, out_gain: float = 1.0) -> nn.Sequential:
  layers: list[nn.Module] = []
  d = in_dim
  for h in hidden:
    lin = nn.Linear(d, h)
    nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
    nn.init.zeros_(lin.bias)
    layers.extend([lin, nn.ELU()])
    d = h
  out = nn.Linear(d, out_dim)
  nn.init.orthogonal_(out.weight, gain=out_gain)
  nn.init.zeros_(out.bias)
  layers.append(out)
  return nn.Sequential(*layers)


class RolloverActorCritic(nn.Module):
  """Lightweight 3-layer MLP (128->128->64 ELU) actor & critic with unsquashed Gaussian.

  Unsquashed Gaussian (clipped to [-ACTION_CLIP, ACTION_CLIP] inside the env) avoids
  tanh saturation gradients when reaching large dorsal thigh angles (thigh=3.0 -> a=+4.2).
  """

  def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden=(128, 128, 64)):
    super().__init__()
    self.obs_norm = RunningNorm(obs_dim)
    self.actor_net = _mlp(obs_dim, hidden, act_dim, out_gain=0.1)
    self.critic_net = _mlp(obs_dim, hidden, 1, out_gain=1.0)
    self.log_std = nn.Parameter(torch.full((act_dim,), 0.0))  # init std=1.0 (0.5 rad)

  def _dist_params(self, obs_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mu = self.actor_net(obs_n).clamp(-ACTION_CLIP - 0.5, ACTION_CLIP + 0.5)
    std = self.log_std.clamp(-2.5, 0.5).exp().expand_as(mu)
    return mu, std

  @staticmethod
  def _normal_log_prob(mu: torch.Tensor, std: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return (-0.5 * (((u - mu) / std).pow(2) + 2.0 * torch.log(std) + math.log(2.0 * math.pi))).sum(
      dim=-1
    )

  @torch.no_grad()
  def act(self, obs: torch.Tensor, deterministic: bool = False):
    obs_n = self.obs_norm(obs)
    mu, std = self._dist_params(obs_n)
    val = self.critic_net(obs_n).squeeze(-1)
    if deterministic:
      u = mu
    else:
      u = mu + std * torch.randn_like(mu)
    action = u.clamp(-ACTION_CLIP, ACTION_CLIP)
    logp = self._normal_log_prob(mu, std, u)
    return action, u, logp, val

  def evaluate(self, obs: torch.Tensor, u: torch.Tensor):
    obs_n = self.obs_norm(obs)
    mu, std = self._dist_params(obs_n)
    val = self.critic_net(obs_n).squeeze(-1)
    logp = self._normal_log_prob(mu, std, u)
    ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std)).sum(dim=-1)
    return logp, ent, val

  def value(self, obs: torch.Tensor) -> torch.Tensor:
    return self.critic_net(self.obs_norm(obs)).squeeze(-1)


@dataclass
class TrainCfg:
  num_envs: int = 1024
  horizon: int = 64
  iterations: int = 400
  epochs: int = 4
  minibatches: int = 8
  gamma: float = 0.99
  lam: float = 0.95
  clip_eps: float = 0.2
  lr: float = 3e-4
  target_kl: float = 0.015
  ent_coef: float = 0.005
  vf_coef: float = 0.5
  max_grad_norm: float = 1.0
  seed: int = 42
  log_interval: int = 10
  save_interval: int = 50


def save_checkpoint(path: Path, model: RolloverActorCritic, iteration: int, cfg: TrainCfg) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "iteration": iteration,
      "model": model.state_dict(),
      "train_cfg": asdict(cfg),
      "actuator_spec": go2.actuator_spec_summary(),
      "obs_dim": OBS_DIM,
      "act_dim": ACT_DIM,
    },
    path,
  )


def render_contact_sheet(
  qpos_seq: np.ndarray,
  out_png: Path,
  out_mp4: Path | None = None,
  title_prefix: str = "",
  num_tiles: int = 12,
  width: int = 480,
  height: int = 320,
) -> None:
  """Render a clean contact sheet (and optional 50 Hz MP4) of a Go2 qpos sequence."""
  spec = go2.get_spec()
  spec.worldbody.add_geom(
    name="terrain",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[5, 5, 0.1],
    rgba=[0.88, 0.90, 0.92, 1.0],
    contype=2,
    conaffinity=1,
    condim=3,
    friction=[1.0, 0.005, 0.0001],
  )
  m = spec.compile()
  d = mujoco.MjData(m)
  jids = [m.joint(n).id for n in go2.JOINT_NAMES]
  qadr = np.array([m.jnt_qposadr[i] for i in jids])

  renderer = mujoco.Renderer(m, height=height, width=width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = m.body("base").id
  cam.distance = 1.25
  cam.elevation = -18.0
  cam.azimuth = 135.0

  n_frames = len(qpos_seq)
  tile_indices = np.linspace(0, n_frames - 1, num_tiles, dtype=int)
  tile_set = set(tile_indices.tolist())
  tiles: dict[int, np.ndarray] = {}

  if out_mp4 is not None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(str(out_mp4), fps=go2.POLICY_HZ) if out_mp4 is not None else None
  try:
    frame_iter = range(n_frames) if writer is not None else tile_indices
    for fi in frame_iter:
      d.qpos[:7] = qpos_seq[fi, :7]
      d.qpos[qadr] = qpos_seq[fi, 7:19]
      mujoco.mj_forward(m, d)
      renderer.update_scene(d, camera=cam)
      img = renderer.render()
      if writer is not None:
        writer.append_data(img)
      if fi in tile_set:
        tiles[fi] = img.copy()
  finally:
    if writer is not None:
      writer.close()
    renderer.close()

  # Assemble 3x4 grid
  cols = 4
  rows = (num_tiles + cols - 1) // cols
  grid = np.full((rows * height, cols * width, 3), 240, dtype=np.uint8)
  for k, fi in enumerate(tile_indices):
    r, c = divmod(k, cols)
    grid[r * height : (r + 1) * height, c * width : (c + 1) * width] = tiles[fi]
  out_png.parent.mkdir(parents=True, exist_ok=True)
  imageio.imwrite(str(out_png), grid)


@torch.no_grad()
def evaluate_matrix(
  model: RolloverActorCritic,
  device: str = "cuda:0",
  seeds_per_cell: int = 100,
  save_dir: Path | None = None,
  record_per_cell: int = 5,
) -> dict:
  """Deterministic evaluation across (stand, supine, side) x (+1, -1) with impact audit."""
  model.eval()
  modes = [
    ("stand", INIT_STAND),
    ("supine", INIT_SUPINE),
    ("side", INIT_SIDE),
  ]
  dirs = [("right", 1.0), ("left", -1.0)]

  env = Go2RolloverEnv(
    RolloverCfg(num_envs=seeds_per_cell, init_joint_noise=0.03, init_yaw_random=True),
    device=device,
    seed=12345,
  )
  summary: dict = {"actuator_spec": go2.actuator_spec_summary(), "cells": {}, "recorded": []}
  if save_dir is not None:
    save_dir.mkdir(parents=True, exist_ok=True)

  try:
    for mname, mode_id in modes:
      for dname, dval in dirs:
        cell_key = f"{mname}_{dname}"
        env.gen.manual_seed(9000 + mode_id * 100 + (1 if dval > 0 else 2))
        obs = env.reset(init_mode=mode_id, direction=dval, noise=True)

        # Allocate recording buffers for all envs in this batch
        T = env.cfg.episode_steps
        qp_buf = np.zeros((seeds_per_cell, T + 1, 19), dtype=np.float32)
        qv_buf = np.zeros((seeds_per_cell, T + 1, 18), dtype=np.float32)
        stage_buf = np.zeros((seeds_per_cell, T + 1), dtype=np.int16)
        qp0, qv0 = env.qpos_qvel()
        qp_buf[:, 0] = qp0.cpu().numpy()
        qv_buf[:, 0] = qv0.cpu().numpy()
        stage_buf[:, 0] = env.stage.cpu().numpy()

        max_stage = env.stage.clone()
        ever_succeeded = torch.zeros(seeds_per_cell, dtype=torch.bool, device=env.device)
        end_step = torch.full((seeds_per_cell,), T, dtype=torch.long, device=env.device)
        active = torch.ones(seeds_per_cell, dtype=torch.bool, device=env.device)

        peak_vel = torch.zeros(seeds_per_cell, device=env.device)
        peak_force_bw = torch.zeros(seeds_per_cell, device=env.device)
        peak_imp_bws = torch.zeros(seeds_per_cell, device=env.device)
        peak_pen_m = torch.zeros(seeds_per_cell, device=env.device)
        peak_qd = torch.zeros(seeds_per_cell, device=env.device)
        peak_wx = torch.zeros(seeds_per_cell, device=env.device)
        saw_four_knee = torch.zeros(seeds_per_cell, dtype=torch.bool, device=env.device)

        for t in range(T):
          action, _, _, _ = model.act(obs, deterministic=True)
          obs, _, done, info = env.step(action)
          qp_t, qv_t = env.qpos_qvel()
          qp_buf[:, t + 1] = qp_t.cpu().numpy()
          qv_buf[:, t + 1] = qv_t.cpu().numpy()
          stage_buf[:, t + 1] = info["stage"].cpu().numpy()

          max_stage = torch.where(active, torch.maximum(max_stage, info["stage"]), max_stage)
          saw_four_knee |= active & (info["stage"] >= 5)
          ever_succeeded |= active & info["succeeded"]
          peak_vel = torch.where(active, torch.maximum(peak_vel, info["max_touchdown_vz"]), peak_vel)
          peak_force_bw = torch.where(
            active, torch.maximum(peak_force_bw, info["max_part_force_bw"]), peak_force_bw
          )
          peak_imp_bws = torch.where(
            active, torch.maximum(peak_imp_bws, info["max_part_impulse_bws"]), peak_imp_bws
          )
          peak_pen_m = torch.where(active, torch.maximum(peak_pen_m, info["max_pen_m"]), peak_pen_m)
          peak_qd = torch.where(active, torch.maximum(peak_qd, info["max_qd"]), peak_qd)
          peak_wx = torch.where(active, torch.maximum(peak_wx, info["max_wx"]), peak_wx)

          finishing = active & (done | info["done_success"])
          end_step = torch.where(finishing, torch.full_like(end_step, t + 1), end_step)
          active &= ~(done | info["done_success"])
          if not active.any():
            break

        gentle_ok = (
          ever_succeeded
          & (peak_vel <= IMPACT_VEL_LIMIT)
          & (peak_force_bw <= IMPACT_FORCE_BW_LIMIT)
          & (peak_imp_bws <= IMPACT_IMPULSE_BW_S_LIMIT)
          & (peak_pen_m <= MAX_PENETRATION_M_LIMIT)
        )
        cell_stats = {
          "seeds": seeds_per_cell,
          "success_count": int(ever_succeeded.sum().item()),
          "success_rate": float(ever_succeeded.float().mean().item()),
          "gentle_pass_count": int(gentle_ok.sum().item()),
          "gentle_pass_rate": float(gentle_ok.float().mean().item()),
          "mean_max_stage": float(max_stage.float().mean().item()),
          "median_peak_vel_ms": float(peak_vel.median().item()),
          "p95_peak_vel_ms": float(torch.quantile(peak_vel, 0.95).item()),
          "median_peak_force_bw": float(peak_force_bw.median().item()),
          "p95_peak_force_bw": float(torch.quantile(peak_force_bw, 0.95).item()),
          "median_peak_imp_bws": float(peak_imp_bws.median().item()),
          "p95_peak_imp_bws": float(torch.quantile(peak_imp_bws, 0.95).item()),
          "median_peak_pen_mm": float(peak_pen_m.median().item() * 1000.0),
          "p95_peak_pen_mm": float(torch.quantile(peak_pen_m, 0.95).item() * 1000.0),
          "median_peak_qd": float(peak_qd.median().item()),
          "median_peak_wx": float(peak_wx.median().item()),
        }
        summary["cells"][cell_key] = cell_stats
        print(
          f"[eval {cell_key:13s}] succ={cell_stats['success_count']:3d}/{seeds_per_cell} "
          f"gentle={cell_stats['gentle_pass_count']:3d}/{seeds_per_cell} "
          f"maxStg={cell_stats['mean_max_stage']:.2f} "
          f"v_med={cell_stats['median_peak_vel_ms']:.3f}m/s "
          f"F_med={cell_stats['median_peak_force_bw']:.2f}BW "
          f"J_med={cell_stats['median_peak_imp_bws']:.4f}BWs "
          f"pen_med={cell_stats['median_peak_pen_mm']:.2f}mm"
        )

        # Save top cleanest successful clips + visual contact sheet of the best one
        if save_dir is not None and ever_succeeded.any():
          # Prefer gentle_ok, sorted by lowest combined impact score
          score = (
            peak_vel / IMPACT_VEL_LIMIT
            + peak_force_bw / IMPACT_FORCE_BW_LIMIT
            + peak_imp_bws / IMPACT_IMPULSE_BW_S_LIMIT
            + peak_pen_m / MAX_PENETRATION_M_LIMIT
          )
          score = torch.where(ever_succeeded, score, torch.full_like(score, 1e9))
          score = torch.where(gentle_ok, score, score + 100.0)
          order = torch.argsort(score).cpu().numpy()
          n_keep = min(record_per_cell, int(ever_succeeded.sum().item()))
          for rank in range(n_keep):
            idx = int(order[rank])
            L = int(end_step[idx].item()) + 1
            qp = qp_buf[idx, :L].copy()
            qv = qv_buf[idx, :L].copy()
            stg = stage_buf[idx, :L].copy()
            # Ensure continuous quaternion sign across frames
            for fi in range(1, L):
              if float(np.dot(qp[fi - 1, 3:7], qp[fi, 3:7])) < 0.0:
                qp[fi, 3:7] = -qp[fi, 3:7]
            # Normalize starting XY to (0, 0) and starting heading yaw to 0 (matching Go2MotionLibrary convention)
            qp[:, :2] -= qp[0:1, :2]
            w0, x0, y0, z0 = [float(v) for v in qp[0, 3:7]]
            yaw0 = math.atan2(2.0 * (w0 * z0 + x0 * y0), 1.0 - 2.0 * (y0 * y0 + z0 * z0))
            cy, sy = math.cos(-yaw0), math.sin(-yaw0)
            xy_c = qp[:, :2].copy()
            qp[:, 0] = cy * xy_c[:, 0] - sy * xy_c[:, 1]
            qp[:, 1] = sy * xy_c[:, 0] + cy * xy_c[:, 1]
            vxy_c = qv[:, :2].copy()
            qv[:, 0] = cy * vxy_c[:, 0] - sy * vxy_c[:, 1]
            qv[:, 1] = sy * vxy_c[:, 0] + cy * vxy_c[:, 1]
            cw, sw = math.cos(-0.5 * yaw0), math.sin(-0.5 * yaw0)
            q_c = qp[:, 3:7].copy()
            qp[:, 3] = cw * q_c[:, 0] - sw * q_c[:, 3]
            qp[:, 4] = cw * q_c[:, 1] - sw * q_c[:, 2]
            qp[:, 5] = cw * q_c[:, 2] + sw * q_c[:, 1]
            qp[:, 6] = cw * q_c[:, 3] + sw * q_c[:, 0]
            qp[:, 3:7] /= np.linalg.norm(qp[:, 3:7], axis=1, keepdims=True)
            for fi in range(1, L):
              if float(np.dot(qp[fi - 1, 3:7], qp[fi, 3:7])) < 0.0:
                qp[fi, 3:7] = -qp[fi, 3:7]
            clip_name = f"go2_rollover_{cell_key}_{rank:02d}"
            npz_path = save_dir / "clips" / f"{clip_name}.npz"
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            audit = {
              "cell": cell_key,
              "mode": mname,
              "direction": dname,
              "seed_index": idx,
              "frames": L,
              "gentle_pass": bool(gentle_ok[idx].item()),
              "peak_touchdown_vz_ms": float(peak_vel[idx].item()),
              "peak_part_force_bw": float(peak_force_bw[idx].item()),
              "peak_part_impulse_bws": float(peak_imp_bws[idx].item()),
              "peak_pen_mm": float(peak_pen_m[idx].item() * 1000.0),
              "peak_qd_rads": float(peak_qd[idx].item()),
              "peak_wx_rads": float(peak_wx[idx].item()),
            }
            np.savez(
              npz_path,
              qpos=qp,
              qvel=qv,
              stage=stg,
              policy_hz=np.int32(go2.POLICY_HZ),
              audit_json=json.dumps(audit),
            )
            summary["recorded"].append({"name": clip_name, "path": str(npz_path), **audit})

            # Save mirror paired with original
            m_qp, m_qv = mirror_go2_qpos_qvel(qp, qv)
            m_name = f"{clip_name}_mirror"
            m_path = save_dir / "clips" / f"{m_name}.npz"
            np.savez(
              m_path,
              qpos=m_qp,
              qvel=m_qv,
              stage=stg,
              policy_hz=np.int32(go2.POLICY_HZ),
              audit_json=json.dumps({**audit, "mirrored_from": clip_name}),
            )
            summary["recorded"].append(
              {"name": m_name, "path": str(m_path), **audit, "mirrored_from": clip_name}
            )

            # Render visual preview for rank 0 of each cell
            if rank == 0:
              render_contact_sheet(
                qp,
                out_png=save_dir / "previews" / f"{clip_name}.png",
                out_mp4=save_dir / "previews" / f"{clip_name}.mp4",
              )
  finally:
    env.close()

  if save_dir is not None:
    (save_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
  return summary


def train(args: argparse.Namespace) -> None:
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  device = args.device
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  tcfg = TrainCfg(
    num_envs=args.num_envs,
    horizon=args.horizon,
    iterations=args.iterations,
    lr=args.lr,
    ent_coef=args.ent_coef,
    seed=args.seed,
  )
  env = Go2RolloverEnv(RolloverCfg(num_envs=tcfg.num_envs), device=device, seed=tcfg.seed)
  model = RolloverActorCritic().to(device)
  if args.resume:
    ck = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"Resumed weights from {args.resume} (iter {ck.get('iteration')})")

  actor_params = list(model.actor_net.parameters()) + [model.log_std]
  critic_params = list(model.critic_net.parameters())
  actor_optim = torch.optim.Adam(actor_params, lr=tcfg.lr)
  critic_optim = torch.optim.Adam(critic_params, lr=tcfg.lr * 3.0)
  cur_lr = tcfg.lr

  # Rollout buffers
  T, N = tcfg.horizon, tcfg.num_envs
  obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
  u_buf = torch.zeros((T, N, ACT_DIM), device=device)
  logp_buf = torch.zeros((T, N), device=device)
  rew_buf = torch.zeros((T, N), device=device)
  val_buf = torch.zeros((T, N), device=device)
  done_buf = torch.zeros((T, N), device=device)
  boot_val_buf = torch.zeros((T, N), device=device)
  boot_mask_buf = torch.zeros((T, N), device=device)

  obs = env.reset()
  t0 = time.time()
  metrics_path = out_dir / "metrics.jsonl"

  # Track rolling episode outcomes
  ep_succ_by_mode = {m: [] for m in (INIT_STAND, INIT_SUPINE, INIT_FOUR_KNEE, INIT_SIDE)}
  ep_max_stg_by_mode = {m: [] for m in (INIT_STAND, INIT_SUPINE, INIT_FOUR_KNEE, INIT_SIDE)}
  running_max_stg = env.stage.clone()

  try:
    for it in range(1, tcfg.iterations + 1):
      model.eval()
      for t in range(T):
        obs_buf[t] = obs
        model.obs_norm.update(obs)
        action, u, logp, val = model.act(obs, deterministic=False)
        nxt_obs, rew, done, info = env.step(action)

        u_buf[t] = u
        logp_buf[t] = logp
        rew_buf[t] = rew
        val_buf[t] = val
        done_buf[t] = done.float()
        # Exact timeout bootstrap using pre-reset nxt_obs value
        timeout_only = info["timeout"] & (~info["bad"]) & (~info["done_success"])
        boot_mask_buf[t] = timeout_only.float()
        if timeout_only.any():
          with torch.no_grad():
            boot_val_buf[t] = model.value(nxt_obs)
        else:
          boot_val_buf[t].zero_()

        running_max_stg = torch.maximum(running_max_stg, info["stage"])
        if done.any():
          done_ids = done.nonzero().flatten()
          modes_d = info["init_mode"][done_ids].cpu().tolist()
          succ_d = info["succeeded"][done_ids].cpu().tolist()
          mstg_d = running_max_stg[done_ids].cpu().tolist()
          for md, sc, ms in zip(modes_d, succ_d, mstg_d, strict=True):
            ep_succ_by_mode[md].append(1.0 if sc else 0.0)
            ep_max_stg_by_mode[md].append(float(ms))
          nxt_obs = env.reset(env_ids=done_ids)
          running_max_stg[done_ids] = env.stage[done_ids]
        obs = nxt_obs

      # GAE computation
      with torch.no_grad():
        last_val = model.value(obs)
        adv = torch.zeros((T, N), device=device)
        gae = torch.zeros(N, device=device)
        for t in reversed(range(T)):
          next_v = last_val if t == T - 1 else val_buf[t + 1]
          non_term = 1.0 - done_buf[t]
          boot_v = torch.where(boot_mask_buf[t] > 0.5, boot_val_buf[t], next_v * non_term)
          delta = rew_buf[t] + tcfg.gamma * boot_v - val_buf[t]
          gae = delta + tcfg.gamma * tcfg.lam * non_term * gae
          adv[t] = gae
        ret = adv + val_buf

      # Flatten & normalize advantages
      b_obs = obs_buf.reshape(-1, OBS_DIM)
      b_u = u_buf.reshape(-1, ACT_DIM)
      b_logp = logp_buf.reshape(-1)
      b_adv = adv.reshape(-1)
      b_ret = ret.reshape(-1)
      b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

      batch_size = T * N
      mb_size = batch_size // tcfg.minibatches
      model.train()
      kl_vals, pg_losses, vf_losses, ent_vals = [], [], [], []
      for _ in range(tcfg.epochs):
        perm = torch.randperm(batch_size, device=device)
        for start in range(0, batch_size, mb_size):
          idx = perm[start : start + mb_size]
          new_logp, ent, new_val = model.evaluate(b_obs[idx], b_u[idx])
          log_ratio = (new_logp - b_logp[idx]).clamp(-10.0, 10.0)
          ratio = log_ratio.exp()
          approx_kl = ((ratio - 1.0) - log_ratio).mean()
          kl_vals.append(float(approx_kl.item()))

          surr1 = ratio * b_adv[idx]
          surr2 = ratio.clamp(1.0 - tcfg.clip_eps, 1.0 + tcfg.clip_eps) * b_adv[idx]
          pg_loss = -torch.min(surr1, surr2).mean()
          vf_loss = 0.5 * (new_val - b_ret[idx]).pow(2).mean()
          ent_mean = ent.mean()
          actor_loss = pg_loss - tcfg.ent_coef * ent_mean

          actor_optim.zero_grad()
          actor_loss.backward()
          nn.utils.clip_grad_norm_(actor_params, tcfg.max_grad_norm)
          actor_optim.step()

          critic_optim.zero_grad()
          vf_loss.backward()
          nn.utils.clip_grad_norm_(critic_params, tcfg.max_grad_norm)
          critic_optim.step()

          pg_losses.append(float(pg_loss.item()))
          vf_losses.append(float(vf_loss.item()))
          ent_vals.append(float(ent_mean.item()))

      mean_kl = float(np.mean(kl_vals))
      if mean_kl > tcfg.target_kl * 2.0:
        cur_lr = max(cur_lr / 1.5, 1e-5)
      elif mean_kl < tcfg.target_kl * 0.5:
        cur_lr = min(cur_lr * 1.5, 1e-3)
      for pg in actor_optim.param_groups:
        pg["lr"] = cur_lr
      for pg in critic_optim.param_groups:
        pg["lr"] = min(cur_lr * 3.0, 3e-3)

      if it % tcfg.log_interval == 0 or it == 1:
        elapsed = time.time() - t0
        row = {
          "iter": it,
          "elapsed_s": round(elapsed, 1),
          "mean_rew": float(rew_buf.mean().item()),
          "kl": mean_kl,
          "lr": cur_lr,
          "std_mean": float(model.log_std.exp().mean().item()),
        }
        parts = []
        for name, mid in (
          ("stand", INIT_STAND),
          ("sup", INIT_SUPINE),
          ("4kn", INIT_FOUR_KNEE),
          ("side", INIT_SIDE),
        ):
          sr = float(np.mean(ep_succ_by_mode[mid][-200:])) if ep_succ_by_mode[mid] else 0.0
          ms = float(np.mean(ep_max_stg_by_mode[mid][-200:])) if ep_max_stg_by_mode[mid] else 0.0
          row[f"succ_{name}"] = sr
          row[f"stg_{name}"] = ms
          parts.append(f"{name}:{sr*100:4.0f}%(s{ms:.1f})")
        with metrics_path.open("a") as f:
          f.write(json.dumps(row) + "\n")
        print(
          f"iter {it:4d}/{tcfg.iterations} | t={elapsed:5.1f}s | rew={row['mean_rew']:+6.2f} "
          f"| kl={mean_kl:.4f} lr={cur_lr:.1e} std={row['std_mean']:.2f} | " + " ".join(parts),
          flush=True,
        )

      if it % tcfg.save_interval == 0 or it == tcfg.iterations:
        save_checkpoint(out_dir / "checkpoints" / f"iter_{it:04d}.pt", model, it, tcfg)
        save_checkpoint(out_dir / "checkpoints" / "latest.pt", model, it, tcfg)
  finally:
    env.close()

  if args.eval_after:
    print("\n=== Running Deterministic Evaluation & Recording ===", flush=True)
    evaluate_matrix(
      model,
      device=device,
      seeds_per_cell=args.eval_seeds,
      save_dir=out_dir / "eval",
      record_per_cell=args.record_per_cell,
    )


def main() -> None:
  p = argparse.ArgumentParser(description="Train/eval Go2 3-layer MLP PPO roll-over expert")
  p.add_argument("--out-dir", type=str, default="runs/go2_rollover_v1")
  p.add_argument("--device", type=str, default="cuda:0")
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--horizon", type=int, default=64)
  p.add_argument("--iterations", type=int, default=400)
  p.add_argument("--lr", type=float, default=3e-4)
  p.add_argument("--ent-coef", type=float, default=0.005)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--resume", type=str, default=None)
  p.add_argument("--eval-only", action="store_true")
  p.add_argument("--eval-after", action="store_true", default=True)
  p.add_argument("--eval-seeds", type=int, default=100)
  p.add_argument("--record-per-cell", type=int, default=5)
  args = p.parse_args()

  if args.eval_only:
    if not args.resume:
      raise SystemExit("--eval-only requires --resume <checkpoint.pt>")
    model = RolloverActorCritic().to(args.device)
    ck = torch.load(args.resume, map_location=args.device, weights_only=False)
    model.load_state_dict(ck["model"])
    evaluate_matrix(
      model,
      device=args.device,
      seeds_per_cell=args.eval_seeds,
      save_dir=Path(args.out_dir) / "eval",
      record_per_cell=args.record_per_cell,
    )
  else:
    train(args)


if __name__ == "__main__":
  main()
