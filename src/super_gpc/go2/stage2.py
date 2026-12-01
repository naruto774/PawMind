"""Stage 2 (Unitree Go2): autoregressive CodePrior over frozen Stage 1 FSQ codes.

Reuses ``super_gpc.rl.prior.CodePrior`` (4 tokens x 2401 vocab from 16x7 FSQ)
with Go2's 42-D sensor frame and ``Go2RealEnv``. Includes teacher-forced
cross-entropy training, closed-loop evaluation, and unconditional push-recovery
quality benchmarks (GPC Table 9 style).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from super_gpc.go2 import env as E
from super_gpc.go2 import mdp as M
from super_gpc.rl import prior as P
from super_gpc.rl.networks import FSQ_HALF_LEVELS, Tracker, tracker_weights
from super_gpc.tasks.tracking.rl.stage2 import code_stats, file_sha256, tensor_digest, tf32


@dataclass
class Go2Stage2Cfg:
  # --- Architecture (matches super_gpc.rl.prior.CodePrior) ---
  d_model: int = P.D_MODEL
  num_layers: int = 3
  num_heads: int = 8
  dropout: float = 0.1
  norm_ema_decay: float = 0.999
  norm_clamp: float = 5.0
  # --- Optimization ---
  lr: float = 1e-4
  betas: tuple[float, float] = (0.9, 0.999)
  eps: float = 1e-8
  weight_decay: float = 0.01
  label_smoothing: float = 0.01
  grad_clip_norm: float = 100.0
  # --- Collection (16 GB RTX 4080 SUPER friendly defaults) ---
  num_envs: int = 512
  batch_size: int = 512
  rollout_steps: int = 64
  mini_epochs: int = 1
  action_noise_std: float = 1e-4
  episode_seconds: float = 10.0
  gamma: float = 0.99
  action_clip: float = 5.0
  # --- Sampling & evaluation ---
  top_p: float = 0.9
  temperature: float = 1.0
  eval_interval: int = 50
  eval_envs: int = 32
  eval_steps: int = 300
  quality_interval: int = 100
  fall_height_m: float = 0.14
  fall_uprightness: float = 0.5
  push_impulses_mps: tuple[float, ...] = (0.0, 1.5, 3.0)
  push_step: int = 100
  quality_steps: int = 400  # 8 s at 50 Hz
  quality_rollouts_per_start: int = 4
  checkpoint_interval: int = 100
  log_interval: int = 5
  seed: int = 1
  eval_seed: int = 12345
  tf32_prior: bool = True
  bf16: bool = False  # keep attention/LN in FP32/TF32 to avoid known prior BF16 divergence
  source_weights: dict[str, float] = field(default_factory=dict)
  category_weights: dict[str, float] = field(default_factory=dict)

  # Per-clip-name prefix, inclusive final clip-local frame of each startup window.
  startup_frame_ends: dict[str, int] = field(default_factory=dict)
  startup_reset_probability: float = 0.0
  startup_ce_weight: float = 1.0

  def validate(self) -> None:
    if self.d_model != P.D_MODEL:
      raise ValueError(f"CodePrior requires d_model={P.D_MODEL}, got {self.d_model}")
    if self.temperature <= 0 or not 0.0 < self.top_p <= 1.0:
      raise ValueError(f"Invalid sampling settings: top_p={self.top_p}, T={self.temperature}")

    if not 0 <= self.startup_reset_probability <= 1:
      raise ValueError("startup_reset_probability must be in [0, 1]")
    if not math.isfinite(self.startup_ce_weight) or self.startup_ce_weight <= 0:
      raise ValueError("startup_ce_weight must be finite and positive")
    if not self.startup_frame_ends and (
      self.startup_reset_probability or self.startup_ce_weight != 1.0
    ):
      raise ValueError("Startup sampling and CE weighting require startup_frame_ends")

  @classmethod
  def from_dict(cls, d: dict) -> Go2Stage2Cfg:
    d = dict(d)
    for k in ("betas", "push_impulses_mps"):
      if k in d and isinstance(d[k], list):
        d[k] = tuple(d[k])
    valid = {f for f in cls.__dataclass_fields__}
    return cls(**{k: v for k, v in d.items() if k in valid})

  def to_dict(self) -> dict:
    return asdict(self) | {
      "ff_size": P.FF_SIZE,
      "obs_dim": M.OBS_DIM,
      "encoder_dim": M.ENCODER_DIM,
      "history_dim": M.HISTORY_DIM,
      "action_dim": M.ACTION_DIM,
    }


def load_go2_teacher(path: Path) -> tuple[Tracker, dict]:
  """Load a frozen Go2 Stage 1 tracker checkpoint (prefers EMA weights)."""
  state = torch.load(path, map_location="cpu", weights_only=False)
  if str(state.get("stage", "1")) != "1":
    raise ValueError(f"Expected Stage 1 checkpoint, got stage={state.get('stage')!r}: {path}")
  cfg = state.get("cfg", {})
  enc_dim = int(cfg.get("encoder_dim", M.ENCODER_DIM))
  hist_dim = int(cfg.get("history_dim", M.HISTORY_DIM))
  act_dim = int(cfg.get("action_dim", M.ACTION_DIM))
  if (enc_dim, hist_dim, act_dim) != (M.ENCODER_DIM, M.HISTORY_DIM, M.ACTION_DIM):
    raise ValueError(
      f"Teacher dimensions {(enc_dim, hist_dim, act_dim)} do not match Go2 "
      f"{(M.ENCODER_DIM, M.HISTORY_DIM, M.ACTION_DIM)}"
    )
  tracker = Tracker(enc_dim, hist_dim, act_dim)
  tracker.load_state_dict(tracker_weights(state))
  tracker.eval().requires_grad_(False)
  ref_offsets = tuple(cfg.get("reference_offsets", M.DEFAULT_REFERENCE_OFFSETS))
  info = {
    "path": str(path),
    "sha256": file_sha256(path),
    "stage": str(state.get("stage", "1")),
    "robot": str(state.get("robot", "unitree_go2")),
    "iteration": int(state.get("iteration", -1)),
    "action_clip": float(cfg.get("action_clip", 5.0)),
    "reference_offsets": ref_offsets,
    "tracker_digest": tensor_digest(tracker.state_dict().values()),
  }
  return tracker, info


def _uprightness(quat_wxyz: torch.Tensor) -> torch.Tensor:
  return 1.0 - 2.0 * quat_wxyz[..., 1:3].square().sum(-1)


def _select_eval_clips(lib: M.Go2MotionLibrary, max_clips: int) -> list[str]:
  """Select diverse evaluation clips stratified across motion categories."""
  by_cat: dict[str, list[str]] = {}
  for c in lib.clips:
    if c["frames"] > M.POLICY_HZ:
      by_cat.setdefault(str(c.get("category", "default")), []).append(c["name"])
  if not by_cat:
    return [c["name"] for c in lib.clips[:max_clips]]
  for names in by_cat.values():
    names.sort()
  cats = sorted(by_cat)
  selected: list[str] = []
  idx = {cat: 0 for cat in cats}
  while len(selected) < max_clips:
    added = False
    for cat in cats:
      if len(selected) >= max_clips:
        break
      i = idx[cat]
      if i < len(by_cat[cat]):
        selected.append(by_cat[cat][i])
        idx[cat] = i + 1
        added = True
    if not added:
      break
  return selected


class _StartupWindows:
  """Resolve opt-in training windows once, then track reset and collected-frame exposure."""

  def __init__(self, lib: M.Go2MotionLibrary, cfg: Go2Stage2Cfg):
    self.prefixes = list(cfg.startup_frame_ends)
    self.probability = cfg.startup_reset_probability
    if any(
      not prefix or type(end) is not int or end < 0
      for prefix, end in cfg.startup_frame_ends.items()
    ):
      raise ValueError("Startup windows need nonempty clip prefixes and integer final frames >= 0")
    groups = []
    ends = []
    for clip in lib.clips:
      matches = [i for i, prefix in enumerate(self.prefixes, 1) if clip["name"].startswith(prefix)]
      if len(matches) > 1:
        raise ValueError(f"Overlapping startup prefixes for {clip['name']}")
      group = matches[0] if matches else 0
      groups.append(group)
      end = cfg.startup_frame_ends[self.prefixes[group - 1]] if group else -1
      if end >= clip["frames"] - 1:
        raise ValueError(f"Startup window exceeds the valid start frames of {clip['name']}")
      ends.append(end)
    for i, prefix in enumerate(self.prefixes, 1):
      if i not in groups:
        raise ValueError(f"No training clip matches startup prefix {prefix!r}")
    self.groups = torch.tensor(groups, device=lib.device)
    self.ends = torch.tensor(ends, device=lib.device)
    self.reset_counts = torch.zeros(len(self.prefixes), 3, dtype=torch.long, device=lib.device)
    self.num_resets = 0

  def sample(self, lib, sampler, n):
    clip, frame = lib.sample_start(sampler.sample(n))
    end = self.ends[clip]
    forced = (end >= 0) & (torch.rand(n, device=lib.device) < self.probability)
    startup_frame = (torch.rand(n, device=lib.device) * (end + 1)).long()
    frame = torch.where(forced, startup_frame, frame)
    group = self.groups[clip]
    for i in range(len(self.prefixes)):
      mask = group == i + 1
      self.reset_counts[i] += torch.stack(
        (mask.sum(), (mask & forced).sum(), (mask & (frame <= end)).sum())
      )
    self.num_resets += n
    return clip, frame

  def frame_groups(self, clip, frame):
    return torch.where(frame <= self.ends[clip], self.groups[clip], 0)

  def metrics(self, frame_groups, ce_weight):
    stats = {}
    n = frame_groups.numel()
    for i, (resets, forced, in_window) in enumerate(self.reset_counts.tolist()):
      tag = self.prefixes[i].rstrip("_")
      frames = int((frame_groups == i + 1).sum())
      stats[f"startup/{tag}/target_resets"] = resets
      stats[f"startup/{tag}/forced_resets"] = forced
      stats[f"startup/{tag}/window_resets"] = in_window
      stats[f"startup/{tag}/forced_fraction_of_target_resets"] = forced / max(resets, 1)
      stats[f"startup/{tag}/window_fraction_of_target_resets"] = in_window / max(resets, 1)
      stats[f"startup/{tag}/window_frames"] = frames
      stats[f"startup/{tag}/fraction_of_all_frames"] = frames / n
    fraction = (frame_groups != 0).float().mean().item()
    stats["startup/resets"] = self.num_resets
    stats["startup/fraction_of_all_frames"] = fraction
    stats["startup/fraction_of_total_ce_weight"] = (
      ce_weight * fraction / (1 - fraction + ce_weight * fraction)
    )
    self.num_resets = 0
    self.reset_counts.zero_()
    return stats


class Go2Stage2Trainer:
  """Teacher-forced supervised CodePrior training on frozen Go2 Stage 1 rollouts."""

  def __init__(
    self,
    cfg: Go2Stage2Cfg,
    motions: Path,
    teacher_path: Path,
    device: str,
    run_dir: Path | None = None,
  ):
    cfg.validate()
    self.cfg = cfg
    self.motions = Path(motions)
    self.device = device
    self.run_dir = Path(run_dir) if run_dir is not None else None
    torch.manual_seed(cfg.seed)

    self.teacher, self.teacher_info = load_go2_teacher(Path(teacher_path))
    self.teacher = self.teacher.to(device).eval().requires_grad_(False)
    self.action_clip = self.teacher_info["action_clip"]
    self.reference_offsets = self.teacher_info["reference_offsets"]
    if abs(cfg.action_clip - self.action_clip) > 1e-6:
      self.cfg.action_clip = self.action_clip

    self.kin, self.kin_base = M.build_go2_kinematics(device)
    for k in (self.kin, self.kin_base):
      k.requires_grad_(False)

    self.lib = M.Go2MotionLibrary(self.motions, device, split="train")
    bin_prior = M.compute_bin_prior(self.lib, cfg.source_weights, cfg.category_weights)
    self.uniform_sampler = M.ReturnSampler(
      self.lib.num_bins, device, mix=(1.0, 0.0, 0.0), bin_prior=bin_prior
    )
    steps = round(cfg.episode_seconds * M.POLICY_HZ)
    self.train_env = E.Go2RealEnv(
      cfg.num_envs,
      device,
      self.lib,
      self.uniform_sampler,
      self.kin,
      self.kin_base,
      cfg.gamma,
      steps,
      reset_perturbation=True,
      nominal_physics=False,
      cuda_graphs=False,
      reference_offsets=self.reference_offsets,
      sensor_noise=True,
    )
    self.startup = _StartupWindows(self.lib, cfg) if cfg.startup_frame_ends else None
    self.startup_buf = (
      torch.empty(cfg.rollout_steps, cfg.num_envs, dtype=torch.long, device=device)
      if self.startup
      else None
    )
    self._reset_training_env()

    eval_names = _select_eval_clips(self.lib, cfg.eval_envs)
    self.eval_lib = M.Go2MotionLibrary(self.motions, device, clip_names=eval_names)
    self.eval_env = E.Go2RealEnv(
      len(eval_names),
      device,
      self.eval_lib,
      None,
      self.kin,
      self.kin_base,
      cfg.gamma,
      steps,
      reset_perturbation=False,
      nominal_physics=True,
      cuda_graphs=False,
      reference_offsets=self.reference_offsets,
      sensor_noise=False,
    )

    self.prior = P.CodePrior(
      M.OBS_DIM,
      cfg.d_model,
      cfg.num_layers,
      cfg.num_heads,
      cfg.dropout,
      cfg.norm_ema_decay,
      cfg.norm_clamp,
    ).to(device)
    self.optimizer = torch.optim.AdamW(
      self.prior.parameters(),
      lr=cfg.lr,
      betas=cfg.betas,
      eps=cfg.eps,
      weight_decay=cfg.weight_decay,
      fused=device.startswith("cuda"),
    )

    self.iteration = 0
    self.transitions = 0
    self.collect_gen = torch.Generator(device=device).manual_seed(cfg.seed + 101)
    self.shuffle_gen = torch.Generator(device=device).manual_seed(cfg.seed + 202)
    self.obs_buf = torch.empty(cfg.rollout_steps, cfg.num_envs, M.OBS_DIM, device=device)
    self.tok_buf = torch.empty(
      cfg.rollout_steps, cfg.num_envs, P.NUM_TOKENS, dtype=torch.long, device=device
    )

  def _reset_training_env(self, ids=None):
    assignment = None
    if self.startup is not None:
      n = self.cfg.num_envs if ids is None else len(ids)
      assignment = self.startup.sample(self.lib, self.uniform_sampler, n)
    self.train_env.reset(ids, assignment=assignment)

  @torch.no_grad()
  def collect_rollout(self) -> dict[str, float]:
    """Collect ``rollout_steps`` fresh frozen-teacher transitions."""
    env = self.train_env
    cfg = self.cfg
    finished = failures = 0
    code_list = []
    for t in range(cfg.rollout_steps):
      obs_frame = env.history[:, -1]
      enc_in = env.encoder_inputs()
      latent, codes, _ = self.teacher.encode(enc_in)
      tokens = P.codes_to_tokens(codes)
      self.obs_buf[t] = obs_frame
      self.tok_buf[t] = tokens
      if t == 0:
        code_list.append((codes, tokens))

      hist_flat = env.history.reshape(cfg.num_envs, -1)
      action = self.teacher.decode(latent, hist_flat)
      if cfg.action_noise_std > 0:
        noise = torch.randn(action.shape, device=action.device, generator=self.collect_gen)
        action = action + cfg.action_noise_std * noise
      action = action.clamp(-self.action_clip, self.action_clip)

      out = env.step(action)
      if self.startup is not None:
        # These are the clip and frame used by this step's teacher, before the clock advanced.
        self.startup_buf[t] = self.startup.frame_groups(out["clip"], out["frame"])
      done = out["done"]
      if done.any():
        finished += int(done.sum())
        failures += int(out["failure"].sum())
        self._reset_training_env(done.nonzero(as_tuple=False).squeeze(-1))

    self.transitions += cfg.rollout_steps * cfg.num_envs
    stats = {
      "collect/finished": float(finished),
      "collect/failures": float(failures),
      "collect/failure_rate": float(failures / max(finished, 1)),
    }
    if self.startup is not None:
      stats |= self.startup.metrics(self.startup_buf, cfg.startup_ce_weight)
    if code_list:
      stats |= code_stats(code_list[0][0], code_list[0][1], "teacher_codes")
    return stats

  def optimize_pass(self) -> dict[str, float]:
    """One shuffled pass of teacher-forced cross-entropy over the collected buffer."""
    cfg = self.cfg
    obs_all = self.obs_buf.reshape(-1, M.OBS_DIM)
    tok_all = self.tok_buf.reshape(-1, P.NUM_TOKENS)
    n = obs_all.shape[0]
    bs = min(cfg.batch_size, n)

    self.prior.train()
    total_loss = 0.0
    total_acc = 0.0
    total_gnorm = 0.0
    pos_acc = torch.zeros(P.NUM_TOKENS, device=self.device)
    batches = 0
    use_bf16 = cfg.bf16 and self.device.startswith("cuda")

    with tf32(cfg.tf32_prior):
      for _ in range(cfg.mini_epochs):
        perm = torch.randperm(n, device=self.device, generator=self.shuffle_gen)
        for start in range(0, n - bs + 1, bs):
          idx = perm[start : start + bs]
          obs = obs_all[idx]
          tok = tok_all[idx]
          self.prior.obs_norm.update(obs)

          self.optimizer.zero_grad(set_to_none=True)
          with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = self.prior.logits(obs, tok)
            weighted = self.startup_buf is not None and cfg.startup_ce_weight != 1.0
            loss = F.cross_entropy(
              logits.reshape(-1, P.VOCAB).float(),
              tok.reshape(-1),
              label_smoothing=cfg.label_smoothing,
              reduction="none" if weighted else "mean",
            )
            if weighted:
              startup = self.startup_buf.flatten()[idx] != 0
              weights = 1.0 + startup.float() * (cfg.startup_ce_weight - 1.0)
              frame_ce = loss.view(-1, P.NUM_TOKENS).mean(-1)
              loss = (frame_ce * weights).sum() / weights.sum()
          loss.backward()
          gnorm = torch.nn.utils.clip_grad_norm_(
            self.prior.parameters(), cfg.grad_clip_norm, error_if_nonfinite=True
          )
          self.optimizer.step()

          with torch.no_grad():
            pred = logits.argmax(-1)
            correct = (pred == tok).float()
            total_loss += float(loss.item())
            total_acc += float(correct.mean().item())
            pos_acc += correct.mean(0)
            total_gnorm += float(gnorm.item())
            batches += 1

    denom = max(batches, 1)
    out = {
      "train/ce_loss": total_loss / denom,
      "train/perplexity": float(math.exp(min(total_loss / denom, 20.0))),
      "train/token_acc": total_acc / denom,
      "train/grad_norm": total_gnorm / denom,
    }
    for k in range(P.NUM_TOKENS):
      out[f"train/pos{k}_acc"] = float((pos_acc[k] / denom).item())
    return out

  @torch.no_grad()
  def evaluate(self) -> dict[str, float]:
    """Held-out teacher CE/accuracy + closed-loop unconditional survival evaluation."""
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(self.cfg.eval_seed)
      return self._evaluate()

  def _evaluate(self) -> dict[str, float]:
    cfg = self.cfg
    self.prior.eval()
    env = self.eval_env
    n = env.num_envs
    clips = torch.arange(n, device=self.device)
    frames = torch.zeros(n, dtype=torch.long, device=self.device)

    # 1) Teacher-forced accuracy on clean rollouts (weighted by active token count)
    env.reset(assignment=(clips, frames))
    ce_weighted = 0.0
    acc_weighted = 0.0
    active_samples = 0
    active = torch.ones(n, dtype=torch.bool, device=self.device)
    for _ in range(min(cfg.eval_steps, 200)):
      if not active.any():
        break
      obs = env.history[:, -1]
      enc_in = env.encoder_inputs()
      latent, codes, _ = self.teacher.encode(enc_in)
      tok = P.codes_to_tokens(codes)
      logits = self.prior.logits(obs, tok)
      cnt = int(active.sum().item())
      loss = F.cross_entropy(logits[active].reshape(-1, P.VOCAB).float(), tok[active].reshape(-1))
      acc = (logits[active].argmax(-1) == tok[active]).float().mean()
      ce_weighted += float(loss.item()) * cnt
      acc_weighted += float(acc.item()) * cnt
      active_samples += cnt

      action = self.teacher.decode(latent, env.history.reshape(n, -1)).clamp(
        -self.action_clip, self.action_clip
      )
      out = env.step(action)
      active = active & ~out["done"]

    # 2) Closed-loop unconditional generation from clip start poses
    env.reset(assignment=(clips, frames))
    gen = torch.Generator(device=self.device).manual_seed(cfg.eval_seed)
    alive = torch.ones(n, dtype=torch.bool, device=self.device)
    surv_steps = torch.zeros(n, dtype=torch.long, device=self.device)
    all_codes = []
    all_tokens = []
    for _ in range(cfg.eval_steps):
      obs = env.history[:, -1]
      u = torch.rand(n, P.NUM_TOKENS, device=self.device, generator=gen)
      tok, _ = self.prior.generate(obs, u, cfg.top_p, cfg.temperature)
      codes = P.tokens_to_codes(tok)
      if len(all_codes) < 50:
        all_codes.append(codes)
        all_tokens.append(tok)
      action = self.teacher.decode(codes / FSQ_HALF_LEVELS, env.history.reshape(n, -1)).clamp(
        -self.action_clip, self.action_clip
      )
      out = env.step(action)
      s_next = out["next_state"]
      fell = (
        (s_next[:, 2] < cfg.fall_height_m)
        | (_uprightness(s_next[:, 3:7]) < cfg.fall_uprightness)
        | ~torch.isfinite(s_next).all(-1)
      )
      surv_steps += alive.long()
      alive = alive & ~fell
      if not alive.any():
        break

    metrics = {
      "eval/teacher_ce": ce_weighted / max(active_samples, 1),
      "eval/teacher_acc": acc_weighted / max(active_samples, 1),
      "eval/closed_loop_survival_rate": float(alive.float().mean().item()),
      "eval/closed_loop_mean_survival_s": float(surv_steps.float().mean().item() / M.POLICY_HZ),
    }
    if all_codes:
      metrics |= code_stats(torch.cat(all_codes, 0), torch.cat(all_tokens, 0), "gen_codes")
    return metrics

  @torch.no_grad()
  def evaluate_quality(self) -> dict[str, float]:
    """GPC Table 9 style unconditional + push-impulse quality & diversity evaluation."""
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(self.cfg.eval_seed)
      return self._evaluate_quality()

  def _evaluate_quality(self) -> dict[str, float]:
    cfg = self.cfg
    self.prior.eval()
    n_starts = min(8, self.eval_lib.num_clips)
    k_rep = cfg.quality_rollouts_per_start
    total = n_starts * k_rep

    q_env = E.Go2RealEnv(
      total,
      self.device,
      self.eval_lib,
      None,
      self.kin,
      self.kin_base,
      cfg.gamma,
      cfg.quality_steps + 10,
      reset_perturbation=False,
      nominal_physics=True,
      cuda_graphs=False,
      reference_offsets=self.reference_offsets,
      sensor_noise=False,
    )
    starts = torch.arange(n_starts, device=self.device).repeat_interleave(k_rep)
    frames = torch.zeros(total, dtype=torch.long, device=self.device)
    # Use identical push directions across impulse magnitudes for fair attribution
    dir_gen = torch.Generator(device=self.device).manual_seed(cfg.eval_seed + 777)
    angles = torch.rand(total, device=self.device, generator=dir_gen) * (2.0 * math.pi)
    unit_xy = torch.stack((angles.cos(), angles.sin()), -1)
    out: dict[str, float] = {}

    try:
      for imp in cfg.push_impulses_mps:
        tag = f"push_{imp:.1f}".replace(".", "p")
        q_env.reset(assignment=(starts, frames))
        gen = torch.Generator(device=self.device).manual_seed(cfg.eval_seed)
        push_xy = unit_xy * imp

        root_traj = torch.zeros(cfg.quality_steps, total, 2, device=self.device)
        pose_traj = torch.zeros(cfg.quality_steps, total, M.NJ, device=self.device)
        vel_traj = torch.zeros(cfg.quality_steps, total, 3, device=self.device)
        ever_fell = torch.zeros(total, dtype=torch.bool, device=self.device)
        ever_diverged = torch.zeros(total, dtype=torch.bool, device=self.device)
        for step in range(cfg.quality_steps):
          if imp > 0 and step == cfg.push_step:
            qvel = q_env.env.sim.data.qvel
            v_adr = q_env.robot.indexing.free_joint_v_adr
            qvel[:, v_adr[0]] += push_xy[:, 0]
            qvel[:, v_adr[1]] += push_xy[:, 1]
          obs = q_env.history[:, -1]
          u = torch.rand(total, P.NUM_TOKENS, device=self.device, generator=gen)
          tok, _ = self.prior.generate(obs, u, cfg.top_p, cfg.temperature)
          codes = P.tokens_to_codes(tok)
          action = self.teacher.decode(
            codes / FSQ_HALF_LEVELS, q_env.history.reshape(total, -1)
          ).clamp(-self.action_clip, self.action_clip)
          res = q_env.step(action)
          s = res["next_state"]
          nonfinite = ~torch.isfinite(q_env.env.sim.data.qpos).all(-1) | ~torch.isfinite(s).all(-1)
          ever_diverged |= nonfinite
          step_fell = (
            nonfinite
            | (s[:, 2] < cfg.fall_height_m)
            | (_uprightness(s[:, 3:7]) < cfg.fall_uprightness)
          )
          ever_fell |= step_fell
          root_traj[step] = s[:, 0:2]
          pose_traj[step] = s[:, 13 : 13 + M.NJ]
          vel_traj[step] = s[:, 7:10]

        s_end = q_env.state()
        end_upright = (
          ~ever_diverged
          & (s_end[:, 2] >= cfg.fall_height_m)
          & (_uprightness(s_end[:, 3:7]) >= cfg.fall_uprightness)
          & torch.isfinite(s_end).all(-1)
        )
        no_fall = ~ever_fell & end_upright
        apd_root, apd_pose = [], []
        if k_rep > 1:
          for s_idx in range(n_starts):
            sl = slice(s_idx * k_rep, (s_idx + 1) * k_rep)
            r_sub = root_traj[:, sl].permute(1, 0, 2)
            p_sub = pose_traj[:, sl].permute(1, 0, 2)
            for i in range(k_rep):
              for j in range(i + 1, k_rep):
                apd_root.append((r_sub[i] - r_sub[j]).norm(dim=-1).mean())
                apd_pose.append((p_sub[i] - p_sub[j]).norm(dim=-1).mean())
        acc = (vel_traj[1:] - vel_traj[:-1]).norm(dim=-1) * M.POLICY_HZ
        out[f"quality/{tag}_survival_rate"] = float(end_upright.float().mean().item())
        out[f"quality/{tag}_no_fall_rate"] = float(no_fall.float().mean().item())
        out[f"quality/{tag}_mean_accel_mps2"] = float(acc.mean().item())
        if apd_root:
          out[f"quality/{tag}_apd_root_m"] = float(torch.stack(apd_root).mean().item())
          out[f"quality/{tag}_apd_pose_rad"] = float(torch.stack(apd_pose).mean().item())
    finally:
      q_env.env.close()
    return out

  def policy_state(self) -> dict:
    return {
      "stage": "2",
      "robot": "unitree_go2",
      "iteration": self.iteration,
      "transitions": self.transitions,
      "prior": {k: v.cpu() for k, v in self.prior.state_dict().items()},
      "tracker": {k: v.cpu() for k, v in self.teacher.state_dict().items()},
      "teacher": self.teacher_info,
      "cfg": self.cfg.to_dict(),
    }

  def save_checkpoint(self, run_dir: Path, numbered: bool = False) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = self.policy_state()
    latest = ckpt_dir / "latest.pt"
    tmp = ckpt_dir / ".latest.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(latest)
    if numbered:
      dst = ckpt_dir / f"policy_{self.iteration:07d}.pt"
      torch.save(state, dst)
      return dst
    return latest

  def save_resume(self, run_dir: Path) -> Path:
    path = run_dir / "resume.pt"
    tmp = run_dir / ".resume.pt.tmp"
    torch.save(
      self.policy_state()
      | {
        "optimizer": self.optimizer.state_dict(),
        "collect_rng": self.collect_gen.get_state().cpu(),
        "shuffle_rng": self.shuffle_gen.get_state().cpu(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(self.device)
        if self.device.startswith("cuda")
        else None,
      },
      tmp,
    )
    tmp.replace(path)
    return path

  def init_from(self, path: Path) -> None:
    """Warm-start prior weights from an existing Stage 2 checkpoint (e.g. after Stage 1 update)."""
    state = torch.load(path, map_location=self.device, weights_only=False)
    if str(state.get("stage")) != "2":
      raise ValueError(
        f"Expected Stage 2 checkpoint for --init-from, got stage={state.get('stage')!r}"
      )
    self.prior.load_state_dict(state["prior"])

  def load_resume(self, path: Path) -> None:
    state = torch.load(path, map_location=self.device, weights_only=False)
    saved_digest = state.get("teacher", {}).get("tracker_digest")
    if saved_digest and saved_digest != self.teacher_info["tracker_digest"]:
      raise ValueError(
        f"Resume teacher mismatch: checkpoint expects {saved_digest}, "
        f"got {self.teacher_info['tracker_digest']}"
      )
    self.prior.load_state_dict(state["prior"])
    self.optimizer.load_state_dict(state["optimizer"])
    self.iteration = int(state["iteration"])
    self.transitions = int(state["transitions"])
    if "collect_rng" in state:
      self.collect_gen.set_state(state["collect_rng"].cpu())
    if "shuffle_rng" in state:
      self.shuffle_gen.set_state(state["shuffle_rng"].cpu())
    if "rng" in state:
      torch.set_rng_state(state["rng"].cpu())
    if state.get("cuda_rng") is not None and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)

  def train(self, target_iterations: int) -> dict[str, float]:
    run_dir = self.run_dir
    if run_dir is not None:
      run_dir.mkdir(parents=True, exist_ok=True)
      (run_dir / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2) + "\n")
    metrics_file = (run_dir / "metrics.jsonl") if run_dir is not None else None
    last_metrics: dict[str, float] = {}
    t0 = time.perf_counter()

    while self.iteration < target_iterations:
      self.iteration += 1
      t_iter = time.perf_counter()
      c_stats = self.collect_rollout()
      o_stats = self.optimize_pass()
      dt = time.perf_counter() - t_iter
      rec: dict[str, float] = (
        {
          "iteration": float(self.iteration),
          "transitions": float(self.transitions),
          "perf/iter_s": dt,
          "perf/fps": (self.cfg.rollout_steps * self.cfg.num_envs) / max(dt, 1e-6),
          "perf/elapsed_s": time.perf_counter() - t0,
        }
        | c_stats
        | o_stats
      )

      if self.cfg.eval_interval > 0 and (
        self.iteration % self.cfg.eval_interval == 0 or self.iteration == target_iterations
      ):
        rec |= self.evaluate()

      if self.cfg.quality_interval > 0 and (
        self.iteration % self.cfg.quality_interval == 0 or self.iteration == target_iterations
      ):
        rec |= self.evaluate_quality()

      if run_dir is not None and (
        self.iteration % self.cfg.checkpoint_interval == 0 or self.iteration == target_iterations
      ):
        self.save_checkpoint(run_dir, numbered=True)
        self.save_resume(run_dir)

      if metrics_file is not None:
        with metrics_file.open("a") as f:
          f.write(json.dumps(rec) + "\n")

      if (
        self.iteration % self.cfg.log_interval == 0
        or self.iteration == 1
        or self.iteration == target_iterations
      ):
        ev = (
          f" | eval_surv={rec['eval/closed_loop_survival_rate']:.2f}"
          f" ({rec['eval/closed_loop_mean_survival_s']:.2f}s)"
          if "eval/closed_loop_survival_rate" in rec
          else ""
        )
        print(
          f"[Go2 Stage2 iter {self.iteration:05d}] "
          f"ce={rec['train/ce_loss']:.4f} acc={rec['train/token_acc']:.3f} "
          f"ppl={rec['train/perplexity']:.2f} fps={rec['perf/fps']:.0f}{ev}",
          flush=True,
        )
      last_metrics = rec
    return last_metrics

  def close(self) -> None:
    self.train_env.env.close()
    self.eval_env.env.close()
