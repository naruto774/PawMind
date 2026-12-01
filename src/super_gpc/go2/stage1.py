"""Go2 SuperMimic Stage 1: real replay, learned dynamics and FSQ policy optimization."""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from super_gpc.asset_zoo.robots.unitree_go2 import MJCF_SHA256
from super_gpc.go2 import mdp as M
from super_gpc.go2.env import Go2RealEnv
from super_gpc.rl.networks import FSQ_DIM, FSQ_HALF_LEVELS, Critic, Tracker, WorldModel
from super_gpc.rl.optim import MuonAdam
from super_gpc.tasks.tracking.rl.stage1 import _grad_norm_t, fsq_stats


@dataclass
class Go2Stage1Cfg:
  num_envs: int = 512
  replay_capacity: int = 512
  initial_fill_steps: int = 64
  model_window: int = 8
  model_batches: int = 6
  model_batch_size: int = 1024
  actor_batch: int = 1024
  actor_microbatch: int = 128
  horizon: int = 32
  critic_epochs: int = 4
  critic_minibatches: int = 4
  action_noise_std: float = 0.1
  action_clip: float = 5.0
  utd: float = 0.4
  lr: float = 4e-4
  actor_lr_multiplier: float = 2.0
  reward_scale: float = 0.02
  contact_weight: float = 0.25
  policy_ema_decay: float = 0.995
  compile: bool = False
  bf16: bool = True
  cuda_graphs: bool = False
  eval_envs: int = 64
  eval_steps: int = 500
  eval_interval: int = 500
  checkpoint_interval: int = 500
  episode_steps: int = 500
  gamma: float = 0.99
  lam: float = 0.95
  grad_clip_norm: float = 1.0
  seed: int = 1
  reference_offsets: tuple[int, ...] = M.DEFAULT_REFERENCE_OFFSETS
  source_weights: dict[str, float] = field(default_factory=dict)
  category_weights: dict[str, float] = field(default_factory=dict)
  recent_share: float = 0.0

  def to_dict(self):
    return asdict(self)


class Go2Stage1Trainer:
  def __init__(self, cfg, motions, device):
    self.cfg, self.device = cfg, str(device)
    if not (max(M.HISTORY, cfg.model_window) <= cfg.initial_fill_steps <= cfg.replay_capacity):
      raise ValueError("Replay fill must cover history and model window and fit the capacity")
    if cfg.reward_scale <= 0 or not 0 < cfg.gamma < 1 or cfg.utd <= 0:
      raise ValueError("Expected positive reward scale and UTD, and discount in (0,1)")
    for k in (
      "num_envs",
      "actor_batch",
      "actor_microbatch",
      "model_batch_size",
      "model_batches",
      "model_window",
      "horizon",
      "critic_epochs",
      "critic_minibatches",
      "eval_steps",
      "eval_envs",
      "episode_steps",
      "checkpoint_interval",
      "eval_interval",
    ):
      if getattr(cfg, k) < 1:
        raise ValueError(f"{k} must be positive")
    torch.manual_seed(cfg.seed)
    self.kin, self.kin_base = M.build_go2_kinematics(device)
    self.lib = M.Go2MotionLibrary(motions, device, split="train")
    bin_prior = M.compute_bin_prior(self.lib, cfg.source_weights, cfg.category_weights)
    self.sampler = M.ReturnSampler(
      self.lib.num_bins, device, bin_prior=bin_prior, recent_share=cfg.recent_share,
      bin_clip=self.lib.bin_clip if cfg.recent_share else None, focus_seed=cfg.seed,
    )
    shared = dict(
      reference_offsets=cfg.reference_offsets,
      reward_scale=cfg.reward_scale,
      cuda_graphs=cfg.cuda_graphs,
    )
    self.train_env = Go2RealEnv(
      cfg.num_envs,
      device,
      self.lib,
      self.sampler,
      self.kin,
      self.kin_base,
      cfg.gamma,
      cfg.episode_steps,
      **shared,
    )
    clips = json.loads((Path(motions) / "clips.json").read_text())
    names = sorted(c["name"] for c in clips if c.get("split") == "val") or sorted(
      c["name"] for c in self.lib.clips
    )
    indices = [
      i * len(names) // min(len(names), cfg.eval_envs)
      for i in range(min(len(names), cfg.eval_envs))
    ]
    self.eval_lib = M.Go2MotionLibrary(motions, device, clip_names=[names[i] for i in indices])
    self.eval_env = Go2RealEnv(
      cfg.eval_envs,
      device,
      self.eval_lib,
      None,
      self.kin,
      self.kin_base,
      cfg.gamma,
      cfg.eval_steps,
      reset_perturbation=False,
      nominal_physics=True,
      sensor_noise=False,
      **shared,
    )
    self.tracker = Tracker(M.ENCODER_DIM, M.HISTORY_DIM, M.NJ).to(device)
    self.world = WorldModel(
      M.LOCAL_STATE_DIM, M.NJ, M.CONTEXT_DIM, M.INCREMENT_DIM, M.STATE_ERROR_DIM
    ).to(device)
    self.critic = Critic(M.LOCAL_STATE_DIM + M.CONTEXT_DIM + M.NJ + M.ENCODER_DIM + 7).to(device)
    self.critic.VALUE_SCALE = 100.0 * cfg.reward_scale
    self.ema = copy.deepcopy(self.tracker).eval().requires_grad_(False)
    use_cuda = self.device.startswith("cuda")
    self.opt_world = MuonAdam(
      self.world, [self.world.dynamics], cfg.lr, betas=(0.9, 0.999), fused=use_cuda
    )
    self.opt_actor = MuonAdam(
      self.tracker,
      [self.tracker.encoder, self.tracker.decoder],
      cfg.lr * cfg.actor_lr_multiplier,
      fused=use_cuda,
    )
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr, fused=use_cuda)
    self.replay = M.Go2Replay(cfg.replay_capacity, cfg.num_envs, device)
    self.ref_contact = None
    if cfg.contact_weight:
      contacts = []
      for i, n in enumerate(self.lib.lengths.tolist()):
        frame = torch.arange(n, device=device)
        s = self.lib.state(torch.full_like(frame, i), frame)
        contacts.append(M.calibrated_reference_contact(self.kin(s)))
      self.ref_contact = torch.cat(contacts)
    self.iteration = 0
    self.normalizers_fitted = False
    self._step = (
      torch.compile(self._imagine_step, dynamic=False) if cfg.compile else self._imagine_step
    )

  def close(self):
    self.train_env.env.close()
    self.eval_env.env.close()

  @torch.no_grad()
  def collect(self, steps):
    env = self.train_env
    metrics = []
    for _ in range(steps):
      a = self.tracker(env.encoder_inputs(), env.history.flatten(1))
      a = (a + self.cfg.action_noise_std * torch.randn_like(a)).clamp(
        -self.cfg.action_clip, self.cfg.action_clip
      )
      out = env.step(a, auto_reset=True)
      self.replay.add(**{k: out[k] for k in self.replay.data})
      terms = out["metrics"]
      metrics.append(
        torch.stack(
          (
            out["reward"].mean(),
            out["failure"].float().mean(),
            terms["err_anchor_pos_m"].mean(),
            terms["actuator_saturation"].mean(),
          )
        )
      )
    if not metrics:
      return {}
    return dict(
      zip(
        ("real/reward", "real/failure_rate", "real/root_error_m", "real/actuator_saturation"),
        torch.stack(metrics).mean(0).unbind(),
        strict=True,
      )
    )

  def _critic_features(self, state, prev, ctx, clip, frame, ref, encoder):
    remaining = (self.lib.lengths[clip] - 1 - frame).clamp(0, 500).float()[:, None] / 500
    return torch.cat(
      (
        M.local_state(state),
        ctx,
        prev,
        encoder,
        M.anchor_errors(self.kin_base, state, ref),
        remaining,
      ),
      -1,
    )

  @torch.no_grad()
  def initial_fill(self):
    self.train_env.reset()
    self.collect(self.cfg.initial_fill_steps)
    n = min(8192, max(2, self.replay.size * self.cfg.num_envs))
    start = self.replay.sample_starts(n, M.HISTORY)
    s, hist = start["state"], start["history"]
    clip, frame = start["clip"].long(), start["frame"].long()
    ref, fut = M.reference_window(self.lib, clip, frame, self.cfg.reference_offsets)
    enc = M.encoder_features(self.kin_base, s, ref, fut)
    self.tracker.encoder_norm.fit(enc)
    hn = self.tracker.history_norm
    hn.fit(hist.flatten(1))
    hn.mean.view(M.HISTORY, -1)[:, M.PREV_ACTION] = 0.0
    hn.std.view(M.HISTORY, -1)[:, M.PREV_ACTION] = 1.0
    ctx = M.normalize_context(start["context"])
    cn = self.critic.norm
    cn.fit(self._critic_features(s, hist[:, -1, M.PREV_ACTION], ctx, clip, frame, ref, enc))
    sl = slice(M.LOCAL_STATE_DIM, M.LOCAL_STATE_DIM + M.CONTEXT_DIM + M.NJ)
    cn.mean[sl], cn.std[sl] = 0.0, 1.0
    t, e = self.replay.sample_windows(n, 1)
    w = self.replay.window(t, e, 1, ("state", "next_state"))
    s, nxt = w["state"][:, 0], w["next_state"][:, 0]
    self.world.local_norm.fit(M.local_state(s))
    self.world.increment_norm.fit(M.increment(s, nxt), min_std=1e-4)
    self.world.error_norm.fit(M.state_error(s, nxt), min_std=1e-4)
    self.ema.load_state_dict(self.tracker.state_dict())
    self.normalizers_fitted = True

  def _amp(self):
    return torch.autocast(
      "cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16 and self.device.startswith("cuda")
    )

  def _predict(self, s, a, ctx):
    with self._amp():
      inc = self.world.increment(M.local_state(s), a, ctx)
    return M.compose(s, inc.float())

  def _world_update(self):
    cfg = self.cfg
    t, e, valid = self.replay.sample_windows_fixed(cfg.model_batch_size, cfg.model_window)
    w = self.replay.window(t, e, cfg.model_window, ("state", "next_state", "action", "context"))
    s = w["state"][:, 0]
    ctx = M.normalize_context(w["context"][:, 0])
    error = 0.0
    for j in range(cfg.model_window):
      s = self._predict(s, w["action"][:, j], ctx)
      error = error + (
        M.state_error(w["next_state"][:, j], s) / self.world.error_norm.std
      ).square().mean(-1)
    loss = (error * valid).sum() / valid.sum().clamp_min(1)
    self.opt_world.zero_grad()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
      self.world.parameters(), cfg.grad_clip_norm, error_if_nonfinite=True
    )
    self.opt_world.step()
    return {
      "model/loss": loss.detach(),
      "model/grad_norm": grad,
      "model/valid_window_fraction": valid.float().mean(),
    }

  def _imagine_step(self, s, hist, ctx, bias, clip, frame, ref, fut, target, contacts, noise):
    env, cfg = self.train_env, self.cfg
    prev = hist[:, -1, M.PREV_ACTION]
    enc = M.encoder_features(self.kin_base, s, ref, fut)
    cf = self._critic_features(s, prev, ctx, clip, frame, ref, enc).detach()
    lat, codes, bounded = self.tracker.encode(enc)
    with self._amp():
      act = self.tracker.decode(lat, hist.flatten(1))
    act = act.float().clamp(-cfg.action_clip, cfg.action_clip)
    nxt = self._predict(s, act, ctx)
    bodies = self.kin(nxt)
    r = M.tracking_reward(
      bodies, self.kin(target), act, prev, nxt[:, 13:25], env.soft_lo, env.soft_hi
    )["total"]
    if cfg.contact_weight:
      r = r + M.contact_bonus(bodies, contacts, cfg.contact_weight)
    obs = M.actor_observation(nxt, act, bias, env.default_q) + noise
    return (
      nxt,
      torch.cat((hist[:, 1:], obs[:, None]), 1),
      r * cfg.reward_scale,
      M.soft_failure(nxt, target),
      cf,
      codes.detach(),
      bounded.detach(),
    )

  def _imagine(self, batch):
    cfg, lib = self.cfg, self.lib
    start = self.replay.sample_starts(batch, M.HISTORY)
    s, hist = start["state"], start["history"]
    ctx, bias = M.normalize_context(start["context"]), start["context"][:, 5:17]
    clip, frame = start["clip"].long(), start["frame"].long()
    last = lib.lengths[clip] - 1
    survival = torch.ones_like(frame, dtype=s.dtype)
    valid = torch.ones_like(survival)
    total = torch.zeros_like(survival)
    features, rewards, ends, valids = [], [], [], []
    for t in range(cfg.horizon):
      ref, fut = M.reference_window(lib, clip, frame, cfg.reference_offsets)
      nf = torch.minimum(frame + 1, last)
      contact = self.ref_contact[lib.offsets[clip] + nf] if self.ref_contact is not None else None
      noise = (2 * torch.rand_like(hist[:, 0]) - 1) * self.train_env.noise
      s, hist, r, fail, cf, codes, bounded = self._step(
        s, hist, ctx, bias, clip, frame, ref, fut, lib.state(clip, nf), contact, noise
      )
      if t == 0:
        codes0, bounded0 = codes, bounded
      end = torch.where(nf >= last, 1.0, fail)
      total = total + cfg.gamma**t * survival * r
      features.append(cf)
      rewards.append(r.detach())
      ends.append(end.detach())
      valids.append(valid)
      survival = survival * (1 - end)
      valid = valid * (nf < last)
      frame = nf
    ref, fut = M.reference_window(lib, clip, frame, cfg.reference_offsets)
    cf = self._critic_features(
      s,
      hist[:, -1, M.PREV_ACTION],
      ctx,
      clip,
      frame,
      ref,
      M.encoder_features(self.kin_base, s, ref, fut),
    )
    features.append(cf.detach())
    total = total + cfg.gamma**cfg.horizon * survival * self.critic(cf)
    loss = -total.mean() / cfg.horizon
    (loss * (batch / cfg.actor_batch)).backward()
    return (
      loss.detach(),
      [torch.stack(v) for v in (features, rewards, ends, valids)],
      codes0,
      bounded0,
    )

  def _policy_update(self):
    cfg = self.cfg
    self.opt_actor.zero_grad()
    self.world.requires_grad_(False)
    self.critic.requires_grad_(False)
    chunks, codes, bounded = [], [], []
    loss = 0.0
    try:
      for i in range(0, cfg.actor_batch, cfg.actor_microbatch):
        n = min(cfg.actor_microbatch, cfg.actor_batch - i)
        value, data, cd, bd = self._imagine(n)
        loss = loss + value * (n / cfg.actor_batch)
        chunks.append(data)
        codes.append(cd)
        bounded.append(bd)
    finally:
      self.world.requires_grad_(True)
      self.critic.requires_grad_(True)
    stats = {
      "actor/loss": loss,
      "actor/encoder_grad_norm": _grad_norm_t(self.tracker.encoder.parameters()),
      "actor/decoder_grad_norm": _grad_norm_t(self.tracker.decoder.parameters()),
      **fsq_stats(torch.cat(codes), torch.cat(bounded)),
    }
    torch.nn.utils.clip_grad_norm_(
      self.tracker.parameters(), cfg.grad_clip_norm, error_if_nonfinite=True
    )
    torch.nn.utils.clip_grad_value_(self.tracker.parameters(), 0.1)
    self.opt_actor.step()
    feats, rewards, ends, valid = [torch.cat(group, dim=1) for group in zip(*chunks, strict=True)]
    with torch.no_grad():
      values = self.critic(feats)
      targets = torch.empty_like(rewards)
      carry = values[-1]
      for t in reversed(range(cfg.horizon)):
        carry = rewards[t] + cfg.gamma * (1 - ends[t]) * (
          (1 - cfg.lam) * values[t + 1] + cfg.lam * carry
        )
        targets[t] = carry
    x, y, mask = feats[:-1].flatten(0, 1), targets.flatten(), valid.flatten()
    for _ in range(cfg.critic_epochs):
      for idx in torch.randperm(len(y), device=self.device).chunk(cfg.critic_minibatches):
        critic_loss = ((self.critic(x[idx]) - y[idx]).square() * mask[idx]).sum() / mask[
          idx
        ].sum().clamp_min(1)
        self.opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
          self.critic.parameters(), cfg.grad_clip_norm, error_if_nonfinite=True
        )
        self.opt_critic.step()
    return stats | {"critic/loss": critic_loss.detach()}

  def train_iteration(self):
    if not self.normalizers_fitted:
      self.initial_fill()
    cfg = self.cfg
    steps = math.floor((self.iteration + 1) / cfg.utd + 1e-9) - math.floor(
      self.iteration / cfg.utd + 1e-9
    )
    stats = self.collect(steps)
    for _ in range(cfg.model_batches):
      stats.update(self._world_update())
    stats.update(self._policy_update())
    with torch.no_grad():
      decay = min(cfg.policy_ema_decay, (self.iteration + 1) / (self.iteration + 10))
      for ema, p in zip(self.ema.parameters(), self.tracker.parameters(), strict=True):
        ema.lerp_(p, 1 - decay)
    self.sampler.accumulate_history()
    self.iteration += 1
    return {k: float(v) for k, v in stats.items()}

  @torch.no_grad()
  def evaluate(self):
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(self.cfg.seed)
      return self._evaluate()

  def _evaluate(self):
    cfg, env = self.cfg, self.eval_env
    ids = torch.arange(env.num_envs, device=self.device)
    clips = ids % env.lib.num_clips
    # Repeated worlds for a clip cover evenly spaced starting phases.
    group = ids // env.lib.num_clips
    count = (env.num_envs - 1 - clips) // env.lib.num_clips + 1
    start = group * (env.lib.lengths[clips] - 1) // count
    env.reset(assignment=(clips, start))
    available = (env.lib.lengths[clips] - 1 - start).clamp(max=cfg.eval_steps)
    active = torch.ones_like(ids, dtype=torch.bool)
    returns = torch.zeros_like(ids, dtype=torch.float)
    root_sq, joint_sq, steps, failures = (torch.zeros((), device=self.device) for _ in range(4))
    levels = torch.arange(-FSQ_HALF_LEVELS, FSQ_HALF_LEVELS + 1, device=self.device)
    hist = torch.zeros(FSQ_DIM, len(levels), device=self.device)
    for t in range(cfg.eval_steps):
      latent, codes, _ = self.ema.encode(env.encoder_inputs())
      act = self.ema.decode(latent, env.history.flatten(1)).clamp(-cfg.action_clip, cfg.action_clip)
      out = env.step(act)
      ref = env.lib.state(clips, env.cmd.frame)
      diff = out["next_state"] - ref
      root_sq += (diff[:, :3].square().sum(-1) * active).sum()
      joint_sq += (diff[:, 13:25].square().mean(-1) * active).sum()
      returns += cfg.gamma**t * out["diagnostic_reward"] * active
      hist += ((codes[..., None] == levels) * active[:, None, None]).sum(0)
      failures += (active & out["failure"]).sum()
      steps += active.sum()
      active &= ~out["done"]
      if not active.any():
        break
      # Keep ended worlds finite while their peers finish. They never contribute again.
      env.reset(out["done"].nonzero().flatten(), assignment=(clips, start))
    p = hist / hist.sum(1, keepdim=True).clamp_min(1)
    return {
      "eval/normalized_return": float(
        (returns / M.max_discounted_return(available, cfg.gamma)).mean()
      ),
      "eval/failure_count": int(failures),
      "eval/survivors": env.num_envs - int(failures),
      "eval/root_pos_rmse_m": float((root_sq / steps).sqrt()),
      "eval/joint_rmse_rad": float((joint_sq / steps).sqrt()),
      "eval/fsq_levels_used_mean": float((hist > 0).float().sum(-1).mean()),
      "eval/fsq_entropy": float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean()),
    }

  def policy_state(self):
    dims = dict(
      obs_dim=M.OBS_DIM,
      encoder_dim=M.ENCODER_DIM,
      history_dim=M.HISTORY_DIM,
      action_dim=M.ACTION_DIM,
      state_dim=M.STATE_DIM,
    )
    return dict(
      stage="1",
      robot="unitree_go2",
      iteration=self.iteration,
      tracker=self.tracker.state_dict(),
      ema=self.ema.state_dict(),
      world=self.world.state_dict(),
      critic=self.critic.state_dict(),
      cfg=self.cfg.to_dict() | dims,
    )

  def save(self, run_dir):
    run_dir = Path(run_dir)
    directory = run_dir / "checkpoints"
    directory.mkdir(exist_ok=True, parents=True)
    state = self.policy_state()
    policy = directory / f"policy_{self.iteration:07d}.pt"
    tmp = policy.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(policy)
    latest = directory / "latest.tmp"
    latest.unlink(missing_ok=True)
    os.link(policy, latest)
    latest.replace(directory / "latest.pt")
    state.update(
      opt_world=self.opt_world.state_dict(),
      opt_actor=self.opt_actor.state_dict(),
      opt_critic=self.opt_critic.state_dict(),
      sampler=self.sampler.state_dict(),
      replay=self.replay.state_dict(),
      rng=torch.get_rng_state(),
      next_episode_id=self.train_env.next_episode_id,
      cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.startswith("cuda") else None,
      clips=[(c["name"], c["frames"]) for c in self.lib.clips],
      manifest=self.lib.manifest,
      mjcf_sha256=MJCF_SHA256,
    )
    tmp = run_dir / "resume.tmp"
    torch.save(state, tmp)
    tmp.replace(run_dir / "resume.pt")

  def init_from(self, path):
    """Warm-start network weights & normalizers from an existing Stage 1 checkpoint on a new corpus."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if str(ck.get("stage")) != "1" or ck.get("robot") != "unitree_go2":
      raise ValueError(f"Expected Go2 Stage 1 checkpoint for --init-from, got {ck.get('stage')!r}")
    for key in ("tracker", "ema", "world", "critic"):
      getattr(self, key).load_state_dict(ck[key])
    # Prefill fresh replay buffer with the warm-started policy without refitting normalizers.
    self.train_env.reset()
    self.collect(self.cfg.initial_fill_steps)
    self.normalizers_fitted = True

  def load(self, path):
    ck = torch.load(path, map_location="cpu", mmap=True)
    if (ck["cfg"]["num_envs"], ck["cfg"]["replay_capacity"]) != (
      self.cfg.num_envs,
      self.cfg.replay_capacity,
    ):
      raise ValueError("Resume requires the saved replay capacity and environment count")
    if (
      ck.get("manifest", self.lib.manifest) != self.lib.manifest
      or ck.get("mjcf_sha256", MJCF_SHA256) != MJCF_SHA256
    ):
      raise ValueError("Resume requires the saved motion manifest and MJCF")
    if (
      ck["stage"] != "1"
      or ck["robot"] != "unitree_go2"
      or ck["clips"] != [(c["name"], c["frames"]) for c in self.lib.clips]
    ):
      raise ValueError("Resume checkpoint does not match the Go2 training corpus")
    for key in (
      "tracker",
      "ema",
      "world",
      "critic",
      "opt_world",
      "opt_actor",
      "opt_critic",
      "replay",
    ):
      getattr(self, key).load_state_dict(ck[key])
    self.sampler.load_state_dict(ck["sampler"], restore_sampling_config=False)
    self.iteration = ck["iteration"]
    self.normalizers_fitted = True
    self.train_env.next_episode_id = ck["next_episode_id"]
    torch.set_rng_state(ck["rng"])
    if ck["cuda_rng"] is not None and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(ck["cuda_rng"], self.device)
    self.train_env.reset()

  def train(self, run_dir, iterations):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "metrics.jsonl").open("a") as log:
      while self.iteration < iterations:
        metrics = self.train_iteration()
        final = self.iteration == iterations
        if final or self.iteration % self.cfg.eval_interval == 0:
          metrics.update(self.evaluate())
        log.write(json.dumps(dict(iteration=self.iteration, **metrics), allow_nan=False) + "\n")
        log.flush()
        if final or self.iteration % self.cfg.checkpoint_interval == 0:
          self.save(run_dir)
