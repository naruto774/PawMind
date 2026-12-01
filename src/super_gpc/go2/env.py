"""Go2 tracking on the nominal MJLab Go2 scene, with explicit episode boundaries."""

from __future__ import annotations

from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.nan_guard import NanGuard

from super_gpc.asset_zoo.robots.unitree_go2 import HOME, JOINT_NAMES
from super_gpc.go2 import mdp as M
from super_gpc.tasks.tracking.config.unitree_go2.env_cfgs import unitree_go2_tracking_env_cfg
from super_gpc.tasks.tracking.mdp.commands import RESET_POSE_RANGE, RESET_VELOCITY_RANGE
from super_gpc.tasks.tracking.rl.real_env import GraphedFn, capture_set_const


def make_go2_tracking_env_cfg(num_envs=256, nominal_physics=False, reset_perturbation=True):
  cfg = unitree_go2_tracking_env_cfg(num_envs)
  cfg.commands = {
    "motion": M.Go2MotionCommandCfg(
      pose_range=RESET_POSE_RANGE if reset_perturbation else {},
      velocity_range=RESET_VELOCITY_RANGE if reset_perturbation else {},
      joint_position_range=(-0.1, 0.1) if reset_perturbation else (0.0, 0.0),
    )
  }
  cfg.events = {
    "physics": EventTermCfg(
      func=M.Go2PhysicsRandomization, mode="reset", params={"nominal": nominal_physics}
    )
  }
  if not nominal_physics:
    # Equal geom priority combines sliding friction by max. Let each foot
    # determine its own coefficient even below the nominal ground value of 1.
    (ground,) = cfg.scene.terrain.collisions
    cfg.scene.terrain.collisions = (replace(ground, friction=(0.4, *ground.friction[1:])),)
  return cfg


class Go2RealEnv:
  def __init__(
    self,
    num_envs,
    device,
    library,
    sampler,
    kin,
    kin_base,
    gamma,
    episode_steps,
    reset_perturbation=True,
    nominal_physics=False,
    cuda_graphs=False,
    reference_offsets=M.DEFAULT_REFERENCE_OFFSETS,
    reward_scale=1.0,
    sensor_noise=True,
  ):
    cfg = make_go2_tracking_env_cfg(num_envs, nominal_physics, reset_perturbation)
    self.device, self.num_envs = device, num_envs
    self.lib, self.sampler, self.kin, self.kin_base = library, sampler, kin, kin_base
    self.reference_offsets = M.validate_reference_offsets(reference_offsets)
    self.reward_scale, self.gamma, self.episode_steps = reward_scale, gamma, episode_steps
    self.env = ManagerBasedRlEnv(cfg, device=device)
    self.robot = self.env.scene["robot"]
    self.a2t = torch.tensor([self.robot.joint_names.index(n) for n in JOINT_NAMES], device=device)
    term = self.env.action_manager.get_term("joint_pos")
    self.action_order = [
      JOINT_NAMES.index(self.robot.joint_names[i]) for i in term.target_ids.tolist()
    ]
    self.cmd = self.env.command_manager.get_term("motion")
    self.cmd.attach(library, sampler, self.a2t)
    self.phys = self.env.event_manager.get_term_cfg("physics").func
    self.default_q = torch.tensor(HOME, device=device)
    soft = self.robot.data.soft_joint_pos_limits[0, self.a2t]
    self.soft_lo, self.soft_hi = soft.unbind(-1)
    self.noise = M.noise_scale(device)
    if not sensor_noise:
      self.noise.zero_()
    self.history = torch.zeros(num_envs, M.HISTORY, M.OBS_DIM, device=device)
    self.prev_action = torch.zeros(num_envs, M.ACTION_DIM, device=device)
    self.ep_len = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.episode = torch.zeros_like(self.ep_len)
    self.next_episode_id = 0
    self.ep_return = torch.zeros(num_envs, device=device)
    self.ep_disc_return = torch.zeros_like(self.ep_return)
    self.done = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self._features = lambda s, now, fut: M.encoder_features(kin_base, s, now, fut)
    self._outcome = self._reward
    if cuda_graphs and str(device).startswith("cuda"):
      self._features, self._outcome = GraphedFn(self._features), GraphedFn(self._outcome)
      capture_set_const(self.env)

  @property
  def context(self):
    return self.phys.context

  def state(self):
    return M.robot_generalized_state(self.robot, self.env.scene.env_origins, self.a2t)

  def observe(self, state, prev_action, ids=None):
    ctx = self.context if ids is None else self.context[ids]
    return M.add_sensor_noise(
      M.actor_observation(state, prev_action, ctx[:, 5:17], self.default_q), self.noise
    )

  def reset(self, env_ids=None, assignment=None):
    ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    if not len(ids):
      return
    if assignment is not None and len(assignment[0]) != self.num_envs:
      clip, frame = self.cmd.clip.clone(), self.cmd.frame.clone()
      clip[ids], frame[ids] = assignment
      assignment = clip, frame
    if assignment is None and self.sampler is None:
      zeros = torch.zeros_like(self.cmd.clip)
      assignment = (zeros, zeros)
    self.cmd.assignment = assignment
    try:
      self.env.reset(env_ids=ids)
    finally:
      self.cmd.assignment = None
    self.prev_action[ids] = 0.0
    self.history[ids] = self.observe(self.state()[ids], self.prev_action[ids], ids)[:, None]
    self.ep_len[ids] = 0
    self.ep_return[ids] = 0.0
    self.ep_disc_return[ids] = 0.0
    self.episode[ids] = self.next_episode_id + torch.arange(len(ids), device=self.device)
    self.next_episode_id += len(ids)
    self.done[ids] = False

  def encoder_inputs(self):
    now, fut = M.reference_window(self.lib, self.cmd.clip, self.cmd.frame, self.reference_offsets)
    return self._features(self.state(), now, fut)

  def _reward(self, nxt, ref, action, prev):
    return M.tracking_reward(
      self.kin(nxt), self.kin(ref), action, prev, nxt[:, 13:25], self.soft_lo, self.soft_hi
    )

  @torch.no_grad()
  def step(self, action, auto_reset=False):
    s, obs = self.state(), self.history[:, -1].clone()
    clip, frame = self.cmd.clip.clone(), self.cmd.frame.clone()
    self.env.step(action[:, self.action_order])
    nxt = self.state()
    diverged = NanGuard.detect_nans(self.env.sim.data) | ~torch.isfinite(nxt).all(-1)
    nxt = torch.where(diverged[:, None], s, nxt)
    target = self.lib.state(clip, self.cmd.frame)
    terms = self._outcome(nxt, target, action, self.prev_action)
    failure, dz, dg = M.physical_failure(nxt, target)
    failure = failure | diverged
    clip_end = ~failure & (self.cmd.frame >= self.lib.lengths[clip] - 1)
    timeout = ~failure & ~clip_end & (self.ep_len + 1 >= self.episode_steps)
    done = failure | clip_end | timeout
    reward = terms["total"] * self.reward_scale
    ctrl = self.phys.ctrl
    force = self.env.sim.data.actuator_force[:, ctrl]
    limit = self.phys.force_limit()
    lo_dc, hi_dc = self.phys.dc_bounds(nxt[:, 25:])
    dc_sat = (force >= hi_dc - 0.01 * limit) | (force <= lo_dc + 0.01 * limit)
    metrics = dict(
      terms,
      dz=dz,
      dg=dg,
      actuator_saturation=(force.abs() >= 0.99 * limit).float().mean(-1),
      actuator_speed_saturation=dc_sat.float().mean(-1),
    )
    result = dict(
      state=s,
      obs=obs,
      action=action,
      next_state=nxt,
      context=self.context.clone(),
      clip=clip,
      frame=frame,
      episode=self.episode.clone(),
      ep_step=self.ep_len.clone(),
      reward=reward,
      diagnostic_reward=terms["total"],
      failure=failure,
      clip_end=clip_end,
      timeout=timeout,
      done=done,
      metrics=metrics,
    )
    self.ep_disc_return += self.gamma ** self.ep_len.float() * reward
    self.ep_return += reward
    self.ep_len += 1
    self.done |= done
    self.history = torch.cat((self.history[:, 1:], self.observe(nxt, action)[:, None]), 1)
    self.prev_action = action.clone()
    if auto_reset:
      ids = done.nonzero().flatten()
      if len(ids):
        available = (self.lib.lengths[clip[ids]] - 1 - self.cmd.start_frame[ids]).clamp(
          1, self.episode_steps
        )
        norm = self.ep_disc_return[ids] / (
          self.reward_scale * M.max_discounted_return(available, self.gamma)
        )
        metrics["episode_normalized_return"] = norm
        metrics["episode_length"] = self.ep_len[ids].clone()
        if self.sampler is not None:
          bins = self.cmd.start_bin[ids]
          sampled = bins >= 0
          if self.sampler.recent_share:
            self.sampler.record_failures(clip[ids], self.cmd.frame[ids], failure[ids])
          self.sampler.update(bins[sampled], norm[sampled])
        self.reset(ids)
    return result
