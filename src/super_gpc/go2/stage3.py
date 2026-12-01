"""Stage 3 (Unitree Go2): CoLA DoRA/FiLM RLFT for quadruped joystick steering.

Reuses ``super_gpc.rl.cola.ColaPolicy`` and ``categorical_statistics`` on top
of the frozen Go2 Stage 2 ``CodePrior`` and frozen Go2 Stage 1 ``Tracker``
decoder. Uses a clean 4-D quadruped local joystick command
``(vx_local, vy_local, facing_cos_local, facing_sin_local)`` with no humanoid
arm or neck gaze hacks.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.events import reset_joints_by_offset, reset_root_state_uniform
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.nan_guard import NanGuard
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig
from torch import nn

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2 import mdp as M
from super_gpc.go2.stage2 import Go2Stage2Cfg
from super_gpc.rl import prior as P
from super_gpc.rl.cola import COMMAND_DIM, ColaPolicy, categorical_statistics
from super_gpc.rl.networks import Tracker
from super_gpc.tasks.steering.mdp import rotate_xy, uprightness_wxyz, yaw_wxyz
from super_gpc.tasks.steering.rl.cola import gae, tf32
from super_gpc.tasks.tracking.rl.stage2 import code_stats, file_sha256, tensor_digest

NONFOOT_CONTACT_SENSOR = "nonfoot_ground_contact"
PRIVILEGED_DIM = 6  # local vel_xy (2), vz (1), base_z (1), fallen_frac (1), cmd_rem_frac (1)


@dataclass
class Go2SteeringCfg:
  # --- Adapter & PPO ---
  rank: int = 32
  alpha: float = 64.0
  kl_beta: float = 0.08
  num_envs: int = 512
  rollout_steps: int = 16
  minibatch_size: int = 1024
  mini_epochs: int = 2
  gamma: float = 0.99
  gae_lambda: float = 0.95
  clip_ratio: float = 0.2
  entropy_coefficient: float = 0.0
  actor_lr: float = 1e-3
  critic_lr: float = 1e-4
  gradient_clip: float = 25.0
  target_update_kl: float = 0.02
  critic_width: int = 512
  critic_layers: int = 3
  action_clip: float = 5.0
  # --- Quadruped joystick commands ---
  speed_min: float = 0.2
  speed_max: float = 1.5
  stop_probability: float = 0.2
  command_min_steps: int = 100
  command_max_steps: int = 250
  facing_change_probability: float = 0.5
  near_zero_speed: float = 0.1
  # --- Rewards ---
  facing_width: float = 1.0
  direction_width: float = 1.0
  speed_sigma: float = 0.5
  facing_weight: float = 1.0
  direction_weight: float = 1.0
  speed_weight: float = 1.0
  still_weight: float = 1.0
  still_sigma: float = 0.15
  action_rate_weight: float = -0.1
  joint_limit_weight: float = -5.0
  contact_weight: float = -0.2
  contact_threshold_n: float = 1.0
  # --- Episodes & terminations ---
  episode_steps: int = 600  # 12 s at 50 Hz
  fallen_height: float = 0.14
  fallen_uprightness: float = 0.5
  fallen_grace_steps: int = 50
  joint_limit_terminate_rad: float = 0.8
  reset_joint_noise: float = 0.03
  # --- Training & logging ---
  eval_interval: int = 25
  eval_envs: int = 64
  eval_steps: int = 300
  checkpoint_interval: int = 50
  log_interval: int = 5
  seed: int = 1729
  eval_seed: int = 99173
  tf32: bool = True
  bf16_prior: bool = True
  fused_base: bool = True

  @property
  def command_dim(self) -> int:
    return COMMAND_DIM  # 4: vx_local, vy_local, cos(dfacing), sin(dfacing)

  def validate(self) -> None:
    if (self.num_envs * self.rollout_steps) % self.minibatch_size:
      raise ValueError(
        f"num_envs*rollout_steps ({self.num_envs * self.rollout_steps}) must be divisible by "
        f"minibatch_size ({self.minibatch_size})"
      )

  @classmethod
  def from_dict(cls, d: dict) -> Go2SteeringCfg:
    valid = {f for f in cls.__dataclass_fields__}
    return cls(**{k: v for k, v in d.items() if k in valid})

  def to_dict(self) -> dict:
    return asdict(self) | {"command_dim": self.command_dim, "obs_dim": M.OBS_DIM}


def load_go2_prior(path: Path) -> tuple[P.CodePrior, Tracker, dict]:
  """Load frozen Go2 Stage 2 CodePrior and Stage 1 Tracker from a Stage 2 checkpoint."""
  state = torch.load(path, map_location="cpu", weights_only=False)
  if str(state.get("stage")) != "2":
    raise ValueError(f"Expected Stage 2 checkpoint, got stage={state.get('stage')!r}: {path}")
  s2 = Go2Stage2Cfg.from_dict(state["cfg"])
  prior = P.CodePrior(
    M.OBS_DIM,
    s2.d_model,
    s2.num_layers,
    s2.num_heads,
    s2.dropout,
    s2.norm_ema_decay,
    s2.norm_clamp,
  )
  prior.load_state_dict(state["prior"])
  tracker = Tracker(M.ENCODER_DIM, M.HISTORY_DIM, M.ACTION_DIM)
  tracker.load_state_dict(state["tracker"])
  info = {
    "path": str(path),
    "sha256": file_sha256(path),
    "iteration": int(state["iteration"]),
    "transitions": int(state.get("transitions", 0)),
    "d_model": s2.d_model,
    "prior_cfg": {
      "d_model": s2.d_model,
      "num_layers": s2.num_layers,
      "num_heads": s2.num_heads,
      "dropout": s2.dropout,
      "norm_ema_decay": s2.norm_ema_decay,
      "norm_clamp": s2.norm_clamp,
    },
    "action_clip": float(s2.action_clip),
    "prior_digest": tensor_digest(prior.state_dict().values()),
    "tracker_digest": tensor_digest(tracker.state_dict().values()),
    "teacher": state.get("teacher", {}),
  }
  return prior, tracker, info


def _nonfoot_collision_geoms() -> tuple[str, ...]:
  """Collect every robot collision geom EXCEPT the four foot collision spheres."""
  spec = go2.get_spec()
  model = spec.compile()
  foot_set = set(go2.FOOT_GEOMS)
  names = []
  for gid in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if not name or name in foot_set:
      continue
    if model.geom_contype[gid] != 0 or model.geom_conaffinity[gid] != 0:
      names.append(name)
  return tuple(names)


def make_go2_steering_env_cfg(
  num_envs: int,
  episode_length_s: float,
  reset_joint_noise: float,
  nominal_physics: bool = False,
) -> ManagerBasedRlEnvCfg:
  nonfoot_geoms = _nonfoot_collision_geoms()
  cfg = ManagerBasedRlEnvCfg(
    scene=M.make_go2_scene_cfg(num_envs) if hasattr(M, "make_go2_scene_cfg") else None,
    observations={},
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=go2.JOINT_NAMES,
        scale=go2.ACTION_SCALE,
        use_default_offset=True,
      )
    },
    commands={},
    events={
      "reset_root": EventTermCfg(
        func=reset_root_state_uniform,
        mode="reset",
        params={
          "pose_range": {"yaw": (-math.pi, math.pi)},
          "velocity_range": {},
        },
      ),
      "reset_joints": EventTermCfg(
        func=reset_joints_by_offset,
        mode="reset",
        params={
          "position_range": (-reset_joint_noise, reset_joint_noise),
          "velocity_range": (0.0, 0.0),
        },
      ),
      "physics": EventTermCfg(
        func=M.Go2PhysicsRandomization,
        mode="reset",
        params={"nominal": nominal_physics},
      ),
    },
    rewards={},
    terminations={},
    sim=SimulationCfg(
      nconmax=128,
      njmax=500,
      mujoco=MujocoCfg(timestep=M.PHYSICS_DT, integrator="implicitfast", cone="pyramidal"),
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="base"
    ),
    decimation=M.DECIMATION,
    episode_length_s=episode_length_s,
    scale_rewards_by_dt=False,
    auto_reset=False,
  )
  # Populate scene explicitly so we never depend on an optional helper
  from mjlab.scene import SceneCfg

  cfg.scene = SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    num_envs=num_envs,
    entities={"robot": go2.get_go2_robot_cfg()},
  )
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.collisions = (
    CollisionCfg(
      geom_names_expr=("terrain",),
      contype=2,
      conaffinity=1,
      condim=3,
      priority=0,
      friction=(1.0 if nominal_physics else 0.4, 0.005, 0.0001),
    ),
  )
  sensors = [
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="geom", entity="robot", pattern=go2.FOOT_GEOMS),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    )
  ]
  if nonfoot_geoms:
    sensors.append(
      ContactSensorCfg(
        name=NONFOOT_CONTACT_SENSOR,
        primary=ContactMatch(mode="geom", entity="robot", pattern=nonfoot_geoms),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
      )
    )
  cfg.scene.sensors = tuple(sensors)
  return cfg


class Go2SteeringCommands:
  """4-D local joystick commands: velocity (x, y) in facing frame + target facing."""

  def __init__(self, count: int, device: str, cfg: Go2SteeringCfg, seed: int):
    self.cfg = cfg
    self.device = device
    self.gen = torch.Generator(device=device).manual_seed(seed)
    self.anchor = torch.zeros(count, device=device)
    self.facing = torch.zeros(count, device=device)
    self.velocity = torch.zeros(count, 2, device=device)
    self.remaining = torch.zeros(count, dtype=torch.long, device=device)

  def _rand(self, *shape: int) -> torch.Tensor:
    return torch.rand(shape, device=self.device, generator=self.gen)

  def sample(self, ids: torch.Tensor, yaw: torch.Tensor, reset: bool = False) -> None:
    n = len(ids)
    if n == 0:
      return
    cfg = self.cfg
    stop = self._rand(n) < cfg.stop_probability
    speed = cfg.speed_min + self._rand(n) * (cfg.speed_max - cfg.speed_min)
    speed = torch.where(stop, torch.zeros_like(speed), speed)
    # Bias forward walking slightly while still covering omnidirectional motion
    v_ang = (self._rand(n) * 2.0 - 1.0) * math.pi
    vel = torch.stack((speed * v_ang.cos(), speed * v_ang.sin()), -1)

    change_face = self._rand(n) < cfg.facing_change_probability
    if reset:
      change_face = torch.ones_like(change_face)
    new_face = (self._rand(n) * 2.0 - 1.0) * math.pi
    self.anchor[ids] = torch.where(change_face, yaw, self.anchor[ids])
    self.facing[ids] = torch.where(change_face, new_face, self.facing[ids])
    self.velocity[ids] = vel
    dur = torch.randint(
      cfg.command_min_steps,
      cfg.command_max_steps + 1,
      (n,),
      device=self.device,
      generator=self.gen,
    )
    self.remaining[ids] = dur

  def advance(self, yaw: torch.Tensor) -> None:
    self.remaining -= 1
    expired = (self.remaining <= 0).nonzero(as_tuple=False).squeeze(-1)
    if len(expired):
      self.sample(expired, yaw[expired], reset=False)

  def idle(self) -> torch.Tensor:
    return self.velocity.norm(dim=-1) < self.cfg.near_zero_speed

  def world(self) -> tuple[torch.Tensor, torch.Tensor]:
    angle = self.anchor + self.facing
    return rotate_xy(self.velocity, angle), torch.stack((angle.cos(), angle.sin()), -1)

  def local(self, yaw: torch.Tensor) -> torch.Tensor:
    vel_w, _ = self.world()
    vel_local = rotate_xy(vel_w, -yaw)
    dfacing = (self.anchor + self.facing) - yaw
    return torch.cat((vel_local, dfacing.cos()[:, None], dfacing.sin()[:, None]), -1)


def go2_steering_reward(
  yaw: torch.Tensor,
  vel_xy: torch.Tensor,
  target_vel_w: torch.Tensor,
  target_facing_w: torch.Tensor,
  rate_rad: torch.Tensor,
  q: torch.Tensor,
  soft_lo: torch.Tensor,
  soft_hi: torch.Tensor,
  nonfoot_contacts: torch.Tensor,
  cfg: Go2SteeringCfg,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  heading = torch.stack((yaw.cos(), yaw.sin()), -1)
  cos_face = (heading * target_facing_w).sum(-1).clamp(-1.0, 1.0)
  r_face = cfg.facing_weight * torch.exp((cos_face - 1.0) / cfg.facing_width)

  cmd_speed = target_vel_w.norm(dim=-1)
  meas_speed = vel_xy.norm(dim=-1)
  moving = cmd_speed >= cfg.near_zero_speed
  dir_valid = moving & (meas_speed >= cfg.near_zero_speed)
  cos_dir = (
    (vel_xy * target_vel_w).sum(-1) / (meas_speed * cmd_speed).clamp_min(1e-6)
  ).clamp(-1.0, 1.0)
  r_dir = torch.where(
    dir_valid,
    cfg.direction_weight * torch.exp((cos_dir - 1.0) / cfg.direction_width),
    torch.zeros_like(cos_dir),
  )
  r_speed = cfg.speed_weight * torch.exp(-0.5 * ((meas_speed - cmd_speed) / cfg.speed_sigma) ** 2)
  r_still = torch.where(
    ~moving,
    cfg.still_weight * torch.exp(-((meas_speed / cfg.still_sigma) ** 2)),
    torch.zeros_like(meas_speed),
  )
  r_rate = cfg.action_rate_weight * rate_rad.norm(dim=-1)
  limit_viol = (torch.relu(q - soft_hi) + torch.relu(soft_lo - q)).sum(-1)
  r_limit = cfg.joint_limit_weight * limit_viol
  r_contact = cfg.contact_weight * nonfoot_contacts

  terms = {
    "facing": r_face,
    "direction": r_dir,
    "speed": r_speed,
    "still": r_still,
    "action_rate": r_rate,
    "joint_limit": r_limit,
    "nonfoot_contact": r_contact,
  }
  total = sum(terms.values())
  return total, terms


class Go2SteeringEnv:
  """MJLab quadruped joystick steering environment using Stage 1 sensor contract."""

  def __init__(
    self,
    cfg: Go2SteeringCfg,
    num_envs: int,
    device: str,
    seed: int,
    nominal_physics: bool = False,
    start_lib: M.Go2MotionLibrary | None = None,
    *,
    configure_env: Callable[[ManagerBasedRlEnvCfg], None] | None = None,
  ):
    self.cfg = cfg
    self.device = device
    self.num_envs = num_envs
    self.start_lib = start_lib
    env_cfg = make_go2_steering_env_cfg(
      num_envs, cfg.episode_steps / M.POLICY_HZ, cfg.reset_joint_noise, nominal_physics
    )
    if configure_env is not None:
      configure_env(env_cfg)
    self.env = ManagerBasedRlEnv(env_cfg, device=device)
    self.robot = self.env.scene["robot"]
    self.nonfoot_contact = (
      self.env.scene[NONFOOT_CONTACT_SENSOR]
      if NONFOOT_CONTACT_SENSOR in self.env.scene.sensors
      else None
    )
    tree = list(self.robot.joint_names)
    self.a2t = torch.tensor([tree.index(n) for n in go2.JOINT_NAMES], device=device)
    term = self.env.action_manager.get_term("joint_pos")
    self.action_order = [
      go2.JOINT_NAMES.index(self.robot.joint_names[i]) for i in term.target_ids.tolist()
    ]
    self.phys = self.env.event_manager.get_term_cfg("physics").func
    self.default_q = torch.tensor(go2.HOME, dtype=torch.float32, device=device)
    self.scale = torch.full((M.NJ,), term.cfg.scale, dtype=torch.float32, device=device)
    soft = self.robot.data.soft_joint_pos_limits[0][self.a2t]
    hard = self.robot.data.joint_pos_limits[0][self.a2t]
    self.soft_lo, self.soft_hi = soft[:, 0].clone(), soft[:, 1].clone()
    self.hard_lo, self.hard_hi = hard[:, 0].clone(), hard[:, 1].clone()
    self.noise = M.noise_scale(device)
    if nominal_physics:
      self.noise.zero_()
    self.commands = Go2SteeringCommands(num_envs, device, cfg, seed)
    self.history = torch.zeros(num_envs, M.HISTORY, M.OBS_DIM, device=device)
    self.prev_action = torch.zeros(num_envs, M.ACTION_DIM, device=device)
    self.ep_len = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.ep_return = torch.zeros(num_envs, device=device)
    self.fallen_steps = torch.zeros(num_envs, dtype=torch.long, device=device)

  def state(self) -> torch.Tensor:
    return M.robot_generalized_state(self.robot, self.env.scene.env_origins, self.a2t)

  def _frame(
    self, s: torch.Tensor, prev_action: torch.Tensor, ids=None, noisy: bool = True
  ) -> torch.Tensor:
    bias = self.phys.context[:, 5 : 5 + M.NJ]
    bias = bias if ids is None else bias[ids]
    if not noisy:
      bias = torch.zeros_like(bias)
    clean = M.actor_observation(s, prev_action, bias, self.default_q)
    return M.add_sensor_noise(clean, self.noise) if noisy else clean

  def reset(self, ids: torch.Tensor | None = None) -> None:
    if ids is None:
      ids = torch.arange(self.num_envs, device=self.device)
    if len(ids) == 0:
      return
    self.env.reset(env_ids=ids)
    # Optionally initialize 50% of resets from random reference clip poses for richer starts
    if self.start_lib is not None:
      n = len(ids)
      use_ref = torch.rand(n, device=self.device, generator=self.commands.gen) < 0.5
      if use_ref.any():
        ref_ids = ids[use_ref]
        bins = torch.randint(
          0, self.start_lib.num_bins, (len(ref_ids),), device=self.device, generator=self.commands.gen
        )
        c, f = self.start_lib.sample_start(bins)
        st = self.start_lib.state(c, f)
        root_pose = torch.cat((st[:, 0:3] + self.env.scene.env_origins[ref_ids], st[:, 3:7]), -1)
        # write_root_link_velocity_to_sim expects world-frame linear & angular velocity
        ang_world = M.quat_rotate(st[:, 3:7], st[:, 10:13])
        root_vel = torch.cat((st[:, 7:10], ang_world), -1)
        self.robot.write_root_link_pose_to_sim(root_pose, env_ids=ref_ids)
        self.robot.write_root_link_velocity_to_sim(root_vel, env_ids=ref_ids)
        q_tree = torch.empty(len(ref_ids), M.NJ, device=self.device)
        qd_tree = torch.empty(len(ref_ids), M.NJ, device=self.device)
        q_tree[:, self.a2t] = st[:, 13 : 13 + M.NJ]
        qd_tree[:, self.a2t] = st[:, 13 + M.NJ : 13 + 2 * M.NJ]
        self.robot.write_joint_state_to_sim(q_tree, qd_tree, env_ids=ref_ids)
        self.env.sim.forward()
    s = self.state()[ids]
    zero = torch.zeros(len(ids), M.ACTION_DIM, device=self.device)
    self.history[ids] = self._frame(s, zero, ids)[:, None].expand(-1, M.HISTORY, -1)
    self.prev_action[ids] = 0.0
    self.ep_len[ids] = 0
    self.ep_return[ids] = 0.0
    self.fallen_steps[ids] = 0
    self.commands.sample(ids, yaw_wxyz(s[:, 3:7]), reset=True)

  def inputs(self) -> dict[str, torch.Tensor]:
    s = self.state()
    if not torch.isfinite(s).all():
      safe = torch.zeros_like(s)
      safe[:, 2] = 0.30
      safe[:, 3] = 1.0
      safe[:, 13 : 13 + M.NJ] = self.default_q
      s = torch.where(torch.isfinite(s).all(-1, keepdim=True), s, safe)
    yaw = yaw_wxyz(s[:, 3:7])
    privileged = torch.cat(
      (
        rotate_xy(s[:, 7:9], -yaw),
        s[:, 9:10],
        s[:, 2:3],
        self.fallen_steps[:, None] / float(self.cfg.fallen_grace_steps),
        self.commands.remaining[:, None] / float(self.cfg.command_max_steps),
      ),
      -1,
    )
    return {
      "obs": self.history[:, -1],
      "history": self.history.reshape(self.num_envs, -1),
      "command": self.commands.local(yaw),
      "clean": self._frame(s, self.prev_action, noisy=False),
      "privileged": privileged,
    }

  def step(self, action: torch.Tensor) -> dict:
    cfg = self.cfg
    s = self.state()
    target_vel_w, target_face_w = self.commands.world()
    self.env.step(action[:, self.action_order])
    s_next = self.state()
    diverged = NanGuard.detect_nans(self.env.sim.data) | ~torch.isfinite(s_next).all(-1)
    if diverged.any():
      s_next = torch.where(diverged[:, None], s, s_next)

    yaw = yaw_wxyz(s_next[:, 3:7])
    q = s_next[:, 13 : 13 + M.NJ]
    if self.nonfoot_contact is not None:
      force = self.nonfoot_contact.data.force.norm(dim=-1)
      contacts = (force > cfg.contact_threshold_n).float().sum(-1)
    else:
      contacts = torch.zeros(self.num_envs, device=self.device)
    rate_rad = (action - self.prev_action) * self.scale
    reward, terms = go2_steering_reward(
      yaw,
      s_next[:, 7:9],
      target_vel_w,
      target_face_w,
      rate_rad,
      q,
      self.soft_lo,
      self.soft_hi,
      contacts,
      cfg,
    )
    fallen = (s_next[:, 2] < cfg.fallen_height) | (
      uprightness_wxyz(s_next[:, 3:7]) < cfg.fallen_uprightness
    )
    self.fallen_steps = torch.where(fallen, self.fallen_steps + 1, 0)
    lim = cfg.joint_limit_terminate_rad
    beyond = ((q < self.hard_lo - lim) | (q > self.hard_hi + lim)).any(-1)
    terminated = (self.fallen_steps >= cfg.fallen_grace_steps) | beyond | diverged
    self.ep_len += 1
    self.ep_return += reward
    timeout = self.ep_len >= cfg.episode_steps
    done = terminated | timeout

    vel = s_next[:, 7:9]
    face_err = torch.acos(
      (torch.stack((yaw.cos(), yaw.sin()), -1) * target_face_w).sum(-1).clamp(-1.0, 1.0)
    )
    info = {f"reward/{k}": v for k, v in terms.items()} | {
      "task/speed_error_mps": (vel.norm(dim=-1) - target_vel_w.norm(dim=-1)).abs(),
      "task/velocity_error_mps": (vel - target_vel_w).norm(dim=-1),
      "task/facing_error_rad": face_err,
      "task/fallen": fallen.float(),
      "task/nonfoot_contacts": contacts,
      "task/base_height_m": s_next[:, 2],
    }

    self.prev_action = action
    frame = self._frame(s_next, action)
    self.history = torch.cat((self.history[:, 1:], frame[:, None]), 1)
    self.commands.advance(yaw)
    return {
      "reward": reward,
      "terminated": terminated,
      "timeout": timeout,
      "done": done,
      "info": info,
    }

  def finish(self, done: torch.Tensor) -> None:
    if done.any():
      self.reset(done.nonzero(as_tuple=False).squeeze(-1))


class Go2ColaTrainer:
  """Categorical PPO trainer for CoLA adapters on Go2 joystick steering."""

  def __init__(
    self,
    cfg: Go2SteeringCfg,
    prior_path: Path,
    device: str,
    run_dir: Path | None = None,
    motions: Path | None = None,
  ):
    cfg.validate()
    self.cfg = cfg
    self.device = device
    self.run_dir = Path(run_dir) if run_dir is not None else None
    torch.manual_seed(cfg.seed)

    prior, tracker, self.prior_info = load_go2_prior(Path(prior_path))
    if abs(self.prior_info["action_clip"] - cfg.action_clip) > 1e-6:
      cfg.action_clip = self.prior_info["action_clip"]

    self.policy = ColaPolicy(
      prior, tracker, cfg.action_clip, cfg.rank, cfg.alpha, cfg.command_dim
    ).to(device)
    self.policy.set_bf16(cfg.bf16_prior and device.startswith("cuda"))

    width = M.OBS_DIM + cfg.command_dim + PRIVILEGED_DIM
    layers: list[nn.Module] = []
    for _ in range(cfg.critic_layers):
      layers += [nn.Linear(width, cfg.critic_width), nn.ReLU()]
      width = cfg.critic_width
    self.critic = nn.Sequential(*layers, nn.Linear(width, 1)).to(device)

    fused = device.startswith("cuda")
    self.actor_opt = torch.optim.AdamW(
      self.policy.adapter_parameters(), lr=cfg.actor_lr, fused=fused
    )
    self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr, fused=fused)

    start_lib = M.Go2MotionLibrary(Path(motions), device, split="train") if motions else None
    self.env = Go2SteeringEnv(cfg, cfg.num_envs, device, cfg.seed + 2, False, start_lib)
    self.eval_env = Go2SteeringEnv(cfg, cfg.eval_envs, device, cfg.eval_seed + 1, True, None)
    self.env.reset()

    self.sampler = torch.Generator(device=device).manual_seed(cfg.seed + 3)
    self.shuffle = torch.Generator(device=device).manual_seed(cfg.seed + 4)
    self.iteration = 0
    self.transitions = 0

    T, N = cfg.rollout_steps, cfg.num_envs
    self.obs_buf = torch.empty(T, N, M.OBS_DIM, device=device)
    self.cmd_buf = torch.empty(T, N, cfg.command_dim, device=device)
    self.critic_in_buf = torch.empty(T, N, M.OBS_DIM + cfg.command_dim + PRIVILEGED_DIM, device=device)
    self.tok_buf = torch.empty(T, N, P.NUM_TOKENS, dtype=torch.long, device=device)
    self.old_logp_buf = torch.empty(T, N, P.NUM_TOKENS, device=device)
    self.base_logp_buf = torch.empty(T, N, P.NUM_TOKENS, P.VOCAB, device=device)
    self.layer0_buf = (
      torch.empty(T, N, P.NUM_TOKENS, prior.head.in_features, device=device)
      if cfg.fused_base
      else None
    )
    self.rew_buf = torch.empty(T, N, device=device)
    self.val_buf = torch.empty(T, N, device=device)
    self.next_val_buf = torch.empty(T, N, device=device)
    self.term_buf = torch.empty(T, N, dtype=torch.bool, device=device)
    self.done_buf = torch.empty(T, N, dtype=torch.bool, device=device)

  def _critic_in(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
    clean = self.policy.prior.obs_norm(inp["clean"])
    return torch.cat((clean, inp["command"], inp["privileged"]), -1)

  @torch.no_grad()
  def collect_and_gae(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    cfg = self.cfg
    self.policy.eval()
    self.critic.eval()
    info_sums: dict[str, float] = {}
    kl_sum = 0.0
    ent_sum = 0.0
    rew_sum = 0.0

    with tf32(cfg.tf32):
      for t in range(cfg.rollout_steps):
        inp = self.env.inputs()
        c_in = self._critic_in(inp)
        val = self.critic(c_in).squeeze(-1)
        u = torch.rand(cfg.num_envs, P.NUM_TOKENS, device=self.device, generator=self.sampler)
        tok, lg_adapt, lg_base, layer0 = self.policy.rollout_step(inp["obs"], inp["command"], u)
        base_lp = lg_base.float().log_softmax(-1)
        sel_lp, ent, kl = categorical_statistics(lg_adapt, tok, base_lp, entropy_grad=False)
        action = self.policy.decode(tok, inp["history"])
        out = self.env.step(action)

        next_inp = self.env.inputs()
        next_val = self.critic(self._critic_in(next_inp)).squeeze(-1)
        # Zero terminated rows explicitly so any diverged state can never produce NaN * 0 in GAE
        next_val = torch.where(out["terminated"], torch.zeros_like(next_val), next_val)
        total_rew = out["reward"] - cfg.kl_beta * kl

        self.obs_buf[t] = inp["obs"]
        self.cmd_buf[t] = inp["command"]
        self.critic_in_buf[t] = c_in
        self.tok_buf[t] = tok
        self.old_logp_buf[t] = sel_lp
        self.base_logp_buf[t] = base_lp
        if self.layer0_buf is not None:
          self.layer0_buf[t] = layer0
        self.rew_buf[t] = total_rew
        self.val_buf[t] = val
        self.next_val_buf[t] = next_val
        self.term_buf[t] = out["terminated"]
        self.done_buf[t] = out["done"]

        kl_sum += float(kl.mean().item())
        ent_sum += float(ent.mean().item())
        rew_sum += float(out["reward"].mean().item())
        for k, v in out["info"].items():
          info_sums[k] = info_sums.get(k, 0.0) + float(v.mean().item())

        self.env.finish(out["done"])

    self.transitions += cfg.rollout_steps * cfg.num_envs
    adv, ret = gae(
      self.rew_buf,
      self.val_buf,
      self.next_val_buf,
      self.term_buf,
      self.done_buf,
      cfg.gamma,
      cfg.gae_lambda,
    )
    # Center advantages without scaling so kl_beta retains physical scale
    adv = adv - adv.mean()
    metrics = {k: v / cfg.rollout_steps for k, v in info_sums.items()} | {
      "rollout/task_reward": rew_sum / cfg.rollout_steps,
      "rollout/kl_to_base": kl_sum / cfg.rollout_steps,
      "rollout/entropy": ent_sum / cfg.rollout_steps,
    }
    return adv, ret, metrics

  def ppo_update(self, adv: torch.Tensor, ret: torch.Tensor) -> dict[str, float]:
    cfg = self.cfg
    self.policy.train()
    self.critic.train()
    N = cfg.rollout_steps * cfg.num_envs
    obs = self.obs_buf.reshape(N, M.OBS_DIM)
    cmd = self.cmd_buf.reshape(N, cfg.command_dim)
    c_in = self.critic_in_buf.reshape(N, -1)
    tok = self.tok_buf.reshape(N, P.NUM_TOKENS)
    old_lp = self.old_logp_buf.reshape(N, P.NUM_TOKENS).sum(-1)
    base_lp = self.base_logp_buf.reshape(N, P.NUM_TOKENS, P.VOCAB)
    layer0 = (
      self.layer0_buf.reshape(N, P.NUM_TOKENS, -1) if self.layer0_buf is not None else None
    )
    adv_f = adv.reshape(N)
    ret_f = ret.reshape(N)

    pi_loss_sum = v_loss_sum = kl_upd_sum = 0.0
    actor_steps = critic_steps = 0
    actor_stopped = False

    with tf32(cfg.tf32):
      for _ in range(cfg.mini_epochs):
        perm = torch.randperm(N, device=self.device, generator=self.shuffle)
        for start in range(0, N, cfg.minibatch_size):
          idx = perm[start : start + cfg.minibatch_size]
          if not actor_stopped:
            self.actor_opt.zero_grad(set_to_none=True)
            l0 = layer0[idx] if layer0 is not None else None
            logits = self.policy.logits(obs[idx], cmd[idx], tok[idx], base=False, layer0=l0)
            sel_lp, ent, kl = categorical_statistics(
              logits, tok[idx], base_lp[idx], entropy_grad=(cfg.entropy_coefficient > 0)
            )
            log_ratio = sel_lp.sum(-1) - old_lp[idx]
            ratio = log_ratio.exp()
            surr1 = ratio * adv_f[idx]
            surr2 = ratio.clamp(1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv_f[idx]
            pi_loss = -torch.minimum(surr1, surr2).mean()
            loss = pi_loss + cfg.kl_beta * kl.mean() - cfg.entropy_coefficient * ent.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.adapter_parameters(), cfg.gradient_clip)
            self.actor_opt.step()

            approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
            pi_loss_sum += float(pi_loss.detach().item())
            kl_upd_sum += approx_kl
            actor_steps += 1
            if approx_kl > 1.5 * cfg.target_update_kl:
              actor_stopped = True

          self.critic_opt.zero_grad(set_to_none=True)
          v_pred = self.critic(c_in[idx]).squeeze(-1)
          v_loss = 0.5 * (v_pred - ret_f[idx]).square().mean()
          v_loss.backward()
          torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.gradient_clip)
          self.critic_opt.step()
          v_loss_sum += float(v_loss.detach().item())
          critic_steps += 1

    return {
      "ppo/pi_loss": pi_loss_sum / max(actor_steps, 1),
      "ppo/v_loss": v_loss_sum / max(critic_steps, 1),
      "ppo/approx_kl": kl_upd_sum / max(actor_steps, 1),
      "ppo/actor_steps": float(actor_steps),
    }

  @torch.no_grad()
  def evaluate(self, base: bool = False) -> dict[str, float]:
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(self.cfg.eval_seed)
      return self._evaluate(base=base)

  def _evaluate(self, base: bool = False) -> dict[str, float]:
    cfg = self.cfg
    self.policy.eval()
    env = self.eval_env
    # Pair base vs adapted evaluations on identical initial poses & command draws
    env.commands.gen.manual_seed(cfg.eval_seed + 1)
    env.reset()
    gen = torch.Generator(device=self.device).manual_seed(cfg.eval_seed)
    n = env.num_envs
    alive = torch.ones(n, dtype=torch.bool, device=self.device)
    rew_sum = speed_err_sum = vel_err_sum = face_err_sum = 0.0
    alive_steps = 0.0
    prefix = "eval_base" if base else "eval"
    all_toks = []

    with tf32(cfg.tf32):
      for _ in range(cfg.eval_steps):
        if not alive.any():
          break
        inp = env.inputs()
        u = torch.rand(n, P.NUM_TOKENS, device=self.device, generator=gen)
        tok, _ = self.policy.sample(inp["obs"], inp["command"], u, base=base)
        if len(all_toks) < 50:
          all_toks.append(tok[alive])
        action = self.policy.decode(tok, inp["history"])
        out = env.step(action)
        w = alive.float()
        cnt = float(w.sum().item())
        rew_sum += float((out["reward"] * w).sum().item())
        speed_err_sum += float((out["info"]["task/speed_error_mps"] * w).sum().item())
        vel_err_sum += float((out["info"]["task/velocity_error_mps"] * w).sum().item())
        face_err_sum += float((out["info"]["task/facing_error_rad"] * w).sum().item())
        alive_steps += cnt
        alive = alive & ~out["terminated"]

    denom = max(alive_steps, 1.0)
    out_m = {
      f"{prefix}/mean_reward": rew_sum / denom,
      f"{prefix}/survival_rate": float(alive.float().mean().item()),
      f"{prefix}/speed_error_mps": speed_err_sum / denom,
      f"{prefix}/velocity_error_mps": vel_err_sum / denom,
      f"{prefix}/facing_error_rad": face_err_sum / denom,
    }
    if all_toks:
      toks_cat = torch.cat(all_toks, 0)
      if len(toks_cat):
        out_m |= code_stats(P.tokens_to_codes(toks_cat), toks_cat, f"{prefix}_codes")
    return out_m

  def policy_state(self) -> dict:
    return {
      "stage": "3",
      "robot": "unitree_go2",
      "iteration": self.iteration,
      "transitions": self.transitions,
      "adapters": {k: v.cpu() for k, v in self.policy.adapters.state_dict().items()},
      "prior": {k: v.cpu() for k, v in self.policy.prior.state_dict().items()},
      "tracker": {k: v.cpu() for k, v in self.policy.tracker.state_dict().items()},
      "critic": {k: v.cpu() for k, v in self.critic.state_dict().items()},
      "prior_info": self.prior_info,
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
        "actor_opt": self.actor_opt.state_dict(),
        "critic_opt": self.critic_opt.state_dict(),
        "sampler_rng": self.sampler.get_state().cpu(),
        "shuffle_rng": self.shuffle.get_state().cpu(),
        "cmd_rng": self.env.commands.gen.get_state().cpu(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.startswith("cuda") else None,
      },
      tmp,
    )
    tmp.replace(path)
    return path

  def init_from(self, path: Path) -> None:
    """Warm-start CoLA adapter & critic weights from an existing Stage 3 checkpoint."""
    state = torch.load(path, map_location=self.device, weights_only=False)
    if str(state.get("stage")) != "3":
      raise ValueError(f"Expected Stage 3 checkpoint for --init-from, got stage={state.get('stage')!r}")
    self.policy.adapters.load_state_dict(state["adapters"])
    self.critic.load_state_dict(state["critic"])

  def load_resume(self, path: Path) -> None:
    state = torch.load(path, map_location=self.device, weights_only=False)
    saved_prior = state.get("prior_info", {}).get("prior_digest")
    saved_tracker = state.get("prior_info", {}).get("tracker_digest")
    if saved_prior and saved_prior != self.prior_info["prior_digest"]:
      raise ValueError(
        f"Resume prior mismatch: checkpoint expects {saved_prior}, "
        f"got {self.prior_info['prior_digest']}"
      )
    if saved_tracker and saved_tracker != self.prior_info["tracker_digest"]:
      raise ValueError(
        f"Resume tracker mismatch: checkpoint expects {saved_tracker}, "
        f"got {self.prior_info['tracker_digest']}"
      )
    self.policy.adapters.load_state_dict(state["adapters"])
    self.critic.load_state_dict(state["critic"])
    self.actor_opt.load_state_dict(state["actor_opt"])
    self.critic_opt.load_state_dict(state["critic_opt"])
    self.iteration = int(state["iteration"])
    self.transitions = int(state["transitions"])
    if "sampler_rng" in state:
      self.sampler.set_state(state["sampler_rng"].cpu())
    if "shuffle_rng" in state:
      self.shuffle.set_state(state["shuffle_rng"].cpu())
    if "cmd_rng" in state:
      self.env.commands.gen.set_state(state["cmd_rng"].cpu())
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
    t0 = time.perf_counter()

    # Evaluate frozen base prior at iteration 0 for direct A/B comparison
    if self.iteration == 0:
      base_eval = self.evaluate(base=True)
      print(
        f"[Go2 Stage3 iter 00000 BASE] "
        f"rew={base_eval['eval_base/mean_reward']:.3f} "
        f"surv={base_eval['eval_base/survival_rate']:.2f} "
        f"vel_err={base_eval['eval_base/velocity_error_mps']:.3f} m/s "
        f"face_err={base_eval['eval_base/facing_error_rad']:.3f} rad",
        flush=True,
      )
      if metrics_file is not None:
        with metrics_file.open("a") as f:
          f.write(json.dumps({"iteration": 0.0} | base_eval) + "\n")

    last_metrics: dict[str, float] = {}
    while self.iteration < target_iterations:
      self.iteration += 1
      t_iter = time.perf_counter()
      adv, ret, c_stats = self.collect_and_gae()
      p_stats = self.ppo_update(adv, ret)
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
        | p_stats
      )
      if self.cfg.eval_interval > 0 and (
        self.iteration % self.cfg.eval_interval == 0 or self.iteration == target_iterations
      ):
        rec |= self.evaluate(base=False)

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
          f" | eval_rew={rec['eval/mean_reward']:.3f}"
          f" surv={rec['eval/survival_rate']:.2f}"
          f" vel_err={rec['eval/velocity_error_mps']:.3f}"
          if "eval/mean_reward" in rec
          else ""
        )
        print(
          f"[Go2 Stage3 iter {self.iteration:05d}] "
          f"rew={rec['rollout/task_reward']:.3f} kl={rec['rollout/kl_to_base']:.3f} "
          f"vel_err={rec['task/velocity_error_mps']:.3f} fps={rec['perf/fps']:.0f}{ev}",
          flush=True,
        )
      last_metrics = rec
    return last_metrics

  def close(self) -> None:
    self.env.env.close()
    self.eval_env.env.close()
