"""Go2 generalized state, differentiable tracking terms and MJLab reset events.

States are [base xyz, base wxyz, world linear velocity, body angular velocity,
12 joint positions, 12 joint velocities]. Joint blocks use JOINT_NAMES order.
All position vectors are local to each simulation world's origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mujoco
import torch
from mjlab.actuator import DcMotorActuator
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from super_gpc.asset_zoo.robots.unitree_go2 import (
  DECIMATION,
  FOOT_GEOMS,
  JOINT_NAMES,
  MJCF_SHA256,
  PHYSICS_DT,
  POLICY_HZ,
  model_path,
)
from super_gpc.rl.replay import FLAG_FIELDS, INDEX_FIELDS, Replay
from super_gpc.tasks.tracking.mdp import kinematics as K
from super_gpc.tasks.tracking.mdp.commands import (
  MotionCommand,
  MotionCommandCfg,
)
from super_gpc.tasks.tracking.mdp.commands import (
  ReturnSampler as ReturnSampler,
)
from super_gpc.tasks.tracking.mdp.commands import (
  max_discounted_return as max_discounted_return,
)
from super_gpc.tasks.tracking.mdp.kinematics import (
  BodyStates,
  cross,
  normalize,
  quat_conj,
  quat_from_rotvec,
  quat_mul,
  quat_rotate,
  quat_rotate_inv,
  quat_to_matrix,
  quat_to_rotvec,
  yaw_matrix_from,
)
from super_gpc.tasks.tracking.mdp.kinematics import (
  quat_angle_sq as quat_angle_sq,
)
from super_gpc.tasks.tracking.mdp.motion_library import MotionLibrary
from super_gpc.tasks.tracking.mdp.observations import (
  DEFAULT_REFERENCE_OFFSETS as DEFAULT_REFERENCE_OFFSETS,
)
from super_gpc.tasks.tracking.mdp.observations import (
  NOISE_HALF_WIDTH,
)
from super_gpc.tasks.tracking.mdp.observations import (
  add_sensor_noise as add_sensor_noise,
)
from super_gpc.tasks.tracking.mdp.observations import (
  anchor_errors as anchor_errors,
)
from super_gpc.tasks.tracking.mdp.observations import (
  robot_generalized_state as robot_generalized_state,
)
from super_gpc.tasks.tracking.mdp.observations import (
  validate_reference_offsets as validate_reference_offsets,
)
from super_gpc.tasks.tracking.mdp.rewards import tracking_reward as _tracking_reward
from super_gpc.tasks.tracking.rl.real_env import reference_window as reference_window

assert abs(PHYSICS_DT * DECIMATION - 1.0 / POLICY_HZ) < 1e-9, "Go2 physics clock must equal 1/POLICY_HZ"
NJ = ACTION_DIM = 12
STATE_DIM = 37
OBS_DIM = 42
PREV_ACTION = slice(30, 42)
HISTORY = FUTURE = 10
HISTORY_DIM = 420
ENCODER_FRAME_DIM = 39
ENCODER_DIM = 390
LOCAL_STATE_DIM = 34
INCREMENT_DIM = 18
STATE_ERROR_DIM = 36
CONTEXT_DIM = 53
TRACKED_BODIES = ("base",) + tuple(name.removesuffix("_joint") for name in JOINT_NAMES)
CALF_INDICES = (3, 6, 9, 12)
CONTACT_Z = 0.032


class Go2Kinematics(K.Kinematics):
  def __init__(self, mj_model, joint_names, body_names):
    super().__init__(mj_model, joint_names, body_names)
    self.nj = len(joint_names)

  def foot_tips(self, body_states):
    return foot_tips(body_states)

  def forward(self, state: torch.Tensor, velocities: bool = True) -> BodyStates:
    pos0, quat0 = state[..., 0:3], normalize(state[..., 3:7])
    q, qd = state[..., 13 : 13 + self.nj], state[..., 13 + self.nj : 13 + 2 * self.nj]
    P: list[torch.Tensor] = []
    Q: list[torch.Tensor] = []
    V: list[torch.Tensor] = []
    W: list[torch.Tensor] = []
    for i, _ in enumerate(self.order):
      p = self.parents[i]
      if p < 0:
        P.append(pos0)
        Q.append(quat0)
        if velocities:
          V.append(state[..., 7:10])
          W.append(quat_rotate(quat0, state[..., 10:13]))
        continue
      off = self.offsets[i].expand_as(pos0)
      pos = P[p] + quat_rotate(Q[p], off)
      quat = quat_mul(Q[p], self.fixed[i].expand_as(quat0))
      j = self.joint_index[i]
      axis = self.axes[i].expand_as(pos0)
      if j >= 0:
        quat = quat_mul(quat, quat_from_rotvec(axis * q[..., j : j + 1]))
      P.append(pos)
      Q.append(quat)
      if velocities:
        w = W[p]
        if j >= 0:
          w = w + quat_rotate(quat, axis) * qd[..., j : j + 1]
        V.append(V[p] + cross(W[p], pos - P[p]))
        W.append(w)
    s = self.out_slots
    stack = lambda xs: torch.stack([xs[k] for k in s], -2)  # noqa: E731
    if velocities:
      return BodyStates(stack(P), stack(Q), stack(V), stack(W))
    return BodyStates(stack(P), stack(Q), torch.empty(0), torch.empty(0))


def build_go2_kinematics(device):
  model = mujoco.MjModel.from_xml_path(str(model_path()))
  return (
    Go2Kinematics(model, JOINT_NAMES, TRACKED_BODIES).to(device),
    Go2Kinematics(model, JOINT_NAMES, ("base",)).to(device),
  )


def foot_tips(body_states):
  pos = body_states.pos[..., CALF_INDICES, :]
  arm = quat_rotate(body_states.quat[..., CALF_INDICES, :], pos.new_tensor([0.0, 0.0, -0.213]))
  return pos + arm, body_states.lin_vel[..., CALF_INDICES, :] + cross(
    body_states.ang_vel[..., CALF_INDICES, :], arm
  )


class Go2MotionLibrary(MotionLibrary):
  def __init__(self, directory: Path, device: str, split=None, clip_names=None):
    super().__init__(directory, device, split, clip_names)
    if tuple(self.manifest.get("jointOrder", JOINT_NAMES)) != JOINT_NAMES:
      raise ValueError("Go2 motion joints must be in FL, FR, RL, RR action order")
    if self.manifest.get("mjcfSha256", MJCF_SHA256) != MJCF_SHA256:
      raise ValueError("Motion geometry differs from the Go2 tracking asset")
    if self.qpos.shape != (len(self.qvel), 19) or self.qvel.shape[1:] != (18,):
      raise ValueError("Go2 clips require 19 qpos and 18 qvel channels")
    if (
      self.manifest.get("policy_hz", self.manifest.get("policyRate", 50)) != 50
      or (self.lengths < 2).any()
    ):
      raise ValueError("Go2 clips require at least two frames at 50 Hz")

  def state(self, clip, frame, pad_zero_velocity=True):
    last = self.lengths[clip] - 1
    row = self.offsets[clip] + torch.minimum(frame.clamp_min(0), last)
    qp, qv = self.qpos[row], self.qvel[row]
    if pad_zero_velocity:
      qv = torch.where((frame > last)[..., None], 0.0, qv)
    return torch.cat((qp[..., :7], qv[..., :6], qp[..., 7:], qv[..., 6:]), -1)


def _match_weight(value: str, weights: dict[str, float]) -> float:
  if not weights:
    return 1.0
  if value in weights:
    return float(weights[value])
  for pat, w in weights.items():
    if pat.endswith("*") and value.startswith(pat[:-1]):
      return float(w)
  return 1.0


def compute_bin_prior(
  lib: MotionLibrary,
  source_weights: dict[str, float] | None = None,
  category_weights: dict[str, float] | None = None,
) -> torch.Tensor | None:
  """Build a per-bin prior weight tensor from clip ``source`` / ``category`` multipliers.

  Returns ``None`` when no weights are specified (preserving exact uniform behavior).
  Keys support exact match or trailing ``*`` prefix glob (e.g. ``"dison_*"``).
  """
  if not source_weights and not category_weights:
    return None
  sw = source_weights or {}
  cw = category_weights or {}
  clip_w = torch.empty(len(lib.clips), dtype=torch.float32, device=lib.bin_clip.device)
  for i, clip in enumerate(lib.clips):
    w = _match_weight(str(clip.get("source", "")), sw) * _match_weight(
      str(clip.get("category", "")), cw
    )
    if w <= 0:
      raise ValueError(f"Non-positive sampling weight {w} for clip {clip.get('name')!r}")
    clip_w[i] = w
  return clip_w[lib.bin_clip]


class Go2MotionCommand(MotionCommand):
  def _resample_command(self, env_ids):
    if self.library is None:
      return
    if self.assignment is None:
      bins = self.sampler.sample(len(env_ids))
      clip, frame = self.library.sample_start(bins)
    else:
      clip, frame = (x[env_ids] for x in self.assignment)
      bins = torch.full_like(clip, -1)
    self.clip[env_ids], self.frame[env_ids] = clip, frame
    self.start_bin[env_ids], self.start_frame[env_ids] = bins, frame
    ref = self.library.state(clip, frame)

    def offsets(spec):
      bounds = ref.new_tensor(
        [spec.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
      )
      return bounds[:, 0] + torch.rand(len(env_ids), 6, device=ref.device) * (
        bounds[:, 1] - bounds[:, 0]
      )

    pose = offsets(self.cfg.pose_range)
    vel = offsets(self.cfg.velocity_range)
    quat = ref[:, 3:7]
    root = torch.cat(
      (
        ref[:, :3] + self._env.scene.env_origins[env_ids] + pose[:, :3],
        normalize(quat_mul(quat_from_euler_xyz(*pose[:, 3:].unbind(1)), quat)),
        ref[:, 7:10] + vel[:, :3],
        quat_rotate(quat, ref[:, 10:13]) + vel[:, 3:],
      ),
      -1,
    )
    q = ref[:, 13:25] + torch.empty_like(ref[:, 13:25]).uniform_(*self.cfg.joint_position_range)
    limits = self.robot.data.joint_pos_limits[env_ids][:, self.action_to_tree]
    q_tree, v_tree = torch.empty_like(q), torch.empty_like(q)
    q_tree[:, self.action_to_tree] = q.clamp(limits[..., 0], limits[..., 1])
    v_tree[:, self.action_to_tree] = ref[:, 25:]
    self.robot.write_joint_state_to_sim(q_tree, v_tree, env_ids=env_ids)
    self.robot.write_root_state_to_sim(root, env_ids=env_ids)
    self.robot.reset(env_ids=env_ids)


@dataclass(kw_only=True)
class Go2MotionCommandCfg(MotionCommandCfg):
  def build(self, env):
    return Go2MotionCommand(self, env)


_CONTEXT_RANGES = (
  ((0.4, 1.2), (-1.0, 3.0))
  + ((-0.02, 0.02),) * 3
  + ((-0.01, 0.01),) * NJ
  + ((0.85, 1.15),) * (2 * NJ)
  + ((1.0, 1.05),) * NJ
)


@cache
def _bounds(device):
  return torch.tensor(_CONTEXT_RANGES, device=device).unbind(1)


def normalize_context(context):
  lo, hi = _bounds(context.device)
  return (2 * context - lo - hi) / (hi - lo)


@requires_model_fields(
  "geom_friction",
  "body_mass",
  "body_inertia",
  "body_ipos",
  "dof_armature",
  "actuator_ctrlrange",
  "actuator_forcerange",
  recompute=RecomputeLevel.set_const,
)
class Go2PhysicsRandomization:
  """Episode parameters in action order. Friction and COM are fixed per world."""

  def __init__(self, cfg, env):
    self.nominal = cfg.params.get("nominal", False)
    self.lo, self.hi = _bounds(torch.device(env.device))
    self.nominal_context = self.lo.new_tensor([1.0, 0.0] + [0.0] * (3 + NJ) + [1.0] * (3 * NJ))
    self.context = self.nominal_context.repeat(env.num_envs, 1)
    if not self.nominal:
      for sl in (slice(0, 1), slice(2, 5)):
        self.context[:, sl].uniform_(float(self.lo[sl][0]), float(self.hi[sl][0]))
    robot = env.scene["robot"]
    self.motors = tuple(robot.actuators)
    if not self.motors or not all(isinstance(act, DcMotorActuator) for act in self.motors):
      raise TypeError("Go2 tracking requires the DC torque-speed model for all actuator groups")
    self.motor_orders = [
      [JOINT_NAMES.index(name) for name in act.target_names] for act in self.motors
    ]
    covered = [idx for order in self.motor_orders for idx in order]
    if sorted(covered) != list(range(NJ)):
      raise ValueError(f"Go2 actuator groups must uniquely cover all {NJ} joints, got {covered}")
    ctrl_by_joint = [0] * NJ
    for act, order in zip(self.motors, self.motor_orders, strict=True):
      for local_i, canon_i in enumerate(order):
        ctrl_by_joint[canon_i] = int(act.ctrl_ids[local_i].item())
    self.ctrl = torch.tensor(ctrl_by_joint, dtype=torch.long, device=env.device)
    self.tree = torch.tensor([robot.joint_names.index(n) for n in JOINT_NAMES], device=env.device)
    self.feet = robot.indexing.geom_ids[robot.find_geoms(FOOT_GEOMS)[0]]
    self.base = int(robot.indexing.body_ids[robot.find_bodies("base")[0][0]])
    self.dofs = robot.indexing.joint_v_adr[self.tree]

  def force_limit(self) -> torch.Tensor:
    """Return per-env continuous force limit (num_envs, 12) in canonical JOINT_NAMES order."""
    out = torch.empty((self.context.shape[0], NJ), device=self.context.device)
    for act, order in zip(self.motors, self.motor_orders, strict=True):
      out[:, order] = act.force_limit
    return out

  def saturation_effort(self) -> torch.Tensor:
    """Return per-env DC stall torque (num_envs, 12) in canonical JOINT_NAMES order."""
    out = torch.empty((self.context.shape[0], NJ), device=self.context.device)
    for act, order in zip(self.motors, self.motor_orders, strict=True):
      out[:, order] = act.saturation_effort
    return out

  def velocity_limit(self) -> torch.Tensor:
    """Return per-env DC no-load velocity (num_envs, 12) in canonical JOINT_NAMES order."""
    out = torch.empty((self.context.shape[0], NJ), device=self.context.device)
    for act, order in zip(self.motors, self.motor_orders, strict=True):
      out[:, order] = act.velocity_limit_motor
    return out

  def dc_bounds(self, joint_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dynamic DC torque-speed (min_effort, max_effort) in canonical JOINT_NAMES order."""
    sat = self.saturation_effort()
    vlim = self.velocity_limit()
    flim = self.force_limit()
    vel_at_lim = vlim * (1.0 + flim / sat)
    v = joint_vel.clamp(-vel_at_lim, vel_at_lim)
    hi = (sat * (1.0 - v / vlim)).clamp(max=flim)
    lo = (sat * (-1.0 - v / vlim)).clamp(min=-flim)
    return lo, hi

  def __call__(self, env, env_ids, nominal=False):
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    ctx = self.context[env_ids].clone()
    if not self.nominal:
      for sl in (slice(1, 2), slice(5, CONTEXT_DIM)):
        ctx[:, sl] = self.lo[sl] + torch.rand_like(ctx[:, sl]) * (self.hi[sl] - self.lo[sl])
    self.context[env_ids] = ctx
    sim, b, rows = env.sim, self.base, env_ids[:, None]
    m, default = sim.model, sim.get_default_field
    m.geom_friction[rows, self.feet, 0] = ctx[:, 0:1]
    mass0 = default("body_mass")[b]
    mass = mass0 + ctx[:, 1]
    m.body_mass[env_ids, b] = mass
    m.body_inertia[env_ids, b] = default("body_inertia")[b] * (mass / mass0)[:, None]
    m.body_ipos[env_ids, b] = default("body_ipos")[b] + ctx[:, 2:5]
    bias, strength, gain, armature = ctx[:, 5:].split(NJ, dim=-1)
    env.scene["robot"].data.encoder_bias[rows, self.tree] = bias
    m.dof_armature[rows, self.dofs] = default("dof_armature")[self.dofs] * armature
    for act, order in zip(self.motors, self.motor_orders, strict=True):
      sg = (strength * gain)[:, order]
      st = strength[:, order]
      act.set_gains(env_ids, act.cfg.stiffness * sg, act.cfg.damping * sg)
      act.set_effort_limit(env_ids, act.cfg.effort_limit * st)
      act.saturation_effort[env_ids] = act.cfg.saturation_effort * st
      for field in ("actuator_ctrlrange", "actuator_forcerange"):
        getattr(m, field)[rows, act.ctrl_ids] = default(field)[act.ctrl_ids] * st[..., None]


class Go2Replay(Replay):
  def __init__(self, capacity, num_envs, device):
    self.capacity, self.num_envs, self.device = capacity, num_envs, device
    widths = dict(
      state=STATE_DIM, next_state=STATE_DIM, obs=OBS_DIM, action=NJ, context=CONTEXT_DIM
    )
    self.data = {k: torch.zeros(capacity, num_envs, d, device=device) for k, d in widths.items()}
    for fields, dtype in ((INDEX_FIELDS, torch.int32), (FLAG_FIELDS, torch.bool)):
      for k in fields:
        self.data[k] = torch.zeros(capacity, num_envs, dtype=dtype, device=device)
    self.count = 0
    self.count_t = torch.zeros((), dtype=torch.long, device=device)

  def sample_windows(self, batch, length):
    """Sample uniformly within episodes, including buffers with rare valid starts."""
    if length < 1 or self.size < length:
      raise RuntimeError("Replay holds no full window of that length")
    if length == 1:
      return super().sample_windows(batch, length)
    times = torch.arange(self._oldest(), self.count - length + 1, device=self.device)
    episode = self.data["episode"]
    valid = episode[times % self.capacity] == episode[(times + length - 1) % self.capacity]
    starts = valid.nonzero()
    if not len(starts):
      raise RuntimeError("Replay holds no full window within one episode")
    rows = starts[torch.randint(len(starts), (batch,), device=self.device)]
    return times[rows[:, 0]], rows[:, 1]


def noise_scale(device):
  return torch.cat(
    [
      torch.full((n,), width, device=device)
      for n, width in zip((NJ, NJ, 3, 3, NJ), (*NOISE_HALF_WIDTH, 0.0), strict=True)
    ]
  )


def actor_observation(state, prev_action, encoder_bias, default_q):
  gravity = quat_rotate_inv(state[..., 3:7], state.new_tensor([0.0, 0.0, -1.0]))
  return torch.cat(
    (
      state[..., 13:25] + encoder_bias - default_q,
      state[..., 25:],
      state[..., 10:13],
      gravity,
      prev_action,
    ),
    -1,
  )


def local_state(state):
  q = state[..., 3:7]
  return torch.cat(
    (
      state[..., 2:3],
      quat_rotate_inv(q, state.new_tensor([0.0, 0.0, -1.0])),
      quat_rotate_inv(q, state[..., 7:10]),
      state[..., 10:],
    ),
    -1,
  )


def tracking_reward(
  robot, ref, action, prev_action, joint_pos, soft_lower, soft_upper, *, anchor=0
):
  return _tracking_reward(
    robot, ref, action, prev_action, joint_pos, soft_lower, soft_upper, anchor=anchor
  )


@torch.no_grad()
def calibrated_reference_contact(clip, margin=0.015, vmax=0.5, q=0.05):
  pos, vel = foot_tips(clip)
  if pos.ndim != 3 or not len(pos):
    raise ValueError("Contact calibration requires a complete clip")
  z = pos[..., 2]
  return ((z < z.quantile(q, dim=0) + margin) & (vel[..., :2].norm(dim=-1) < vmax)).float()


def contact_bonus(robot, ref_contact, weight=0.25):
  pos, vel = foot_tips(robot)
  contact = torch.sigmoid((CONTACT_Z - pos[..., 2]) / 0.005)
  slip = vel[..., :2].square().sum(-1)
  return weight * (
    1 - (contact - ref_contact).square() + ref_contact * torch.exp(-slip / 0.3**2)
  ).mean(-1)


def physical_failure(robot_state, ref_state):
  dz = (robot_state[..., 2] - ref_state[..., 2]).abs()
  down = robot_state.new_tensor([0.0, 0.0, -1.0])
  dg = (
    quat_rotate_inv(robot_state[..., 3:7], down)[..., 2]
    - quat_rotate_inv(ref_state[..., 3:7], down)[..., 2]
  ).abs()
  finite = torch.isfinite(robot_state).all(-1) & torch.isfinite(ref_state).all(-1)
  return (~finite) | (dz > 0.15) | (dg > 0.5), dz, dg


def soft_failure(robot_state, ref_state):
  _, dz, dg = physical_failure(robot_state, ref_state)
  probability = 1 - torch.sigmoid((0.15 - dz) / 0.02) * torch.sigmoid((0.5 - dg) / 0.04)
  finite = torch.isfinite(robot_state).all(-1) & torch.isfinite(ref_state).all(-1)
  return torch.where(finite, probability, 1.0)


def encoder_features(kin_base, robot_state, ref_now, ref_future):
  """Align all future base samples to the current robot yaw and reference height."""
  robot_q = normalize(robot_state[..., 3:7])
  now_q = normalize(ref_now[..., 3:7])
  future_q = normalize(ref_future[..., 3:7])
  R_robot = quat_to_matrix(robot_q)
  R_delta = yaw_matrix_from(R_robot @ quat_to_matrix(now_q).transpose(-1, -2))
  R_yaw = yaw_matrix_from(R_robot)
  anchor = torch.cat((robot_state[..., :2], ref_now[..., 2:3]), -1)
  M = R_yaw.transpose(-1, -2) @ R_delta  # aligned window in robot-yaw axes
  Mt = M.transpose(-1, -2)[..., None, :, :]
  rel = ((ref_future[..., :3] - ref_now[..., None, :3])[..., None, :] @ Mt)[..., 0, :]
  rel = rel + ((anchor - robot_state[..., :3])[..., None, :] @ R_yaw)
  rot6 = (M[..., None, :, :] @ quat_to_matrix(future_q))[..., :, :2].transpose(-1, -2)
  rot6 = rot6.reshape(*rel.shape[:-1], 6)
  lin = (ref_future[..., 7:10][..., None, :] @ Mt)[..., 0, :]
  ang = (quat_rotate(future_q, ref_future[..., 10:13])[..., None, :] @ Mt)[..., 0, :]
  frames = torch.cat((rel, rot6, lin, ang, ref_future[..., 13:]), -1)
  return frames.reshape(*frames.shape[:-2], ENCODER_DIM)


def _heading(state: torch.Tensor) -> torch.Tensor:
  return yaw_matrix_from(quat_to_matrix(state[..., 3:7]))


def _to_heading(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return (v[..., None, :] @ H)[..., 0, :]


def increment(state: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
  q, q_next = state[..., 3:7], nxt[..., 3:7]
  return torch.cat(
    (
      quat_rotate_inv(q, nxt[..., 7:10] - state[..., 7:10]),
      quat_rotate_inv(q, quat_rotate(q_next, nxt[..., 10:13])) - state[..., 10:13],
      nxt[..., 25:] - state[..., 25:],
    ),
    -1,
  )


def state_error(state: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
  """Pose and velocity error in heading axes, with tangent-space rotation error."""
  H = _heading(state)
  dq = quat_to_rotvec(quat_mul(quat_conj(state[..., 3:7]), nxt[..., 3:7]))
  return torch.cat(
    (
      _to_heading(H, nxt[..., 0:3] - state[..., 0:3]),
      dq,
      _to_heading(H, nxt[..., 7:10] - state[..., 7:10]),
      nxt[..., 10:] - state[..., 10:],
    ),
    -1,
  )


def compose(state: torch.Tensor, inc: torch.Tensor) -> torch.Tensor:
  """Integrate a velocity delta over DECIMATION semi-implicit physics substeps.

  Assumes equally spaced velocity changes. Contact impulses within a simulator
  step can produce a different pose even when the endpoint velocities match.
  """
  dt = PHYSICS_DT * DECIMATION
  c = (DECIMATION + 1) / (2 * DECIMATION)
  q, w = state[..., 3:7], state[..., 10:13]
  dv, dw, dvj = inc[..., :3], inc[..., 3:6], inc[..., 6:]
  quat = normalize(quat_mul(q, quat_from_rotvec((w + c * dw) * dt)))
  joint_q = state[..., 13:25] + (state[..., 25:] + c * dvj) * dt
  joint_v = state[..., 25:] + dvj
  return torch.cat(
    (
      state[..., 0:3] + (state[..., 7:10] + c * quat_rotate(q, dv)) * dt,
      quat,
      state[..., 7:10] + quat_rotate(q, dv),
      quat_rotate_inv(quat, quat_rotate(q, w + dw)),
      joint_q,
      joint_v,
    ),
    -1,
  )
