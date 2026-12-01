"""Unitree Go2 gentle roll-over & 4-knee self-righting RL environment.

Runs strictly under the locked unified Go2 high-PD + real-hardware-limit spec
(Kp=70, Kd=3.0, 400 Hz physics, 50 Hz policy, ACTION_SCALE=0.5, two DC motor
actuator groups) so recorded 50 Hz trajectories are physically exact for
Stage 1 / 2 / 3 training from scratch.

7-stage event-gated choreography (symmetric under L/R ``direction`` in {+1, -1}):
  0: Slow crouch on all 4 feet (z: 0.268 -> 0.145 m)
  1: Side-push smooth roll onto back (Fig 2, s_roll: 0 -> pi)
  2: Stable supine settle (back on ground, feet up, calm)
  3: Smooth 4-knee tuck (thigh -> 3.0, calf -> -2.2, body lifts off floor)
  4: Stable 4-knee dorsal support (Fig 1, all 4 knees load-bearing, feet up)
  5: Gentle same-side 2-knee lever recovery (s_roll: pi -> 2*pi, no slamming)
  6: Calm stand on all 4 feet (hold 0.50 s -> episode success)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2 import mdp as M

NUM_STAGES = 7
OBS_DIM = 51
ACT_DIM = 12
ACTION_CLIP = 5.0
JOINT_LIMIT_MARGIN = 0.02

# Canonical joint poses (FL, FR, RL, RR; hip, thigh, calf)
HOME_Q = go2.HOME
CROUCH_Q = (0.0, 1.25, -2.35) * 4
FOUR_KNEE_Q = (0.0, 3.00, -2.20) * 4
SIDE_LYING_Q = (0.0, 1.25, -2.15) * 4
# Asymmetric roll-initiation hints (dir=+1: right side down -> left legs push in S1, right knees push in S5)
S1_PUSH_POS_Q = (0.45, 0.75, -1.35, 0.0, 1.55, -2.55, 0.45, 0.75, -1.35, 0.0, 1.55, -2.55)
S1_PUSH_NEG_Q = (0.0, 1.55, -2.55, -0.45, 0.75, -1.35, 0.0, 1.55, -2.55, -0.45, 0.75, -1.35)
S5_LEVER_POS_Q = (0.15, 2.00, -2.50, -0.25, 3.25, -2.00, 0.15, 2.00, -2.50, -0.25, 3.25, -2.00)
S5_LEVER_NEG_Q = (0.25, 3.25, -2.00, -0.15, 2.00, -2.50, 0.25, 3.25, -2.00, -0.15, 2.00, -2.50)

# Per-20ms joint target rate limits (gentle motion, rad/step)
MAX_DQ_PER_STEP = (0.05, 0.08, 0.08) * 4

# Impact / slamming screening thresholds (in SI / body-weight units)
IMPACT_VEL_LIMIT = 0.20  # m/s pre-touchdown downward normal speed
IMPACT_FORCE_BW_LIMIT = 1.50  # multiple of body weight (BW)
IMPACT_IMPULSE_BW_S_LIMIT = 0.020  # BW * s over 20 ms window
MAX_PENETRATION_M_LIMIT = 0.005  # 5 mm

# All 23 collision geoms in pinned go2.xml
KNEE_GEOMS = tuple(f"{leg}_calf_collision1" for leg in go2.LEGS)
LOWER_CALF_GEOMS = tuple(f"{leg}_calf_collision2" for leg in go2.LEGS)
THIGH_GEOMS = tuple(f"{leg}_thigh_collision" for leg in go2.LEGS)
HIP_GEOMS = tuple(f"{leg}_hip_collision" for leg in go2.LEGS)
TORSO_GEOMS = ("base_collision", "head_collision1", "head_collision2")
ALL_COLLISION_GEOMS = (
  go2.FOOT_GEOMS
  + KNEE_GEOMS
  + LOWER_CALF_GEOMS
  + THIGH_GEOMS
  + HIP_GEOMS
  + TORSO_GEOMS
)

# 10 logical parts for impact aggregation & auditing
PART_NAMES = (
  "FL_foot",
  "FR_foot",
  "RL_foot",
  "RR_foot",
  "FL_leg",
  "FR_leg",
  "RL_leg",
  "RR_leg",
  "base",
  "head",
)
PART_GEOMS: dict[str, tuple[str, ...]] = {
  "FL_foot": ("FL_foot_collision",),
  "FR_foot": ("FR_foot_collision",),
  "RL_foot": ("RL_foot_collision",),
  "RR_foot": ("RR_foot_collision",),
  "FL_leg": ("FL_hip_collision", "FL_thigh_collision", "FL_calf_collision1", "FL_calf_collision2"),
  "FR_leg": ("FR_hip_collision", "FR_thigh_collision", "FR_calf_collision1", "FR_calf_collision2"),
  "RL_leg": ("RL_hip_collision", "RL_thigh_collision", "RL_calf_collision1", "RL_calf_collision2"),
  "RR_leg": ("RR_hip_collision", "RR_thigh_collision", "RR_calf_collision1", "RR_calf_collision2"),
  "base": ("base_collision",),
  "head": ("head_collision1", "head_collision2"),
}
PART_BODY_NAMES = (
  "FL_calf",
  "FR_calf",
  "RL_calf",
  "RR_calf",
  "FL_calf",
  "FR_calf",
  "RL_calf",
  "RR_calf",
  "base",
  "base",
)

# Initial mode IDs
INIT_STAND = 0  # Stage 0: full stand -> back -> 4-knee -> stand
INIT_SUPINE = 1  # Stage 2: supine -> 4-knee -> stand
INIT_FOUR_KNEE = 2  # Stage 4: 4-knee dorsal -> 2-knee lever -> stand
INIT_SIDE = 3  # Stage 5: side-lying -> stand


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
  t = x.clamp(0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


def _smoothstep_dot(x: torch.Tensor) -> torch.Tensor:
  t = x.clamp(0.0, 1.0)
  inside = (x >= 0.0) & (x <= 1.0)
  return torch.where(inside, 6.0 * t * (1.0 - t), torch.zeros_like(t))


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(angle), torch.cos(angle))


def _multiscale_q_rew(q: torch.Tensor, q_ref: torch.Tensor, fine_sigma: float = 0.28) -> torch.Tensor:
  """Coarse + fine joint tracking kernel so distant targets (e.g. thigh=3.0 from HOME=0.9) never vanish."""
  mse = (q - q_ref).pow(2).mean(dim=-1)
  return 0.5 * torch.exp(-mse / (1.8**2)) + 0.5 * torch.exp(-mse / (fine_sigma**2))


def _multiscale_z_rew(z: torch.Tensor, z_ref: torch.Tensor, fine_sigma: float = 0.04) -> torch.Tensor:
  """Coarse + fine height kernel with non-vanishing gradient across full 0.07..0.28 m range."""
  err2 = (z - z_ref).pow(2)
  return 0.4 * torch.exp(-err2 / (0.14**2)) + 0.6 * torch.exp(-err2 / (fine_sigma**2))


def mirror_go2_qpos_qvel(qpos: np.ndarray, qvel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Exact left-right sagittal (XZ plane) mirror for canonical Go2 (19,)/(18,) arrays."""
  qp = np.asarray(qpos, dtype=np.float32).copy()
  qv = np.asarray(qvel, dtype=np.float32).copy()
  # Root position: (x, y, z) -> (x, -y, z)
  qp[..., 1] = -qp[..., 1]
  # Root quat (w, x, y, z): mirror across XZ flips roll & yaw -> (w, -x, y, -z)
  qp[..., 4] = -qp[..., 4]
  qp[..., 6] = -qp[..., 6]
  # Root world linear vel: (vx, vy, vz) -> (vx, -vy, vz)
  qv[..., 1] = -qv[..., 1]
  # Root body angular vel (axial vector): (wx, wy, wz) -> (-wx, wy, -wz)
  qv[..., 3] = -qv[..., 3]
  qv[..., 5] = -qv[..., 5]
  # Swap FL(0:3)<->FR(3:6) and RL(6:9)<->RR(9:12), negate hip joints (0, 3, 6, 9)
  perm = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)
  hip_sign = np.array([-1.0, 1.0, 1.0] * 4, dtype=np.float32)
  qp[..., 7:19] = qp[..., 7:19][..., perm] * hip_sign
  qv[..., 6:18] = qv[..., 6:18][..., perm] * hip_sign
  return qp, qv


def _compute_settled_templates() -> dict[str, tuple[np.ndarray, np.ndarray]]:
  """Compute physically settled (root7, joint12) templates on CPU MuJoCo."""
  spec = go2.get_spec()
  spec.worldbody.add_geom(
    name="terrain",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 1],
    contype=2,
    conaffinity=1,
    condim=3,
    friction=[1.0, 0.005, 0.0001],
  )
  m = spec.compile()
  m.opt.timestep = go2.PHYSICS_DT
  m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  d = mujoco.MjData(m)
  jids = [m.joint(n).id for n in go2.JOINT_NAMES]
  qadr = np.array([m.jnt_qposadr[i] for i in jids])
  vadr = np.array([m.jnt_dofadr[i] for i in jids])
  flim = np.array(
    [go2.HIP_THIGH_EFFORT_LIMIT, go2.HIP_THIGH_EFFORT_LIMIT, go2.CALF_EFFORT_LIMIT] * 4
  )
  slim = np.array(
    [
      go2.HIP_THIGH_SATURATION_EFFORT,
      go2.HIP_THIGH_SATURATION_EFFORT,
      go2.CALF_SATURATION_EFFORT,
    ]
    * 4
  )
  vlim = np.array(
    [go2.HIP_THIGH_VELOCITY_LIMIT, go2.HIP_THIGH_VELOCITY_LIMIT, go2.CALF_VELOCITY_LIMIT] * 4
  )

  def settle(z0: float, roll0: float, q_des: tuple[float, ...], steps: int = 320):
    mujoco.mj_resetData(m, d)
    d.qpos[:3] = [0.0, 0.0, z0]
    d.qpos[3:7] = [math.cos(0.5 * roll0), math.sin(0.5 * roll0), 0.0, 0.0]
    qd = np.asarray(q_des, dtype=np.float64)
    d.qpos[qadr] = qd
    for _ in range(steps):
      q = d.qpos[qadr]
      v = d.qvel[vadr]
      tau = go2.PD_STIFFNESS * (qd - q) - go2.PD_DAMPING * v
      v_at = vlim * (1.0 + flim / slim)
      vc = np.clip(v, -v_at, v_at)
      hi = np.minimum(slim * (1.0 - vc / vlim), flim)
      lo = np.maximum(slim * (-1.0 - vc / vlim), -flim)
      d.qfrc_applied[:] = 0.0
      d.qfrc_applied[vadr] = np.clip(tau, lo, hi)
      mujoco.mj_step(m, d)
    root = d.qpos[:7].astype(np.float32).copy()
    root[:2] = 0.0
    joints = d.qpos[qadr].astype(np.float32).copy()
    return root, joints

  return {
    "stand": settle(0.28, 0.0, HOME_Q),
    "supine": settle(0.11, math.pi, HOME_Q),
    "four_knee": settle(0.24, math.pi, FOUR_KNEE_Q),
    "side_pos": settle(0.14, -0.44 * math.pi, SIDE_LYING_Q),  # dir=+1, stably on left side, rolls +wx -> upright
    "side_neg": settle(0.14, 0.44 * math.pi, SIDE_LYING_Q),  # dir=-1, stably on right side, rolls -wx -> upright
  }


def make_rollover_env_cfg(num_envs: int, episode_length_s: float = 10.0) -> ManagerBasedRlEnvCfg:
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      entities={"robot": go2.get_go2_robot_cfg()},
      sensors=(
        ContactSensorCfg(
          name="body_contacts",
          primary=ContactMatch(mode="geom", entity="robot", pattern=ALL_COLLISION_GEOMS),
          secondary=ContactMatch(mode="body", pattern="terrain"),
          fields=("found", "force", "dist"),
          reduce="netforce",
          history_length=go2.DECIMATION,
        ),
      ),
    ),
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
      "physics": EventTermCfg(
        func=M.Go2PhysicsRandomization,
        mode="reset",
        params={"nominal": True},
      ),
    },
    rewards={},
    terminations={},
    sim=SimulationCfg(
      nconmax=192,
      njmax=600,
      mujoco=MujocoCfg(timestep=go2.PHYSICS_DT, integrator="implicitfast", cone="pyramidal"),
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="base"
    ),
    decimation=go2.DECIMATION,
    episode_length_s=episode_length_s,
    scale_rewards_by_dt=False,
    auto_reset=False,
  )
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.collisions = (
    CollisionCfg(
      geom_names_expr=("terrain",),
      contype=2,
      conaffinity=1,
      condim=3,
      priority=0,
      friction=(1.0, 0.005, 0.0001),
    ),
  )
  return cfg


@dataclass
class RolloverCfg:
  num_envs: int = 1024
  episode_steps: int = 500  # 10.0 s at 50 Hz
  init_probs: tuple[float, float, float, float] = (0.50, 0.20, 0.10, 0.20)
  init_joint_noise: float = 0.04
  init_yaw_random: bool = True
  randomize_direction: bool = True
  # Gentle smoothness & anti-slam weights
  w_qd: float = 0.20
  w_dq_cmd: float = 0.20
  w_torque: float = 0.06
  w_impact_vel: float = 5.0
  w_impact_force: float = 5.0
  w_impact_impulse: float = 5.0
  w_penetration: float = 4.0
  w_roll_speed_excess: float = 4.0
  w_yaw_rate: float = 0.25


class Go2RolloverEnv:
  """GPU-vectorized 7-stage gentle roll-over & 4-knee self-righting environment."""

  def __init__(self, cfg: RolloverCfg, device: str = "cuda:0", seed: int = 0):
    self.cfg = cfg
    self.num_envs = cfg.num_envs
    self.device = torch.device(device)
    self.gen = torch.Generator(device=self.device).manual_seed(seed)
    self.dt = go2.PHYSICS_DT * go2.DECIMATION  # 0.02 s

    env_cfg = make_rollover_env_cfg(cfg.num_envs, episode_length_s=cfg.episode_steps * self.dt)
    self.env = ManagerBasedRlEnv(env_cfg, device=device)
    self.robot = self.env.scene["robot"]
    self.phys: M.Go2PhysicsRandomization = self.env.event_manager.get_term_cfg("physics").func
    self.sensor = self.env.scene["body_contacts"]
    self.kin, _ = M.build_go2_kinematics(device)

    # Canonical <-> tree / action ordering
    self.tree = self.phys.tree  # canonical joint i -> robot tree joint index
    act_names = self.env.action_manager.get_term("joint_pos")._target_names
    self.action_order = torch.tensor(
      [go2.JOINT_NAMES.index(n) for n in act_names], dtype=torch.long, device=self.device
    )

    # Joint limits with 0.02 rad safety margin intersected with Stage-1 reachable [HOME - 2.5, HOME + 2.5]
    m = go2.get_spec().compile()
    jids = [m.joint(n).id for n in go2.JOINT_NAMES]
    jrange = torch.tensor(m.jnt_range[jids], dtype=torch.float32, device=self.device)
    self.home = torch.tensor(HOME_Q, dtype=torch.float32, device=self.device)
    self.q_lo = torch.maximum(jrange[:, 0] + JOINT_LIMIT_MARGIN, self.home - ACTION_CLIP * go2.ACTION_SCALE)
    self.q_hi = torch.minimum(jrange[:, 1] - JOINT_LIMIT_MARGIN, self.home + ACTION_CLIP * go2.ACTION_SCALE)
    self.crouch_q = torch.tensor(CROUCH_Q, dtype=torch.float32, device=self.device)
    self.four_knee_q = torch.tensor(FOUR_KNEE_Q, dtype=torch.float32, device=self.device)
    self.s1_push_pos_q = torch.tensor(S1_PUSH_POS_Q, dtype=torch.float32, device=self.device)
    self.s1_push_neg_q = torch.tensor(S1_PUSH_NEG_Q, dtype=torch.float32, device=self.device)
    self.s5_lever_pos_q = torch.tensor(S5_LEVER_POS_Q, dtype=torch.float32, device=self.device)
    self.s5_lever_neg_q = torch.tensor(S5_LEVER_NEG_Q, dtype=torch.float32, device=self.device)
    self.max_dq = torch.tensor(MAX_DQ_PER_STEP, dtype=torch.float32, device=self.device)

    # Exact body weight (N)
    total_mass = float(m.body_mass.sum())
    self.body_weight = total_mass * 9.81

    # Contact sensor geom index maps (sensor orders primaries by MJCF geom order!)
    pnames = list(self.sensor.primary_names)
    self.foot_sidx = torch.tensor(
      [pnames.index(g) for g in go2.FOOT_GEOMS], dtype=torch.long, device=self.device
    )
    self.knee_sidx = torch.tensor(
      [pnames.index(g) for g in KNEE_GEOMS], dtype=torch.long, device=self.device
    )
    self.torso_sidx = torch.tensor(
      [pnames.index(g) for g in TORSO_GEOMS], dtype=torch.long, device=self.device
    )
    self.nonfoot_sidx = torch.tensor(
      [i for i, n in enumerate(pnames) if n not in go2.FOOT_GEOMS],
      dtype=torch.long,
      device=self.device,
    )
    # Part membership matrix (10, num_primaries)
    part_mat = torch.zeros((len(PART_NAMES), len(pnames)), dtype=torch.float32, device=self.device)
    for pi, pname in enumerate(PART_NAMES):
      for gname in PART_GEOMS[pname]:
        part_mat[pi, pnames.index(gname)] = 1.0
    self.part_mat = part_mat
    self.part_body_idx = torch.tensor(
      [M.TRACKED_BODIES.index(b) for b in PART_BODY_NAMES], dtype=torch.long, device=self.device
    )

    # Pre-settled initial pose templates
    templates = _compute_settled_templates()
    self.tpl_root = {
      k: torch.tensor(v[0], dtype=torch.float32, device=self.device) for k, v in templates.items()
    }
    self.tpl_q = {
      k: torch.tensor(v[1], dtype=torch.float32, device=self.device) for k, v in templates.items()
    }

    # Episode buffers
    N = self.num_envs
    self.stage = torch.zeros(N, dtype=torch.long, device=self.device)
    self.init_mode = torch.zeros(N, dtype=torch.long, device=self.device)
    self.direction = torch.ones(N, dtype=torch.float32, device=self.device)
    self.stage_t = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.stage_hold = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.ep_step = torch.zeros(N, dtype=torch.long, device=self.device)
    self.cum_roll = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.prev_raw_roll = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.stage5_start_roll = torch.full((N,), math.pi, dtype=torch.float32, device=self.device)
    self.push_knee_hold = torch.zeros(N, dtype=torch.float32, device=self.device)
    self.push_knee_primed = torch.zeros(N, dtype=torch.bool, device=self.device)
    self.succeeded = torch.zeros(N, dtype=torch.bool, device=self.device)
    self.prev_q_cmd = self.home.unsqueeze(0).repeat(N, 1)
    self.prev_part_in_contact = torch.zeros((N, len(PART_NAMES)), dtype=torch.bool, device=self.device)
    self.prev_part_down_vz = torch.zeros((N, len(PART_NAMES)), dtype=torch.float32, device=self.device)
    self.init_probs_t = torch.tensor(cfg.init_probs, dtype=torch.float32, device=self.device)

    # Perform an initial sim reset so buffers are valid
    self.env.reset()

  def close(self) -> None:
    self.env.close()

  def raw_state(self) -> torch.Tensor:
    """37-D canonical Go2 state [pos3, quat4, world_v3, body_w3, q12, qd12]."""
    d = self.robot.data
    pos = d.root_link_pos_w - self.env.scene.env_origins
    quat = d.root_link_quat_w
    lin_v = d.root_link_lin_vel_w
    ang_v = M.quat_rotate_inv(quat, d.root_link_ang_vel_w)
    q = d.joint_pos[:, self.tree]
    qd = d.joint_vel[:, self.tree]
    return torch.cat((pos, quat, lin_v, ang_v, q, qd), dim=-1)

  def qpos_qvel(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical 50 Hz (qpos[19], qvel[18]) matching Go2MotionLibrary contract."""
    s = self.raw_state()
    qpos = torch.cat((s[:, :7], s[:, 13:25]), dim=-1)
    qvel = torch.cat((s[:, 7:13], s[:, 25:37]), dim=-1)
    return qpos, qvel

  def _gravity_body(self, quat: torch.Tensor) -> torch.Tensor:
    g_w = torch.zeros((quat.shape[0], 3), dtype=quat.dtype, device=quat.device)
    g_w[:, 2] = -1.0
    return M.quat_rotate_inv(quat, g_w)

  def _raw_roll_from_g(self, g_b: torch.Tensor) -> torch.Tensor:
    # Upright g_b=(0,0,-1) -> 0; right-side-down g_b=(0,-1,0) -> +pi/2; supine g_b=(0,0,+1) -> pi
    return torch.atan2(-g_b[:, 1], -g_b[:, 2])

  def _part_down_vz(self, s: torch.Tensor) -> torch.Tensor:
    """Compute per-part downward vertical velocity (-v_z)+ from current state."""
    bodies = self.kin(s)
    tips, foot_vels = M.foot_tips(bodies)  # (N, 4, 3)
    body_vz = bodies.lin_vel[:, self.part_body_idx, 2]  # (N, 10)
    part_vz = body_vz.clone()
    part_vz[:, :4] = foot_vels[:, :, 2]
    return (-part_vz).clamp(min=0.0)

  def _read_contacts(self) -> dict[str, torch.Tensor]:
    """Read 400 Hz substep contact force history and aggregate to 10 logical parts.

    Note: MuJoCo-Warp's ``reduce="netforce"`` branch reports ``dist=0.0``; true
    geometric penetration depth is audited independently via CPU MuJoCo
    ``Go2PhysicsScreener`` during dataset export in ``build_go2_v4.py``.
    """
    cd = self.sensor.data
    # force_history: (N, P, 8, 3), dist_history: (N, P, 8)
    # Normal points robot -> terrain (-Z), so upward load on robot is (-force_z)+
    fn_hist = (-cd.force_history[..., 2]).clamp(min=0.0)  # (N, P, 8)
    pen_hist = (-cd.dist_history).clamp(min=0.0)  # (N, P, 8)
    fn_now = (-cd.force[..., 2]).clamp(min=0.0)  # (N, P)

    # Aggregate into 10 parts: (N, 10, 8)
    part_fn_hist = torch.einsum("kp,nph->nkh", self.part_mat, fn_hist)
    part_f_peak = part_fn_hist.max(dim=-1).values  # (N, 10)
    part_impulse = part_fn_hist.sum(dim=-1) * go2.PHYSICS_DT  # (N, 10)
    # Per-part max penetration across constituent geoms and 8 substeps
    # Expand part_mat mask to filter pen_hist
    part_pen = (pen_hist[:, None, :, :] * self.part_mat[None, :, :, None]).amax(dim=(2, 3))

    return {
      "foot_f": fn_now[:, self.foot_sidx],  # (N, 4)
      "knee_f": fn_now[:, self.knee_sidx],  # (N, 4)
      "knee_f_peak": fn_hist[:, self.knee_sidx].max(dim=-1).values,  # (N, 4)
      "torso_f": fn_now[:, self.torso_sidx].sum(dim=-1),  # (N,)
      "nonfoot_pen_max": pen_hist[:, self.nonfoot_sidx].amax(dim=(1, 2)),  # (N,)
      "all_pen_max": pen_hist.amax(dim=(1, 2)),  # (N,)
      "part_f_peak": part_f_peak,  # (N, 10)
      "part_impulse": part_impulse,  # (N, 10)
      "part_pen": part_pen,  # (N, 10)
      "part_in_contact": part_f_peak >= 2.0,  # (N, 10)
    }

  def reset(
    self,
    env_ids: torch.Tensor | None = None,
    *,
    init_mode: int | torch.Tensor | None = None,
    direction: float | torch.Tensor | None = None,
    yaw: float | None = None,
    noise: bool = True,
  ) -> torch.Tensor:
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
    else:
      env_ids = env_ids.to(device=self.device, dtype=torch.long)
    k = len(env_ids)
    if k == 0:
      return self.observe()

    # Reset internal MJLab episode state & nominal physics
    self.env.reset(env_ids=env_ids)

    # Sample or assign initial modes
    if init_mode is None:
      modes = torch.multinomial(self.init_probs_t, k, replacement=True, generator=self.gen)
    elif isinstance(init_mode, int):
      modes = torch.full((k,), init_mode, dtype=torch.long, device=self.device)
    else:
      modes = init_mode.to(device=self.device, dtype=torch.long)

    # Sample or assign roll direction (+1 right-down, -1 left-down)
    if direction is None:
      if self.cfg.randomize_direction:
        dirs = torch.where(
          torch.rand(k, generator=self.gen, device=self.device) < 0.5,
          torch.ones(k, device=self.device),
          -torch.ones(k, device=self.device),
        )
      else:
        dirs = torch.ones(k, device=self.device)
    elif isinstance(direction, (int, float)):
      dirs = torch.full((k,), float(direction), dtype=torch.float32, device=self.device)
    else:
      dirs = direction.to(device=self.device, dtype=torch.float32)

    # Assemble settled root7 & joint12 per mode
    roots = torch.empty((k, 7), dtype=torch.float32, device=self.device)
    joints = torch.empty((k, 12), dtype=torch.float32, device=self.device)
    stages = torch.zeros(k, dtype=torch.long, device=self.device)
    cum_rolls = torch.zeros(k, dtype=torch.float32, device=self.device)
    primed = torch.zeros(k, dtype=torch.bool, device=self.device)
    stage5_starts = torch.full((k,), math.pi, dtype=torch.float32, device=self.device)

    for mode_id, tpl_key, stg, sroll0, is_primed in (
      (INIT_STAND, "stand", 0, 0.0, False),
      (INIT_SUPINE, "supine", 2, math.pi, False),
      (INIT_FOUR_KNEE, "four_knee", 4, math.pi, False),
    ):
      mask = modes == mode_id
      if mask.any():
        roots[mask] = self.tpl_root[tpl_key]
        joints[mask] = self.tpl_q[tpl_key]
        stages[mask] = stg
        cum_rolls[mask] = dirs[mask] * sroll0
        primed[mask] = is_primed

    side_mask = modes == INIT_SIDE
    if side_mask.any():
      pos_side = side_mask & (dirs > 0)
      neg_side = side_mask & (dirs < 0)
      if pos_side.any():
        roots[pos_side] = self.tpl_root["side_pos"]
        joints[pos_side] = self.tpl_q["side_pos"]
      if neg_side.any():
        roots[neg_side] = self.tpl_root["side_neg"]
        joints[neg_side] = self.tpl_q["side_neg"]
      stages[side_mask] = 5
      cum_rolls[side_mask] = dirs[side_mask] * (1.5 * math.pi)
      primed[side_mask] = True
      stage5_starts[side_mask] = 1.5 * math.pi

    # Random yaw rotation about world Z
    if yaw is not None:
      yaws = torch.full((k,), float(yaw), dtype=torch.float32, device=self.device)
    elif self.cfg.init_yaw_random:
      yaws = (torch.rand(k, generator=self.gen, device=self.device) * 2.0 - 1.0) * math.pi
    else:
      yaws = torch.zeros(k, dtype=torch.float32, device=self.device)
    q_yaw = torch.zeros((k, 4), dtype=torch.float32, device=self.device)
    q_yaw[:, 0] = torch.cos(0.5 * yaws)
    q_yaw[:, 3] = torch.sin(0.5 * yaws)
    roots[:, 3:7] = M.normalize(M.quat_mul(q_yaw, roots[:, 3:7]))

    # Small joint perturbation on reset
    if noise and self.cfg.init_joint_noise > 0:
      n_q = (torch.rand((k, 12), generator=self.gen, device=self.device) * 2.0 - 1.0) * self.cfg.init_joint_noise
      joints = (joints + n_q).clamp(self.q_lo, self.q_hi)

    # Write settled state into sim
    root_state = torch.zeros((k, 13), dtype=torch.float32, device=self.device)
    root_state[:, :3] = roots[:, :3] + self.env.scene.env_origins[env_ids]
    root_state[:, 3:7] = roots[:, 3:7]
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    q_tree = torch.zeros((k, 12), dtype=torch.float32, device=self.device)
    q_tree[:, self.tree] = joints
    self.robot.write_joint_state_to_sim(q_tree, torch.zeros_like(q_tree), env_ids=env_ids)
    self.env.sim.forward()
    self.env.scene.update(dt=0.0)

    # Initialize episode tracking buffers
    self.init_mode[env_ids] = modes
    self.direction[env_ids] = dirs
    self.stage[env_ids] = stages
    self.stage_t[env_ids] = 0.0
    self.stage_hold[env_ids] = 0.0
    self.ep_step[env_ids] = 0
    g_b = self._gravity_body(roots[:, 3:7])
    raw_r0 = self._raw_roll_from_g(g_b)
    if side_mask.any():
      s_side = 2.0 * math.pi - raw_r0[side_mask].abs()
      cum_rolls[side_mask] = dirs[side_mask] * s_side
      stage5_starts[side_mask] = s_side
    self.cum_roll[env_ids] = cum_rolls
    self.prev_raw_roll[env_ids] = raw_r0
    self.stage5_start_roll[env_ids] = stage5_starts
    self.push_knee_hold[env_ids] = 0.0
    self.push_knee_primed[env_ids] = primed
    self.succeeded[env_ids] = False
    # Initialize previous commanded joint pos to actual joint pos -> zero initial jump
    self.prev_q_cmd[env_ids] = joints
    self.prev_part_in_contact[env_ids] = True
    self.prev_part_down_vz[env_ids] = 0.0

    return self.observe()

  def _stage_progress(self) -> torch.Tensor:
    prog = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    for stg, dur in ((0, 1.0), (1, 2.0), (2, 0.25), (3, 1.2), (4, 0.25), (5, 2.2), (6, 0.50)):
      m = self.stage == stg
      if stg in (2, 4, 6):
        prog = torch.where(m, (self.stage_hold / dur).clamp(0.0, 1.0), prog)
      else:
        prog = torch.where(m, (self.stage_t / dur).clamp(0.0, 1.0), prog)
    return prog

  def observe(self) -> torch.Tensor:
    s = self.raw_state()
    g_b = self._gravity_body(s[:, 3:7])
    omega = s[:, 10:13] * 0.25
    q_rel = s[:, 13:25] - self.home
    qd_scaled = s[:, 25:37] * 0.05
    prev_cmd_norm = (self.prev_q_cmd - self.home) / 2.5
    stage_oh = torch.nn.functional.one_hot(self.stage, num_classes=NUM_STAGES).float()
    prog = self._stage_progress().unsqueeze(-1)
    dir_col = self.direction.unsqueeze(-1)
    return torch.cat((g_b, omega, q_rel, qd_scaled, prev_cmd_norm, stage_oh, prog, dir_col), dim=-1)

  def _stage_nominal_q(self) -> torch.Tensor:
    """Stage-aware nominal joint center (N, 12) so PPO learns smooth residuals with zero offset bias."""
    N = self.num_envs
    s_roll = self.direction * self.cum_roll
    is_pos = self.direction > 0
    q_nom = self.home.unsqueeze(0).expand(N, -1).clone()

    m0 = self.stage == 0
    if m0.any():
      sm0 = _smoothstep((self.stage_t / 0.85).clamp(0.0, 1.0))
      q0 = self.home[None, :] * (1.0 - sm0[:, None]) + self.crouch_q[None, :] * sm0[:, None]
      q_nom = torch.where(m0[:, None], q0, q_nom)

    m1 = self.stage == 1
    if m1.any():
      q_p1 = torch.where(is_pos[:, None], self.s1_push_pos_q[None, :], self.s1_push_neg_q[None, :])
      b1 = ((s_roll - 1.4) / 1.2).clamp(0.0, 1.0)
      q1 = q_p1 * (1.0 - b1[:, None]) + self.home[None, :] * b1[:, None]
      q_nom = torch.where(m1[:, None], q1, q_nom)

    # Stage 2: HOME (supine feet up)
    m3 = self.stage == 3
    if m3.any():
      sm3 = _smoothstep((self.stage_t / 1.2).clamp(0.0, 1.0))
      q3 = self.home[None, :] * (1.0 - sm3[:, None]) + self.four_knee_q[None, :] * sm3[:, None]
      q_nom = torch.where(m3[:, None], q3, q_nom)

    m4 = self.stage == 4
    if m4.any():
      q_nom = torch.where(m4[:, None], self.four_knee_q[None, :], q_nom)

    m5 = self.stage == 5
    if m5.any():
      q_l5 = torch.where(is_pos[:, None], self.s5_lever_pos_q[None, :], self.s5_lever_neg_q[None, :])
      b5 = ((s_roll - 1.35 * math.pi) / (0.55 * math.pi)).clamp(0.0, 1.0)
      q5 = q_l5 * (1.0 - b5[:, None]) + self.home[None, :] * b5[:, None]
      q_nom = torch.where(m5[:, None], q5, q_nom)

    return q_nom

  @torch.no_grad()
  def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    # Pre-step downward vertical velocities for touchdown impact auditing
    pre_s = self.raw_state()
    pre_down_vz = self._part_down_vz(pre_s)
    prev_s_roll = self.direction * self.cum_roll

    # Residual around stage nominal pose, strictly clamped inside Stage-1 reachable [HOME +- 2.5] & joint limits
    a_clip = action.clamp(-ACTION_CLIP, ACTION_CLIP)
    q_nom = self._stage_nominal_q()
    q_raw = (q_nom + go2.ACTION_SCALE * a_clip).clamp(self.q_lo, self.q_hi)
    q_cmd = 0.84 * self.prev_q_cmd + 0.16 * q_raw
    dq_cmd = q_cmd - self.prev_q_cmd
    a_sent = (q_cmd - self.home) / go2.ACTION_SCALE

    # Step 8 physics substeps (400 Hz -> 50 Hz)
    self.env.step(a_sent[:, self.action_order])
    self.prev_q_cmd = q_cmd.clone()
    self.ep_step += 1
    self.stage_t += self.dt

    # Read post-step state & contacts
    s = self.raw_state()
    bad = ~torch.isfinite(s).all(dim=-1)
    s = torch.where(bad[:, None], pre_s, s)
    z = s[:, 2]
    quat = s[:, 3:7]
    lin_v = s[:, 7:10]
    omega = s[:, 10:13]
    q = s[:, 13:25]
    qd = s[:, 25:37]
    g_b = self._gravity_body(quat)

    # Continuous unwrapped roll angle
    raw_roll = self._raw_roll_from_g(g_b)
    d_roll = _wrap_to_pi(raw_roll - self.prev_raw_roll)
    self.cum_roll = self.cum_roll + d_roll
    self.prev_raw_roll = raw_roll
    s_roll = self.direction * self.cum_roll
    delta_s_roll = s_roll - prev_s_roll
    s_wx = self.direction * omega[:, 0]

    # Foot heights via differentiable FK
    bodies = self.kin(s)
    foot_tips, _ = M.foot_tips(bodies)
    foot_z = foot_tips[:, :, 2]  # (N, 4)

    # Contacts & 400 Hz impact metrics
    c = self._read_contacts()
    foot_f = c["foot_f"]
    knee_f = c["knee_f"]
    torso_f = c["torso_f"]
    part_f_peak = c["part_f_peak"]
    part_impulse = c["part_impulse"]
    part_pen = c["part_pen"]
    part_in = c["part_in_contact"]

    # Touchdown detection: airborne -> contact transition
    new_touch = part_in & (~self.prev_part_in_contact)
    touchdown_vz = torch.where(new_touch, pre_down_vz, torch.zeros_like(pre_down_vz))
    self.prev_part_in_contact = part_in
    self.prev_part_down_vz = pre_down_vz

    # Actuator torques & saturation
    tau = self.env.sim.data.actuator_force[:, self.phys.ctrl]
    flim = self.phys.force_limit()

    # Push-side vs pivot-side leg indices per env
    # For dir=+1 (right-down roll): Stage 1 pushes with LEFT feet (FL=0, RL=2);
    # Stage 5 pushes with RIGHT knees (FR=1, RR=3) to continue +omega_x!
    is_pos = self.direction > 0
    s1_push_foot_f = torch.where(is_pos[:, None], foot_f[:, [0, 2]], foot_f[:, [1, 3]])
    s5_push_knee_f = torch.where(is_pos[:, None], knee_f[:, [1, 3]], knee_f[:, [0, 2]])
    total_knee_f = knee_f.sum(dim=-1)
    s5_push_knee_share = s5_push_knee_f.sum(dim=-1) / (total_knee_f + 1e-4)

    # ===== Stage-specific MONOTONIC rewards (strictly increasing baseline per stage -> zero camping!) =====
    rew = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    advance = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    just_succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    pitch_ok = torch.exp(-((g_b[:, 0] / 0.28) ** 2))
    feet_on = (foot_f > 5.0).float().mean(dim=-1)
    knees_on = (knee_f > 8.0).float().mean(dim=-1)
    knee_load_ok = (total_knee_f > 0.70 * self.body_weight).float()
    feet_high = (foot_z > 0.10).float().mean(dim=-1)

    # Stage 0: Slow crouch (base 0.0, max ~2.0)
    m0 = self.stage == 0
    if m0.any():
      a0 = (self.stage_t / 0.85).clamp(0.0, 1.0)
      sm0 = _smoothstep(a0)
      z_ref0 = 0.268 * (1.0 - sm0) + 0.165 * sm0
      q_ref0 = self.home[None, :] * (1.0 - sm0[:, None]) + self.crouch_q[None, :] * sm0[:, None]
      r0 = (
        0.5 * torch.exp(-((s_roll / 0.25) ** 2)) * pitch_ok
        + 0.6 * _multiscale_z_rew(z, z_ref0, 0.04)
        + 0.4 * _multiscale_q_rew(q, q_ref0, 0.30)
        + 0.3 * feet_on
        + 0.2 * torch.exp(-((omega.norm(dim=-1) / 0.6) ** 2))
      )
      rew = torch.where(m0, r0, rew)
      g0 = (
        m0
        & (self.stage_t >= 0.70)
        & (z <= 0.195)
        & (s_roll.abs() <= 0.30)
        & ((foot_f > 3.0).sum(dim=-1) >= 3)
      )
      advance |= g0

    # Stage 1: Side-push roll onto back (Fig 2, base 3.0, max ~6.8)
    m1 = self.stage == 1
    if m1.any():
      rem1 = (math.pi - s_roll).clamp(min=0.0)
      wx_ref1 = (rem1 * 1.0).clamp(0.0, 1.2)
      early1 = (s_roll < 1.3).float()
      push1 = (s1_push_foot_f > 5.0).float().mean(dim=-1) * early1 + (1.0 - early1)
      prog1 = (s_roll / math.pi).clamp(0.0, 1.0)
      q_hint1 = torch.where(is_pos[:, None], self.s1_push_pos_q[None, :], self.s1_push_neg_q[None, :])
      hint1 = early1 * _multiscale_q_rew(q, q_hint1, 0.55)
      r1 = (
        3.0
        + 1.2 * prog1 * pitch_ok
        + 0.8 * torch.exp(-((rem1 / 0.90) ** 2)) * pitch_ok
        + 4.0 * delta_s_roll.clamp(-0.04, 0.035)
        + 1.5 * torch.exp(-(((s_wx - wx_ref1) / 0.45) ** 2))
        + 0.4 * push1
        + 0.6 * hint1
        - 4.0 * (s_roll > 1.0).float() * (s_wx - 1.5).clamp(min=0.0).pow(2).clamp(max=2.5)
        - 2.5 * (s_roll > 1.0).float() * (-lin_v[:, 2] - 0.25).clamp(min=0.0).pow(2).clamp(max=2.5)
      )
      rew = torch.where(m1, r1, rew)
      g1 = m1 & (s_roll >= 2.75) & (g_b[:, 2] >= 0.88)
      advance |= g1

    # Stage 2: Stable supine settle (base 7.0, max ~9.0)
    m2 = self.stage == 2
    if m2.any():
      r2 = (
        7.0
        + 0.5 * torch.exp(-(((s_roll - math.pi) / 0.30) ** 2)) * pitch_ok
        + 0.4 * _multiscale_z_rew(z, torch.full_like(z, 0.076), 0.04)
        + 0.4 * _multiscale_q_rew(q, self.home[None, :], 0.35)
        + 0.3 * torch.exp(-((omega.norm(dim=-1) / 0.5) ** 2))
        + 0.2 * feet_high
        + 0.2 * (torso_f > 15.0).float()
      )
      rew = torch.where(m2, r2, rew)
      ok2 = (
        m2
        & (g_b[:, 2] >= 0.92)
        & (omega[:, 0].abs() < 0.45)
        & (omega.norm(dim=-1) < 0.75)
        & ((foot_z > 0.08).all(dim=-1))
      )
      self.stage_hold = torch.where(m2, torch.where(ok2, self.stage_hold + self.dt, torch.zeros_like(self.stage_hold)), self.stage_hold)
      g2 = m2 & (self.stage_hold >= 0.25)
      advance |= g2

    # Stage 3: Smooth 4-knee tuck (base 10.0, max ~14.0)
    m3 = self.stage == 3
    if m3.any():
      a3 = (self.stage_t / 1.2).clamp(0.0, 1.0)
      sm3 = _smoothstep(a3)
      q_ref3 = self.home[None, :] * (1.0 - sm3[:, None]) + self.four_knee_q[None, :] * sm3[:, None]
      z_ref3 = 0.076 * (1.0 - sm3) + 0.219 * sm3
      thigh_lift = (q[:, [1, 4, 7, 10]] / 3.0).clamp(0.0, 1.0).mean(dim=-1)
      r3 = (
        10.0
        + 0.5 * torch.exp(-(((s_roll - math.pi) / 0.35) ** 2)) * pitch_ok
        + 0.6 * _multiscale_z_rew(z, z_ref3, 0.04)
        + 2.0 * _multiscale_q_rew(q, q_ref3, 0.28)
        + 0.5 * thigh_lift
        + 0.6 * (0.5 * knees_on + 0.5 * knee_load_ok) * feet_high
      )
      rew = torch.where(m3, r3, rew)
      g3 = (
        m3
        & (g_b[:, 2] >= 0.90)
        & ((knee_f > 8.0).all(dim=-1))
        & (total_knee_f > 0.70 * self.body_weight)
        & ((foot_z > 0.10).all(dim=-1))
        & (z >= 0.175)
      )
      advance |= g3

    # Stage 4: Stable 4-knee dorsal support (Fig 1, base 14.5, max ~18.5)
    m4 = self.stage == 4
    if m4.any():
      torso_clear = (torso_f < 20.0).float()
      thigh_lift4 = (q[:, [1, 4, 7, 10]] / 3.0).clamp(0.0, 1.0).mean(dim=-1)
      r4 = (
        14.5
        + 0.5 * torch.exp(-(((s_roll - math.pi) / 0.30) ** 2)) * pitch_ok
        + 0.6 * _multiscale_z_rew(z, torch.full_like(z, 0.219), 0.03)
        + 1.8 * _multiscale_q_rew(q, self.four_knee_q[None, :], 0.25)
        + 0.5 * thigh_lift4
        + 0.6 * (0.4 * knees_on + 0.3 * knee_load_ok + 0.2 * feet_high + 0.1 * torso_clear)
        + 0.2 * torch.exp(-((omega.norm(dim=-1) / 0.50) ** 2))
      )
      rew = torch.where(m4, r4, rew)
      ok4 = (
        m4
        & (g_b[:, 2] >= 0.90)
        & ((knee_f > 8.0).all(dim=-1))
        & (total_knee_f > 0.70 * self.body_weight)
        & ((foot_z > 0.10).all(dim=-1))
        & (torso_f < 20.0)
        & (omega.norm(dim=-1) < 0.50)
      )
      self.stage_hold = torch.where(m4, torch.where(ok4, self.stage_hold + self.dt, torch.zeros_like(self.stage_hold)), self.stage_hold)
      g4 = m4 & (self.stage_hold >= 0.25)
      advance |= g4

    # Stage 5: Gentle same-side 2-knee lever recovery (pi -> 2*pi, base 19.0, max ~24.5)
    m5 = self.stage == 5
    if m5.any():
      push_ok = ((s5_push_knee_f > 8.0).all(dim=-1)) & (s5_push_knee_share > 0.55)
      self.push_knee_hold = torch.where(
        m5 & (~self.push_knee_primed),
        torch.where(push_ok, self.push_knee_hold + self.dt, torch.zeros_like(self.push_knee_hold)),
        self.push_knee_hold,
      )
      self.push_knee_primed |= m5 & (self.push_knee_hold >= 0.04)

      rem5 = (2.0 * math.pi - s_roll).clamp(min=0.0)
      wx_ref5 = (rem5 * 1.0).clamp(0.0, 1.2)

      home_blend = ((s_roll - 1.35 * math.pi) / (0.55 * math.pi)).clamp(0.0, 1.0)
      upright_blend = ((s_roll - 1.65 * math.pi) / (0.30 * math.pi)).clamp(0.0, 1.0)
      q_lever = torch.where(is_pos[:, None], self.s5_lever_pos_q[None, :], self.s5_lever_neg_q[None, :])
      q_ref5 = q_lever * (1.0 - home_blend[:, None]) + self.home[None, :] * home_blend[:, None]
      prime_bonus = torch.where(
        self.push_knee_primed,
        torch.ones_like(s5_push_knee_share),
        0.5 * (s5_push_knee_f > 8.0).float().mean(dim=-1) + 0.5 * (s5_push_knee_share / 0.60).clamp(0.0, 1.0),
      )
      progress5 = ((s_roll - math.pi) / math.pi).clamp(0.0, 1.0)
      backslide_pen = (self.stage5_start_roll - 0.25 - s_roll).clamp(min=0.0)
      knees_clear = (total_knee_f < 5.0).float()
      standup_bonus = upright_blend * (
        1.5 * _multiscale_z_rew(z, torch.full_like(z, 0.268), 0.03)
        + 1.5 * feet_on * knees_clear
        + 1.2 * _multiscale_q_rew(q, self.home[None, :], 0.22)
        - 2.0 * (1.0 - knees_clear)
      )
      r5 = (
        19.0
        + 1.5 * progress5 * pitch_ok
        + 0.8 * torch.exp(-((rem5 / 0.90) ** 2)) * pitch_ok
        + 5.0 * delta_s_roll.clamp(-0.04, 0.04)
        + 1.2 * torch.exp(-(((s_wx - wx_ref5) / 0.45) ** 2))
        + 1.0 * _multiscale_q_rew(q, q_ref5, 0.35)
        + 0.6 * prime_bonus
        + standup_bonus
        - 1.5 * backslide_pen
      )
      rew = torch.where(m5, r5, rew)
      g5 = (
        m5
        & self.push_knee_primed
        & (s_roll >= 2.0 * math.pi - 0.30)
        & (g_b[:, 2] <= -0.92)
        & ((foot_f > 5.0).all(dim=-1))
        & (total_knee_f < 5.0)
        & (torso_f < 5.0)
        & (z >= 0.22)
      )
      advance |= g5

    # Stage 6: Calm 4-foot stand (GLOBAL MAXIMUM: base 25.0, max ~37.0, strictly level & tall!)
    m6 = self.stage == 6
    if m6.any():
      xy_speed = lin_v[:, :2].norm(dim=-1)
      w_norm = omega.norm(dim=-1)
      knees_clear6 = (total_knee_f < 3.0).float()
      torso_clear6 = (torso_f < 3.0).float()
      level_pitch6 = torch.exp(-((g_b[:, 0] / 0.10) ** 2))
      r6 = (
        25.0
        + 3.0 * torch.exp(-(((s_roll - 2.0 * math.pi) / 0.16) ** 2)) * level_pitch6
        + 2.5 * _multiscale_z_rew(z, torch.full_like(z, 0.268), 0.018)
        + 4.5 * _multiscale_q_rew(q, self.home[None, :], 0.12)
        + 2.5 * feet_on * torso_clear6 * knees_clear6
        + 1.5 * torch.exp(-((xy_speed / 0.12) ** 2)) * torch.exp(-((w_norm / 0.30) ** 2))
        - 12.0 * g_b[:, 0].pow(2)
        - 5.0 * (1.0 - knees_clear6)
        - 5.0 * (1.0 - torso_clear6)
      )
      rew = torch.where(m6, r6, rew)
      ok6 = (
        m6
        & (g_b[:, 2] <= -0.96)
        & ((z - 0.268).abs() <= 0.04)
        & ((foot_f > 5.0).all(dim=-1))
        & (torso_f < 5.0)
        & (total_knee_f < 5.0)
        & (xy_speed < 0.12)
        & (w_norm < 0.30)
      )
      self.stage_hold = torch.where(m6, torch.where(ok6, self.stage_hold + self.dt, torch.zeros_like(self.stage_hold)), self.stage_hold)
      just_succeeded = m6 & (~self.succeeded) & (self.stage_hold >= 0.50)
      self.succeeded |= just_succeeded

    # Stage transition bonuses (+8 per stage gate, +25 one-time final success)
    rew = rew + 8.0 * advance.float() + 25.0 * just_succeeded.float()
    if advance.any():
      self.stage = torch.where(advance, (self.stage + 1).clamp(max=NUM_STAGES - 1), self.stage)
      self.stage_t = torch.where(advance, torch.zeros_like(self.stage_t), self.stage_t)
      self.stage_hold = torch.where(advance, torch.zeros_like(self.stage_hold), self.stage_hold)
      entering5 = advance & (self.stage == 5)
      if entering5.any():
        self.stage5_start_roll = torch.where(entering5, s_roll, self.stage5_start_roll)
        self.push_knee_hold = torch.where(entering5, torch.zeros_like(self.push_knee_hold), self.push_knee_hold)
        self.push_knee_primed = torch.where(entering5, torch.zeros_like(self.push_knee_primed), self.push_knee_primed)

    # ===== Gentle smoothness & anti-slam penalties =====
    pen_qd = self.cfg.w_qd * (qd / 4.0).pow(2).mean(dim=-1)
    pen_dq = self.cfg.w_dq_cmd * (dq_cmd / 0.08).pow(2).mean(dim=-1)
    pen_tau = self.cfg.w_torque * (tau / flim).pow(2).mean(dim=-1)

    vel_ex = (touchdown_vz / IMPACT_VEL_LIMIT - 1.0).clamp(min=0.0)
    force_ex = (part_f_peak / (IMPACT_FORCE_BW_LIMIT * self.body_weight) - 1.0).clamp(min=0.0)
    imp_ex = (part_impulse / (IMPACT_IMPULSE_BW_S_LIMIT * self.body_weight) - 1.0).clamp(min=0.0)
    pen_ex = (part_pen / 0.003 - 1.0).clamp(min=0.0)

    pen_impact = (
      self.cfg.w_impact_vel * vel_ex.pow(2).sum(dim=-1)
      + self.cfg.w_impact_force * force_ex.pow(2).sum(dim=-1)
      + self.cfg.w_impact_impulse * imp_ex.pow(2).sum(dim=-1)
      + self.cfg.w_penetration * pen_ex.pow(2).sum(dim=-1)
    ).clamp(max=15.0)
    pen_wx = (self.cfg.w_roll_speed_excess * (omega[:, 0].abs() - 1.5).clamp(min=0.0).pow(2)).clamp(max=6.0)
    pen_wz = (self.cfg.w_yaw_rate * omega[:, 2].pow(2)).clamp(max=1.5)

    rew = (rew - pen_qd - pen_dq - pen_tau - pen_impact - pen_wx - pen_wz) * 0.1

    # Episode termination: NaN/explosion, severe wrong-way roll, or timeout.
    # Never cut off early on success during training so Stage 6 strictly dominates all earlier stages!
    wrong_way = (s_roll < -0.75) | (s_roll > 2.0 * math.pi + 0.75)
    timeout = self.ep_step >= self.cfg.episode_steps
    done_success = self.succeeded & (self.stage_hold >= 0.75)
    done = bad | wrong_way | timeout

    info = {
      "stage": self.stage.clone(),
      "init_mode": self.init_mode.clone(),
      "direction": self.direction.clone(),
      "s_roll": s_roll,
      "succeeded": self.succeeded.clone(),
      "done_success": done_success,
      "timeout": timeout,
      "bad": bad | wrong_way,
      "max_touchdown_vz": touchdown_vz.max(dim=-1).values,
      "max_part_force_bw": part_f_peak.max(dim=-1).values / self.body_weight,
      "max_part_impulse_bws": part_impulse.max(dim=-1).values / self.body_weight,
      "max_pen_m": c["all_pen_max"],
      "nonfoot_pen_m": c["nonfoot_pen_max"],
      "max_qd": qd.abs().max(dim=-1).values,
      "max_wx": omega[:, 0].abs(),
      "knee_f": knee_f,
      "foot_f": foot_f,
      "torso_f": torso_f,
      "foot_z": foot_z,
      "tau": tau,
      "q_cmd": q_cmd,
    }
    return self.observe(), rew, done, info
