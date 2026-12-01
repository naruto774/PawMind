"""Unitree Go2 geometry and unified high-PD + real-hardware-limit motor profile.

The MJCF and adjacent meshes come from the pinned go2-supermimic checkout.
Torque and armature limits follow Unitree Go2's real hardware specifications
(``unitree_rl_mjlab`` ``go2_constants.py`` & ``scene_go2.xml``):
  - Hip & Thigh (8 joints): 23.5 / 23.7 N·m, velocity limit 30.1 rad/s, armature 0.01 kg·m²
  - Calf / Knee (4 joints): 45.0 / 45.43 N·m, velocity limit 21.0 rad/s, armature 0.02 kg·m²
Unified high-PD gains (Kp=70, Kd=3.0) run at 400 Hz physics (dt=0.0025 s, decimation=8 -> 50 Hz
policy) with ACTION_SCALE=0.5 so both backflip bursts and supine 4-knee support (thigh ~3.0 rad)
sit cleanly inside the policy action range.
"""

import hashlib
import os
from pathlib import Path

import mujoco
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

MJCF_SHA256 = "cf4a996477e42962c86ac44521db1e956aa8e9da4f0533abe85ee100d7e28740"
LEGS = ("FL", "FR", "RL", "RR")
JOINT_NAMES = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf"))
HIP_THIGH_JOINT_NAMES = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh"))
CALF_JOINT_NAMES = tuple(f"{leg}_calf_joint" for leg in LEGS)
FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in LEGS)
HOME = (0.0, 0.9, -1.8) * 4

POLICY_HZ = 50
PHYSICS_DT = 0.0025
DECIMATION = 8
ACTION_SCALE = 0.5
PD_STIFFNESS = 70.0
PD_DAMPING = 3.0
HIP_THIGH_EFFORT_LIMIT = 23.5
HIP_THIGH_SATURATION_EFFORT = 23.7
HIP_THIGH_VELOCITY_LIMIT = 30.1
HIP_THIGH_ARMATURE = 0.01
CALF_EFFORT_LIMIT = 45.0
CALF_SATURATION_EFFORT = 45.43
CALF_VELOCITY_LIMIT = 21.0
CALF_ARMATURE = 0.02

assert abs(PHYSICS_DT * DECIMATION - 1.0 / POLICY_HZ) < 1e-12, (
  f"PHYSICS_DT ({PHYSICS_DT}) * DECIMATION ({DECIMATION}) must equal 1 / POLICY_HZ ({1.0 / POLICY_HZ})"
)


def actuator_spec_summary() -> dict:
  """Canonical locked Go2 actuator & simulation timing spec for manifests and checkpoints."""
  return {
    "mjcf_sha256": MJCF_SHA256,
    "policy_hz": POLICY_HZ,
    "physics_dt": PHYSICS_DT,
    "decimation": DECIMATION,
    "action_scale": ACTION_SCALE,
    "pd_stiffness": PD_STIFFNESS,
    "pd_damping": PD_DAMPING,
    "hip_thigh": {
      "effort_limit": HIP_THIGH_EFFORT_LIMIT,
      "saturation_effort": HIP_THIGH_SATURATION_EFFORT,
      "velocity_limit": HIP_THIGH_VELOCITY_LIMIT,
      "armature": HIP_THIGH_ARMATURE,
    },
    "calf": {
      "effort_limit": CALF_EFFORT_LIMIT,
      "saturation_effort": CALF_SATURATION_EFFORT,
      "velocity_limit": CALF_VELOCITY_LIMIT,
      "armature": CALF_ARMATURE,
    },
  }


def model_path() -> Path:
  """Resolve the original XML; other workstations can set GO2_SUPERMIMIC_ROOT."""
  root = Path(os.environ.get("GO2_SUPERMIMIC_ROOT", Path.home() / "go" / "go2-supermimic"))
  path = root.expanduser() / "go2_supermimic/robot/go2.xml"
  if not path.is_file():
    raise FileNotFoundError(f"Missing {path}. Set GO2_SUPERMIMIC_ROOT to the source checkout.")
  if hashlib.sha256(path.read_bytes()).hexdigest() != MJCF_SHA256:
    raise ValueError(f"Go2 MJCF differs from the tracking dataset's geometry: {path}")
  return path


def get_geometry_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(model_path()))
  for geom in spec.geoms:
    if geom.contype or geom.conaffinity:
      geom.contype, geom.conaffinity, geom.condim = 1, 2, 3
      geom.friction[0] = 1.0  # Upstream tracking evaluation uses unit sliding friction.
  return spec


def get_spec() -> mujoco.MjSpec:
  spec = get_geometry_spec()
  for joint in spec.joints:
    if joint.name in CALF_JOINT_NAMES:
      joint.armature = CALF_ARMATURE
    elif joint.name in HIP_THIGH_JOINT_NAMES:
      joint.armature = HIP_THIGH_ARMATURE
  return spec


def get_go2_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.3), joint_pos=dict(zip(JOINT_NAMES, HOME, strict=True))
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DcMotorActuatorCfg(
          target_names_expr=HIP_THIGH_JOINT_NAMES,
          stiffness=PD_STIFFNESS,
          damping=PD_DAMPING,
          effort_limit=HIP_THIGH_EFFORT_LIMIT,
          saturation_effort=HIP_THIGH_SATURATION_EFFORT,
          velocity_limit=HIP_THIGH_VELOCITY_LIMIT,
        ),
        DcMotorActuatorCfg(
          target_names_expr=CALF_JOINT_NAMES,
          stiffness=PD_STIFFNESS,
          damping=PD_DAMPING,
          effort_limit=CALF_EFFORT_LIMIT,
          saturation_effort=CALF_SATURATION_EFFORT,
          velocity_limit=CALF_VELOCITY_LIMIT,
        ),
      ),
    ),
  )
