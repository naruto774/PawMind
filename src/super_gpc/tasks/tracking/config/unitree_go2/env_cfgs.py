"""Nominal Go2 MJLab flat scene for GPC tracking and reference validation."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.spec_config import CollisionCfg

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


def unitree_go2_tracking_env_cfg(num_envs: int = 1, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Both registry variants use the same nominal physics for initial comparisons."""
  cfg = make_tracking_env_cfg(num_envs=num_envs, nominal_physics=True, reset_perturbation=False)
  cfg.commands = {}
  cfg.events = {"reset_scene_to_default": EventTermCfg(func=reset_scene_to_default, mode="reset")}
  cfg.scene.entities = {"robot": go2.get_go2_robot_cfg()}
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
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="geom", entity="robot", pattern=go2.FOOT_GEOMS),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    ),
  )
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=go2.JOINT_NAMES,
      scale=go2.ACTION_SCALE,
      use_default_offset=True,
    )
  }
  cfg.decimation = go2.DECIMATION
  cfg.sim = SimulationCfg(
    nconmax=128,
    njmax=500,
    mujoco=MujocoCfg(timestep=go2.PHYSICS_DT, integrator="implicitfast", cone="pyramidal"),
  )
  cfg.viewer.body_name = "base"
  return cfg
