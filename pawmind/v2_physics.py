"""Training-time actuation for the Go2 v2 Stage 3 playback checkpoints."""

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg

from super_gpc.asset_zoo.robots import unitree_go2 as go2

# These checkpoints predate the saved motor profile. Match file contents so
# a renamed copy works and a different run's latest.pt keeps its own defaults.
V2_CHECKPOINTS = frozenset({
  "5735016d536413507e554b17266753bd7497c62a2aea38fc6da07a0d7a98412e",  # latest
  "20b5286633219c91b55b83f87133c4ee76d0c3a4ea38010a265a3a6e235520b2",  # 500
  "efb47339b2728c51e6f482fbda6d5eeaf786717b4400f325679066eed7cd102c",  # 250
})


def configure_v2_physics(cfg: ManagerBasedRlEnvCfg) -> None:
  robot = cfg.scene.entities["robot"]
  robot.spec_fn = go2.get_geometry_spec
  assert robot.articulation is not None
  robot.articulation.actuators = (
    DcMotorActuatorCfg(
      target_names_expr=go2.JOINT_NAMES,
      stiffness=25.0,
      damping=0.5,
      effort_limit=23.5,
      saturation_effort=23.5,
      velocity_limit=30.0,
    ),
  )
  cfg.actions["joint_pos"].scale = 0.25
  cfg.sim.mujoco.timestep = 0.005
  cfg.decimation = 4
