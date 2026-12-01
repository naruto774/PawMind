"""Register the nominal, 12-axis Unitree Go2 GPC scene."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import unitree_go2_tracking_env_cfg

TASK_ID = "Gpc-Tracking-Flat-Unitree-Go2"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=unitree_go2_tracking_env_cfg(),
  play_env_cfg=unitree_go2_tracking_env_cfg(play=True),
  rl_cfg=None,  # type: ignore[arg-type]
  runner_cls=None,
)
