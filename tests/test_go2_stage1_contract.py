"""Go2 acceptance checks on the pinned asset, CUDA simulator and full tracker networks."""

import json
import math

import mujoco
import numpy as np
import pytest
import torch

from super_gpc.asset_zoo.robots import unitree_go2 as robot_cfg
from super_gpc.go2 import mdp
from super_gpc.go2.env import Go2RealEnv
from super_gpc.go2.stage1 import Go2Stage1Cfg, Go2Stage1Trainer
from super_gpc.rl.networks import Tracker, tracker_weights


@pytest.fixture
def motions(tmp_path):
  n = 90
  qp = np.zeros((n, 19), np.float32)
  qv = np.zeros((n, 18), np.float32)
  qp[:, 2:4] = (0.29, 1.0)
  qp[:, 7:] = robot_cfg.HOME
  qp[:, 0] = np.arange(n) * 0.0002
  qv[:, 0] = 0.01
  np.save(tmp_path / "qpos.npy", qp)
  np.save(tmp_path / "qvel.npy", qv)
  (tmp_path / "clips.json").write_text(
    json.dumps([dict(name="stand", offset=0, frames=n, split="train")])
  )
  (tmp_path / "manifest.json").write_text(json.dumps(dict(policy_hz=50)))
  return tmp_path


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fk_and_feet(device):
  model = mujoco.MjModel.from_xml_path(str(robot_cfg.model_path()))
  data = mujoco.MjData(model)
  kin, _ = mdp.build_go2_kinematics(device)
  rng = np.random.default_rng(417)
  joint_ids = [model.joint(n).id for n in robot_cfg.JOINT_NAMES]
  for _ in range(10):
    state = rng.normal(size=37)
    state[3:7] /= np.linalg.norm(state[3:7])
    data.qpos[:7] = state[:7]
    data.qpos[model.jnt_qposadr[joint_ids]] = state[13:25]
    data.qvel[:6] = state[7:13]
    data.qvel[model.jnt_dofadr[joint_ids]] = state[25:]
    mujoco.mj_forward(model, data)
    bodies = kin(torch.tensor(state, dtype=torch.float32, device=device))
    tips, speeds = mdp.foot_tips(bodies)
    for i, name in enumerate(mdp.TRACKED_BODIES):
      idx = model.body(name).id
      vel = np.empty(6)
      mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, idx, vel, 0)
      np.testing.assert_allclose(bodies.pos[i].cpu(), data.xpos[idx], atol=1e-5, rtol=0)
      np.testing.assert_allclose(
        mdp.quat_to_matrix(bodies.quat[i]).cpu(), data.xmat[idx].reshape(3, 3), atol=1e-5, rtol=0
      )
      np.testing.assert_allclose(bodies.ang_vel[i].cpu(), vel[:3], atol=1e-5, rtol=0)
      np.testing.assert_allclose(bodies.lin_vel[i].cpu(), vel[3:], atol=1e-5, rtol=0)
      if i in mdp.CALF_INDICES:
        j = mdp.CALF_INDICES.index(i)
        off = -0.213 * data.xmat[idx].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(tips[j].cpu(), data.xpos[idx] + off, atol=1e-5, rtol=0)
        np.testing.assert_allclose(
          speeds[j].cpu(), vel[3:] + np.cross(vel[:3], off), atol=1e-5, rtol=0
        )


def test_increments():
  torch.manual_seed(9)
  # Drive MuJoCo's independent pose integrator through DECIMATION substeps.
  # Use one fixed rotation axis per sample, so successive rotations commute.
  model = mujoco.MjModel.from_xml_path(str(robot_cfg.model_path()))
  s = torch.randn(32, 37, device="cuda:0")
  s[:, 3:7] = mdp.normalize(s[:, 3:7])
  inc = torch.randn(32, 18, device=s.device)
  inc[:, 3:6] = 0.2 * s[:, 10:13]
  expected = []
  for state, delta in zip(s.cpu().numpy(), inc.cpu().numpy(), strict=True):
    orientation = np.empty(9)
    mujoco.mju_quat2Mat(orientation, state[3:7].astype(float))
    dv_world = orientation.reshape(3, 3) @ delta[:3]
    qpos = np.concatenate((state[:7], state[13:25])).astype(float)
    qvel = np.concatenate((state[7:13], state[25:])).astype(float)
    acceleration_step = np.concatenate((dv_world, delta[3:])) / robot_cfg.DECIMATION
    for _ in range(robot_cfg.DECIMATION):
      qvel += acceleration_step
      mujoco.mj_integratePos(model, qpos, qvel, robot_cfg.PHYSICS_DT)
    expected.append(np.concatenate((qpos[:7], qvel[:6], qpos[7:], qvel[6:])))
  nxt = torch.tensor(np.stack(expected), device=s.device, dtype=s.dtype)
  measured = mdp.increment(s, nxt)
  torch.testing.assert_close(inc, measured, atol=1e-5, rtol=0)
  reconstructed = mdp.compose(s, measured)
  assert mdp.state_error(nxt, reconstructed).abs().max() < 1e-5
  assert mdp.state_error(s, nxt).shape == (32, 36)


def test_replay_boundaries_and_padding():
  replay = mdp.Go2Replay(12, 1, "cpu")
  for t in range(17):
    replay.add(
      episode=torch.tensor([t // 3]),
      ep_step=torch.tensor([t % 3]),
      obs=torch.full((1, 42), t),
      frame=torch.tensor([t]),
    )
  t, e = replay.sample_windows(50, 3)
  seq = replay.window(t, e, 3)
  assert (seq["episode"][:, 0] == seq["episode"][:, 2]).all()
  with pytest.raises(RuntimeError, match="within one episode"):
    replay.sample_windows(2, 4)
  t, e, mask = replay.sample_windows_fixed(8, 4)
  assert not mask.any()
  starts = replay.sample_starts(16, 10)
  for f, h in zip(starts["frame"].tolist(), starts["history"], strict=True):
    wanted = [max(f - f % 3, f - t) for t in reversed(range(10))]
    assert h[:, 0].tolist() == wanted


@pytest.mark.parametrize("nominal", [True, False])
def test_real_env(motions, nominal):
  dev = "cuda:0"
  lib = mdp.Go2MotionLibrary(motions, dev)
  kin, base = mdp.build_go2_kinematics(dev)
  env = Go2RealEnv(
    3,
    dev,
    lib,
    mdp.ReturnSampler(lib.num_bins, dev, bin_clip=lib.bin_clip, recent_share=0.3),
    kin,
    base,
    0.99,
    2,
    nominal_physics=nominal,
    reset_perturbation=False,
    sensor_noise=False,
  )
  ids = torch.arange(3, device=dev)
  clips = torch.zeros_like(ids)
  env.reset(assignment=(clips, ids))
  torch.testing.assert_close(env.state(), lib.state(clips, ids), atol=1e-6, rtol=0)
  assert env.encoder_inputs().shape == (3, 390)
  assert env.history.shape == (3, 10, 42)
  assert env.context.shape == (3, 53)
  ctx = env.context.clone()
  assert len(env.robot.actuators) == 2
  sg = ctx[:, 17:29] * ctx[:, 29:41]
  st = ctx[:, 17:29]
  stiffness_all = torch.empty_like(sg)
  for motor, order in zip(env.phys.motors, env.phys.motor_orders, strict=True):
    torch.testing.assert_close(motor.stiffness, robot_cfg.PD_STIFFNESS * sg[:, order])
    torch.testing.assert_close(motor.damping, robot_cfg.PD_DAMPING * sg[:, order])
    torch.testing.assert_close(motor.force_limit, motor.cfg.effort_limit * st[:, order])
    torch.testing.assert_close(motor.saturation_effort, motor.cfg.saturation_effort * st[:, order])
    assert (motor.velocity_limit_motor == motor.cfg.velocity_limit).all()
    stiffness_all[:, order] = motor.stiffness
  force_limit = env.phys.force_limit()
  sat_effort = env.phys.saturation_effort()
  vel_limit = env.phys.velocity_limit()
  model = env.env.sim.model
  ctrl = env.phys.ctrl
  for name in ("actuator_forcerange", "actuator_ctrlrange"):
    limits = getattr(model, name)[:, ctrl]
    torch.testing.assert_close(limits[..., 1], force_limit)
    torch.testing.assert_close(limits[..., 0], -force_limit)
  torch.testing.assert_close(model.geom_friction[:, env.phys.feet, 0], ctx[:, :1].expand(-1, 4))
  base = env.phys.base
  default = env.env.sim.get_default_field
  torch.testing.assert_close(model.body_mass[:, base], default("body_mass")[base] + ctx[:, 1])
  torch.testing.assert_close(model.body_ipos[:, base], default("body_ipos")[base] + ctx[:, 2:5])
  torch.testing.assert_close(
    model.dof_armature[:, env.phys.dofs], default("dof_armature")[env.phys.dofs] * ctx[:, 41:]
  )
  # Inspect the live fused control law and the MuJoCo force on the same
  # unchanged zero-velocity pose, once below saturation and once at stall.
  for action in (0.4, 10.0):
    env.env.action_manager.process_action(torch.full_like(env.prev_action, action))
    env.env.action_manager.apply_action()
    env.env.scene.write_data_to_sim()
    env.env.sim.forward()
    expected = (stiffness_all * (action * robot_cfg.ACTION_SCALE - ctx[:, 5:17])).clamp(
      -force_limit, force_limit
    )
    torch.testing.assert_close(env.env.sim.data.ctrl[:, ctrl], expected, atol=6e-6, rtol=1e-6)
    torch.testing.assert_close(
      env.env.sim.data.actuator_force[:, ctrl], expected, atol=6e-6, rtol=1e-6
    )

  # At half no-load speed the positive torque bound must fall to half
  # the randomized stall torque even with a command beyond saturation.
  start_q = env.robot.data.joint_pos.clone()
  half_v_tree = torch.zeros_like(start_q)
  half_v_tree[:, env.phys.tree] = 0.5 * vel_limit
  env.robot.write_joint_state_to_sim(start_q, half_v_tree, env_ids=ids)
  env.env.action_manager.apply_action()
  env.env.scene.write_data_to_sim()
  env.env.sim.forward()
  torch.testing.assert_close(
    env.env.sim.data.actuator_force[:, ctrl], 0.5 * sat_effort, rtol=1e-6, atol=6e-6
  )
  env.robot.write_joint_state_to_sim(start_q, torch.zeros_like(start_q), env_ids=ids)
  env.env.sim.forward()
  assert (mdp.normalize_context(ctx).abs() < 1.00001).all()
  if nominal:
    assert (sg == 1).all()
  else:
    assert (sg.std(0) > 0).all()
  out = env.step(torch.zeros_like(env.prev_action), auto_reset=False)
  assert torch.isfinite(out["reward"]).all()
  assert torch.equal(out["frame"], ids.int())
  assert torch.equal(env.cmd.frame, ids + 1)
  assert not out["done"].any()
  prev = env.history.clone()
  neighbor_state = env.state()[1:].clone()
  only = ids[:1]
  env.reset(only, assignment=(clips, ids))
  torch.testing.assert_close(env.history[1:], prev[1:])
  torch.testing.assert_close(env.state()[1:], neighbor_state, rtol=0, atol=0)
  torch.testing.assert_close(env.context[1:], ctx[1:])
  out = env.step(torch.zeros_like(env.prev_action), auto_reset=False)
  assert out["timeout"].tolist() == [False, True, True]
  ref = lib.state(clips, ids)
  bad = ref.clone()
  bad[0, 2] += 0.151
  bad[1, -1] = float("nan")
  assert mdp.physical_failure(bad, ref)[0].tolist() == [True, True, False]
  assert mdp.calibrated_reference_contact(kin(ref)).shape == (3, 4)
  env.reset(assignment=(clips, lib.lengths[clips] - 2))
  end = env.step(torch.zeros_like(env.prev_action))
  assert end["clip_end"].all() and not end["timeout"].any()
  env.reset(assignment=(clips, ids))
  state = env.state()
  state[:, 2] += 0.25
  root = torch.cat(
    (
      state[:, :3] + env.env.scene.env_origins,
      state[:, 3:10],
      mdp.quat_rotate(state[:, 3:7], state[:, 10:13]),
    ),
    dim=-1,
  )
  env.robot.write_root_state_to_sim(root, env_ids=ids)
  failure = env.step(torch.zeros_like(env.prev_action), auto_reset=True)
  assert failure["failure"].all() and failure["done"].all()
  assert not failure["clip_end"].any()
  assert env.sampler.recent_failure[0].item() == pytest.approx(0.1)
  env.env.close()


def test_sampler_resume_with_new_weights():
  clips = torch.tensor([0, 0, 1])
  old = mdp.ReturnSampler(3, "cpu", bin_prior=torch.ones(3), bin_clip=clips)
  old.update(torch.tensor([0]), torch.tensor([0.5]))
  weights = torch.tensor([1.0, 1.0, 3.0])
  sampler = mdp.ReturnSampler(3, "cpu", bin_prior=weights, bin_clip=clips, recent_share=0.3)
  sampler.load_state_dict(old.state_dict(), restore_sampling_config=False)
  torch.testing.assert_close(sampler.prior, weights / weights.sum())
  torch.testing.assert_close(sampler.visits, old.visits)
  assert sampler.recent_share == 0.3


def assert_eval_repeatable(expected, actual):
  # Parallel Warp contact reductions can differ by a few float32 ULPs.
  for key, value in expected.items():
    if key in ("eval/failure_count", "eval/survivors", "eval/fsq_levels_used_mean"):
      assert actual[key] == value
    else:
      assert actual[key] == pytest.approx(value, abs=1e-6, rel=0.0)


def test_training_smoke(motions, tmp_path):
  cfg = Go2Stage1Cfg(
    num_envs=4,
    replay_capacity=32,
    initial_fill_steps=12,
    model_window=3,
    model_batches=1,
    model_batch_size=8,
    actor_batch=4,
    horizon=32,
    critic_epochs=1,
    critic_minibatches=2,
    eval_envs=2,
    eval_steps=10,
    checkpoint_interval=5,
    eval_interval=5,
  )
  trainer = Go2Stage1Trainer(cfg, motions, "cuda:0")
  run = tmp_path / "run"
  trainer.train(run, 5)
  rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
  assert len(rows) == 5
  for r in rows:
    for key in (
      "model/loss",
      "critic/loss",
      "actor/loss",
      "actor/encoder_grad_norm",
      "actor/decoder_grad_norm",
    ):
      assert math.isfinite(r[key])
    assert min(r["actor/encoder_grad_norm"], r["actor/decoder_grad_norm"]) > 0
  progress = trainer.train_env.cmd.frame.clone()
  first = trainer.evaluate()
  assert_eval_repeatable(first, trainer.evaluate())
  assert torch.equal(progress, trainer.train_env.cmd.frame)
  assert all(math.isfinite(v) for v in first.values())
  ck = torch.load(run / "checkpoints" / "policy_0000005.pt", map_location="cpu")
  assert (ck["stage"], ck["robot"], ck["iteration"]) == ("1", "unitree_go2", 5)
  tracker = Tracker(390, 420, 12)
  tracker.load_state_dict(tracker_weights(ck))
  assert (run / "checkpoints" / "latest.pt").is_file()
  replay_count = trainer.replay.count
  min_episode = trainer.train_env.next_episode_id
  trainer.close()
  trainer = Go2Stage1Trainer(cfg, motions, "cuda:0")
  trainer.load(run / "resume.pt")
  assert trainer.replay.count == replay_count and trainer.iteration == 5
  assert int(trainer.train_env.episode.min()) >= min_episode
  for k, v in trainer.ema.state_dict().items():
    torch.testing.assert_close(v.cpu(), ck["ema"][k], rtol=0, atol=0)
  assert_eval_repeatable(first, trainer.evaluate())
  trainer.train_iteration()
  assert trainer.iteration == 6
  trainer.close()
