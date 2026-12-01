"""Process, smoothly constrain, and verify Kine2Go Go2 backflip rollouts.

Converts the 5 Kine2Go backflip expert trajectories (60 Hz Genesis rollouts from
``MIMUW-Robotics/kine2go``) to canonical 50 Hz Super-GPC Go2 format:
  - Extracts ``links_pos[0]`` (base pos), ``base_quat`` (wxyz), and ``dof_pos``
    reordered from (FR, FL, RR, RL) -> canonical (FL, FR, RL, RR).
  - Resamples 60 Hz (181 frames, 3.0 s) -> 50 Hz (151 frames, 3.0 s) using
    linear interpolation for positions/joints and exact SLERP for quaternions.
  - Resolves minor takeoff elastic joint-limit overshoot (~0.02-0.07 rad) via
    smooth C2 box-constrained quadratic optimization (no hard-clipping kinks,
    no frame truncation).
  - Audits static contacts/FK via ``Go2PhysicsScreener`` and runs an inverse-
    dynamics + DC torque-speed feasibility check under the locked Go2 70/3 @
    400 Hz actuator specification (comparing calf velocity_limit 21.0 vs 15.70).
  - Exports verified 50 Hz NPZs (original + exact Go2 mirrors) and contact-sheet
    previews ready for ``go2_quadmotion_v4``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize
import torch

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2.rollover import mirror_go2_qpos_qvel
from super_gpc.scripts.prepare_go2_motions import (
  Go2PhysicsScreener,
  compute_qvel,
  ensure_quat_continuity,
)
from super_gpc.scripts.train_go2_rollover import render_contact_sheet

KINE2GO_TO_GO2_PERM = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.int64)


def normalize_root_xy_yaw(qpos: np.ndarray) -> np.ndarray:
  """Translate starting XY to (0, 0) and rotate starting heading yaw to 0."""
  out = np.asarray(qpos, dtype=np.float64).copy()
  out[:, :2] -= out[0:1, :2]
  w, x, y, z = out[0, 3:7]
  yaw0 = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  c, s = math.cos(-yaw0), math.sin(-yaw0)
  xy = out[:, :2].copy()
  out[:, 0] = c * xy[:, 0] - s * xy[:, 1]
  out[:, 1] = s * xy[:, 0] + c * xy[:, 1]
  # Left-multiply quaternions by qz(-yaw0)
  cw, sw = math.cos(-0.5 * yaw0), math.sin(-0.5 * yaw0)
  q0 = out[:, 3:7].copy()
  qw, qx, qy, qz = q0[:, 0], q0[:, 1], q0[:, 2], q0[:, 3]
  out[:, 3] = cw * qw - sw * qz
  out[:, 4] = cw * qx - sw * qy
  out[:, 5] = cw * qy + sw * qx
  out[:, 6] = cw * qz + sw * qw
  out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
  return out


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
  q0 = q0 / np.linalg.norm(q0)
  q1 = q1 / np.linalg.norm(q1)
  dot = float(np.dot(q0, q1))
  if dot < 0.0:
    q1 = -q1
    dot = -dot
  dot = min(1.0, max(-1.0, dot))
  if dot > 0.99995:
    out = (1.0 - alpha) * q0 + alpha * q1
    return out / np.linalg.norm(out)
  theta = math.acos(dot)
  s = math.sin(theta)
  w0 = math.sin((1.0 - alpha) * theta) / s
  w1 = math.sin(alpha * theta) / s
  out = w0 * q0 + w1 * q1
  return out / np.linalg.norm(out)


def _resample_60_to_50(
  pos60: np.ndarray, quat60: np.ndarray, dof60: np.ndarray, src_hz: float = 60.0, dst_hz: float = 50.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  n_src = len(pos60)
  dur = (n_src - 1) / src_hz
  n_dst = int(round(dur * dst_hz)) + 1
  t_dst = np.linspace(0.0, dur, n_dst)
  s_idx = t_dst * src_hz

  pos50 = np.empty((n_dst, 3), dtype=np.float64)
  quat50 = np.empty((n_dst, 4), dtype=np.float64)
  dof50 = np.empty((n_dst, 12), dtype=np.float64)

  for k, sf in enumerate(s_idx):
    i0 = int(math.floor(sf))
    i1 = min(i0 + 1, n_src - 1)
    a = sf - i0
    pos50[k] = (1.0 - a) * pos60[i0] + a * pos60[i1]
    dof50[k] = (1.0 - a) * dof60[i0] + a * dof60[i1]
    quat50[k] = _slerp(quat60[i0], quat60[i1], a)

  quat50 = ensure_quat_continuity(quat50)
  return pos50, quat50, dof50


def smooth_project_joint_limits(
  q_raw: np.ndarray,
  q_lo: np.ndarray,
  q_hi: np.ndarray,
  margin: float = 0.002,
  lam1: float = 2.0,
  lam2: float = 10.0,
) -> tuple[np.ndarray, dict[str, float]]:
  """C2-smooth box-constrained QP projection of (T, 12) joints inside [lo+margin, hi-margin]."""
  T, nj = q_raw.shape
  q_out = q_raw.copy()
  lo = q_lo + margin
  hi = q_hi - margin

  for j in range(nj):
    y = q_raw[:, j]
    if np.all((y >= lo[j]) & (y <= hi[j])):
      continue

    def fun_and_grad(x: np.ndarray):
      r = x - y
      d1 = np.diff(r)
      d2 = np.diff(r, n=2)
      val = 0.5 * float(np.dot(r, r)) + 0.5 * lam1 * float(np.dot(d1, d1)) + 0.5 * lam2 * float(np.dot(d2, d2))
      g = r.copy()
      # Gradient of 0.5 * lam1 * ||D1 r||^2
      g[:-1] -= lam1 * d1
      g[1:] += lam1 * d1
      # Gradient of 0.5 * lam2 * ||D2 r||^2
      g[:-2] += lam2 * d2
      g[1:-1] -= 2.0 * lam2 * d2
      g[2:] += lam2 * d2
      return val, g

    x0 = np.clip(y, lo[j], hi[j])
    bounds = [(float(lo[j]), float(hi[j]))] * T
    res = minimize(fun_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-10})
    if not res.success:
      raise RuntimeError(f"Smooth joint projection failed for joint {j}: {res.message}")
    q_out[:, j] = np.clip(res.x, lo[j], hi[j])

  diff = q_out - q_raw
  raw_d2 = np.abs(np.diff(q_raw, n=2, axis=0)).max()
  new_d2 = np.abs(np.diff(q_out, n=2, axis=0)).max()
  stats = {
    "max_delta_rad": float(np.abs(diff).max()),
    "rms_delta_rad": float(np.sqrt(np.mean(diff**2))),
    "frames_modified_gt_1mrad": int((np.abs(diff).max(axis=1) > 1e-3).sum()),
    "raw_max_d2": float(raw_d2),
    "proj_max_d2": float(new_d2),
  }
  return q_out, stats


def _dc_bounds_np(vel: np.ndarray, flim: np.ndarray, slim: np.ndarray, vlim: np.ndarray):
  v_at = vlim * (1.0 + flim / slim)
  vc = np.clip(vel, -v_at, v_at)
  hi = np.minimum(slim * (1.0 - vc / vlim), flim)
  lo = np.maximum(slim * (-1.0 - vc / vlim), -flim)
  return lo, hi


def check_dynamics_and_dc_envelope(
  qpos: np.ndarray, qvel: np.ndarray, calf_vlim: float
) -> dict[str, float]:
  """Audit required feedforward torques and closed-loop PD response under locked 70/3 @ 400 Hz."""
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
  vlim = np.array([go2.HIP_THIGH_VELOCITY_LIMIT, go2.HIP_THIGH_VELOCITY_LIMIT, calf_vlim] * 4)

  T = len(qpos)
  dt_pol = 1.0 / go2.POLICY_HZ
  # Estimate required joint accelerations along the reference trajectory
  qacc = np.gradient(qvel, dt_pol, axis=0)

  # 1. Inverse dynamics & DC envelope check on airborne frames (where ground reaction = 0)
  calf_idx = np.array([2, 5, 8, 11])
  peak_calf_vel = float(np.abs(qvel[:, 6 + calf_idx]).max())
  peak_hip_thigh_vel = float(np.abs(qvel[:, 6 + np.array([0, 1, 3, 4, 6, 7, 9, 10])]).max())

  # Check DC available torque in the direction of motion at every frame
  lo_dc, hi_dc = _dc_bounds_np(qvel[:, 6:18], flim[None, :], slim[None, :], vlim[None, :])
  # Count frames where positive velocity meets negative/zero positive torque bound (active braking!)
  braking_frames = int(
    (((qvel[:, 6:18] > 1.0) & (hi_dc <= 0.0)) | ((qvel[:, 6:18] < -1.0) & (lo_dc >= 0.0))).any(axis=1).sum()
  )

  # 2. Pure PD tracking replay with lead-compensated joint targets (q_ref + ff) in 400 Hz MuJoCo
  # Measure takeoff impulse capability & flip completion
  mujoco.mj_resetData(m, d)
  d.qpos[:7] = qpos[0, :7]
  d.qpos[qadr] = qpos[0, 7:19]
  d.qvel[:6] = qvel[0, :6]
  d.qvel[vadr] = qvel[0, 6:18]
  mujoco.mj_forward(m, d)

  # Compute inverse-dynamics joint torque estimate (only accurate in flight; helpful lead during stance)
  tau_id = np.zeros((T, 12), dtype=np.float64)
  for t in range(T):
    d.qpos[:7] = qpos[t, :7]
    d.qpos[qadr] = qpos[t, 7:19]
    d.qvel[:6] = qvel[t, :6]
    d.qvel[vadr] = qvel[t, 6:18]
    d.qacc[:6] = qacc[t, :6]
    d.qacc[vadr] = qacc[t, 6:18]
    mujoco.mj_inverse(m, d)
    tau_id[t] = d.qfrc_inverse[vadr]

  # Replay from frame 0 with PD tracking q_des = q_ref(t+1) + (Kp^-1 * tau_ff_clipped)
  mujoco.mj_resetData(m, d)
  d.qpos[:7] = qpos[0, :7]
  d.qpos[qadr] = qpos[0, 7:19]
  d.qvel[:6] = qvel[0, :6]
  d.qvel[vadr] = qvel[0, 6:18]
  mujoco.mj_forward(m, d)

  max_z = 0.0
  cum_pitch = 0.0
  sat_steps = 0
  total_steps = 0
  for t in range(T - 1):
    q_ref_next = qpos[t + 1, 7:19]
    qd_ref_next = qvel[t + 1, 6:18]
    # Standard feedforward-augmented PD target within action range
    q_des = q_ref_next + (go2.PD_DAMPING / go2.PD_STIFFNESS) * qd_ref_next + np.clip(tau_id[t], -flim, flim) / go2.PD_STIFFNESS
    for _ in range(go2.DECIMATION):
      q = d.qpos[qadr]
      v = d.qvel[vadr]
      tau = go2.PD_STIFFNESS * (q_des - q) - go2.PD_DAMPING * v
      lo, hi = _dc_bounds_np(v, flim, slim, vlim)
      tau_c = np.clip(tau, lo, hi)
      sat_steps += int(np.any((tau > hi) | (tau < lo)))
      total_steps += 1
      d.qfrc_applied[:] = 0.0
      d.qfrc_applied[vadr] = tau_c
      mujoco.mj_step(m, d)
      max_z = max(max_z, float(d.qpos[2]))
      # Body pitch rate wy (d.qvel[4] is body-frame angular velocity y)
      cum_pitch += float(d.qvel[4]) * go2.PHYSICS_DT

  return {
    "calf_vlim": calf_vlim,
    "peak_calf_vel_rads": peak_calf_vel,
    "peak_hip_thigh_vel_rads": peak_hip_thigh_vel,
    "dc_braking_frames": braking_frames,
    "openloop_ff_apex_z_m": max_z,
    "openloop_ff_cum_pitch_rad": cum_pitch,
    "openloop_ff_sat_step_frac": sat_steps / max(1, total_steps),
  }


def main() -> None:
  p = argparse.ArgumentParser(description="Prepare & verify Kine2Go Go2 backflip clips")
  p.add_argument("--raw-dir", type=str, default="data/raw/kine2go_backflip")
  p.add_argument("--out-dir", type=str, default="runs/kine2go_backflip_v4")
  p.add_argument("--margin-rad", type=float, default=0.002)
  args = p.parse_args()

  raw_dir = Path(args.raw_dir)
  out_dir = Path(args.out_dir)
  (out_dir / "clips").mkdir(parents=True, exist_ok=True)
  (out_dir / "previews").mkdir(parents=True, exist_ok=True)

  screener = Go2PhysicsScreener(min_frames=51)
  summary: dict = {
    "actuator_spec": go2.actuator_spec_summary(),
    "source_dir": str(raw_dir),
    "clips": [],
  }

  for i in range(5):
    pkl_path = raw_dir / f"traj_{i:04d}" / "traj.pkl"
    src_sha = hashlib.sha256(pkl_path.read_bytes()).hexdigest()
    frames = torch.load(pkl_path, map_location="cpu", weights_only=False)

    pos60 = np.stack([f["links_pos"][0].detach().cpu().numpy() for f in frames]).astype(np.float64)
    quat60 = np.stack([f["base_quat"].reshape(-1).detach().cpu().numpy() for f in frames]).astype(np.float64)
    dof60 = np.stack([f["dof_pos"].reshape(-1).detach().cpu().numpy() for f in frames]).astype(np.float64)[:, KINE2GO_TO_GO2_PERM]

    pos50, quat50, dof50 = _resample_60_to_50(pos60, quat60, dof60, src_hz=60.0, dst_hz=float(go2.POLICY_HZ))

    # Smooth C2 projection into exact go2.xml joint limits
    dof50_proj, proj_stats = smooth_project_joint_limits(
      dof50, screener.q_lo, screener.q_hi, margin=args.margin_rad
    )

    qpos = np.concatenate((pos50, quat50, dof50_proj), axis=-1)
    qpos = normalize_root_xy_yaw(qpos)
    qpos[:, 3:7] = ensure_quat_continuity(qpos[:, 3:7])

    # Run official Go2PhysicsScreener — must pass ALL 151 frames with ZERO truncation!
    passed = screener.screen_candidate(qpos, fps=float(go2.POLICY_HZ))
    if len(passed) != 1 or passed[0][0] != 0 or passed[0][1] != len(qpos):
      raise RuntimeError(
        f"traj_{i:04d} did not pass full-clip Go2PhysicsScreener cleanly: "
        f"{[(a, b) for a, b, *_ in passed]} (expected [(0, {len(qpos)})])"
      )
    _, _, qpos_f32, qvel_f32, metrics = passed[0]

    # Measure total pitch rotation and apex height
    cum_pitch_ref = float(np.sum(qvel_f32[:, 4]) / go2.POLICY_HZ)
    apex_z_ref = float(qpos_f32[:, 2].max())

    # Dynamics & DC envelope audit at both calf_vlim=21.0 and 15.70
    dyn_21 = check_dynamics_and_dc_envelope(qpos_f32, qvel_f32, calf_vlim=go2.CALF_VELOCITY_LIMIT)
    dyn_157 = check_dynamics_and_dc_envelope(qpos_f32, qvel_f32, calf_vlim=15.70)

    clip_name = f"kine2go_backflip_{i:02d}"
    clip_meta = {
      "name": clip_name,
      "source_file": str(pkl_path),
      "source_sha256": src_sha,
      "frames": int(len(qpos_f32)),
      "apex_z_m": apex_z_ref,
      "cum_pitch_rad": cum_pitch_ref,
      "projection": proj_stats,
      "screener": metrics,
      "dynamics_vlim_21": dyn_21,
      "dynamics_vlim_15_7": dyn_157,
    }
    def _json_clean(obj):
      if isinstance(obj, np.ndarray):
        return obj.tolist()
      if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
      raise TypeError(type(obj))

    np.savez(
      out_dir / "clips" / f"{clip_name}.npz",
      qpos=qpos_f32,
      qvel=qvel_f32,
      policy_hz=np.int32(go2.POLICY_HZ),
      meta_json=json.dumps(clip_meta, default=_json_clean),
    )
    summary["clips"].append(clip_meta)

    # Save exact mirror & verify mirror also passes full Go2PhysicsScreener
    m_qp, m_qv = mirror_go2_qpos_qvel(qpos_f32, qvel_f32)
    m_passed = screener.screen_candidate(m_qp, fps=float(go2.POLICY_HZ))
    if len(m_passed) != 1 or m_passed[0][0] != 0 or m_passed[0][1] != len(m_qp):
      raise RuntimeError(f"Mirror of {clip_name} failed Go2PhysicsScreener")
    _, _, m_qp_f32, m_qv_f32, m_metrics = m_passed[0]
    m_name = f"{clip_name}_mirror"
    m_meta = {
      "name": m_name,
      "mirrored_from": clip_name,
      "source_sha256": src_sha,
      "frames": int(len(m_qp_f32)),
      "apex_z_m": float(m_qp_f32[:, 2].max()),
      "cum_pitch_rad": float(np.sum(m_qv_f32[:, 4]) / go2.POLICY_HZ),
      "screener": m_metrics,
    }
    np.savez(
      out_dir / "clips" / f"{m_name}.npz",
      qpos=m_qp_f32,
      qvel=m_qv_f32,
      policy_hz=np.int32(go2.POLICY_HZ),
      meta_json=json.dumps(m_meta, default=_json_clean),
    )
    summary["clips"].append(m_meta)

    if i == 0:
      render_contact_sheet(
        qpos_f32,
        out_png=out_dir / "previews" / f"{clip_name}.png",
        out_mp4=out_dir / "previews" / f"{clip_name}.mp4",
      )

    print(
      f"[{clip_name}] frames={len(qpos_f32)} apex={apex_z_ref:.3f}m pitch={cum_pitch_ref:.2f}rad "
      f"proj_max={proj_stats['max_delta_rad']:.4f}rad nf_pen={metrics['worst_nonfoot_depth_m']*1000:.2f}mm | "
      f"vlim21: brake={dyn_21['dc_braking_frames']}f apex={dyn_21['openloop_ff_apex_z_m']:.2f}m pitch={dyn_21['openloop_ff_cum_pitch_rad']:.2f} | "
      f"vlim15.7: brake={dyn_157['dc_braking_frames']}f apex={dyn_157['openloop_ff_apex_z_m']:.2f}m pitch={dyn_157['openloop_ff_cum_pitch_rad']:.2f}"
    )

  (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_clean))
  print(f"Saved {len(summary['clips'])} verified backflip clips to {out_dir}")


if __name__ == "__main__":
  main()
