"""Build data/go2_quadmotion_v2: base 508 clips + stacked-leg AI4Animation stand/sit/lie/rise clips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.scripts.prepare_go2_motions import (
  _normalise_xy_yaw,
  compute_qvel,
  ensure_quat_continuity,
  load_go2_quadruped,
  sha256_file,
)

# Curated AI4Animation Border Collie stand/sit/lie/rise windows (dog-time seconds).
# Every window was verified from our 51-file timeline scan to contain clean real-dog transitions.
AI4_SIT_LIE_WINDOWS: tuple[tuple[str, str, float, float, str], ...] = (
  ("ai4_sit_stand_004", "D1_004_KAN01_001.bvh", 8.0, 15.8, "sit"),
  ("ai4_lie_stand_005", "D1_005_KAN01_001.bvh", 9.5, 16.5, "lie"),
  ("ai4_lie_sit_stand_006", "D1_006_KAN01_001.bvh", 6.5, 16.0, "lie"),
  ("ai4_lie_sit_stand_006b", "D1_006_KAN01_002.bvh", 12.0, 20.5, "lie"),
  ("ai4_stand_sit_stand_008", "D1_008_KAN01_002.bvh", 0.0, 8.5, "sit"),
  ("ai4_sit_stand_009", "D1_009_KAN01_002.bvh", 0.5, 8.8, "sit"),
  ("ai4_sit_stand_010", "D1_010_KAN01_001.bvh", 2.5, 9.4, "sit"),
  ("ai4_stand_sit_lie_rise_013", "D1_013_KAN01_001.bvh", 6.0, 30.5, "lie"),
  ("ai4_stand_lie_rise_013", "D1_013_KAN01_001.bvh", 30.5, 41.5, "lie"),
  ("ai4_stand_sit_025", "D1_025_KAN01_001.bvh", 5.0, 15.0, "sit"),
  ("ai4_sit_stand_sit_031", "D1_031_KAN01_001.bvh", 5.5, 16.0, "sit"),
  ("ai4_lie_stand_lie_045", "D1_045_KAN01_001.bvh", 0.5, 12.0, "lie"),
  ("ai4_stand_sit_047", "D1_047_KAN01_001.bvh", 8.0, 17.8, "sit"),
  ("ai4_stand_sit_049", "D1_049_KAN01_001.bvh", 6.0, 14.7, "sit"),
  ("ai4_stand_sit_stand_058", "D1_058_KAN01_001.bvh", 10.5, 19.0, "sit"),
  ("ai4_stand_sit_stand_059", "D1_059_KAN01_001.bvh", 3.5, 15.0, "sit"),
  ("ai4_stand_sit_lie_rise_061b", "D1_061z_KAN01_002.bvh", 13.0, 25.0, "lie"),
  ("ai4_stand_sit_lie_rise_061c", "D1_061z_KAN01_002.bvh", 26.0, 42.5, "lie"),
  ("ai4_stand_sit_lie_071", "D1_071_KAN02_002.bvh", 6.0, 15.0, "lie"),
  ("ai4_lie_sit_stand_071", "D1_071_KAN02_002.bvh", 32.0, 44.5, "lie"),
  ("ai4_stand_sit_stand_ex04", "D1_ex04_KAN02_004.bvh", 2.0, 10.0, "sit"),
)


def _mirror_go2_qpos(qpos: np.ndarray) -> np.ndarray:
  """Left-right mirror (T, 19) Go2 qpos across the X-Z plane (FL<->FR, RL<->RR)."""
  out = qpos.copy()
  # Root position: flip y
  out[:, 1] = -out[:, 1]
  # Root quat wxyz: flip x and z (reflects roll and yaw, preserves pitch)
  out[:, 4] = -out[:, 4]
  out[:, 6] = -out[:, 6]
  out[:, 3:7] = ensure_quat_continuity(out[:, 3:7])
  # Joints: [FL(0:3), FR(3:6), RL(6:9), RR(9:12)] -> swap L/R and negate hip abad
  j = qpos[:, 7:19].reshape(-1, 4, 3).copy()
  jm = j[:, [1, 0, 3, 2], :]
  jm[:, :, 0] = -jm[:, :, 0]
  out[:, 7:19] = jm.reshape(-1, 12)
  return out


def build_v2(
  base_dir: Path,
  output_dir: Path,
  quadmotion_root: Path,
  robot_yaml: Path,
  max_dq_rad_s: float = 18.0,
  max_pen_m: float = 0.026,
) -> dict:
  sys.path.insert(0, str((quadmotion_root / "src").resolve()))
  from quadmotion import dog as QDog
  from quadmotion.robot import LEGS, solve_ik

  robot = load_go2_quadruped(robot_yaml, quadmotion_root)
  bvh_dir = quadmotion_root / "data/raw/ai4animation_dog/bvh"
  cal = QDog.SourceCalibration(
    scale=0.8086,
    pitch_bias=np.radians(3.31),
    dog_height=0.3547,
    robot_height=0.3547 * 0.8086,
  )
  sit_checks = QDog.Checks(
    min_trunk_corner_z=-0.5,
    min_knee_z=-0.5,
    max_tilt_deg=85.0,
    max_joint_speed=25.0,
  )

  spec = go2.get_spec()
  spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
  mjm = spec.compile()
  mjd = mujoco.MjData(mjm)
  joint_adrs = [mjm.jnt_qposadr[mjm.joint(n).id] for n in go2.JOINT_NAMES]
  foot_gids = [mjm.geom(n).id for n in go2.FOOT_GEOMS]
  floor_gid = mjm.geom("floor").id
  trunk_gids = {
    g
    for g in range(mjm.ngeom)
    if mjm.geom_bodyid[g] == mjm.body("base").id
    and (mjm.geom_contype[g] or mjm.geom_conaffinity[g])
  }
  jlo = np.array([mjm.jnt_range[mjm.joint(n).id, 0] for n in go2.JOINT_NAMES])
  jhi = np.array([mjm.jnt_range[mjm.joint(n).id, 1] for n in go2.JOINT_NAMES])
  thigh_b = np.stack([robot.legs[l].thigh_pos for l in LEGS])

  def retarget_window(ret: QDog.Retarget, i0: int, i1: int) -> np.ndarray:
    root = ret.root_pos[i0:i1].copy()
    quat = ret.root_quat[i0:i1].copy()
    q_init = ret.joint_pos[i0:i1].copy()
    contacts = ret.contacts[i0:i1].copy()
    T = len(q_init)

    feet_w = np.zeros((T, 4, 3))
    for t in range(T):
      mjd.qpos[:7] = np.concatenate([root[t], quat[t]])
      mjd.qpos[joint_adrs] = q_init[t]
      mujoco.mj_forward(mjm, mjd)
      for i, gid in enumerate(foot_gids):
        feet_w[t, i] = mjd.geom_xpos[gid]
    feet_w[:, :, 2] = np.where(contacts, 0.022, np.maximum(feet_w[:, :, 2], 0.022))

    rpy = Rotation.from_quat(quat, scalar_first=True).as_euler("xyz")
    rpy[:, 1] = np.clip(rpy[:, 1], np.radians(-36.0), np.radians(18.0))
    rpy[:, 0] = np.clip(rpy[:, 0], np.radians(-15.0), np.radians(15.0))
    quat = ensure_quat_continuity(Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True))
    R = Rotation.from_quat(quat, scalar_first=True).as_matrix()

    hips_w = root[:, None] + np.einsum("tij,lj->tli", R, thigh_b)
    min_hip_z = hips_w[:, :, 2].min(axis=1)
    hip_lift = np.maximum(0.0, 0.120 - min_hip_z)
    if hip_lift.max() > 0:
      root[:, 2] += gaussian_filter1d(hip_lift, sigma=2.0)

    trunk_lift = np.zeros(T)
    for t in range(T):
      mjd.qpos[:7] = np.concatenate([root[t], quat[t]])
      mjd.qpos[joint_adrs] = q_init[t]
      mujoco.mj_forward(mjm, mjd)
      pen = 0.0
      for ci in range(mjd.ncon):
        c = mjd.contact[ci]
        if (c.geom1 == floor_gid and c.geom2 in trunk_gids) or (
          c.geom2 == floor_gid and c.geom1 in trunk_gids
        ):
          if c.dist < 0:
            pen = max(pen, -float(c.dist))
      trunk_lift[t] = pen
    if trunk_lift.max() > 0:
      root[:, 2] += np.maximum(trunk_lift, gaussian_filter1d(trunk_lift, sigma=2.0))

    hips_w = root[:, None] + np.einsum("tij,lj->tli", R, thigh_b)
    fwd_xy = R[:, :, 0].copy()
    fwd_xy[:, 2] = 0.0
    fwd_xy /= np.maximum(np.linalg.norm(fwd_xy, axis=-1, keepdims=True), 1e-6)

    # Smooth pocketknife leg fold as each hip descends from 0.26m -> 0.14m.
    feet_adj = feet_w.copy()
    for li in range(4):
      zh = hips_w[:, li, 2]
      u = np.clip((0.26 - zh) / 0.12, 0.0, 1.0)
      c = u * u * (3.0 - 2.0 * u)
      under_hip = hips_w[:, li].copy()
      under_hip[:, :2] += 0.02 * fwd_xy[:, :2]
      under_hip[:, 2] = 0.022
      feet_adj[:, li] = (1.0 - c[:, None]) * feet_w[:, li] + c[:, None] * under_hip

    feet_b = np.einsum("tji,tlj->tli", R, feet_adj - root[:, None])
    q, _, _ = solve_ik(robot, {l: feet_b[:, i] for i, l in enumerate(LEGS)})
    for j in range(12):
      q[:, j] = np.clip(gaussian_filter1d(q[:, j], sigma=1.5), jlo[j] + 0.015, jhi[j] - 0.015)

    root_n, quat_n = _normalise_xy_yaw(root, quat)
    return np.concatenate([root_n, quat_n, q], axis=-1).astype(np.float32)

  def inspect_clip(qpos: np.ndarray) -> tuple[float, float, float]:
    max_dq = float(np.abs(np.diff(qpos[:, 7:19], axis=0)).max() * 50.0)
    worst_pen = 0.0
    for t in range(len(qpos)):
      mjd.qpos[:7] = qpos[t, :7]
      mjd.qpos[joint_adrs] = qpos[t, 7:19]
      mujoco.mj_forward(mjm, mjd)
      for ci in range(mjd.ncon):
        c = mjd.contact[ci]
        if c.geom1 == floor_gid or c.geom2 == floor_gid:
          if c.dist < 0:
            worst_pen = max(worst_pen, -float(c.dist))
    j = qpos[:, 7:19]
    j_margin = float(np.minimum(j - jlo[None, :], jhi[None, :] - j).min())
    return max_dq, worst_pen, j_margin

  # Load existing base dataset
  base_qpos = np.load(base_dir / "qpos.npy")
  base_qvel = np.load(base_dir / "qvel.npy")
  base_clips = json.loads((base_dir / "clips.json").read_text())
  base_manifest = json.loads((base_dir / "manifest.json").read_text())

  qpos_chunks = [base_qpos]
  qvel_chunks = [base_qvel]
  clips_out = list(base_clips)
  offset = int(len(base_qpos))

  cache: dict[str, QDog.Retarget] = {}
  tf = QDog.froude_time_factor(cal.scale)
  added_orig = 0
  added_total = 0
  added_frames = 0
  skipped = []

  for name, fname, t0, t1, cat in AI4_SIT_LIE_WINDOWS:
    if fname not in cache:
      kp = QDog.load_keypoints(bvh_dir / fname, QDog.AI4ANIMATION)
      cache[fname] = QDog.retarget(kp, QDog.AI4ANIMATION, cal, robot, checks=sit_checks, time_scaling=True)
    ret = cache[fname]
    i0 = max(0, int(round(t0 * tf * 50)))
    i1 = min(len(ret.joint_pos), int(round(t1 * tf * 50)))
    if i1 - i0 < 100:
      skipped.append((name, "too_short"))
      continue
    qp = retarget_window(ret, i0, i1)
    max_dq, worst_pen, j_margin = inspect_clip(qp)
    if not np.isfinite(qp).all() or max_dq > max_dq_rad_s or worst_pen > max_pen_m or j_margin < -1e-3:
      skipped.append((name, f"dq={max_dq:.1f},pen={worst_pen*100:.2f}cm,jm={j_margin:.4f}"))
      continue

    added_orig += 1
    for is_mirror in (False, True):
      q_use = _mirror_go2_qpos(qp) if is_mirror else qp
      qv_use = compute_qvel(q_use, fps=50.0)
      cname = f"{name}_mirror" if is_mirror else name
      qpos_chunks.append(q_use)
      qvel_chunks.append(qv_use)
      clips_out.append(
        {
          "name": cname,
          "group": name,
          "split": "train",
          "offset": offset,
          "frames": int(len(q_use)),
          "category": cat,
          "mirror": is_mirror,
          "source": "ai4animation_sit_lie",
          "worst_nonfoot_depth_m": float(worst_pen),
        }
      )
      offset += int(len(q_use))
      added_total += 1
      added_frames += int(len(q_use))
    print(
      f"  + {name:28s} [{cat:3s}] {len(qp):4d}f ({len(qp)/50:4.1f}s) "
      f"z=[{qp[:,2].min():.3f},{qp[:,2].max():.3f}]m dq={max_dq:4.1f} pen={worst_pen*100:.2f}cm",
      flush=True,
    )

  output_dir.mkdir(parents=True, exist_ok=True)
  full_qpos = np.concatenate(qpos_chunks, axis=0).astype(np.float32)
  full_qvel = np.concatenate(qvel_chunks, axis=0).astype(np.float32)
  np.save(output_dir / "qpos.npy", full_qpos)
  np.save(output_dir / "qvel.npy", full_qvel)
  (output_dir / "clips.json").write_text(json.dumps(clips_out, indent=2) + "\n")

  manifest = dict(base_manifest)
  manifest["dataset"] = output_dir.name
  manifest["clips"] = {"train": len(clips_out)}
  manifest["hours"] = {"train": float(len(full_qpos) / 50.0 / 3600.0)}
  manifest["qposSha256"] = sha256_file(output_dir / "qpos.npy")
  manifest["qvelSha256"] = sha256_file(output_dir / "qvel.npy")
  manifest["clipsSha256"] = sha256_file(output_dir / "clips.json")
  manifest["sitLieAugmentation"] = {
    "baseDataset": str(base_dir),
    "baseClips": len(base_clips),
    "addedOriginalClips": added_orig,
    "addedClipsWithMirrors": added_total,
    "addedMinutes": round(added_frames / 50.0 / 60.0, 3),
    "skipped": skipped,
  }
  (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(
    f"\nBuilt {output_dir}: {len(clips_out)} clips (+{added_total} sit/lie), "
    f"{len(full_qpos)} frames ({len(full_qpos)/50/60:.2f} min), skipped={skipped}",
    flush=True,
  )
  return manifest


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--base-dir", type=Path, default=Path("data/go2_quadmotion"))
  p.add_argument("--output-dir", type=Path, default=Path("data/go2_quadmotion_v2"))
  p.add_argument("--quadmotion-root", type=Path, default=Path.home() / "go" / "supermimic-quadruped")
  p.add_argument(
    "--robot-yaml",
    type=Path,
    default=Path("src/super_gpc/asset_zoo/robots/unitree_go2/quadmotion_go2.yaml"),
  )
  args = p.parse_args()
  build_v2(args.base_dir, args.output_dir, args.quadmotion_root, args.robot_yaml)


if __name__ == "__main__":
  main()
