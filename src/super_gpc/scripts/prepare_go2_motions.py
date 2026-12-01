"""Build verified, physics-screened 50 Hz Unitree Go2 motion corpora.

Generates prepared Super-GPC motion directories (``qpos.npy``, ``qvel.npy``,
``clips.json``, ``manifest.json``) at 50 Hz in canonical ``unitree_go2.JOINT_NAMES``
order for:

1. ``go2_trot_smoke``: Kine2Go ``ai4_dog_trot_00`` (60 Hz -> 50 Hz) with full
   SHA-256 verification and MuJoCo FK + contact penetration screening.
2. ``go2_quadmotion``: ``quadmotion`` retargeting of the locally cached
   AI4Animation dog mocap, Tencent Labrador mocap, and Xiaomi CyberDog2 motion
   lists onto the pinned Unitree Go2 MJCF, merged with Kine2Go ``ai4_dog_trot_00``,
   with full MuJoCo static floor-contact screening, joint-limit checks, and
   left-right mirroring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.tasks.tracking.mdp import kinematics as K
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, _slerp

KINE2GO_REVISION = "7f03a3fb7f6b2e684899530862ba103e81570363"
KINE2GO_FPS = 60.0
KINE2GO_LEGS = ("FL", "FR", "RL", "RR")
KINE2GO_RAW_FEET = ("FL", "RL", "FR", "RR")
KINE2GO_RAW_JOINTS = tuple(
  f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in KINE2GO_LEGS
)
FOOT_LINK_OFFSET_Z = -0.213  # URDF foot-link origin relative to *_calf body

MAX_NONFOOT_DEPTH_M = 0.02
JOINT_LIMIT_TOL_RAD = 1e-3
QUAT_NORM_TOL = 1e-4
MIN_FRAMES = 51  # >= 1.0 s at 50 Hz (1 s sampling bins + 45-frame lookahead)

# quadmotion build constants (mirrors supermimic-quadruped/scripts/data/build_dataset.py)
CYBERDOG_AFTER = {
  "cyberdog2_sitDown_posCtrl_left": "cyberdog2_sitDown_posCtrl",
  "cyberdog2_sitDown_posCtrl_right": "cyberdog2_sitDown_posCtrl",
  "cyberdog2_sitDown_posCtrl_shake": "cyberdog2_sitDown_posCtrl",
}
CYBERDOG_CATEGORY = {
  "hiFive": "gesture",
  "sitDown": "sit",
  "swing": "pose",
  "bodystretch": "pose",
  "up_down": "pose",
}
CYBERDOG_AMPLITUDES = (1.0, 0.9, 0.8, 0.7, 0.6)
MIN_DOG_SEGMENT_S = 2.0
MIN_CYBERDOG_CLIP_S = 1.0
KEEP_STATIC_S = 1.0

DEFAULT_ROBOT_YAML = (
  Path(__file__).resolve().parents[1]
  / "asset_zoo"
  / "robots"
  / "unitree_go2"
  / "quadmotion_go2.yaml"
)


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(1 << 24):
      h.update(chunk)
  return h.hexdigest()


def ensure_quat_continuity(quat: np.ndarray) -> np.ndarray:
  """Normalize WXYZ quaternions and keep consecutive frames in the same hemisphere."""
  q = np.asarray(quat, dtype=np.float64).copy()
  q /= np.linalg.norm(q, axis=-1, keepdims=True)
  for t in range(1, len(q)):
    if float(np.dot(q[t - 1], q[t])) < 0.0:
      q[t] = -q[t]
  return q


def compute_qvel(qpos: np.ndarray, fps: float = float(POLICY_HZ)) -> np.ndarray:
  """Derive (T, 18) float32 qvel from 50 Hz (T, 19) qpos.

  Matches ``super_gpc.tasks.tracking.mdp.motion_library.resample_shard``:
  central differences (``np.gradient``) for world linear velocity and joint
  velocities, and body-frame quaternion-log differences for angular velocity.
  """
  dt = 1.0 / fps
  p = np.asarray(qpos[:, 0:3], dtype=np.float64)
  q = ensure_quat_continuity(qpos[:, 3:7])
  j = np.asarray(qpos[:, 7:19], dtype=np.float64)
  v = np.gradient(p, dt, axis=0)
  jd = np.gradient(j, dt, axis=0)
  qt = torch.from_numpy(q)
  rel = K.quat_to_rotvec(K.quat_mul(K.quat_conj(qt[:-1]), qt[1:])).numpy() / dt
  w = np.empty_like(p)
  w[0], w[-1] = rel[0], rel[-1]
  if len(p) > 2:
    w[1:-1] = 0.5 * (rel[1:] + rel[:-1])
  return np.concatenate([v, w, jd], axis=1).astype(np.float32)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
  d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
  return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def _normalise_xy_yaw(root_pos: np.ndarray, root_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Start at x=0, y=0 facing +x; height and trajectory geometry unchanged."""
  rot = Rotation.from_quat(root_quat, scalar_first=True)
  fwd = rot[0].apply([1.0, 0.0, 0.0])
  yaw0 = float(np.arctan2(fwd[1], fwd[0]))
  undo = Rotation.from_euler("z", -yaw0)
  pos = root_pos - np.array([root_pos[0, 0], root_pos[0, 1], 0.0])
  return undo.apply(pos), ensure_quat_continuity((undo * rot).as_quat(scalar_first=True))


def _edge_outlier(root_pos: np.ndarray, root_quat: np.ndarray, fps: float = float(POLICY_HZ)) -> tuple[bool, bool]:
  """Matches ``build_dataset.edge_outlier`` on float32 root trajectories."""
  if len(root_pos) < 8:
    return False, False
  p = np.asarray(root_pos, dtype=np.float32)
  q = np.asarray(root_quat, dtype=np.float32)
  out = []
  for sl, i0 in ((slice(0, 8), 0), (slice(-8, None), -1)):
    pp, qq = p[sl], q[sl]
    w, x, y, z = qq.T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    dp = np.linalg.norm(np.diff(pp[:, :2], axis=0), axis=1) * fps
    dy = np.abs(np.diff(yaw)) * fps
    rest = slice(1, None) if i0 == 0 else slice(None, -1)
    sp, sp_ref, y_e, y_ref = dp[i0], np.median(dp[rest]), dy[i0], np.median(dy[rest])
    out.append(bool((sp > sp_ref + 0.5 and sp > 2 * sp_ref) or (y_e > y_ref + 2.0)))
  return out[0], out[1]


def _classify_dog_clip(
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  qvel: np.ndarray,
  contacts: np.ndarray | None,
  nominal_z: float,
) -> str:
  """Coarse automatic gait/behavior label matching ``build_dataset.classify``."""
  rot = Rotation.from_quat(root_quat, scalar_first=True)
  v_w = qvel[:, 0:3].astype(np.float64)
  v_b = rot.inv().apply(v_w)
  w_w = rot.apply(qvel[:, 3:6].astype(np.float64))
  speed = float(np.linalg.norm(v_w[:, :2], axis=-1).mean())
  fwd = float(v_b[:, 0].mean())
  yaw_rate = float(np.abs(w_w[:, 2]).mean())
  z = root_pos[:, 2]
  flight = float((~contacts.any(1)).mean()) if contacts is not None else 0.0
  if flight > 0.03 and z.max() > nominal_z + 0.08:
    return "jump"
  if speed < 0.1:
    return "posture" if z.max() - z.min() > 0.08 else ("turn_in_place" if yaw_rate > 0.4 else "idle")
  if fwd < -0.1:
    return "backward"
  if speed < 0.6:
    return "turn" if yaw_rate > 0.6 else "walk"
  return "trot" if speed < 1.4 else "run"


class Go2PhysicsScreener:
  """Static floor-contact penetration, joint-limit, and FK verifier for Go2."""

  def __init__(
    self,
    max_nonfoot_depth_m: float = MAX_NONFOOT_DEPTH_M,
    joint_limit_tol_rad: float = JOINT_LIMIT_TOL_RAD,
    quat_norm_tol: float = QUAT_NORM_TOL,
    min_frames: int = MIN_FRAMES,
  ):
    self.max_nonfoot_depth_m = max_nonfoot_depth_m
    self.joint_limit_tol_rad = joint_limit_tol_rad
    self.quat_norm_tol = quat_norm_tol
    self.min_frames = min_frames

    spec = go2.get_spec()
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 1.0]
    floor.contype = 2
    floor.conaffinity = 1
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)

    self.floor_id = self.model.geom("floor").id
    self.joint_ids = np.array([self.model.joint(n).id for n in go2.JOINT_NAMES], dtype=np.int64)
    self.qpos_adr = self.model.jnt_qposadr[self.joint_ids]
    # Canonical joint order must match compiled MJCF order [7:19]
    if not np.array_equal(self.qpos_adr, np.arange(7, 19)):
      raise RuntimeError(f"Unexpected Go2 qpos joint addresses: {self.qpos_adr}")
    self.q_lo = self.model.jnt_range[self.joint_ids, 0].copy()
    self.q_hi = self.model.jnt_range[self.joint_ids, 1].copy()

    self.foot_geom_ids = [self.model.geom(f"{leg}_foot_collision").id for leg in go2.LEGS]
    self.foot_geom_set = set(self.foot_geom_ids)
    self.foot_radii = np.array(
      [float(self.model.geom_size[gid, 0]) for gid in self.foot_geom_ids], dtype=np.float64
    )
    self.calf_body_ids = [self.model.body(f"{leg}_calf").id for leg in go2.LEGS]

  def inspect_frames(self, qpos: np.ndarray) -> dict[str, Any]:
    """Run MuJoCo static contact + FK inspection on every frame of (T, 19) qpos."""
    T = len(qpos)
    nf_depth = np.zeros(T, dtype=np.float64)
    nf_geom = [""] * T
    foot_bottom_z = np.zeros((T, 4), dtype=np.float64)
    foot_sphere_xy = np.zeros((T, 4, 2), dtype=np.float64)
    foot_link_pos = np.zeros((T, 4, 3), dtype=np.float64)

    model, data = self.model, self.data
    floor_id = self.floor_id
    foot_set = self.foot_geom_set
    foot_ids = self.foot_geom_ids
    foot_r = self.foot_radii
    calves = self.calf_body_ids
    local_offset = np.array([0.0, 0.0, FOOT_LINK_OFFSET_Z], dtype=np.float64)

    for t in range(T):
      data.qpos[0:19] = qpos[t]
      mujoco.mj_fwdPosition(model, data)
      for leg_i, gid in enumerate(foot_ids):
        gp = data.geom_xpos[gid]
        foot_bottom_z[t, leg_i] = gp[2] - foot_r[leg_i]
        foot_sphere_xy[t, leg_i] = gp[:2]
      for leg_i, bid in enumerate(calves):
        foot_link_pos[t, leg_i] = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ local_offset

      worst = 0.0
      wname = ""
      for ci in range(data.ncon):
        c = data.contact[ci]
        if c.geom1 == floor_id or c.geom2 == floor_id:
          other = c.geom2 if c.geom1 == floor_id else c.geom1
          if other not in foot_set:
            d = max(0.0, -float(c.dist))
            if d > worst:
              worst = d
              wname = model.geom(other).name
      nf_depth[t] = worst
      nf_geom[t] = wname

    return {
      "nonfoot_depth": nf_depth,
      "nonfoot_geom": nf_geom,
      "foot_bottom_z": foot_bottom_z,
      "foot_sphere_xy": foot_sphere_xy,
      "foot_link_pos": foot_link_pos,
    }

  def screen_candidate(
    self,
    qpos: np.ndarray,
    fps: float = float(POLICY_HZ),
  ) -> list[tuple[int, int, np.ndarray, np.ndarray, dict[str, Any]]]:
    """Screen a candidate (T, 19) clip, returning passing contiguous sub-clips.

    Each returned item is ``(start_idx, end_idx, qpos_f32, qvel_f32, metrics)``.
    If all frames pass, returns a single item ``(0, T, ...)``.
    If some frames fail, trims to maximal passing runs with ``frames >= min_frames``.
    """
    qpos64 = np.asarray(qpos, dtype=np.float64)
    T = len(qpos64)
    if T < self.min_frames:
      return []

    finite_ok = np.isfinite(qpos64).all(axis=1)
    qnorm = np.linalg.norm(qpos64[:, 3:7], axis=1)
    quat_ok = finite_ok & (np.abs(qnorm - 1.0) <= self.quat_norm_tol)
    j = qpos64[:, 7:19]
    j_margin = np.minimum(j - self.q_lo[None, :], self.q_hi[None, :] - j).min(axis=1)
    jlim_ok = finite_ok & (j_margin >= -self.joint_limit_tol_rad)

    # Evaluate MuJoCo contacts on finite frames
    nf_depth = np.full(T, np.inf, dtype=np.float64)
    nf_geom = ["nonfinite"] * T
    foot_bottom_z = np.zeros((T, 4), dtype=np.float64)
    foot_sphere_xy = np.zeros((T, 4, 2), dtype=np.float64)
    foot_link_pos = np.zeros((T, 4, 3), dtype=np.float64)

    if finite_ok.all():
      insp = self.inspect_frames(qpos64)
      nf_depth = insp["nonfoot_depth"]
      nf_geom = insp["nonfoot_geom"]
      foot_bottom_z = insp["foot_bottom_z"]
      foot_sphere_xy = insp["foot_sphere_xy"]
      foot_link_pos = insp["foot_link_pos"]
    else:
      valid_idx = np.nonzero(finite_ok)[0]
      if len(valid_idx) > 0:
        insp = self.inspect_frames(qpos64[valid_idx])
        nf_depth[valid_idx] = insp["nonfoot_depth"]
        for k, idx in enumerate(valid_idx):
          nf_geom[idx] = insp["nonfoot_geom"][k]
        foot_bottom_z[valid_idx] = insp["foot_bottom_z"]
        foot_sphere_xy[valid_idx] = insp["foot_sphere_xy"]
        foot_link_pos[valid_idx] = insp["foot_link_pos"]

    contact_ok = nf_depth <= self.max_nonfoot_depth_m
    frame_ok = finite_ok & quat_ok & jlim_ok & contact_ok

    results = []
    for a, b in _runs(frame_ok):
      if b - a < self.min_frames:
        continue
      seg_qpos = qpos64[a:b].copy()
      seg_qpos[:, 3:7] = ensure_quat_continuity(seg_qpos[:, 3:7])
      seg_qvel = compute_qvel(seg_qpos, fps=fps)
      if not np.isfinite(seg_qvel).all():
        continue
      seg_qpos_f32 = seg_qpos.astype(np.float32)
      # Re-verify float32 representation meets every gate
      qnorm_err = float(np.max(np.abs(np.linalg.norm(seg_qpos_f32[:, 3:7].astype(np.float64), axis=1) - 1.0)))
      if qnorm_err > self.quat_norm_tol:
        continue
      seg_j = seg_qpos_f32[:, 7:19].astype(np.float64)
      seg_jmargin = float(np.minimum(seg_j - self.q_lo[None, :], self.q_hi[None, :] - seg_j).min())
      if seg_jmargin < -self.joint_limit_tol_rad:
        continue

      seg_nf = nf_depth[a:b]
      worst_idx = int(np.argmax(seg_nf))
      worst_nf = float(seg_nf[worst_idx])
      worst_geom = nf_geom[a + worst_idx] if worst_nf > 0.0 else ""

      seg_fbz = foot_bottom_z[a:b]
      seg_fxy = foot_sphere_xy[a:b]
      fxy_speed = np.linalg.norm(np.gradient(seg_fxy, 1.0 / fps, axis=0), axis=-1)
      # Stance feet: planar speed < 0.3 m/s and foot bottom within 3 cm of ground
      stance_mask = (fxy_speed < 0.3) & (seg_fbz < 0.03)
      stance_z = seg_fbz[stance_mask] if stance_mask.any() else seg_fbz.min(axis=1)

      results.append(
        (
          a,
          b,
          seg_qpos_f32,
          seg_qvel,
          {
            "worst_nonfoot_depth_m": worst_nf,
            "worst_nonfoot_geom": worst_geom,
            "min_joint_limit_margin_rad": seg_jmargin,
            "max_quat_norm_error": qnorm_err,
            "min_foot_bottom_z": seg_fbz.min(axis=1),
            "stance_foot_bottom_z": stance_z,
            "foot_link_pos": foot_link_pos[a:b],
          },
        )
      )
    return results


@dataclass
class CandidateClip:
  name: str
  group: str
  category: str
  mirror: bool
  source: str
  qpos: np.ndarray  # (T, 19) float64
  expected_foot_link_w: np.ndarray | None = None  # optional (T, 4, 3) for FK check


def load_kine2go_trot(kine2go_root: Path, screener: Go2PhysicsScreener) -> tuple[CandidateClip, dict[str, Any]]:
  """Load, verify checksums, resample 60 Hz -> 50 Hz, and FK-verify ai4_dog_trot_00."""
  manifest_path = kine2go_root / "source_manifest.json"
  manifest = json.loads(manifest_path.read_text())
  if manifest["dataset"] != "MIMUW-Robotics/kine2go" or manifest["revision"] != KINE2GO_REVISION:
    raise ValueError(f"Unexpected Kine2Go manifest at {kine2go_root}")
  hashes = {r["file"]: r["sha256"] for r in manifest["files"]}
  clip_name = "ai4_dog_trot_00"
  folder = Path("data") / clip_name
  for fn in ("clip.json", "motion.npy"):
    rel = str(folder / fn)
    actual = sha256_file(kine2go_root / rel)
    if actual != hashes[rel]:
      raise ValueError(f"SHA-256 mismatch for {kine2go_root / rel}")
  meta = json.loads((kine2go_root / folder / "clip.json").read_text())
  if meta["fps"] != int(KINE2GO_FPS):
    raise ValueError(f"Expected 60 Hz Kine2Go clip, got {meta['fps']}")

  raw = np.load(kine2go_root / folder / "motion.npy", allow_pickle=False)
  if raw.ndim != 2 or raw.shape[1] != 61 or len(raw) < 2 or not np.isfinite(raw).all():
    raise ValueError(f"Invalid Kine2Go array shape/values: {raw.shape}")
  if np.max(np.abs(np.linalg.norm(raw[:, 51:55], axis=1) - 1.0)) > 1e-4:
    raise ValueError("Unnormalized root quaternion in Kine2Go motion.npy")

  # Map Kine2Go RAW_JOINTS -> canonical unitree_go2.JOINT_NAMES
  raw_to_canon = [KINE2GO_RAW_JOINTS.index(n) for n in go2.JOINT_NAMES]
  root_p_60 = raw[:, 48:51].astype(np.float64)
  root_q_60 = ensure_quat_continuity(raw[:, 51:55])
  dof_60 = raw[:, 6:18][:, raw_to_canon].astype(np.float64)
  source_feet_60 = raw[:, 36:48].reshape(-1, 4, 3)[:, [KINE2GO_RAW_FEET.index(l) for l in KINE2GO_LEGS]].astype(np.float64)

  # 1. Native 60 Hz FK verification
  qpos_60 = np.concatenate([root_p_60, root_q_60, dof_60], axis=1)
  insp_60 = screener.inspect_frames(qpos_60)
  err_60 = np.linalg.norm(insp_60["foot_link_pos"] - source_feet_60, axis=-1)
  native_60_max_err = float(err_60.max())
  if native_60_max_err > 1e-4:
    raise ValueError(f"Native 60 Hz Kine2Go FK failed: {native_60_max_err:.6g} m")

  # 2. Resample 60 Hz -> 50 Hz (exact motion_library formula)
  n = len(raw)
  duration = (n - 1) / KINE2GO_FPS
  m = int(np.floor(duration * POLICY_HZ + 1e-9)) + 1
  src = np.arange(m, dtype=np.float64) * (KINE2GO_FPS / POLICY_HZ)
  i0 = np.minimum(np.floor(src).astype(np.int64), n - 2)
  a = (src - i0)[:, None]
  p_50 = root_p_60[i0] * (1.0 - a) + root_p_60[i0 + 1] * a
  q_50 = ensure_quat_continuity(_slerp(root_q_60[i0], root_q_60[i0 + 1], a))
  j_50 = dof_60[i0] * (1.0 - a) + dof_60[i0 + 1] * a
  feet_50_interp = source_feet_60[i0] * (1.0 - a[:, None]) + source_feet_60[i0 + 1] * a[:, None]

  qpos_50 = np.concatenate([p_50, q_50, j_50], axis=1)

  # 3. 50 Hz FK verification (both exact coincident timestamps and all interpolated frames)
  insp_50 = screener.inspect_frames(qpos_50)
  err_50_all = np.linalg.norm(insp_50["foot_link_pos"] - feet_50_interp, axis=-1)
  coincident = np.abs(src - np.round(src)) < 1e-9
  err_50_coincident = err_50_all[coincident]
  coincident_max_err = float(err_50_coincident.max())
  if coincident_max_err > 1e-4:
    raise ValueError(f"50 Hz coincident-frame Kine2Go FK failed: {coincident_max_err:.6g} m")

  fk_report = {
    "source_frames_60hz": n,
    "resampled_frames_50hz": m,
    "native_60hz_max_foot_link_err_m": native_60_max_err,
    "resampled_50hz_coincident_frames": int(coincident.sum()),
    "resampled_50hz_coincident_max_foot_link_err_m": coincident_max_err,
    "resampled_50hz_all_max_foot_link_err_m": float(err_50_all.max()),
    "resampled_50hz_all_mean_foot_link_err_m": float(err_50_all.mean()),
    "raw_motion_sha256": hashes[str(folder / "motion.npy")],
  }

  clip = CandidateClip(
    name=clip_name,
    group=clip_name,
    category="trot",
    mirror=False,
    source="kine2go",
    qpos=qpos_50,
    expected_foot_link_w=feet_50_interp,
  )
  return clip, fk_report


def load_go2_quadruped(robot_yaml: Path, quadmotion_root: Path):
  """Construct ``quadmotion.robot.Quadruped`` for our pinned Go2 MJCF.

  ``quadmotion.robot.load_robot`` asserts ``site_pos[:2] == 0`` to 1e-8 m, while
  the pinned Go2 MJCF places the foot sphere/site 2 mm behind the calf axis
  (``pos="-0.002 0 -0.213"``). This loader performs the exact same geometry
  checks with a 2.5 mm tolerance on ``site_pos[0]`` and verifies ``MJCF_SHA256``.
  """
  src_dir = str((quadmotion_root / "src").resolve())
  if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
  from quadmotion import robot as qm_robot

  cfg = yaml.safe_load(robot_yaml.read_text())
  xml = go2.model_path()
  actual_sha = sha256_file(xml)
  expected_sha = cfg.get("xml_sha256", go2.MJCF_SHA256)
  if actual_sha != expected_sha or actual_sha != go2.MJCF_SHA256:
    raise ValueError(f"Go2 MJCF SHA-256 mismatch: {actual_sha}")

  model = mujoco.MjModel.from_xml_path(str(xml))
  joint_names = qm_robot.model_joint_names(model)
  if tuple(joint_names) != go2.JOINT_NAMES:
    raise ValueError(f"Unexpected Go2 MJCF joint order: {joint_names}")
  if len(joint_names) != 12 or not all(model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE):
    raise ValueError("Expected 12 hinge joints")

  legs, leg_q, sites = {}, {}, []
  for leg in qm_robot.LEGS:
    abad, thigh, calf, site_name = cfg["legs"][leg]
    ja, jt, jc = (model.joint(n).id for n in (abad, thigh, calf))
    for j, axis in ((ja, (1, 0, 0)), (jt, (0, 1, 0)), (jc, (0, 1, 0))):
      assert np.allclose(model.jnt_axis[j], axis)
      assert np.allclose(model.jnt_pos[j], 0)
    hip_b, thigh_b, calf_b = (int(model.jnt_bodyid[j]) for j in (ja, jt, jc))
    site = model.site(site_name).id
    assert model.site_bodyid[site] == calf_b
    assert np.allclose(model.body_pos[thigh_b][[0, 2]], 0)
    assert np.allclose(model.body_pos[calf_b][:2], 0)
    # Go2 foot site has a -0.002 m x-offset; verify y == 0 and |x| <= 0.0025 m.
    assert abs(float(model.site_pos[site][0])) <= 0.0025 and abs(float(model.site_pos[site][1])) < 1e-6
    legs[leg] = qm_robot.LegGeometry(
      abad_pos=model.body_pos[hip_b].copy(),
      thigh_offset=float(model.body_pos[thigh_b][1]),
      l_thigh=float(-model.body_pos[calf_b][2]),
      l_calf=float(-model.site_pos[site][2]),
    )
    leg_q[leg] = np.array([joint_names.index(n) for n in (abad, thigh, calf)])
    sites.append(site_name)

  perm = [0] * 12
  sign = np.ones(12)
  for leg in qm_robot.LEGS:
    for k in range(3):
      perm[int(leg_q[leg][k])] = int(leg_q[qm_robot.MIRROR_LEG[leg]][k])
      sign[int(leg_q[leg][k])] = -1.0 if k == 0 else 1.0

  foot_gid = model.geom(cfg["geoms"]["foot"]).id
  trunk_gid = model.geom(cfg["geoms"]["trunk"]).id
  assert model.geom_type[trunk_gid] == mujoco.mjtGeom.mjGEOM_BOX
  jids = [model.joint(n).id for n in joint_names]

  return qm_robot.Quadruped(
    name="unitree_go2",
    xml=xml,
    model=model,
    root_body=cfg["root_body"],
    joint_names=joint_names,
    leg_q=leg_q,
    foot_sites=tuple(sites),
    legs=legs,
    foot_radius=float(model.geom_size[foot_gid][0]),
    q_lo=model.jnt_range[jids, 0].copy(),
    q_hi=model.jnt_range[jids, 1].copy(),
    trunk_half=model.geom_size[trunk_gid].copy(),
    trunk_box_pos=model.geom_pos[trunk_gid].copy(),
    knee_sign=float(cfg.get("knee_sign", -1.0)),
    stance=tuple(float(x) for x in cfg["stance"]),
    mirror_perm=tuple(perm),
    mirror_sign=sign,
    checks=dict(cfg.get("checks") or {}),
  )


def _trim_and_normalise_quadmotion(
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  q: np.ndarray,
  min_s: float,
  trim_bounds_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]] | None:
  qd = np.zeros_like(q)
  qd[:-1] = np.diff(q, axis=0) * POLICY_HZ
  a, b = trim_bounds_fn(qd, float(POLICY_HZ), KEEP_STATIC_S)
  if (b - a) / POLICY_HZ < min_s or (b - a) < MIN_FRAMES:
    return None
  rp, rq = _normalise_xy_yaw(root_pos[a:b], root_quat[a:b])
  return rp, rq, q[a:b].copy(), (a, len(q) - b)


def _analytic_feet_world(quad, qpos: np.ndarray, feet_in_trunk_fn) -> np.ndarray:
  """Compute (T, 4, 3) world foot-link origins from quadmotion analytic FK."""
  rp = qpos[:, 0:3]
  R = Rotation.from_quat(qpos[:, 3:7], scalar_first=True).as_matrix()
  fb = feet_in_trunk_fn(quad, qpos[:, 7:19])
  return rp[:, None, :] + np.einsum("tij,tlj->tli", R, fb)


def build_quadmotion_candidates(
  quadmotion_root: Path,
  quad,
  mirror: bool,
) -> tuple[list[CandidateClip], dict[str, Any]]:
  """Retarget AI4Animation, Tencent Labrador, and CyberDog2 via quadmotion."""
  from quadmotion import cyberdog, dog, robot as qm_robot
  from quadmotion.clip import froude_time_factor, mirror_pose, trim_bounds

  candidates: list[CandidateClip] = []
  cal_out: dict[str, Any] = {}
  raw_counts: dict[str, int] = {}

  dog_sources = {
    "ai4animation_dog": (dog.AI4ANIMATION, "data/raw/ai4animation_dog/bvh/*.bvh", "ai4a"),
    "tencent_labrador": (dog.TENCENT, "data/raw/tencent_labrador/*.bvh", "tencent"),
  }

  for source, (skel, pattern, prefix) in dog_sources.items():
    paths = sorted(quadmotion_root.glob(pattern))
    raw_counts[source] = len(paths)
    kps = [dog.load_keypoints(p, skel) for p in paths]
    cal = dog.calibrate(kps, skel, quad.nominal_root_height())
    tf = froude_time_factor(cal.scale)
    cal_out[source] = {
      "raw_files": len(paths),
      "scale": round(cal.scale, 4),
      "time_factor": round(tf, 4),
      "dog_nominal_height_m": round(cal.dog_height, 4),
      "pitch_bias_deg": round(float(np.degrees(cal.pitch_bias)), 2),
    }
    print(
      f"[{source}] {len(paths)} BVHs, scale={cal.scale:.3f}, time=x{tf:.3f}, "
      f"pitch_bias={np.degrees(cal.pitch_bias):.1f} deg"
    )
    checks = dog.checks_for(quad)
    for k in kps:
      r = dog.retarget(k, skel, cal, quad, checks=checks)
      stale = r.fail.get("stale_source")
      for si, (a, b) in enumerate(_runs(r.valid)):
        a0 = a
        while (
          stale is not None
          and a0 > 0
          and stale[a0 - 1]
          and not any(m[a0 - 1] for n, m in r.fail.items() if n != "stale_source")
        ):
          a0 -= 1
        min_s = MIN_DOG_SEGMENT_S - (a - a0) / POLICY_HZ
        if (b - a) / POLICY_HZ < min_s - 1e-9:
          continue
        res = _trim_and_normalise_quadmotion(
          r.root_pos[a:b], r.root_quat[a:b], r.joint_pos[a:b], min_s - 1e-9, trim_bounds
        )
        while res is not None:
          rp, rq, qq, (lead, trail) = res
          bad_start, bad_end = _edge_outlier(rp, rq)
          if not (bad_start or bad_end):
            break
          a, b = a + lead, b - trail
          if bad_start:
            a += 1
          if bad_end:
            b -= 1
          if b - a < MIN_FRAMES:
            res = None
            break
          res = _trim_and_normalise_quadmotion(
            r.root_pos[a:b], r.root_quat[a:b], r.joint_pos[a:b], min_s - 1e-9, trim_bounds
          )
        if res is None:
          continue
        rp, rq, qq, (lead, trail) = res
        contacts = r.contacts[a + lead : b - trail]
        qpos = np.concatenate([rp, rq, qq], axis=1)
        qvel = compute_qvel(qpos)
        cat = _classify_dog_clip(rp, rq, qvel, contacts, quad.nominal_root_height())
        name = f"{prefix}_{k.name}_s{si}"
        candidates.append(
          CandidateClip(
            name=name,
            group=name,
            category=cat,
            mirror=False,
            source=source,
            qpos=qpos,
            expected_foot_link_w=_analytic_feet_world(quad, qpos, qm_robot.feet_in_trunk),
          )
        )
        if mirror:
          mrp, mrq, mq = mirror_pose(quad, rp, rq, qq)
          mrq = ensure_quat_continuity(mrq)
          mqpos = np.concatenate([mrp, mrq, mq], axis=1)
          candidates.append(
            CandidateClip(
              name=f"{name}_mirror",
              group=name,
              category=cat,
              mirror=True,
              source=source,
              qpos=mqpos,
              expected_foot_link_w=_analytic_feet_world(quad, mqpos, qm_robot.feet_in_trunk),
            )
          )

  # CyberDog2 preinstalled motion lists
  cd_dir = quadmotion_root / "data" / "raw" / "cyberdog2" / "motion_list" / "preinstalled"
  cd_paths = sorted(cd_dir.glob("*.toml"))
  raw_counts["cyberdog2"] = len(cd_paths)
  s_cd = cyberdog.scale_for(quad)
  cal_out["cyberdog2"] = {
    "raw_files": len(cd_paths),
    "scale": round(s_cd, 4),
    "time_factor": round(froude_time_factor(s_cd), 4),
  }
  print(f"[cyberdog2] {len(cd_paths)} TOMLs, scale={s_cd:.3f}, time=x{froude_time_factor(s_cd):.3f}")
  checks = dog.checks_for(quad)
  for path in cd_paths:
    stem = path.stem
    after = cd_dir / f"{CYBERDOG_AFTER[stem]}.toml" if stem in CYBERDOG_AFTER else None
    try:
      cyberdog.interpret(path, quad, after=after)
    except cyberdog.UnsupportedStep:
      continue
    chosen = None
    for amp in CYBERDOG_AMPLITUDES:
      m = cyberdog.interpret(path, quad, amplitude=amp, after=after)
      q, resid, clip_amt = qm_robot.solve_ik(quad, {l: m.feet_b[:, i] for i, l in enumerate(qm_robot.LEGS)})
      R = Rotation.from_quat(m.root_quat, scalar_first=True).as_matrix()
      fail = dog.frame_checks(quad, m.root_pos, R, q, resid, clip_amt, checks)
      if not any(v.any() for v in fail.values()):
        chosen = (amp, m, q)
        break
    if chosen is None:
      continue
    _, m, q = chosen
    res = _trim_and_normalise_quadmotion(m.root_pos, m.root_quat, q, MIN_CYBERDOG_CLIP_S, trim_bounds)
    if res is None:
      continue
    rp, rq, qq, _ = res
    qpos = np.concatenate([rp, rq, qq], axis=1)
    cat = next((c for key, c in CYBERDOG_CATEGORY.items() if key in stem), "pose")
    name = f"cd2_{stem.removeprefix('cyberdog2_')}"
    candidates.append(
      CandidateClip(
        name=name,
        group=name,
        category=cat,
        mirror=False,
        source="cyberdog2",
        qpos=qpos,
        expected_foot_link_w=_analytic_feet_world(quad, qpos, qm_robot.feet_in_trunk),
      )
    )
    if mirror:
      mrp, mrq, mq = mirror_pose(quad, rp, rq, qq)
      mrq = ensure_quat_continuity(mrq)
      mqpos = np.concatenate([mrp, mrq, mq], axis=1)
      candidates.append(
        CandidateClip(
          name=f"{name}_mirror",
          group=name,
          category=cat,
          mirror=True,
          source="cyberdog2",
          qpos=mqpos,
          expected_foot_link_w=_analytic_feet_world(quad, mqpos, qm_robot.feet_in_trunk),
        )
      )

  return candidates, cal_out


def export_dataset(
  dataset_name: str,
  output_dir: Path,
  candidates: list[CandidateClip],
  screener: Go2PhysicsScreener,
  fk_extra: dict[str, Any] | None = None,
  calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Screen every candidate clip with MuJoCo and write the 50 Hz corpus."""
  output_dir.mkdir(parents=True, exist_ok=True)

  qpos_list: list[np.ndarray] = []
  qvel_list: list[np.ndarray] = []
  clips_meta: list[dict[str, Any]] = []
  offset = 0

  trimmed_count = 0
  dropped_count = 0
  dropped_reasons: Counter[str] = Counter()

  worst_nf_depth = 0.0
  worst_nf_clip = ""
  worst_nf_geom = ""
  min_j_margin = float("inf")
  max_quat_err = 0.0
  all_min_foot_z: list[np.ndarray] = []
  all_stance_foot_z: list[np.ndarray] = []
  qm_fk_max_err = 0.0
  qm_fk_err_sum = 0.0
  qm_fk_err_count = 0

  for cand in candidates:
    orig_len = len(cand.qpos)
    passing = screener.screen_candidate(cand.qpos, fps=float(POLICY_HZ))
    if not passing:
      dropped_count += 1
      dropped_reasons[f"{cand.source}:failed_physics_or_length"] += 1
      continue
    if len(passing) > 1 or (passing[0][0] != 0 or passing[0][1] != orig_len):
      trimmed_count += 1

    for sub_i, (a, b, qp, qv, metrics) in enumerate(passing):
      clip_name = cand.name if len(passing) == 1 else f"{cand.name}_t{sub_i}"
      clip_group = cand.group if len(passing) == 1 else f"{cand.group}_t{sub_i}"
      frames = len(qp)

      if cand.expected_foot_link_w is not None and cand.source != "kine2go":
        fk_err = np.linalg.norm(metrics["foot_link_pos"] - cand.expected_foot_link_w[a:b], axis=-1)
        qm_fk_max_err = max(qm_fk_max_err, float(fk_err.max()))
        qm_fk_err_sum += float(fk_err.sum())
        qm_fk_err_count += int(fk_err.size)
        if float(fk_err.max()) > 1e-4:
          raise RuntimeError(
            f"FK mismatch for {clip_name}: {float(fk_err.max()):.6g} m (joint-order/frame bug)"
          )

      nf = float(metrics["worst_nonfoot_depth_m"])
      if nf > worst_nf_depth:
        worst_nf_depth = nf
        worst_nf_clip = clip_name
        worst_nf_geom = str(metrics["worst_nonfoot_geom"])
      min_j_margin = min(min_j_margin, float(metrics["min_joint_limit_margin_rad"]))
      max_quat_err = max(max_quat_err, float(metrics["max_quat_norm_error"]))
      all_min_foot_z.append(metrics["min_foot_bottom_z"])
      all_stance_foot_z.append(metrics["stance_foot_bottom_z"])

      clips_meta.append(
        {
          "name": clip_name,
          "group": clip_group,
          "split": "train",
          "offset": offset,
          "frames": frames,
          "category": cand.category,
          "mirror": bool(cand.mirror),
          "source": cand.source,
          "worst_nonfoot_depth_m": round(nf, 6),
        }
      )
      qpos_list.append(qp)
      qvel_list.append(qv)
      offset += frames

  if not clips_meta:
    raise RuntimeError(f"No clips survived screening for {dataset_name}")

  dup_names = [n for n, c in Counter(c["name"] for c in clips_meta).items() if c > 1]
  if dup_names:
    raise RuntimeError(f"Duplicate clip names in {dataset_name}: {dup_names[:10]}")

  qpos_arr = np.concatenate(qpos_list, axis=0).astype(np.float32)
  qvel_arr = np.concatenate(qvel_list, axis=0).astype(np.float32)
  assert qpos_arr.shape == (offset, 19)
  assert qvel_arr.shape == (offset, 18)
  assert np.isfinite(qpos_arr).all() and np.isfinite(qvel_arr).all()

  qpos_path = output_dir / "qpos.npy"
  qvel_path = output_dir / "qvel.npy"
  clips_path = output_dir / "clips.json"
  manifest_path = output_dir / "manifest.json"

  np.save(qpos_path, qpos_arr)
  np.save(qvel_path, qvel_arr)
  clips_path.write_text(json.dumps(clips_meta, indent=2) + "\n")

  total_seconds = sum((c["frames"] - 1) / float(POLICY_HZ) for c in clips_meta)
  total_hours = total_seconds / 3600.0

  by_source: dict[str, dict[str, Any]] = {}
  by_category: dict[str, dict[str, Any]] = {}
  for c in clips_meta:
    dur_min = (c["frames"] - 1) / float(POLICY_HZ) / 60.0
    for bucket, key in ((by_source, c["source"]), (by_category, c["category"])):
      rec = bucket.setdefault(key, {"clips": 0, "unmirroredClips": 0, "frames": 0, "minutes": 0.0})
      rec["clips"] += 1
      if not c["mirror"]:
        rec["unmirroredClips"] += 1
      rec["frames"] += c["frames"]
      rec["minutes"] += dur_min
  for bucket in (by_source, by_category):
    for rec in bucket.values():
      rec["minutes"] = round(rec["minutes"], 3)

  min_fz_cat = np.concatenate(all_min_foot_z)
  stance_fz_cat = np.concatenate(all_stance_foot_z)

  fk_summary: dict[str, Any] = {}
  if fk_extra:
    fk_summary["kine2go"] = fk_extra
  if qm_fk_err_count > 0:
    fk_summary["quadmotion"] = {
      "foot_samples_checked": qm_fk_err_count,
      "max_foot_link_err_m": qm_fk_max_err,
      "mean_foot_link_err_m": qm_fk_err_sum / qm_fk_err_count,
    }

  screening_summary = {
    "maxAllowedNonfootDepthM": screener.max_nonfoot_depth_m,
    "jointLimitToleranceRad": screener.joint_limit_tol_rad,
    "quatNormTolerance": screener.quat_norm_tol,
    "minFrames": screener.min_frames,
    "candidatesEvaluated": len(candidates),
    "clipsKept": len(clips_meta),
    "clipsTrimmed": trimmed_count,
    "clipsDropped": dropped_count,
    "droppedReasons": dict(dropped_reasons),
    "totalFrames": offset,
    "totalSeconds": round(total_seconds, 3),
    "totalMinutes": round(total_seconds / 60.0, 3),
    "worstNonfootDepthM": worst_nf_depth,
    "worstNonfootClip": worst_nf_clip,
    "worstNonfootGeom": worst_nf_geom,
    "minJointLimitMarginRad": min_j_margin,
    "maxQuatNormError": max_quat_err,
    "allFinite": True,
    "stanceFootBottomZM": {
      "min": round(float(stance_fz_cat.min()), 5),
      "p5": round(float(np.percentile(stance_fz_cat, 5)), 5),
      "median": round(float(np.median(stance_fz_cat)), 5),
      "mean": round(float(stance_fz_cat.mean()), 5),
      "p95": round(float(np.percentile(stance_fz_cat, 95)), 5),
      "max": round(float(stance_fz_cat.max()), 5),
    },
    "perFrameMinFootBottomZM": {
      "min": round(float(min_fz_cat.min()), 5),
      "p5": round(float(np.percentile(min_fz_cat, 5)), 5),
      "median": round(float(np.median(min_fz_cat)), 5),
      "max": round(float(min_fz_cat.max()), 5),
    },
    "fkVerification": fk_summary,
    "bySource": by_source,
    "byCategory": by_category,
  }
  if calibration:
    screening_summary["calibration"] = calibration

  manifest = {
    "dataset": dataset_name,
    "policyRate": POLICY_HZ,
    "jointOrder": list(go2.JOINT_NAMES),
    "stateLayout": "qpos: base pos3, wxyz4, joints12; qvel: lin3 world, ang3 body, joints12",
    "clips": {"train": len(clips_meta)},
    "hours": {"train": total_hours},
    "mjcfSha256": go2.MJCF_SHA256,
    "qposSha256": sha256_file(qpos_path),
    "qvelSha256": sha256_file(qvel_path),
    "clipsSha256": sha256_file(clips_path),
    "screeningSummary": screening_summary,
  }
  manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
  return manifest


def verify_written_dataset(output_dir: Path) -> None:
  """Reload written dataset from disk and assert full format & checksum contract."""
  manifest = json.loads((output_dir / "manifest.json").read_text())
  clips = json.loads((output_dir / "clips.json").read_text())
  qpos = np.load(output_dir / "qpos.npy", mmap_mode="r")
  qvel = np.load(output_dir / "qvel.npy", mmap_mode="r")

  assert manifest["policyRate"] == 50
  assert manifest["jointOrder"] == list(go2.JOINT_NAMES)
  assert manifest["mjcfSha256"] == go2.MJCF_SHA256
  assert manifest["qposSha256"] == sha256_file(output_dir / "qpos.npy")
  assert manifest["qvelSha256"] == sha256_file(output_dir / "qvel.npy")
  assert manifest["clipsSha256"] == sha256_file(output_dir / "clips.json")
  assert qpos.dtype == np.float32 and qpos.ndim == 2 and qpos.shape[1] == 19
  assert qvel.dtype == np.float32 and qvel.ndim == 2 and qvel.shape[1] == 18
  assert len(qpos) == len(qvel)
  assert np.isfinite(qpos).all() and np.isfinite(qvel).all()
  assert manifest["clips"]["train"] == len(clips)

  required_clip_keys = {
    "name",
    "group",
    "split",
    "offset",
    "frames",
    "category",
    "mirror",
    "source",
    "worst_nonfoot_depth_m",
  }
  cursor = 0
  for c in clips:
    assert required_clip_keys.issubset(c.keys()), f"Missing clip keys: {required_clip_keys - set(c.keys())}"
    assert c["split"] == "train"
    assert c["offset"] == cursor
    assert c["frames"] >= MIN_FRAMES
    assert c["worst_nonfoot_depth_m"] <= MAX_NONFOOT_DEPTH_M
    cursor += c["frames"]
  assert cursor == len(qpos)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--mode", choices=("smoke", "quadmotion", "all"), default="all")
  parser.add_argument(
    "--kine2go-root",
    type=Path,
    default=Path.home() / "go" / "go2-supermimic" / "data" / "raw" / "kine2go",
  )
  parser.add_argument(
    "--quadmotion-root",
    type=Path,
    default=Path.home() / "go" / "supermimic-quadruped",
  )
  parser.add_argument("--robot-yaml", type=Path, default=DEFAULT_ROBOT_YAML)
  parser.add_argument("--smoke-output", type=Path, default=Path("data/go2_trot_smoke"))
  parser.add_argument("--quadmotion-output", type=Path, default=Path("data/go2_quadmotion"))
  parser.add_argument("--max-nonfoot-depth", type=float, default=MAX_NONFOOT_DEPTH_M)
  parser.add_argument("--min-frames", type=int, default=MIN_FRAMES)
  parser.add_argument("--no-mirror", action="store_true")
  args = parser.parse_args()

  screener = Go2PhysicsScreener(
    max_nonfoot_depth_m=args.max_nonfoot_depth,
    min_frames=args.min_frames,
  )

  kine2go_clip, kine2go_fk = load_kine2go_trot(args.kine2go_root.expanduser().resolve(), screener)

  if args.mode in ("smoke", "all"):
    print(f"Building go2_trot_smoke -> {args.smoke_output}")
    smoke_manifest = export_dataset(
      dataset_name="go2_trot_smoke",
      output_dir=args.smoke_output,
      candidates=[kine2go_clip],
      screener=screener,
      fk_extra=kine2go_fk,
    )
    verify_written_dataset(args.smoke_output)
    print(json.dumps(smoke_manifest, indent=2))

  if args.mode in ("quadmotion", "all"):
    qm_root = args.quadmotion_root.expanduser().resolve()
    quad = load_go2_quadruped(args.robot_yaml.resolve(), qm_root)
    from quadmotion.clip import mirror_pose

    print(f"Building go2_quadmotion -> {args.quadmotion_output}")
    qm_candidates, cal_out = build_quadmotion_candidates(qm_root, quad, mirror=not args.no_mirror)

    # Merge Kine2Go ai4_dog_trot_00 (+ mirror if mirroring enabled)
    merged_candidates = [kine2go_clip]
    if not args.no_mirror:
      mrp, mrq, mq = mirror_pose(
        quad,
        kine2go_clip.qpos[:, 0:3],
        kine2go_clip.qpos[:, 3:7],
        kine2go_clip.qpos[:, 7:19],
      )
      mrq = ensure_quat_continuity(mrq)
      merged_candidates.append(
        CandidateClip(
          name=f"{kine2go_clip.name}_mirror",
          group=kine2go_clip.group,
          category=kine2go_clip.category,
          mirror=True,
          source=kine2go_clip.source,
          qpos=np.concatenate([mrp, mrq, mq], axis=1),
        )
      )
    merged_candidates.extend(qm_candidates)

    qm_manifest = export_dataset(
      dataset_name="go2_quadmotion",
      output_dir=args.quadmotion_output,
      candidates=merged_candidates,
      screener=screener,
      fk_extra=kine2go_fk,
      calibration=cal_out,
    )
    verify_written_dataset(args.quadmotion_output)
    print(json.dumps(qm_manifest, indent=2))


if __name__ == "__main__":
  main()
