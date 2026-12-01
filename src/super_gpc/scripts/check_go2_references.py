"""Check native-rate Kine2Go foot-link coordinates against the task's assembled Go2."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import Entity

from super_gpc.asset_zoo.robots.unitree_go2 import get_go2_robot_cfg

LEGS = ("FL", "FR", "RL", "RR")
RAW_FEET = ("FL", "RL", "FR", "RR")
RAW_JOINTS = tuple(f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in LEGS)
DATA_REVISION = "7f03a3fb7f6b2e684899530862ba103e81570363"


def check_motion(model, path):
  raw = np.load(path, allow_pickle=False)
  if raw.ndim != 2 or raw.shape[1] != 61 or len(raw) < 2 or not np.isfinite(raw).all():
    raise ValueError(f"Invalid Kine2Go motion array: {path}")
  if np.max(np.abs(np.linalg.norm(raw[:, 51:55], axis=1) - 1)) > 1e-4:
    raise ValueError(f"Unnormalized root quaternion: {path}")
  joints = [model.joint(name).id for name in RAW_JOINTS]
  lo, hi = model.jnt_range[joints].T
  q = raw[:, 6:18]
  margin = min((q - lo).min(), (hi - q).min())
  if margin < -1e-4:
    raise ValueError(f"Joint outside nominal limits: {path}")
  source_feet = raw[:, 36:48].reshape(-1, 4, 3)[:, [RAW_FEET.index(leg) for leg in LEGS]]
  calves = [model.body(f"{leg}_calf").id for leg in LEGS]
  data = mujoco.MjData(model)
  peak = 0.0
  for i, frame in enumerate(raw):
    data.qpos[:3], data.qpos[3:7] = frame[48:51], frame[51:55]
    data.qpos[model.jnt_qposadr[joints]] = q[i]
    mujoco.mj_kinematics(model, data)
    # Kine2Go exports URDF foot-link origins. The collision spheres sit 2 mm off-axis.
    feet = data.xpos[calves] - 0.213 * data.xmat[calves].reshape(4, 3, 3)[:, :, 2]
    error = float(np.linalg.norm(feet - source_feet[i], axis=1).max())
    if error > 1e-4:
      raise ValueError(f"{path}, frame {i}: foot-link error {error:.6g} m")
    peak = max(error, peak)
  return {
    "frames": len(raw),
    "max_foot_link_error_m": peak,
    "joint_limit_margin_rad": float(margin),
  }


def check_sources(sources):
  model = Entity(get_go2_robot_cfg()).spec.compile()
  unique = {}
  for source in sources:
    manifest = json.loads((source / "source_manifest.json").read_text())
    if manifest["dataset"] != "MIMUW-Robotics/kine2go" or manifest["revision"] != DATA_REVISION:
      raise ValueError(f"Expected the pinned Kine2Go format: {source}")
    hashes = {r["file"]: r["sha256"] for r in manifest["files"]}
    for name in manifest["clips"]:
      folder = Path("data") / name
      for filename in ("clip.json", "motion.npy"):
        rel = folder / filename
        digest = hashlib.sha256((source / rel).read_bytes()).hexdigest()
        if digest != hashes[str(rel)]:
          raise ValueError(f"Source checksum mismatch: {source / rel}")
      meta = json.loads((source / folder / "clip.json").read_text())
      if meta["fps"] != 60:
        raise ValueError(f"Unexpected source frequency for {name}")
      motion_hash = hashes[str(folder / "motion.npy")]
      if motion_hash not in unique:
        unique[motion_hash] = check_motion(model, source / folder / "motion.npy")
        unique[motion_hash]["sources"] = []
      unique[motion_hash]["sources"].append(
        {
          "name": name,
          "path": str((source / folder).resolve()),
          "reported_frames": meta["n_frames"],
        }
      )
  if not unique:
    raise ValueError("No motions found")
  return {"revision": DATA_REVISION, "source_hz": 60, "unique_motions_by_sha256": unique}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--sources", type=Path, nargs="+", required=True)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  report = check_sources(args.sources)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2) + "\n")
  print(f"{len(report['unique_motions_by_sha256'])} unique motions verified: {args.output}")


if __name__ == "__main__":
  main()
