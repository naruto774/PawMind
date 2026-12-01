"""Build data/go2_quadmotion_v3: base 540 v2 clips + 7 curated Dison actions (and mirrors).

Reads the verified 50 Hz curated NPZ clips exported by
``scripts/data/build_dison2go2_curated.py``,
validates every newly added clip strictly against ``Go2PhysicsScreener``, preserves
the exact ``go2_quadmotion_v2`` array prefix and clip metadata untouched, appends
the curated Dison clips with ``category`` and ``trigger_mode`` (``command`` vs
``spontaneous``), writes updated SHA-256 checksums to ``manifest.json``, and
verifies loading with ``Go2MotionLibrary``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from super_gpc.asset_zoo.robots import unitree_go2 as go2
from super_gpc.go2.mdp import Go2MotionLibrary
from super_gpc.scripts.prepare_go2_motions import (
  Go2PhysicsScreener,
  ensure_quat_continuity,
  sha256_file,
)


def build_v3(
  base_dir: Path,
  output_dir: Path,
  curated_npz_dir: Path,
  *,
  include_mirrors: bool = True,
  max_nonfoot_depth_m: float = 0.02,
) -> dict:
  if base_dir.resolve() == output_dir.resolve():
    raise ValueError(f"--output-dir ({output_dir}) must not resolve to the same directory as --base-dir ({base_dir})")
  base_qpos = np.load(base_dir / "qpos.npy")
  base_qvel = np.load(base_dir / "qvel.npy")
  base_clips = json.loads((base_dir / "clips.json").read_text())
  base_manifest = json.loads((base_dir / "manifest.json").read_text())

  # Verify v2 base checksums before extending so we never build on a corrupted prefix.
  for fn, key in (("qpos.npy", "qposSha256"), ("qvel.npy", "qvelSha256"), ("clips.json", "clipsSha256")):
    actual = sha256_file(base_dir / fn)
    if actual != base_manifest[key]:
      raise ValueError(f"Base {base_dir / fn} SHA-256 mismatch: {actual} != {base_manifest[key]}")

  manifest_rows = list(csv.DictReader((curated_npz_dir / "manifest.csv").open()))
  clips_yaml = yaml.safe_load((curated_npz_dir / "clips.yaml").read_text())
  if not manifest_rows:
    raise RuntimeError(f"Empty curated manifest: {curated_npz_dir / 'manifest.csv'}")

  screener = Go2PhysicsScreener(max_nonfoot_depth_m=max_nonfoot_depth_m)

  qpos_chunks = [base_qpos]
  qvel_chunks = [base_qvel]
  clips_out = list(base_clips)
  offset = int(len(base_qpos))

  added_orig = 0
  added_total = 0
  added_frames = 0
  by_trigger: Counter[str] = Counter()
  by_category: Counter[str] = Counter()
  worst_new_nf = 0.0
  min_new_jmargin = float("inf")
  max_new_qerr = 0.0
  max_new_dq = 0.0
  added_names: list[str] = []

  for row in manifest_rows:
    is_mirror = bool(row.get("mirror_of"))
    if is_mirror and not include_mirrors:
      continue
    name = row["name"]
    group = row["mirror_of"] if is_mirror else name
    category = row["category"]
    trigger_mode = row["trigger_mode"]
    source = row["source"]
    if trigger_mode not in ("command", "spontaneous"):
      raise ValueError(f"{name}: unexpected trigger_mode {trigger_mode!r}")

    npz_path = curated_npz_dir / f"{name}.npz"
    with np.load(npz_path) as d:
      jnames = tuple(str(x) for x in d["joint_names"])
      bnames = [str(x) for x in d["body_names"]]
      fps = float(np.asarray(d["fps"]).reshape(-1)[0])
      if jnames != go2.JOINT_NAMES:
        raise ValueError(f"{name}: joint order mismatch {jnames}")
      if abs(fps - 50.0) > 1e-6:
        raise ValueError(f"{name}: expected 50 Hz, got {fps}")
      ri = bnames.index("base")
      rp = np.asarray(d["body_pos_w"][:, ri], dtype=np.float64)
      rq = ensure_quat_continuity(np.asarray(d["body_quat_w"][:, ri], dtype=np.float64))
      jp = np.asarray(d["joint_pos"], dtype=np.float64)
      qpos = np.concatenate([rp, rq, jp], axis=1)

    passing = screener.screen_candidate(qpos, fps=50.0)
    if len(passing) != 1 or passing[0][0] != 0 or passing[0][1] != len(qpos):
      raise RuntimeError(f"Curated clip {name} did not pass Go2PhysicsScreener intact (got {len(passing)} segments)")
    _, _, qp_f32, qv_f32, metrics = passing[0]
    clip_dq = float(np.abs(qv_f32[:, 6:18]).max())

    qpos_chunks.append(qp_f32)
    qvel_chunks.append(qv_f32)
    clips_out.append(
      {
        "name": name,
        "group": group,
        "split": "train",
        "offset": offset,
        "frames": int(len(qp_f32)),
        "category": category,
        "trigger_mode": trigger_mode,
        "mirror": is_mirror,
        "source": source,
        "worst_nonfoot_depth_m": float(metrics["worst_nonfoot_depth_m"]),
      }
    )
    offset += int(len(qp_f32))
    added_total += 1
    if not is_mirror:
      added_orig += 1
    added_frames += int(len(qp_f32))
    by_trigger[trigger_mode] += 1
    by_category[category] += 1
    worst_new_nf = max(worst_new_nf, float(metrics["worst_nonfoot_depth_m"]))
    min_new_jmargin = min(min_new_jmargin, float(metrics["min_joint_limit_margin_rad"]))
    max_new_qerr = max(max_new_qerr, float(metrics["max_quat_norm_error"]))
    max_new_dq = max(max_new_dq, clip_dq)
    added_names.append(name)
    print(
      f"  + {name:26s} [{trigger_mode:11s} | {category:12s}] "
      f"{len(qp_f32):3d}f ({len(qp_f32)/50:4.2f}s) "
      f"nf_pen={metrics['worst_nonfoot_depth_m']*1000:.2f}mm "
      f"jmargin={metrics['min_joint_limit_margin_rad']:.4f}rad dq_max={clip_dq:5.2f}"
    )

  output_dir.mkdir(parents=True, exist_ok=True)
  stage = Path(tempfile.mkdtemp(prefix=".build_v3_", dir=output_dir))
  try:
    full_qpos = np.concatenate(qpos_chunks, axis=0).astype(np.float32)
    full_qvel = np.concatenate(qvel_chunks, axis=0).astype(np.float32)
    np.save(stage / "qpos.npy", full_qpos)
    np.save(stage / "qvel.npy", full_qvel)
    (stage / "clips.json").write_text(json.dumps(clips_out, indent=2) + "\n")

    manifest = dict(base_manifest)
    manifest["dataset"] = output_dir.name
    manifest["clips"] = {"train": len(clips_out)}
    manifest["hours"] = {"train": float(len(full_qpos) / 50.0 / 3600.0)}
    manifest["qposSha256"] = sha256_file(stage / "qpos.npy")
    manifest["qvelSha256"] = sha256_file(stage / "qvel.npy")
    manifest["clipsSha256"] = sha256_file(stage / "clips.json")
    manifest["disonCuratedAugmentation"] = {
      "baseDataset": str(base_dir),
      "baseClips": len(base_clips),
      "baseFrames": int(len(base_qpos)),
      "curatedNpzDir": str(curated_npz_dir),
      "includeMirrors": include_mirrors,
      "addedOriginalClips": added_orig,
      "addedTotalClips": added_total,
      "addedFrames": added_frames,
      "addedSeconds": round(added_frames / 50.0, 2),
      "byTriggerMode": dict(by_trigger),
      "byCategory": dict(by_category),
      "calibration": clips_yaml.get("calibration", {}),
      "newClipsScreening": {
        "allPassedIntact": True,
        "maxAllowedNonfootDepthM": max_nonfoot_depth_m,
        "worstNonfootDepthM": worst_new_nf,
        "minJointLimitMarginRad": min_new_jmargin,
        "maxQuatNormError": max_new_qerr,
        "maxJointSpeedRadPerSec": max_new_dq,
      },
      "addedClipNames": added_names,
      "notes": (
        "Preserves go2_quadmotion_v2 prefix byte-for-byte; legacy v2 screeningSummary covers "
        "the original 508 base clips, and v2 sit/lie augmentation contains 4 legacy clips "
        "(ai4_stand_sit_lie_rise_013, ai4_lie_stand_lie_045 and mirrors) with 20.97-23.88 mm "
        "non-foot depth that are unchanged here."
      ),
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Verify round-trip loading from stage BEFORE committing into output_dir
    lib = Go2MotionLibrary(stage, device="cpu", split="train")
    assert len(lib.clips) == len(clips_out)
    assert int(lib.qpos.shape[0]) == len(full_qpos)
    assert np.array_equal(full_qpos[: len(base_qpos)], base_qpos)
    assert np.array_equal(full_qvel[: len(base_qvel)], base_qvel)

    for staged_file in stage.iterdir():
      staged_file.replace(output_dir / staged_file.name)
  finally:
    shutil.rmtree(stage, ignore_errors=True)

  print(
    f"\nBuilt & verified {output_dir}: {len(clips_out)} clips (+{added_total} curated Dison, "
    f"{by_trigger['command']} command / {by_trigger['spontaneous']} spontaneous), "
    f"{len(full_qpos)} frames ({len(full_qpos)/50/60:.2f} min), "
    f"Go2MotionLibrary bins={lib.num_bins}, new worst_nf={worst_new_nf*1000:.2f} mm"
  )
  return manifest


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--base-dir", type=Path, default=Path("data/go2_quadmotion_v2"))
  p.add_argument("--output-dir", type=Path, default=Path("data/go2_quadmotion_v3"))
  p.add_argument(
    "--curated-npz-dir",
    type=Path,
    default=Path("data/npz/dison2go2_curated"),
  )
  p.add_argument("--no-mirror", action="store_true")
  args = p.parse_args()
  build_v3(
    args.base_dir,
    args.output_dir,
    args.curated_npz_dir,
    include_mirrors=not args.no_mirror,
  )


if __name__ == "__main__":
  main()
