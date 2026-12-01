"""Publish the static world geometry of a MuJoCo house in Viser."""

import mujoco
import numpy as np
import trimesh
import viser
from mjviser.conversions import group_geoms_by_visual_compat, merge_geoms
from PIL import Image


def _textured_box(model: mujoco.MjModel, geom_id: int, mat_id: int, tex_id: int) -> trimesh.Trimesh:
  """Map a single image onto each face of a MuJoCo box."""
  box = trimesh.creation.box(extents=2 * model.geom_size[geom_id])
  triangles = box.triangles
  uv = np.empty((len(triangles), 3, 2))
  for i, normal in enumerate(box.face_normals):
    axes = np.flatnonzero(np.abs(normal) < 0.5)
    uv[i] = triangles[i][:, axes] / (2 * model.geom_size[geom_id, axes]) + 0.5
  uv *= model.mat_texrepeat[mat_id]

  width, height, channels = (
    int(model.tex_width[tex_id]),
    int(model.tex_height[tex_id]),
    int(model.tex_nchannel[tex_id]),
  )
  offset = int(model.tex_adr[tex_id])
  pixels = model.tex_data[offset : offset + width * height * channels]
  shape = (height, width) if channels == 1 else (height, width, channels)
  image = Image.fromarray(np.flipud(pixels.reshape(shape)))
  material = trimesh.visual.material.PBRMaterial(
    baseColorFactor=model.mat_rgba[mat_id],
    baseColorTexture=image,
    metallicFactor=0.0,
    roughnessFactor=1.0,
  )
  vertices = triangles.reshape(-1, 3)
  return trimesh.Trimesh(
    vertices=vertices,
    faces=np.arange(len(vertices)).reshape(-1, 3),
    visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2), material=material),
    process=False,
  )


def add_house(server: viser.ViserServer, model: mujoco.MjModel) -> None:
  scene = server.scene
  roof = scene.add_frame("/pawmind/house/ceiling", show_axes=False, visible=False)
  opaque: dict[str, list[int]] = {"interior": [], "ceiling": []}
  for geom_id in range(model.ngeom):
    if model.geom_bodyid[geom_id] != 0:
      continue
    geom = model.geom(geom_id)
    part = "ceiling" if geom.name.endswith("_ceiling") else "interior"
    mat_id = int(model.geom_matid[geom_id])
    rgba = geom.rgba if mat_id < 0 else model.mat_rgba[mat_id]
    if rgba[3] == 0:
      continue
    if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
      name = f"/pawmind/house/{part}/{geom.name}"
      if rgba[3] < 1:
        scene.add_box(
          name, dimensions=tuple(2 * geom.size), color=tuple(rgba[:3]),
          opacity=float(rgba[3]), position=geom.pos, wxyz=geom.quat,
          cast_shadow=False,
        )
        continue
      if mat_id >= 0:
        tex_id = int(model.mat_texid[mat_id, mujoco.mjtTextureRole.mjTEXROLE_RGB])
        if tex_id >= 0 and model.tex_height[tex_id] == model.tex_width[tex_id]:
          scene.add_mesh_trimesh(
            name, _textured_box(model, geom_id, mat_id, tex_id),
            position=geom.pos, wxyz=geom.quat, cast_shadow=False,
          )
          continue
    opaque[part].append(geom_id)

  for part, geom_ids in opaque.items():
    for i, ids in enumerate(group_geoms_by_visual_compat(model, geom_ids)):
      scene.add_mesh_trimesh(
        f"/pawmind/house/{part}/mesh_{i}", merge_geoms(model, ids), cast_shadow=False,
      )

  show_roof = server.gui.add_checkbox("显示房屋天花板", initial_value=False)

  @show_roof.on_update
  def _(_) -> None:
    roof.visible = show_roof.value

  center = model.stat.center
  server.initial_camera.look_at = center
  server.initial_camera.position = center + model.stat.extent * np.array([0.65, -1.05, 1.35])
