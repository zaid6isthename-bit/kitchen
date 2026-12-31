#!/usr/bin/env python3
"""
08_bake_and_export_glb.py - M8: Lightmap Baking & Web-Ready GLB Export.

Executes inside Blender 5.3.1 headless mode on `Kitchen_Final_Photorealistic.blend`
WITHOUT modifying or overwriting `Kitchen_Final_Photorealistic.blend` (all export-only
decimation, mesh batching, UVLightmap packing, glTF shader conversion, and GLB export
run strictly on the in-memory session copy; reusable baked PBR textures and the denoised
lightmap atlas are saved cleanly under `assets/textures/baked/`).

Pipeline:
  1. Prepare in-memory export copy (convert any FONT/CURVE to MESH, apply transforms
     and modifiers, ensure UVMap on every exportable mesh, keep Exterior_* & Lights
     active during Cycles lightmap bake for authentic window daylight/shadow bounce).
  2. Decimate high-poly foliage (`PH_Plant_*`) and wicker baskets (`PH_WickerBasket_*`)
     in-memory so exported GLB triangle count stays cleanly <= 120,000 tris.
  3. Batch/join meshes into ~33 clean logical objects (<= 50 draw-call budget) while
     strictly preserving `STATIC_LIGHTMAP_PREFIXES`, transparent glass separation,
     `Floor_` raycast naming, and `lightmapMaterial.js` material classification.
  4. Unwrap `UVMap` (UV0) cleanly per world-space material (`Mat_Marble_Wall`,
     `Mat_Marble_Floor`, `Mat_Countertop_Stone`) and bake `UVLightmap` (UV1,
     `TEXCOORD_1`) into ONE unified disjoint `2048x2048` atlas across all static
     baked batches (`island_margin=0.004`).
  5. Bake Cycles `DIFFUSE` (`DIRECT + INDIRECT`, `COLOR=False`) lightmap inside
     Blender 5.3 Cycles, denoise via Blender Compositor `CompositorNodeDenoise`
     (with `Standard` view transform & calibrated exposure so RGB irradiance is never
     double-tonemapped), and save `assets/textures/baked/kitchen_lightmap.png`.
  6. Bake procedural Cycles shaders (`Mat_Marble_Wall`, `Mat_Marble_Floor`,
     `Mat_Countertop_Stone`, `Mat_Warm_Wood`, `Mat_Cabinet_Ivory`, `Mat_Ceiling_Plaster`,
     `Mat_Hob_Brushed_Steel`, `Mat_Stainless_Steel`, `Mat_Cast_Iron`, `Mat_Sink_Composite`,
     spices, pasta, pothos) inside Blender 5.3 Cycles into `assets/textures/baked/`
     (`2048x2048` / `1024x1024` / `512x512` Albedo, Roughness, Normal — keeping all
     Roughness maps <= 1024x1024 so `io_scene_gltf2` never merges them with the
     `2048x2048` `Occlusion` lightmap into ORM!).
  7. Convert all export materials to glTF-compatible `Principled BSDF` nodes:
     - `Mat_Window_Glass`: `Alpha=0.18`, `Roughness=0.04`, `IOR=1.51`, `BLEND`
     - `Mat_Clear_Glass`: `Alpha=0.25`, `Roughness=0.04`, `IOR=1.50`, `BLEND`
     - `Mat_Washer_Door_Glass`: `Alpha=0.55`, `Roughness=0.03`, `IOR=1.51`, `BLEND`
     - `Mat_Warm_LED_3000K` / `Mat_Downlight_LED_3600K`: `Emission Strength` <= 10.0
     - Wire `kitchen_lightmap.png` via `UVLightmap` into `glTF Material Output -> Occlusion`
       on every lightmapped material (cloning `_NoLM` copies for non-lightmapped meshes).
  8. Remove `Exterior_*`, `LIGHT`, `CAMERA`, and non-exportable objects, export
     `web_walkthrough/assets/kitchen_walkthrough.glb` (`export_yup=True`,
     `export_format='GLB'`, zero external URIs), and inject the full-RGB denoised
     `kitchen_lightmap.png` into the GLB's `occlusionTexture` `bufferView` (so
     Blender's R-only occlusion channel stripping never drops warm/cool GI color).
  9. Validate the final GLB structurally (header, size <= 25 MB, tris <= 120,000,
     `TEXCOORD_1` on all `STATIC_LIGHTMAP_PREFIXES`, zero external URIs, RGB
     occlusion texture intact).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402

try:
    from io_scene_gltf2.blender.com.material_helpers import (
        create_settings_group,
        get_gltf_node_name,
    )
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Blender 5.3 io_scene_gltf2 material_helpers unavailable; run inside Blender 5.3."
    ) from exc


EXPORTABLE_COLLECTIONS = {
    scene_utils.COL_ARCHITECTURE,
    scene_utils.COL_FLOOR_WALLS,
    scene_utils.COL_CEILING_LIGHTING,
    scene_utils.COL_LEFT_CABINETRY,
    scene_utils.COL_RIGHT_CABINETRY,
    scene_utils.COL_APPLIANCES,
    scene_utils.COL_COUNTERTOPS,
    scene_utils.COL_WINDOW_FRAMES,
    scene_utils.COL_DECOR,
}

STATIC_LIGHTMAP_PREFIXES = (
    "Wall_",
    "Floor_",
    "Ceiling_",
    "L_BaseCab",
    "L_SinkCab",
    "L_UpperCab",
    "L_WoodShelf",
    "L_Countertop",
    "R_Base",
    "R_OverFridge",
    "R_Produce",
    "R_UpperCab",
    "R_WoodShelf",
    "R_Countertop",
    "Window_Frame",
    "Window_Sill",
    "Window_RightSash",
    "Window_Transom",
    "Hallway_",
)

STATIC_LIGHTMAP_EXCLUDE_SUBSTRINGS = (
    "Glass",
    "LED",
    "LightStrip",
    "Downlight_Trim",
)

# Additional opaque interior batches that benefit visually from Cycles GI lightmapping
EXTRA_LIGHTMAP_BATCH_NAMES = {
    "LG_Fridge_Batch",
    "LG_Washer_Batch",
    "Dishwasher_Batch",
    "Faber_Chimney_Batch",
}

MAX_GLB_TRIS = 120_000
TARGET_GLB_TRIS = 105_000
MAX_GLB_BYTES = 25 * 1024 * 1024
SOFT_GLB_BYTES = 24 * 1024 * 1024


# ---------------------------------------------------------------------------
# CLI Parsing
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if argv is None:
        raw = sys.argv
        argv = raw[raw.index("--") + 1 :] if "--" in raw else []
    parser = argparse.ArgumentParser(description="M8 Lightmap Bake & GLB Export")
    parser.add_argument(
        "--output",
        default=scene_utils.MASTER_GLB,
        help="Output GLB path (default: web_walkthrough/assets/kitchen_walkthrough.glb)",
    )
    parser.add_argument(
        "--baked-dir",
        default=os.path.join(scene_utils.TEXTURES_DIR, "baked"),
        help="Directory for reusable Cycles-baked PBR & lightmap PNGs.",
    )
    parser.add_argument(
        "--lightmap-res",
        type=int,
        default=2048,
        help="Unified UVLightmap atlas resolution (default: 2048; must stay != 1024 Roughness maps).",
    )
    parser.add_argument(
        "--lightmap-samples",
        type=int,
        default=128,
        help="Cycles samples for unified DIFFUSE lightmap bake (default: 128).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Fast lightmap preview settings (48 samples, 2048px).",
    )
    parser.add_argument(
        "--dry-run-api",
        action="store_true",
        help="Verify Blender 5.3 glTF exporter & Cycles node APIs without modifying or writing files.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Blender 5.3 API Verification Helper
# ---------------------------------------------------------------------------


def verify_blender_53_apis() -> dict[str, object]:
    """Verify glTF exporter kwargs, glTF Material Output node group, and Cycles bake props."""
    op_rna = bpy.ops.export_scene.gltf.get_rna_type()
    valid_props = {p.identifier for p in op_rna.properties}
    required_export_kwargs = {
        "filepath",
        "export_format",
        "export_yup",
        "export_texcoords",
        "export_normals",
        "export_tangents",
        "export_materials",
        "export_image_format",
        "export_image_quality",
        "export_keep_originals",
        "export_cameras",
        "export_lights",
        "export_apply",
    }
    missing_kwargs = sorted(required_export_kwargs - valid_props)
    if missing_kwargs:
        raise RuntimeError(f"Blender glTF exporter missing expected kwargs: {missing_kwargs}")

    bake_props = {p.identifier for p in bpy.context.scene.render.bake.bl_rna.properties}
    if "margin_type" not in bake_props or "use_pass_direct" not in bake_props:
        raise RuntimeError("Unexpected Cycles BakeSettings RNA properties in Blender 5.3.")

    gname = get_gltf_node_name()
    return {
        "blender_version": bpy.app.version_string,
        "gltf_node_name": gname,
        "required_kwargs_verified": len(required_export_kwargs),
    }


# ---------------------------------------------------------------------------
# Export-Copy Preparation, Decimation & Batching (In-Memory Only)
# ---------------------------------------------------------------------------


def _obj_in_exportable_collection(obj: bpy.types.Object) -> bool:
    return any(c.name in EXPORTABLE_COLLECTIONS for c in obj.users_collection)


def _deselect_all() -> None:
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in bpy.context.view_layer.objects:
        o.select_set(False)


def _bake_world_transform_into_mesh(obj: bpy.types.Object) -> None:
    """Apply object matrix_world directly onto mesh vertices so object transform becomes identity."""
    if obj.type != "MESH" or obj.data is None:
        return
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mw = obj.matrix_world.copy()
    if mw != Matrix.Identity(4):
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.transform(bm, matrix=mw, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)


def _apply_all_modifiers(obj: bpy.types.Object) -> None:
    """Evaluate and bake any active modifiers (Bevel, Solidify, etc.) cleanly via depsgraph."""
    if obj.type != "MESH" or len(obj.modifiers) == 0:
        return
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(
        eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
    )
    old_mesh = obj.data
    old_name = old_mesh.name
    obj.modifiers.clear()
    obj.data = new_mesh
    if old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)
    new_mesh.name = old_name


def _ensure_uv0_on_mesh(obj: bpy.types.Object) -> None:
    """Guarantee UVMap exists as UV layer index 0 before joining."""
    if obj.type != "MESH" or obj.data is None:
        return
    me = obj.data
    if len(me.uv_layers) == 0:
        scene_utils.ensure_uv_map(obj, texel_scale=1.0, uv_name="UVMap", overwrite=True, use_world_space=True)
    elif me.uv_layers[0].name != "UVMap":
        existing = me.uv_layers.get("UVMap")
        if existing is not None:
            # Copy UVMap to slot 0 if another name occupies slot 0
            uv0_data = [l.uv.copy() for l in existing.data]
            me.uv_layers[0].name = "_temp_uv0"
            me.uv_layers.remove(existing)
            me.uv_layers[0].name = "UVMap"
            for l, uv in zip(me.uv_layers[0].data, uv0_data):
                l.uv = uv
        else:
            me.uv_layers[0].name = "UVMap"
    # Remove any stray extra UV layers so join() produces clean single UVMap
    while len(me.uv_layers) > 1:
        me.uv_layers.remove(me.uv_layers[-1])


def prepare_export_meshes() -> list[bpy.types.Object]:
    """
    Normalize all exportable meshes (excluding Exterior_*) into world-space unit-scale
    MESH objects with UVMap at index 0. Keeps Exterior_* and LIGHTs intact until
    after Cycles lightmap baking.
    """
    # Ensure scene view_layer is updated and all exportable collections/objects are visible for bake/join
    for col_name in EXPORTABLE_COLLECTIONS:
        col = bpy.data.collections.get(col_name)
        if col is not None:
            col.hide_render = False
            col.hide_viewport = False

    export_objs: list[bpy.types.Object] = []
    for obj in list(bpy.data.objects):
        if obj.name.startswith("Exterior_"):
            continue
        if not _obj_in_exportable_collection(obj):
            continue
        if obj.type in {"LIGHT", "CAMERA"}:
            continue
        obj.hide_set(False)
        obj.hide_viewport = False
        obj.hide_render = False

        if obj.type in {"CURVE", "FONT", "SURFACE"}:
            scene_utils.convert_to_mesh(obj)
        if obj.type != "MESH" or obj.data is None:
            continue

        if obj.data.users > 1:
            obj.data = obj.data.copy()
        _apply_all_modifiers(obj)
        _bake_world_transform_into_mesh(obj)
        _ensure_uv0_on_mesh(obj)
        export_objs.append(obj)

    bpy.context.view_layer.update()
    return export_objs


def _count_triangles(objs: list[bpy.types.Object]) -> int:
    total = 0
    for obj in objs:
        if obj.type == "MESH" and obj.data is not None:
            obj.data.calc_loop_triangles()
            total += len(obj.data.loop_triangles)
    return total


def _apply_decimate_ratio(obj: bpy.types.Object, ratio: float) -> None:
    if obj.type != "MESH" or obj.data is None or ratio >= 0.99:
        return
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mod = obj.modifiers.new(name="GLB_Decimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(0.02, min(1.0, float(ratio)))
    mod.use_collapse_triangulate = True
    _apply_all_modifiers(obj)
    _ensure_uv0_on_mesh(obj)


def decimate_high_poly_assets(export_objs: list[bpy.types.Object]) -> int:
    """
    Decimate high-poly foliage and wicker baskets cleanly in the export copy so total
    scene triangles stay comfortably under the 120,000 GLB triangle budget.
    """
    for obj in export_objs:
        obj.data.calc_loop_triangles()
        tris = len(obj.data.loop_triangles)
        if tris < 800:
            continue
        name = obj.name
        if name.startswith("PH_Plant_LeftFront") or name.startswith("PH_Plant_RightRear"):
            if "leaves" in name.lower() or tris > 4000:
                target = 6800 if tris > 20000 else 1200
                _apply_decimate_ratio(obj, min(0.85, target / tris))
        elif name.startswith("PH_Plant_LeftShelf"):
            if tris > 3000:
                target = 5000 if tris > 15000 else 1200
                _apply_decimate_ratio(obj, min(0.85, target / tris))
        elif name.startswith("PH_Plant_LeftRear"):
            if tris > 2500:
                _apply_decimate_ratio(obj, min(0.85, 2500 / tris))
        elif name.startswith("PH_WickerBasket_"):
            if tris > 3200:
                _apply_decimate_ratio(obj, min(0.85, 3200 / tris))
        elif name.startswith("PH_Apple_") or name.startswith("PH_Potato_"):
            if tris > 1200:
                _apply_decimate_ratio(obj, min(0.85, 900 / tris))

    # Enforce strict target triangle budget (<= 105k so final GLB < 120k with safety margin)
    total_tris = _count_triangles(export_objs)
    if total_tris > TARGET_GLB_TRIS:
        reducible = [
            o for o in export_objs
            if o.name.startswith(("PH_Plant_", "PH_WickerBasket_", "PH_Apple_", "PH_Potato_", "LeftShelf_TrailingPothos"))
            and len(o.data.loop_triangles) > 600
        ]
        reducible_tris = sum(len(o.data.loop_triangles) for o in reducible)
        non_reducible_tris = total_tris - reducible_tris
        allowed_reducible = max(8000, TARGET_GLB_TRIS - non_reducible_tris)
        if reducible_tris > 0 and allowed_reducible < reducible_tris:
            factor = allowed_reducible / reducible_tris
            for o in reducible:
                _apply_decimate_ratio(o, max(0.08, factor * 0.92))
            total_tris = _count_triangles(export_objs)

    print(f"[08_bake_and_export] Post-decimation total triangles: {total_tris:,}")
    return total_tris


def _classify_batch_name(obj_name: str) -> tuple[str, str]:
    """Return (batch_name, target_collection_name) preserving STATIC_LIGHTMAP_PREFIXES & glass separation."""
    n = obj_name
    if n.startswith("Wall_"):
        return "Wall_Interior_Batch", scene_utils.COL_FLOOR_WALLS
    if n.startswith("Floor_"):
        return "Floor_Slab_Batch", scene_utils.COL_FLOOR_WALLS
    if n.startswith("Hallway_"):
        return "Hallway_Vestibule_Batch", scene_utils.COL_FLOOR_WALLS
    if n.startswith("Ceiling_Downlight_Trim_"):
        return "Ceiling_Downlight_Trim_Batch", scene_utils.COL_CEILING_LIGHTING
    if n.startswith("Ceiling_Downlight_Lens_"):
        return "Ceiling_Downlight_Lens_Batch", scene_utils.COL_CEILING_LIGHTING
    if n.startswith("Ceiling_"):
        return "Ceiling_Structure_Batch", scene_utils.COL_CEILING_LIGHTING
    if n in {"L_InShelf_LED", "L_UnderShelf_LED", "R_InShelf_LED", "R_UnderShelf_LED", "Faber_Chimney_LightStrip"} or n.startswith("Faber_Chimney_Spot_"):
        return "LED_Channels_Batch", scene_utils.COL_CEILING_LIGHTING
    if n.startswith("L_BaseCab") or n.startswith("L_SinkCab"):
        return "L_BaseCab_Batch", scene_utils.COL_LEFT_CABINETRY
    if n.startswith("L_UpperCab"):
        return "L_UpperCab_Batch", scene_utils.COL_LEFT_CABINETRY
    if n.startswith("L_WoodShelf"):
        return "L_WoodShelf_Batch", scene_utils.COL_LEFT_CABINETRY
    if n.startswith("L_Countertop"):
        return "L_Countertop_Batch", scene_utils.COL_COUNTERTOPS
    if n.startswith("L_Sink_") or n.startswith("L_Faucet_"):
        return "L_Sink_Faucet_Batch", scene_utils.COL_COUNTERTOPS
    if n.startswith("R_Base"):
        return "R_BaseCab_Batch", scene_utils.COL_RIGHT_CABINETRY
    if n.startswith("R_Produce"):
        return "R_Produce_Batch", scene_utils.COL_RIGHT_CABINETRY
    if n.startswith("R_OverFridge"):
        return "R_OverFridge_Batch", scene_utils.COL_RIGHT_CABINETRY
    if n.startswith("R_UpperCab"):
        return "R_UpperCab_Batch", scene_utils.COL_RIGHT_CABINETRY
    if n.startswith("R_WoodShelf"):
        return "R_WoodShelf_Batch", scene_utils.COL_RIGHT_CABINETRY
    if n.startswith("R_Countertop"):
        return "R_Countertop_Batch", scene_utils.COL_COUNTERTOPS
    if n.startswith("Window_Glass_"):
        return "Window_Glass_Batch", scene_utils.COL_WINDOW_FRAMES
    if n == "Window_Sill":
        return "Window_Sill_Batch", scene_utils.COL_WINDOW_FRAMES
    if n.startswith("Window_"):
        return "Window_Frame_Batch", scene_utils.COL_WINDOW_FRAMES
    if n.startswith("LG_Fridge_"):
        return "LG_Fridge_Batch", scene_utils.COL_APPLIANCES
    if n == "LG_Washer_DoorGlassDome":
        return "LG_Washer_DoorGlassDome", scene_utils.COL_APPLIANCES
    if n.startswith("LG_Washer_"):
        return "LG_Washer_Batch", scene_utils.COL_APPLIANCES
    if n.startswith("Dishwasher_"):
        return "Dishwasher_Batch", scene_utils.COL_APPLIANCES
    if n.startswith("Faber_"):
        return "Faber_Chimney_Batch", scene_utils.COL_APPLIANCES
    if n.startswith("GasHob_"):
        return "GasHob_Batch", scene_utils.COL_APPLIANCES
    if n.startswith("PH_Plant_LeftFront"):
        return "PH_Plant_LeftFront_Batch", scene_utils.COL_DECOR
    if n.startswith("PH_Plant_LeftRear"):
        return "PH_Plant_LeftRear_Batch", scene_utils.COL_DECOR
    if n.startswith("PH_Plant_RightRear"):
        return "PH_Plant_RightRear_Batch", scene_utils.COL_DECOR
    if n.startswith("PH_Plant_LeftShelf") or n == "LeftShelf_TrailingPothos":
        return "PH_Plant_LeftShelf_Batch", scene_utils.COL_DECOR
    if n.startswith("PH_WickerBasket_"):
        return "PH_WickerBasket_Batch", scene_utils.COL_DECOR
    if n.startswith("PH_Apple_") or n.startswith("PH_Potato_"):
        return "PH_Produce_Batch", scene_utils.COL_DECOR
    if n.startswith("PastaJar_Glass_") or n.startswith("SpiceJar_Glass_"):
        return "Counter_Jars_Glass_Batch", scene_utils.COL_DECOR
    return "Counter_Props_Batch", scene_utils.COL_DECOR


def batch_export_meshes(export_objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Join export meshes into <= 35 clean batches while preserving prefixes & material boundaries."""
    groups: dict[str, tuple[str, list[bpy.types.Object]]] = {}
    for obj in export_objs:
        batch_name, col_name = _classify_batch_name(obj.name)
        if batch_name not in groups:
            groups[batch_name] = (col_name, [])
        groups[batch_name][1].append(obj)

    # Remove empty parent Empties from exportable collections (since child transforms are baked)
    for obj in list(bpy.data.objects):
        if obj.type == "EMPTY" and _obj_in_exportable_collection(obj):
            bpy.data.objects.remove(obj, do_unlink=True)

    batched: list[bpy.types.Object] = []
    for batch_name in sorted(groups.keys()):
        col_name, members = groups[batch_name]
        if not members:
            continue
        if len(members) == 1:
            joined = members[0]
            joined.name = batch_name
            joined.data.name = f"{batch_name}_Mesh"
            scene_utils.link_object_to_collection(joined, col_name, exclusive=True)
            batched.append(joined)
            continue

        _deselect_all()
        for m in members:
            m.select_set(True)
        active = members[0]
        bpy.context.view_layer.objects.active = active
        bpy.ops.object.join()

        joined = bpy.context.active_object
        joined.name = batch_name
        joined.data.name = f"{batch_name}_Mesh"
        scene_utils.link_object_to_collection(joined, col_name, exclusive=True)
        batched.append(joined)

    _deselect_all()
    bpy.context.view_layer.update()
    print(f"[08_bake_and_export] Batched into {len(batched)} clean export meshes.")
    return batched


# ---------------------------------------------------------------------------
# UV0 Unwrapping (World-Space Materials) & UV1 (UVLightmap) Atlas Packing
# ---------------------------------------------------------------------------


def _is_static_lightmap_batch(batch_name: str) -> bool:
    if batch_name in EXTRA_LIGHTMAP_BATCH_NAMES:
        return True
    return batch_name.startswith(STATIC_LIGHTMAP_PREFIXES) and not any(
        ex in batch_name for ex in STATIC_LIGHTMAP_EXCLUDE_SUBSTRINGS
    )


def _unwrap_marble_wall_uv0(batched_objs: list[bpy.types.Object]) -> None:
    """
    Assign continuous, upright, non-overlapping planar UV0 regions per wall plane for
    `Mat_Marble_Wall` so coplanar wall runs (`Wall_Left`, `Wall_Right*`, `Wall_Rear*`,
    `Wall_Front*`) never fragment or rotate into mismatched rectangular blocks.
    """
    extra_faces_objs: list[bpy.types.Object] = []
    for obj in batched_objs:
        slot_indices = {
            idx for idx, s in enumerate(obj.material_slots)
            if s.material and s.material.name == "Mat_Marble_Wall"
        }
        if not slot_indices:
            continue
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")

        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False

        has_extra = False
        for f in bm.faces:
            f.select = False
            if f.material_index not in slot_indices:
                continue
            n = f.normal
            c = f.calc_center_median()

            # 1. Left Wall interior (X ~ 0.00, normal +X)
            if n.x > 0.5 and abs(c.x) < 0.05:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.01 + 0.47 * max(0.0, min(1.0, (co.y + 0.15) / 3.10))
                    v = 0.01 + 0.46 * max(0.0, min(1.0, co.z / 2.45))
                    loop[uv_layer].uv = (u, v)
            # 2. Right Wall interior: FridgeAlcove (X=2.22), Column (X=1.95), CookingBay (X=2.10)
            #    (c.y < 2.81 excludes Wall_Rear_RightReturn's window jamb at X=1.95, Y=2.80..2.95)
            elif n.x < -0.5 and c.x > 1.90 and -0.20 <= c.y < 2.81:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.52 + 0.47 * max(0.0, min(1.0, (co.y + 0.15) / 3.10))
                    v = 0.01 + 0.46 * max(0.0, min(1.0, co.z / 2.45))
                    loop[uv_layer].uv = (u, v)
            # 3. Rear Wall interior (Y ~ 2.80, normal -Y)
            elif n.y < -0.5 and 2.75 <= c.y <= 2.85:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.01 + 0.39 * max(0.0, min(1.0, co.x / 2.10))
                    v = 0.51 + 0.46 * max(0.0, min(1.0, co.z / 2.45))
                    loop[uv_layer].uv = (u, v)
            # 4. Front Wall interior (Y ~ 0.00, normal +Y)
            elif n.y > 0.5 and abs(c.y) < 0.05:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.42 + 0.40 * max(0.0, min(1.0, co.x / 2.22))
                    v = 0.51 + 0.46 * max(0.0, min(1.0, co.z / 2.45))
                    loop[uv_layer].uv = (u, v)
            # 5a. Right Column front cheek (Y ~ 0.92, normal -Y)
            elif n.y < -0.5 and 0.88 <= c.y <= 0.96 and 1.92 <= c.x <= 2.25:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.84 + 0.05 * max(0.0, min(1.0, (co.x - 1.95) / 0.27))
                    v = 0.51 + 0.46 * max(0.0, min(1.0, co.z / 2.45))
                    loop[uv_layer].uv = (u, v)
            # 5b. Right Column rear cheek (Y ~ 1.35, normal +Y)
            elif n.y > 0.5 and 1.31 <= c.y <= 1.39 and 1.92 <= c.x <= 2.15:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.90 + 0.04 * max(0.0, min(1.0, (co.x - 1.95) / 0.15))
                    v = 0.51 + 0.46 * max(0.0, min(1.0, co.z / 2.45))
                    loop[uv_layer].uv = (u, v)
            # 6a. Window/Doorway jamb returns (visible reveals)
            elif (
                (abs(n.x) > 0.5 and 0.55 <= c.x <= 1.98 and (c.y > 2.75 or c.y < 0.05))
                or (abs(n.z) > 0.5 and c.y > 2.75 and 0.55 <= c.x <= 1.98 and 0.85 <= c.z <= 2.35)
            ):
                f.select = True
                has_extra = True
            # 6b. Exterior / bottom hidden faces parked safely outside visible regions
            else:
                for loop in f.loops:
                    loop[uv_layer].uv = (0.97, 0.92)

        bm.select_mode = {"FACE"}
        bm.select_flush(False)
        bm.to_mesh(me)
        bm.free()
        me.update()
        if has_extra:
            extra_faces_objs.append(obj)

    if extra_faces_objs:
        _deselect_all()
        bpy.context.tool_settings.mesh_select_mode = (False, False, True)
        for o in extra_faces_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = extra_faces_objs[0]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(85.0),
            island_margin=0.02,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        _deselect_all()
        # Rescale smart-projected jamb faces cleanly into [0.95, 0.99] x [0.51, 0.80]
        for o in extra_faces_objs:
            me = o.data
            bm = bmesh.new()
            bm.from_mesh(me)
            uv_layer = bm.loops.layers.uv.get("UVMap")
            for f in bm.faces:
                if f.select:
                    for loop in f.loops:
                        uv = loop[uv_layer].uv
                        loop[uv_layer].uv = (0.95 + 0.04 * uv.x, 0.51 + 0.29 * uv.y)
            bm.to_mesh(me)
            bm.free()
            me.update()


def _unwrap_marble_floor_uv0(batched_objs: list[bpy.types.Object]) -> None:
    """
    Assign continuous top-down planar UV0 coordinates across `Mat_Marble_Floor`
    (`Floor_Slab` + `Floor_Vestibule`) so 60x60 cm marble floor tiles never split
    or rotate.
    """
    for obj in batched_objs:
        slot_indices = {
            idx for idx, s in enumerate(obj.material_slots)
            if s.material and s.material.name == "Mat_Marble_Floor"
        }
        if not slot_indices:
            continue
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            if f.material_index not in slot_indices:
                continue
            if f.normal.z > 0.5 and abs(f.calc_center_median().z) < 0.05:
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.02 + 0.90 * max(0.0, min(1.0, (co.x + 0.40) / 4.75))
                    v = 0.02 + 0.90 * max(0.0, min(1.0, (co.y + 1.80) / 4.75))
                    loop[uv_layer].uv = (u, v)
            else:
                for loop in f.loops:
                    loop[uv_layer].uv = (0.80, 0.20)
        bm.to_mesh(me)
        bm.free()
        me.update()


def _bisect_wall_corners(batched_objs: list[bpy.types.Object]) -> None:
    """
    Bisect `Wall_Interior_Batch` cleanly at Y=0.000 and Y=2.800 so `Wall_Left` and
    `Wall_Right` interior quads terminate flush at the rear/front wall intersections
    instead of extending behind `Wall_Rear_*` / `Wall_Front_*` where buried texels
    bake to (0,0,0) and bleed dark vertical lines into kitchen corners.
    """
    wall_obj = next((o for o in batched_objs if o.name == "Wall_Interior_Batch"), None)
    if wall_obj is None or wall_obj.type != "MESH":
        return
    me = wall_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for y_cut in (0.000, 2.800):
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-4,
            plane_co=(0.0, y_cut, 0.0),
            plane_no=(0.0, 1.0, 0.0),
            clear_outer=False,
            clear_inner=False,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()


def prepare_world_material_uv0(batched_objs: list[bpy.types.Object]) -> None:
    """
    Unwrap UVMap (UV0) cleanly without seams/fragmentation on multi-surface world-space
    architectural materials (`Mat_Marble_Wall`, `Mat_Marble_Floor`, `Mat_Countertop_Stone`)
    and bake `Mat_Warm_Wood`'s (1.15, 2.25) Mapping scale directly into UVMap.
    """
    _bisect_wall_corners(batched_objs)
    # 1. Bake (1.15, 2.25) Mapping scale into UVMap on faces using Mat_Warm_Wood
    for obj in batched_objs:
        wood_slot_indices = {
            idx for idx, slot in enumerate(obj.material_slots)
            if slot.material and slot.material.name == "Mat_Warm_Wood"
        }
        if not wood_slot_indices:
            continue
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.get("UVMap")
        if uv_layer is not None:
            for face in bm.faces:
                if face.material_index in wood_slot_indices:
                    for loop in face.loops:
                        uv = loop[uv_layer].uv
                        loop[uv_layer].uv = (uv.x * 1.15, uv.y * 2.25)
        bm.to_mesh(me)
        bm.free()
        me.update()

    # 2. Continuous unsplit planar wall & floor UV0 projection
    _unwrap_marble_wall_uv0(batched_objs)
    _unwrap_marble_floor_uv0(batched_objs)

    # 3. Smart UV Project UVMap (UV0) for Mat_Countertop_Stone with high angle_limit (85 deg)
    def smart_uv_for_material(mat_name: str, island_margin: float = 0.004) -> None:
        targets: list[bpy.types.Object] = []
        for obj in batched_objs:
            slot_indices = {
                idx for idx, s in enumerate(obj.material_slots)
                if s.material and s.material.name == mat_name
            }
            if not slot_indices:
                continue
            me = obj.data
            me.uv_layers.active_index = 0
            bm = bmesh.new()
            bm.from_mesh(me)
            for v in bm.verts:
                v.select = False
            for e in bm.edges:
                e.select = False
            has_faces = False
            for f in bm.faces:
                sel = f.material_index in slot_indices
                f.select = sel
                if sel:
                    has_faces = True
            bm.select_mode = {"FACE"}
            bm.select_flush(False)
            bm.to_mesh(me)
            bm.free()
            me.update()
            if has_faces:
                targets.append(obj)

        if not targets:
            return
        _deselect_all()
        bpy.context.tool_settings.mesh_select_mode = (False, False, True)
        for o in targets:
            o.select_set(True)
        bpy.context.view_layer.objects.active = targets[0]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(85.0),
            island_margin=island_margin,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        _deselect_all()

    smart_uv_for_material("Mat_Countertop_Stone", island_margin=0.004)


def _is_hidden_exterior_face(obj_name: str, f: bmesh.types.BMFace) -> bool:
    """Return True for unseen exterior/wall-flush back faces so they don't waste lightmap UV space or bleed (0,0,0) into visible islands."""
    n = f.normal
    c = f.calc_center_median()
    if obj_name == "Wall_Interior_Batch":
        if (n.z < -0.5 and c.z < 0.01) or (n.z > 0.5 and c.z > 2.64):
            return True
        if (n.x < -0.5 and c.x < -0.10) or (n.x > 0.5 and c.x > 2.20) or (n.y > 0.5 and c.y > 2.90):
            return True
    elif obj_name == "Floor_Slab_Batch":
        if n.z < 0.5:
            return True
    elif obj_name == "Ceiling_Structure_Batch":
        if n.z > 0.5 and c.z > 2.70:
            return True
    elif obj_name == "Hallway_Vestibule_Batch":
        if (n.z < -0.5 and c.z < 0.01) or (n.z > 0.5 and c.z > 2.75):
            return True
        if (n.x < -0.5 and c.x < -0.50) or (n.x > 0.5 and c.x > 2.60) or (n.y < -0.5 and c.y < -1.85):
            return True
        if n.y > 0.5 and abs(c.y + 0.150) < 0.005 and 0.50 <= c.x <= 1.65:
            return True
    elif obj_name.startswith("L_"):
        if (n.x < -0.5 and c.x < 0.01) or (n.y > 0.5 and c.y > 2.79):
            return True
    elif obj_name.startswith("R_"):
        if (n.x > 0.5 and c.x > 2.09) or (n.y > 0.5 and c.y > 2.79):
            return True
    return False


def pack_unified_uv_lightmap(batched_objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """
    Create `UVLightmap` (index 1 -> TEXCOORD_1) on all static baked batches and pack
    visible faces into [0.005, 0.955] with angle_limit=55 deg and margin 0.0025, while
    parking hidden exterior/wall-flush back faces safely at (0.985, 0.985).
    """
    lm_objs = [o for o in batched_objs if _is_static_lightmap_batch(o.name)]
    for obj in lm_objs:
        me = obj.data
        uv_lm = me.uv_layers.get("UVLightmap")
        if uv_lm is None:
            uv_lm = me.uv_layers.new(name="UVLightmap")
        me.uv_layers.active = uv_lm
        # Clear selection before entering Face-mode Edit Mode
        bm = bmesh.new()
        bm.from_mesh(me)
        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False
        bm.to_mesh(me)
        bm.free()
        me.update()

    _deselect_all()
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    for obj in lm_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = lm_objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")

    for obj in lm_objs:
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.get("UVLightmap")
        for f in bm.faces:
            hidden = _is_hidden_exterior_face(obj.name, f)
            f.select_set(not hidden)
            if hidden and uv_layer is not None:
                for loop in f.loops:
                    loop[uv_layer].uv = (0.985, 0.985)
        bmesh.update_edit_mesh(obj.data)

    bpy.ops.uv.smart_project(
        angle_limit=math.radians(55.0),
        island_margin=0.0025,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=True,
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    _deselect_all()

    # Scale visible islands into [0.005, 0.955] so parked exterior faces at 0.985 stay isolated
    for obj in lm_objs:
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.get("UVLightmap")
        if uv_layer is not None:
            for f in bm.faces:
                if not _is_hidden_exterior_face(obj.name, f):
                    for loop in f.loops:
                        uv = loop[uv_layer].uv
                        loop[uv_layer].uv = (0.005 + 0.950 * uv.x, 0.005 + 0.950 * uv.y)
        bm.to_mesh(me)
        bm.free()
        me.update()

    # Keep UVMap (index 0) active for rendering, UVLightmap at index 1
    for obj in lm_objs:
        obj.data.uv_layers.active_index = 0
        obj.data.uv_layers["UVMap"].active_render = True

    print(f"[08_bake_and_export] Packed unified UVLightmap (TEXCOORD_1) across {len(lm_objs)} static batches.")
    return lm_objs


# ---------------------------------------------------------------------------
# Cycles Lightmap Baking & Blender Compositor Denoise
# ---------------------------------------------------------------------------


def _configure_cycles_for_bake(samples: int, margin: int = 16, use_clear: bool = True) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.010
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    bake = scene.render.bake
    bake.target = "IMAGE_TEXTURES"
    bake.margin = int(margin)
    bake.margin_type = "EXTEND"
    bake.use_clear = bool(use_clear)


def _denoise_image_in_compositor(raw_img: bpy.types.Image, out_png_path: str, exposure: float = 0.15) -> bpy.types.Image:
    """
    Denoise `raw_img` via Blender 5.3's Compositor `CompositorNodeDenoise` inside an
    isolated temporary scene with `Standard` view transform and calibrated neutral-bright
    exposure (`+0.15` EV so Three.js `AgXToneMapping` never double-darkens ivory/walls).
    """
    w, h = raw_img.size[0], raw_img.size[1]
    prev_scene = bpy.context.window.scene if bpy.context.window else bpy.context.scene

    den_scene = bpy.data.scenes.new("_LM_Denoise_Scene")
    den_scene.render.engine = "CYCLES"
    den_scene.cycles.device = "CPU"
    den_scene.cycles.samples = 1
    den_scene.render.resolution_x = w
    den_scene.render.resolution_y = h
    den_scene.render.resolution_percentage = 100
    den_scene.render.filepath = out_png_path
    den_scene.render.image_settings.file_format = "PNG"
    den_scene.render.image_settings.color_mode = "RGB"
    den_scene.render.image_settings.color_depth = "8"
    den_scene.render.image_settings.compression = 85

    # Standard sRGB output with calibrated exposure (Three.js applies AgX at runtime)
    den_scene.view_settings.view_transform = "Standard"
    den_scene.view_settings.look = "None"
    den_scene.view_settings.exposure = float(exposure)
    den_scene.view_settings.gamma = 1.0

    # Dummy camera so bpy.ops.render.render runs cleanly
    cam_data = bpy.data.cameras.new("_LM_Denoise_Cam")
    cam_obj = bpy.data.objects.new("_LM_Denoise_Cam", cam_data)
    den_scene.collection.objects.link(cam_obj)
    den_scene.camera = cam_obj

    nt = bpy.data.node_groups.new("_LM_Denoise_CompTree", "CompositorNodeTree")
    den_scene.compositing_node_group = nt
    nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    n_img = nt.nodes.new("CompositorNodeImage")
    n_img.image = raw_img
    n_den = nt.nodes.new("CompositorNodeDenoise")
    n_bilat = nt.nodes.new("CompositorNodeBilateralblur")
    n_bilat.inputs["Size"].default_value = 2
    n_bilat.inputs["Threshold"].default_value = 0.14
    n_out = nt.nodes.new("NodeGroupOutput")
    nt.links.new(n_img.outputs["Image"], n_den.inputs["Image"])
    nt.links.new(n_den.outputs["Image"], n_bilat.inputs["Image"])
    nt.links.new(n_den.outputs["Image"], n_bilat.inputs["Determinator"])
    nt.links.new(n_bilat.outputs["Image"], n_out.inputs["Image"])

    if bpy.context.window:
        bpy.context.window.scene = den_scene
    with bpy.context.temp_override(scene=den_scene):
        bpy.ops.render.render(write_still=True)
    if bpy.context.window:
        bpy.context.window.scene = prev_scene

    bpy.data.scenes.remove(den_scene)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    bpy.data.node_groups.remove(nt)

    if not os.path.isfile(out_png_path):
        raise RuntimeError(f"Compositor denoise failed to write {out_png_path}")

    denoised_img = bpy.data.images.load(out_png_path, check_existing=False)
    denoised_img.name = "kitchen_lightmap.png"
    denoised_img.colorspace_settings.name = "sRGB"
    denoised_img.pack()
    return denoised_img


def bake_unified_cycles_lightmap(
    lm_objs: list[bpy.types.Object],
    baked_dir: str,
    res: int,
    samples: int,
) -> bpy.types.Image:
    """
    Bake Cycles DIFFUSE (DIRECT + INDIRECT, COLOR=False) onto `UVLightmap` across all
    static objects into a single float image (`use_clear=True`, `margin=16`, `EXTEND`)
    so island edges extend cleanly without brown/grey gutter smears, then denoise.
    """
    os.makedirs(baked_dir, exist_ok=True)
    raw_img = bpy.data.images.new("kitchen_lightmap_raw", width=res, height=res, alpha=False, float_buffer=True)
    raw_img.colorspace_settings.name = "Linear Rec.709"

    # Insert temporary active unlinked Image Texture node on every material used by lm_objs
    used_mats: set[bpy.types.Material] = set()
    for obj in lm_objs:
        for slot in obj.material_slots:
            if slot.material is not None:
                used_mats.add(slot.material)

    temp_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node | None]] = []
    for mat in used_mats:
        nt = scene_utils.enable_material_nodes(mat)
        prev_active = nt.nodes.active
        for n in nt.nodes:
            n.select = False
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = "__TEMP_LM_BAKE_TARGET"
        tex.image = raw_img
        tex.select = True
        nt.nodes.active = tex
        temp_nodes.append((nt, tex, prev_active))

    _configure_cycles_for_bake(samples=samples, margin=16, use_clear=True)
    scene = bpy.context.scene
    scene.render.bake.use_pass_direct = True
    scene.render.bake.use_pass_indirect = True
    scene.render.bake.use_pass_color = False

    _deselect_all()
    for obj in lm_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = lm_objs[0]

    print(f"[08_bake_and_export] Baking unified Cycles DIFFUSE lightmap ({res}x{res}, {samples} samples)...")
    bpy.ops.object.bake(
        type="DIFFUSE",
        pass_filter={"DIRECT", "INDIRECT"},
        uv_layer="UVLightmap",
        use_clear=True,
        margin=16,
        margin_type="EXTEND",
    )
    _deselect_all()

    # Remove temporary bake target nodes
    for nt, tex, prev_active in temp_nodes:
        nt.nodes.remove(tex)
        if prev_active is not None and prev_active.name in nt.nodes:
            nt.nodes.active = prev_active

    out_lm_path = os.path.join(baked_dir, "kitchen_lightmap.png")
    denoised_img = _denoise_image_in_compositor(raw_img, out_lm_path, exposure=0.15)
    bpy.data.images.remove(raw_img, do_unlink=True)
    print(f"[08_bake_and_export] Saved denoised lightmap: {out_lm_path}")
    return denoised_img


# ---------------------------------------------------------------------------
# Procedural-to-Image PBR Material Baking (Cycles EMIT & NORMAL)
# ---------------------------------------------------------------------------


def _save_baked_image(img: bpy.types.Image, filepath: str, colorspace: str) -> bpy.types.Image:
    img.filepath_raw = filepath
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img, do_unlink=True)
    loaded = bpy.data.images.load(filepath, check_existing=False)
    loaded.name = os.path.basename(filepath)
    loaded.colorspace_settings.name = colorspace
    loaded.pack()
    return loaded


def _bake_socket_via_emit(
    objs: list[bpy.types.Object],
    mat: bpy.types.Material,
    socket_name: str,
    out_path: str,
    res: int,
    colorspace: str,
    uv_layer_name: str = "UVMap",
) -> bpy.types.Image | None:
    """
    Bake a Principled BSDF input socket (Base Color, Roughness, etc.) cleanly via
    Cycles `EMIT` pass at 1 sample (noise-free, exact, works even on metals).
    """
    nt = scene_utils.enable_material_nodes(mat)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if bsdf is None or out_node is None:
        return None
    sock = bsdf.inputs.get(socket_name)
    if sock is None:
        return None

    img = bpy.data.images.new(os.path.basename(out_path) + "_tmp", width=res, height=res, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace

    # Save existing Surface link
    surf_in = out_node.inputs["Surface"]
    orig_surf_link = surf_in.links[0].from_socket if surf_in.is_linked else None

    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.inputs["Strength"].default_value = 1.0
    if sock.is_linked:
        nt.links.new(sock.links[0].from_socket, emit_node.inputs["Color"])
    else:
        val = sock.default_value
        if isinstance(val, (int, float)):
            emit_node.inputs["Color"].default_value = (float(val), float(val), float(val), 1.0)
        else:
            emit_node.inputs["Color"].default_value = tuple(val)[:4]
    nt.links.new(emit_node.outputs["Emission"], surf_in)

    # Isolate active node so sibling material slots on the same mesh cannot overwrite this image
    isolated_other: list[tuple[bpy.types.NodeTree, bpy.types.Node | None]] = []
    for o in objs:
        for s in o.material_slots:
            if s.material is not None and s.material != mat and s.material.node_tree is not None:
                ont = s.material.node_tree
                isolated_other.append((ont, ont.nodes.active))
                ont.nodes.active = None
                for n in ont.nodes:
                    n.select = False

    for n in nt.nodes:
        n.select = False
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    tex_node.select = True
    nt.nodes.active = tex_node

    _configure_cycles_for_bake(samples=1)
    _deselect_all()
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.bake(
        type="EMIT",
        uv_layer=uv_layer_name,
        use_clear=True,
        margin=4,
        margin_type="EXTEND",
    )
    _deselect_all()

    # Restore original surface link & sibling material active nodes
    nt.nodes.remove(tex_node)
    nt.nodes.remove(emit_node)
    if orig_surf_link is not None:
        nt.links.new(orig_surf_link, surf_in)
    for ont, prev_act in isolated_other:
        if prev_act is not None and prev_act.name in ont.nodes:
            ont.nodes.active = prev_act

    return _save_baked_image(img, out_path, colorspace=colorspace)


def _bake_normal_map(
    objs: list[bpy.types.Object],
    mat: bpy.types.Material,
    out_path: str,
    res: int,
    uv_layer_name: str = "UVMap",
) -> bpy.types.Image | None:
    """Bake tangent-space Normal map for `mat` in Cycles."""
    nt = scene_utils.enable_material_nodes(mat)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or not bsdf.inputs["Normal"].is_linked:
        return None

    img = bpy.data.images.new(os.path.basename(out_path) + "_tmp", width=res, height=res, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"

    isolated_other: list[tuple[bpy.types.NodeTree, bpy.types.Node | None]] = []
    for o in objs:
        for s in o.material_slots:
            if s.material is not None and s.material != mat and s.material.node_tree is not None:
                ont = s.material.node_tree
                isolated_other.append((ont, ont.nodes.active))
                ont.nodes.active = None
                for n in ont.nodes:
                    n.select = False

    for n in nt.nodes:
        n.select = False
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    tex_node.select = True
    nt.nodes.active = tex_node

    _configure_cycles_for_bake(samples=1)
    scene = bpy.context.scene
    scene.render.bake.normal_space = "TANGENT"
    _deselect_all()
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.bake(
        type="NORMAL",
        normal_space="TANGENT",
        uv_layer=uv_layer_name,
        use_clear=True,
        margin=4,
        margin_type="EXTEND",
    )
    _deselect_all()
    nt.nodes.remove(tex_node)
    for ont, prev_act in isolated_other:
        if prev_act is not None and prev_act.name in ont.nodes:
            ont.nodes.active = prev_act
    return _save_baked_image(img, out_path, colorspace="Non-Color")


def _create_temp_calib_plane(size_m: float, mat: bpy.types.Material) -> bpy.types.Object:
    """Create a temporary horizontal XY plane with [0..1] UVMap for tileable shader baking."""
    bm = bmesh.new()
    v0 = bm.verts.new((0.0, 0.0, 0.0))
    v1 = bm.verts.new((size_m, 0.0, 0.0))
    v2 = bm.verts.new((size_m, size_m, 0.0))
    v3 = bm.verts.new((0.0, size_m, 0.0))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv
    me = bpy.data.meshes.new("_BakeCalibPlane_Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("_BakeCalibPlane", me)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _rebuild_material_as_gltf_pbr(
    mat: bpy.types.Material,
    base_color_val: tuple[float, float, float, float],
    metallic_val: float,
    roughness_val: float,
    specular_ior: float,
    coat_weight: float,
    coat_roughness: float,
    ior: float,
    albedo_img: bpy.types.Image | None = None,
    rough_img: bpy.types.Image | None = None,
    normal_img: bpy.types.Image | None = None,
    normal_strength: float = 1.0,
) -> None:
    """Replace procedural node chains with clean glTF-compatible Principled BSDF image links."""
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=True)
    scene_utils.set_bsdf_inputs(
        bsdf,
        **{
            "Base Color": base_color_val,
            "Metallic": metallic_val,
            "Roughness": roughness_val,
            "Specular IOR Level": specular_ior,
            "Coat Weight": coat_weight,
            "Coat Roughness": coat_roughness,
            "IOR": ior,
            "Alpha": 1.0,
        },
    )

    uv0 = nt.nodes.new("ShaderNodeUVMap")
    uv0.location = (-720, 0)
    uv0.uv_map = "UVMap"

    if albedo_img is not None:
        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.location = (-420, 260)
        t_alb.image = albedo_img
        nt.links.new(uv0.outputs["UV"], t_alb.inputs["Vector"])
        nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_img is not None:
        t_rgh = nt.nodes.new("ShaderNodeTexImage")
        t_rgh.location = (-420, -20)
        t_rgh.image = rough_img
        nt.links.new(uv0.outputs["UV"], t_rgh.inputs["Vector"])
        nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        t_nor = nt.nodes.new("ShaderNodeTexImage")
        t_nor.location = (-420, -300)
        t_nor.image = normal_img
        nt.links.new(uv0.outputs["UV"], t_nor.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-160, -300)
        nmap.space = "TANGENT"
        nmap.uv_map = "UVMap"
        nmap.inputs["Strength"].default_value = float(normal_strength)
        nt.links.new(t_nor.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def _read_bsdf_scalars(mat: bpy.types.Material) -> dict[str, object]:
    nt = scene_utils.enable_material_nodes(mat)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return {
            "base_color": (0.8, 0.8, 0.8, 1.0),
            "metallic": 0.0,
            "roughness": 0.4,
            "specular": 0.5,
            "coat_weight": 0.0,
            "coat_roughness": 0.03,
            "ior": 1.45,
        }
    return {
        "base_color": tuple(bsdf.inputs["Base Color"].default_value)[:4],
        "metallic": float(bsdf.inputs["Metallic"].default_value),
        "roughness": float(bsdf.inputs["Roughness"].default_value),
        "specular": float(bsdf.inputs["Specular IOR Level"].default_value),
        "coat_weight": float(bsdf.inputs["Coat Weight"].default_value),
        "coat_roughness": float(bsdf.inputs["Coat Roughness"].default_value),
        "ior": float(bsdf.inputs["IOR"].default_value),
    }


def bake_all_procedural_materials(batched_objs: list[bpy.types.Object], baked_dir: str) -> None:
    """
    Bake all procedural Cycles materials to PNG PBR textures under `assets/textures/baked/`
    and rebuild them with glTF-compatible `Principled BSDF` image nodes.
    Note: All Roughness maps are baked at <= 1024x1024 so `io_scene_gltf2` never merges
    them with the 2048x2048 `kitchen_lightmap.png` `Occlusion` map into ORM.
    """
    os.makedirs(baked_dir, exist_ok=True)

    def objs_with_mat(mname: str) -> list[bpy.types.Object]:
        return [
            o for o in batched_objs
            if any(s.material and s.material.name == mname for s in o.material_slots)
        ]

    # 1. World-space architectural materials (2048 Albedo/Normal, 1024 Roughness)
    world_bake_specs = [
        ("Mat_Marble_Wall", "marble_wall", 2048, 1024, 2048, True),
        ("Mat_Marble_Floor", "marble_floor", 2048, 1024, 2048, True),
        ("Mat_Countertop_Stone", "countertop_stone", 2048, 1024, 0, False),
    ]
    for mname, prefix, alb_res, rgh_res, nor_res, bake_nor in world_bake_specs:
        mat = bpy.data.materials.get(mname)
        targets = objs_with_mat(mname)
        if mat is None or not targets:
            continue
        sc = _read_bsdf_scalars(mat)
        alb_img = _bake_socket_via_emit(
            targets, mat, "Base Color", os.path.join(baked_dir, f"{prefix}_albedo.png"), alb_res, "sRGB"
        )
        rgh_img = _bake_socket_via_emit(
            targets, mat, "Roughness", os.path.join(baked_dir, f"{prefix}_roughness.png"), rgh_res, "Non-Color"
        )
        nor_img = (
            _bake_normal_map(targets, mat, os.path.join(baked_dir, f"{prefix}_normal.png"), nor_res)
            if bake_nor and nor_res > 0
            else None
        )
        _rebuild_material_as_gltf_pbr(
            mat,
            base_color_val=sc["base_color"],
            metallic_val=0.02 if mname == "Mat_Countertop_Stone" else sc["metallic"],
            roughness_val=sc["roughness"],
            specular_ior=sc["specular"],
            coat_weight=sc["coat_weight"],
            coat_roughness=sc["coat_roughness"],
            ior=sc["ior"],
            albedo_img=alb_img,
            rough_img=rgh_img,
            normal_img=nor_img,
        )

    # 2. Mat_Warm_Wood (bake calibrated HSV albedo + [0.26..0.38] roughness + normal on 1x1 UV plane)
    wood_mat = bpy.data.materials.get("Mat_Warm_Wood")
    if wood_mat is not None:
        sc = _read_bsdf_scalars(wood_mat)
        nt = scene_utils.enable_material_nodes(wood_mat)
        # Temporarily set Mapping Scale to (1,1,1) for tileable 1:1 plane bake (UV already scaled!)
        saved_scales = []
        for n in nt.nodes:
            if n.type == "MAPPING":
                saved_scales.append((n, tuple(n.inputs["Scale"].default_value)))
                n.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
        plane = _create_temp_calib_plane(1.0, wood_mat)
        alb_img = _bake_socket_via_emit(
            [plane], wood_mat, "Base Color", os.path.join(baked_dir, "warm_wood_albedo.png"), 1024, "sRGB"
        )
        rgh_img = _bake_socket_via_emit(
            [plane], wood_mat, "Roughness", os.path.join(baked_dir, "warm_wood_roughness.png"), 512, "Non-Color"
        )
        nor_img = _bake_normal_map(
            [plane], wood_mat, os.path.join(baked_dir, "warm_wood_normal.png"), 1024
        )
        bpy.data.objects.remove(plane, do_unlink=True)
        _rebuild_material_as_gltf_pbr(
            wood_mat,
            base_color_val=sc["base_color"],
            metallic_val=sc["metallic"],
            roughness_val=sc["roughness"],
            specular_ior=sc["specular"],
            coat_weight=sc["coat_weight"],
            coat_roughness=sc["coat_roughness"],
            ior=sc["ior"],
            albedo_img=alb_img,
            rough_img=rgh_img,
            normal_img=nor_img,
            normal_strength=0.45,
        )

    # 3. Tileable procedural surface materials (Roughness <= 1024 + Normal + optional Albedo)
    tileable_specs = [
        # (mat_name, prefix, plane_m, alb_res, rgh_res, nor_res)
        ("Mat_Cabinet_Ivory", "cabinet_ivory", 1.0, 0, 0, 512),
        ("Mat_Ceiling_Plaster", "ceiling_plaster", 1.0, 0, 0, 512),
        ("Mat_Hob_Brushed_Steel", "hob_brushed_steel", 1.0, 0, 1024, 1024),
        ("Mat_Stainless_Steel", "stainless_steel", 1.0, 0, 1024, 1024),
        ("Mat_Cast_Iron", "cast_iron", 0.5, 0, 512, 512),
        ("Mat_Sink_Composite", "sink_composite", 0.5, 0, 512, 512),
        ("Mat_Pasta_Fusilli", "pasta_fusilli", 0.12, 512, 512, 512),
        ("Mat_Spice_Paprika", "spice_paprika", 0.10, 512, 512, 512),
        ("Mat_Spice_Turmeric", "spice_turmeric", 0.10, 512, 512, 512),
        ("Mat_Spice_Oregano", "spice_oregano", 0.10, 512, 512, 512),
        ("Mat_Spice_Peppercorns", "spice_peppercorns", 0.10, 512, 512, 512),
        ("Mat_Spice_SeaSalt", "spice_seasalt", 0.10, 512, 512, 512),
        ("Mat_Pothos_Leaf", "pothos_leaf", 0.20, 512, 512, 512),
        ("Mat_Pothos_Stem", "pothos_stem", 0.20, 512, 512, 512),
    ]
    for mname, prefix, plane_m, alb_res, rgh_res, nor_res in tileable_specs:
        mat = bpy.data.materials.get(mname)
        if mat is None:
            continue
        sc = _read_bsdf_scalars(mat)
        plane = _create_temp_calib_plane(plane_m, mat)
        alb_img = (
            _bake_socket_via_emit([plane], mat, "Base Color", os.path.join(baked_dir, f"{prefix}_albedo.png"), alb_res, "sRGB")
            if alb_res > 0 else None
        )
        rgh_img = (
            _bake_socket_via_emit([plane], mat, "Roughness", os.path.join(baked_dir, f"{prefix}_roughness.png"), rgh_res, "Non-Color")
            if rgh_res > 0 else None
        )
        nor_img = (
            _bake_normal_map([plane], mat, os.path.join(baked_dir, f"{prefix}_normal.png"), nor_res)
            if nor_res > 0 else None
        )
        bpy.data.objects.remove(plane, do_unlink=True)
        _rebuild_material_as_gltf_pbr(
            mat,
            base_color_val=sc["base_color"],
            metallic_val=sc["metallic"],
            roughness_val=sc["roughness"],
            specular_ior=sc["specular"],
            coat_weight=sc["coat_weight"],
            coat_roughness=sc["coat_roughness"],
            ior=sc["ior"],
            albedo_img=alb_img,
            rough_img=rgh_img,
            normal_img=nor_img,
        )

    print(f"[08_bake_and_export] Baked procedural PBR maps into: {baked_dir}")


# ---------------------------------------------------------------------------
# Glass, Emissive & Lightmap Occlusion Node Setup
# ---------------------------------------------------------------------------


def convert_glass_and_emissive_for_gltf() -> None:
    """Convert Cycles architectural glass and high-intensity LED shaders into glTF-ready PBR."""
    # Glass conversions (single Principled BSDF, BLEND, Transmission Weight = 0.0)
    glass_specs = {
        "Mat_Window_Glass": ((0.93, 0.96, 0.98, 1.0), 0.04, 1.51, 0.18, 0.0),
        "Mat_Clear_Glass": ((0.95, 0.97, 0.98, 1.0), 0.04, 1.50, 0.25, 0.0),
        "Mat_Washer_Door_Glass": ((0.04, 0.05, 0.06, 1.0), 0.03, 1.51, 0.55, 0.75),
    }
    for mname, (col, rgh, ior, alpha, coat) in glass_specs.items():
        mat = bpy.data.materials.get(mname)
        if mat is None:
            continue
        scene_utils.create_principled_material(
            mname,
            base_color=col,
            metallic=0.0,
            roughness=rgh,
            specular_ior_level=0.55,
            coat_weight=coat,
            coat_roughness=0.02,
            transmission_weight=0.0,
            ior=ior,
            alpha=alpha,
            clear_nodes=True,
        )
        mat.blend_method = "BLEND"

    # Emissive conversions (calibrated <= 10.0 for KHR_materials_emissive_strength)
    emissive_caps = {
        "Mat_Warm_LED_3000K": ((1.0, 0.85, 0.65, 1.0), (1.0, 0.72, 0.40, 1.0), 4.5),
        "Mat_Downlight_LED_3600K": ((1.0, 0.94, 0.86, 1.0), (1.0, 0.90, 0.76, 1.0), 5.5),
    }
    for mname, (bcol, ecol, estr) in emissive_caps.items():
        mat = bpy.data.materials.get(mname)
        if mat is None:
            continue
        scene_utils.create_principled_material(
            mname,
            base_color=bcol,
            metallic=0.0,
            roughness=0.20,
            emission_color=ecol,
            emission_strength=estr,
            clear_nodes=True,
        )


def wire_lightmap_occlusion_nodes(
    batched_objs: list[bpy.types.Object],
    lm_objs: list[bpy.types.Object],
    lightmap_img: bpy.types.Image,
) -> int:
    """
    Wire `kitchen_lightmap.png` via `UVLightmap` into `glTF Material Output -> Occlusion`
    on every material used by `lm_objs`. If any material is shared with a non-lightmapped
    mesh (e.g., foliage or glass), clone a `_NoLM` copy for the non-lightmapped mesh so
    Three.js never applies lightmap UVs onto meshes without `TEXCOORD_1`.
    """
    lm_obj_set = {o.name for o in lm_objs}
    lm_mats: set[bpy.types.Material] = set()
    for obj in lm_objs:
        for slot in obj.material_slots:
            if slot.material is not None:
                lm_mats.add(slot.material)

    # Isolate any material shared between lightmapped and non-lightmapped batches
    nolm_clones: dict[str, bpy.types.Material] = {}
    for obj in batched_objs:
        if obj.name in lm_obj_set:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat not in lm_mats:
                continue
            if mat.name not in nolm_clones:
                clone = mat.copy()
                clone.name = f"{mat.name}_NoLM"
                nolm_clones[mat.name] = clone
            slot.material = nolm_clones[mat.name]

    gname = get_gltf_node_name()
    grp = bpy.data.node_groups.get(gname) or create_settings_group(gname)

    wired = 0
    for mat in lm_mats:
        if mat.name in {"Mat_Window_Glass", "Mat_Clear_Glass", "Mat_Washer_Door_Glass", "Mat_Warm_LED_3000K", "Mat_Downlight_LED_3600K"}:
            continue
        nt = scene_utils.enable_material_nodes(mat)
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.location = (-520, -560)
        uv_node.uv_map = "UVLightmap"

        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.location = (-260, -560)
        tex_node.image = lightmap_img

        gnode = nt.nodes.new("ShaderNodeGroup")
        gnode.location = (60, -560)
        gnode.node_tree = grp

        nt.links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])
        nt.links.new(tex_node.outputs["Color"], gnode.inputs["Occlusion"])
        wired += 1

    print(f"[08_bake_and_export] Wired UVLightmap -> glTF Material Output Occlusion on {wired} materials.")
    return wired


# ---------------------------------------------------------------------------
# GLB Export, Full-RGB Lightmap Injection & Structural Validation
# ---------------------------------------------------------------------------


def _cleanup_non_export_objects(keep_objs: list[bpy.types.Object]) -> None:
    keep_names = {o.name for o in keep_objs}
    for obj in list(bpy.data.objects):
        if obj.name not in keep_names:
            bpy.data.objects.remove(obj, do_unlink=True)


def _export_glb_file(output_path: str, image_format: str = "AUTO", jpeg_quality: int = 88) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=output_path,
        export_format="GLB",
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_image_format=image_format,
        export_jpeg_quality=int(jpeg_quality),
        export_image_quality=int(jpeg_quality),
        export_keep_originals=False,
        export_cameras=False,
        export_lights=False,
        export_apply=True,
    )


def _inject_rgb_lightmap_into_glb(glb_path: str, lm_png_path: str) -> None:
    """
    Blender's `io_scene_gltf2` copies only channel R when encoding `Occlusion` maps
    unless packed in ORM. Replace the occlusion image's bufferView bytes inside `glb_path`
    with the genuine full-RGB denoised `kitchen_lightmap.png` bytes so Three.js receives
    complete warm/cool RGB Cycles GI irradiance.
    """
    with open(lm_png_path, "rb") as fh:
        lm_bytes = fh.read()

    with open(glb_path, "rb") as fh:
        raw = fh.read()

    magic, version, _total_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise RuntimeError(f"Invalid GLB header in {glb_path}")

    pos = 12
    json_bytes = None
    bin_bytes = None
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack("<II", raw[pos : pos + 8])
        cdata = raw[pos + 8 : pos + 8 + clen]
        pos += 8 + clen
        if ctype == 0x4E4F534A:  # JSON
            json_bytes = cdata
        elif ctype == 0x004E4942:  # BIN
            bin_bytes = cdata

    if json_bytes is None or bin_bytes is None:
        raise RuntimeError("GLB missing JSON or BIN chunk.")

    gltf = json.loads(json_bytes.decode("utf-8").rstrip("\x00 "))
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    buffer_views = gltf.get("bufferViews", [])

    # Collect image indices referenced by occlusionTexture
    occ_img_indices: set[int] = set()
    mr_img_indices: set[int] = set()
    for mat in gltf.get("materials", []):
        occ = mat.get("occlusionTexture")
        if occ and "index" in occ:
            tex = textures[occ["index"]]
            if "source" in tex:
                occ_img_indices.add(tex["source"])
        mr = mat.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture")
        if mr and "index" in mr:
            tex = textures[mr["index"]]
            if "source" in tex:
                mr_img_indices.add(tex["source"])

    if not occ_img_indices:
        raise RuntimeError("Exported GLB contains no occlusionTexture references.")
    overlap = occ_img_indices & mr_img_indices
    if overlap:
        raise RuntimeError(
            f"occlusionTexture shares image(s) {overlap} with metallicRoughnessTexture; "
            f"lightmap resolution must differ from Roughness map resolutions."
        )

    target_bvs = {images[idx]["bufferView"] for idx in occ_img_indices if "bufferView" in images[idx]}
    for idx in occ_img_indices:
        images[idx]["mimeType"] = "image/png"
        images[idx]["name"] = "kitchen_lightmap"

    # Rebuild BIN chunk updating target bufferView(s) cleanly with 4-byte alignment
    old_slices = []
    for bv_idx, bv in enumerate(buffer_views):
        off = bv.get("byteOffset", 0)
        length = bv["byteLength"]
        old_slices.append((bv_idx, bin_bytes[off : off + length]))

    new_bin = bytearray()
    for bv_idx, slice_data in old_slices:
        pad = (-len(new_bin)) % 4
        if pad:
            new_bin.extend(b"\x00" * pad)
        new_off = len(new_bin)
        payload = lm_bytes if bv_idx in target_bvs else slice_data
        new_bin.extend(payload)
        buffer_views[bv_idx]["byteOffset"] = new_off
        buffer_views[bv_idx]["byteLength"] = len(payload)

    pad_end = (-len(new_bin)) % 4
    if pad_end:
        new_bin.extend(b"\x00" * pad_end)
    gltf["buffers"][0]["byteLength"] = len(new_bin)

    new_json = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(new_json)) % 4
    if json_pad:
        new_json += b" " * json_pad

    total_len = 12 + 8 + len(new_json) + 8 + len(new_bin)
    with open(glb_path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total_len))
        fh.write(struct.pack("<II", len(new_json), 0x4E4F534A))
        fh.write(new_json)
        fh.write(struct.pack("<II", len(new_bin), 0x004E4942))
        fh.write(new_bin)

    print(
        f"[08_bake_and_export] Injected full-RGB kitchen_lightmap.png ({len(lm_bytes):,} bytes) "
        f"into GLB occlusion bufferView(s) {sorted(target_bvs)}."
    )


def validate_exported_glb(glb_path: str) -> dict[str, object]:
    """Run local Check-6 structural, UV1, triangle, size, and URI validation on the exported GLB."""
    if not os.path.isfile(glb_path):
        raise FileNotFoundError(f"Exported GLB missing: {glb_path}")
    size_bytes = os.path.getsize(glb_path)
    with open(glb_path, "rb") as fh:
        data = fh.read()

    magic, version, total_len = struct.unpack("<4sII", data[:12])
    if magic != b"glTF" or version != 2 or total_len != len(data):
        raise RuntimeError("Exported GLB header failed integrity check.")

    clen, ctype = struct.unpack("<II", data[12:20])
    assert ctype == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + clen].decode("utf-8"))

    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    images = gltf.get("images", [])

    mesh_to_names: dict[int, list[str]] = {}
    for node in nodes:
        if "mesh" in node:
            mesh_to_names.setdefault(node["mesh"], []).append(node.get("name", ""))

    total_tris = 0
    missing_uv1 = []
    for midx, mesh in enumerate(meshes):
        mname = mesh.get("name", f"mesh_{midx}")
        all_names = [mname] + mesh_to_names.get(midx, [])
        is_static = any(
            n.startswith(STATIC_LIGHTMAP_PREFIXES)
            and not any(ex in n for ex in STATIC_LIGHTMAP_EXCLUDE_SUBSTRINGS)
            for n in all_names
        )
        for pidx, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            cnt = accessors[prim["indices"]]["count"] if "indices" in prim else accessors[attrs["POSITION"]]["count"]
            total_tris += cnt // 3
            if is_static and "TEXCOORD_1" not in attrs:
                missing_uv1.append(f"{mname}[{pidx}]")

    bad_uris = [i for i, img in enumerate(images) if "uri" in img or "bufferView" not in img]
    if total_tris > MAX_GLB_TRIS:
        raise RuntimeError(f"GLB triangle count {total_tris:,} exceeds budget {MAX_GLB_TRIS:,}.")
    if size_bytes > MAX_GLB_BYTES:
        raise RuntimeError(f"GLB size {size_bytes / (1024*1024):.2f} MB exceeds 25 MB budget.")
    if missing_uv1:
        raise RuntimeError(f"Static primitives missing TEXCOORD_1: {missing_uv1}")
    if bad_uris:
        raise RuntimeError(f"GLB images with external URIs or missing bufferViews: {bad_uris}")

    summary = {
        "glb_path": glb_path,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "total_triangles": total_tris,
        "mesh_count": len(meshes),
        "material_count": len(gltf.get("materials", [])),
        "image_count": len(images),
    }
    print(f"[08_bake_and_export] VALIDATED GLB: {json.dumps(summary)}")
    return summary


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_info = verify_blender_53_apis()
    if args.dry_run_api:
        print(f"[08_bake_and_export] DRY RUN API OK: {json.dumps(api_info)}")
        return 0

    lm_res = 2048 if args.lightmap_res == 1024 else args.lightmap_res
    lm_samples = 48 if args.preview else args.lightmap_samples

    # 1. Prepare in-memory export copy (never saves over Master .blend)
    export_objs = prepare_export_meshes()
    decimate_high_poly_assets(export_objs)
    batched_objs = batch_export_meshes(export_objs)

    # 2. Prepare UV0 (world-space materials) and UV1 (unified UVLightmap atlas)
    prepare_world_material_uv0(batched_objs)
    lm_objs = pack_unified_uv_lightmap(batched_objs)

    # 3. Bake unified Cycles DIFFUSE lightmap + compositor denoise BEFORE converting shaders
    lightmap_img = bake_unified_cycles_lightmap(
        lm_objs=lm_objs,
        baked_dir=args.baked_dir,
        res=lm_res,
        samples=lm_samples,
    )

    # 4. Bake procedural Cycles PBR materials to assets/textures/baked/
    bake_all_procedural_materials(batched_objs=batched_objs, baked_dir=args.baked_dir)

    # 5. Convert glass/emissives and wire UVLightmap -> glTF Material Output -> Occlusion
    convert_glass_and_emissive_for_gltf()
    wire_lightmap_occlusion_nodes(
        batched_objs=batched_objs,
        lm_objs=lm_objs,
        lightmap_img=lightmap_img,
    )

    # 6. Strip Exterior_*, LIGHTs, CAMERAs from export scene and export GLB
    _cleanup_non_export_objects(batched_objs)
    out_glb = os.path.abspath(args.output)
    lm_png_path = os.path.join(args.baked_dir, "kitchen_lightmap.png")

    _export_glb_file(out_glb, image_format="AUTO")
    _inject_rgb_lightmap_into_glb(out_glb, lm_png_path)

    if os.path.getsize(out_glb) > SOFT_GLB_BYTES:
        print("[08_bake_and_export] GLB > 24 MB with lossless PNGs; re-exporting color/normal maps as JPEG (Q=88)...")
        _export_glb_file(out_glb, image_format="JPEG", jpeg_quality=88)
        _inject_rgb_lightmap_into_glb(out_glb, lm_png_path)

    validate_exported_glb(out_glb)
    print("[08_bake_and_export] Completed M8 cleanly without modifying Kitchen_Final_Photorealistic.blend.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
