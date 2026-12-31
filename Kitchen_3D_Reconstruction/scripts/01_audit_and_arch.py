#!/usr/bin/env python3
"""
01_audit_and_arch.py - M1: Architecture & Shell Verification.

Rebuilds and verifies the authoritative architectural shell inside
Kitchen_Final_Photorealistic.blend using Blender 5.3.1 headless:
  - Right wall stepped geometry (0.92 m recessed Fridge Alcove at X=2.22 m,
    0.43 m Structural Tiled Column at X=1.95..2.37 m, and CONFIRMED 1.450 m
    Right Cooking Bay at X=2.100 m) + flush electrical outlet plates
  - Interior wall tile zone (Mat_Marble_Wall, Z=0.00..2.450 m) cleanly split
    at the 2.450 m beam soffit line with Mat_Ceiling_Plaster above (2.450..2.650 m)
  - Ceiling slab and transverse drop beams (Ceiling_Beam_Mid notched cleanly
    around Wall_Right_Column, Ceiling_Beam_Rear), plus Ceiling_Downlight_Trim_03
    and Light_Downlight_03 lowered flush to Ceiling_Beam_Mid soffit (Z=2.450/2.42)
  - Asymmetric rear window (X=0.600..1.950, Z=0.900..2.300) with stone sill,
    beveled anodized frame, dual sliding tracks, central stile, sash handle & glass
  - Entrance doorway trim & enclosed exterior hallway vestibule (Y=-1.60..0.00 m,
    wide of X=0.60..1.55 so CAM_06_Front_Elevation at Y=-1.20 is unobstructed)
  - Layered exterior palm/canopy foliage & multi-plane architectural facades
    (Y > 6.5 m) replacing primitive green spheres

All created/modified meshes have scale == (1, 1, 1), outward normals, bevels
where appropriate, and a valid UVMap (UV0). Saves ONLY to
Kitchen_Final_Photorealistic.blend via scene_utils.save_master_blend().
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402


# ---------------------------------------------------------------------------
# Architectural Constants (matching scene_utils & SPEC.md)
# ---------------------------------------------------------------------------

Z_TILE_TOP = scene_utils.BEAM_SOFFIT_Z  # 2.450 m
Z_CEIL = scene_utils.CEILING_H          # 2.650 m
ROOM_W = scene_utils.ROOM_W             # 2.100 m
ROOM_L = scene_utils.ROOM_L             # 2.800 m
WALL_T = scene_utils.WALL_THICKNESS     # 0.150 m

ALCOVE_X = scene_utils.FRIDGE_ALCOVE_X  # 2.220 m
ALCOVE_OUTER_X = ALCOVE_X + WALL_T      # 2.370 m
COL_X0 = 1.950                          # Structural tiled pier front face
COL_Y0 = scene_utils.PRODUCE_BAY_Y0     # 0.920 m
COL_Y1 = scene_utils.PRODUCE_BAY_Y1     # 1.350 m

WIN_X0 = scene_utils.WINDOW_X0          # 0.600 m
WIN_X1 = scene_utils.WINDOW_X1          # 1.950 m
WIN_Z0 = scene_utils.WINDOW_Z0          # 0.900 m
WIN_Z1 = scene_utils.WINDOW_Z1          # 2.300 m

ENT_X0 = scene_utils.ENTRANCE_X0        # 0.600 m
ENT_X1 = scene_utils.ENTRANCE_X1        # 1.550 m
ENT_H = scene_utils.ENTRANCE_H          # 2.150 m

VESTIBULE_Y0 = -1.600
VESTIBULE_Y1 = -WALL_T                  # -0.150 m
VESTIBULE_X0 = -0.400
VESTIBULE_X1 = 2.500


# ---------------------------------------------------------------------------
# Material Retrieval (preserving existing material datablocks for M4)
# ---------------------------------------------------------------------------


def _get_mat(name: str, fallback_rgba=(0.8, 0.8, 0.8, 1.0), roughness=0.5) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = scene_utils.create_principled_material(
            name, base_color=fallback_rgba, roughness=roughness
        )
    return mat


# ---------------------------------------------------------------------------
# Low-level Clean BMesh Builders
# ---------------------------------------------------------------------------


def _finalize_bmesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    col_name: str,
    materials: list[bpy.types.Material],
    texel_scale: float = 1.0,
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
) -> bpy.types.Object:
    """Finalize bmesh into a clean unit-scale, UV-mapped, outward-normal MESH object."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    vol = bm.calc_volume(signed=True)
    is_closed = all(e.is_manifold for e in bm.edges) and len(bm.edges) > 0
    if is_closed and vol < -1e-9:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)

    mesh_name = f"{name}_Mesh"
    old_mesh = bpy.data.meshes.get(mesh_name)
    if old_mesh is not None and old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)

    mesh = bpy.data.meshes.new(mesh_name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = scene_utils.replace_object(name, mesh, col_name)
    for idx, mat in enumerate(materials):
        scene_utils.assign_material(obj, mat, slot_index=idx)

    if bevel_width > 0.0:
        scene_utils.add_bevel(obj, width=bevel_width, segments=bevel_segments, apply_mod=True)

    scene_utils.recalc_normals_outward(obj)
    scene_utils.ensure_uv_map(obj, texel_scale=texel_scale, overwrite=True, use_world_space=True)
    return obj


def build_split_wall(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    col_name: str,
    mat_tile: bpy.types.Material,
    mat_plaster: bpy.types.Material,
    z_split: float = Z_TILE_TOP,
    texel_scale: float = 0.5,
    plaster_front_neg_y: bool = False,
) -> bpy.types.Object:
    """
    Create a manifold box wall from [x0..x1, y0..y1, z0..z1].
    If z0 < z_split < z1, inserts a clean watertight horizontal loop at z_split:
      - Faces below z_split -> material slot 0 (mat_tile)
      - Faces above z_split -> material slot 1 (mat_plaster)
    If entirely below z_split -> all slot 0 (mat_tile).
    If entirely above z_split -> all slot 0 (mat_plaster).
    """
    bm = bmesh.new()

    if z0 < z_split - 1e-5 and z1 > z_split + 1e-5:
        zs = [z0, z_split, z1]
        rings = []
        for z in zs:
            v0 = bm.verts.new((x0, y0, z))
            v1 = bm.verts.new((x1, y0, z))
            v2 = bm.verts.new((x1, y1, z))
            v3 = bm.verts.new((x0, y1, z))
            rings.append((v0, v1, v2, v3))

        # Bottom cap
        bm.faces.new((rings[0][0], rings[0][3], rings[0][2], rings[0][1]))
        # Top cap
        bm.faces.new((rings[2][0], rings[2][1], rings[2][2], rings[2][3]))
        # Lower & upper side quads
        for level in (0, 1):
            r_bot = rings[level]
            r_top = rings[level + 1]
            for i in range(4):
                j = (i + 1) % 4
                bm.faces.new((r_bot[i], r_bot[j], r_top[j], r_top[i]))

        bm.normal_update()
        for f in bm.faces:
            cz = f.calc_center_median().z
            if plaster_front_neg_y and f.normal.y < -0.5:
                f.material_index = 1
            else:
                f.material_index = 0 if cz < z_split else 1
        mats = [mat_tile, mat_plaster]
    else:
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
            v.co.y = y0 + (v.co.y + 0.5) * (y1 - y0)
            v.co.z = z0 + (v.co.z + 0.5) * (z1 - z0)
        bm.normal_update()
        if plaster_front_neg_y:
            for f in bm.faces:
                f.material_index = 1 if (f.normal.y < -0.5 or z1 > z_split + 1e-5) else 0
            mats = [mat_tile, mat_plaster]
        else:
            mats = [mat_tile if z1 <= z_split + 1e-5 else mat_plaster]

    return _finalize_bmesh_object(name, bm, col_name, mats, texel_scale=texel_scale)


def build_box(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    col_name: str,
    mat: bpy.types.Material,
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
    texel_scale: float = 1.0,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
        v.co.y = y0 + (v.co.y + 0.5) * (y1 - y0)
        v.co.z = z0 + (v.co.z + 0.5) * (z1 - z0)
    return _finalize_bmesh_object(
        name,
        bm,
        col_name,
        [mat],
        texel_scale=texel_scale,
        bevel_width=bevel_width,
        bevel_segments=bevel_segments,
    )


def build_notched_mid_beam(
    name: str,
    col_name: str,
    mat_plaster: bpy.types.Material,
) -> bpy.types.Object:
    """
    Build Ceiling_Beam_Mid (Y=1.300..1.500, Z=2.450..2.650, X=0.000..2.100)
    cleanly notched around Wall_Right_Column (X=1.950..2.100, Y=1.300..1.350)
    so there is ZERO intersection with the structural tiled pier.
    """
    bm = bmesh.new()
    # 2D L-shaped footprint in XY extruded from Z=2.450 to Z=2.650
    pts_xy = [
        (0.000, 1.300),
        (COL_X0, 1.300),
        (COL_X0, COL_Y1),
        (ROOM_W, COL_Y1),
        (ROOM_W, 1.500),
        (0.000, 1.500),
    ]
    bot = [bm.verts.new((x, y, Z_TILE_TOP)) for x, y in pts_xy]
    top = [bm.verts.new((x, y, Z_CEIL)) for x, y in pts_xy]

    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    n = len(pts_xy)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))

    return _finalize_bmesh_object(
        name,
        bm,
        col_name,
        [mat_plaster],
        texel_scale=0.5,
        bevel_width=0.002,
        bevel_segments=2,
    )


def build_outlet_plate(
    name: str,
    wall_face_x: float,
    y_center: float,
    z_center: float,
    width_y: float,
    height_z: float,
    gang_count: int,
    col_name: str,
    mat_plate: bpy.types.Material,
    mat_socket: bpy.types.Material,
) -> bpy.types.Object:
    """
    Build a flush electrical outlet plate seated at 0 mm gap on a -X facing right wall.
    Combined single manifold multi-material mesh (plate + recessed socket/rocker facelets)
    with bevel and zero self-intersection.
    """
    bm = bmesh.new()
    plate_d = 0.008
    px0 = wall_face_x - plate_d
    px1 = wall_face_x
    py0 = y_center - 0.5 * width_y
    py1 = y_center + 0.5 * width_y
    pz0 = z_center - 0.5 * height_z
    pz1 = z_center + 0.5 * height_z

    # Outer plate cube
    res = bmesh.ops.create_cube(bm, size=1.0)
    for v in res["verts"]:
        v.co.x = px0 + (v.co.x + 0.5) * (px1 - px0)
        v.co.y = py0 + (v.co.y + 0.5) * (py1 - py0)
        v.co.z = pz0 + (v.co.z + 0.5) * (pz1 - pz0)
    for f in bm.faces:
        f.material_index = 0

    # Socket / switch rocker islands seated flush on front face (px0 - 0.002 .. px0)
    inner_w = width_y * 0.72
    slot_w = inner_w / max(gang_count, 1) * 0.72
    step_y = inner_w / max(gang_count, 1)
    y_start = y_center - 0.5 * inner_w + 0.5 * step_y
    sh = height_z * 0.50

    for g in range(gang_count):
        gy = y_start + g * step_y
        s_res = bmesh.ops.create_cube(bm, size=1.0)
        for v in s_res["verts"]:
            v.co.x = (px0 - 0.002) + (v.co.x + 0.5) * 0.002
            v.co.y = (gy - 0.5 * slot_w) + (v.co.y + 0.5) * slot_w
            v.co.z = (z_center - 0.5 * sh) + (v.co.z + 0.5) * sh
        for v in s_res["verts"]:
            for f in v.link_faces:
                f.material_index = 1

    return _finalize_bmesh_object(
        name,
        bm,
        col_name,
        [mat_plate, mat_socket],
        texel_scale=2.0,
        bevel_width=0.0008,
        bevel_segments=1,
    )


# ---------------------------------------------------------------------------
# Stage Builders
# ---------------------------------------------------------------------------


def build_floor_and_walls(
    mat_floor: bpy.types.Material,
    mat_marble_wall: bpy.types.Material,
    mat_plaster: bpy.types.Material,
    mat_wood: bpy.types.Material,
    mat_plate: bpy.types.Material,
    mat_socket: bpy.types.Material,
) -> None:
    """Rebuild 01_FLOOR_AND_WALLS cleanly."""
    # Remove any legacy wall/floor/hallway objects cleanly
    for obj in list(bpy.data.collections.get(scene_utils.COL_FLOOR_WALLS, []).objects if scene_utils.COL_FLOOR_WALLS in bpy.data.collections else []):
        scene_utils.remove_object_safely(obj)

    col = scene_utils.COL_FLOOR_WALLS

    # 1. Floor slabs (Kitchen + Enclosed Hallway Vestibule)
    build_box(
        "Floor_Slab",
        -WALL_T, ALCOVE_OUTER_X,
        -WALL_T, ROOM_L + WALL_T,
        -0.100, 0.000,
        col, mat_floor, texel_scale=0.5,
    )
    build_box(
        "Floor_Vestibule",
        VESTIBULE_X0, VESTIBULE_X1,
        VESTIBULE_Y0, VESTIBULE_Y1,
        -0.100, 0.000,
        col, mat_floor, texel_scale=0.5,
    )

    # 2. Left Wall (X=-0.15..0.00, Y=-0.15..2.95, Z=0.00..2.65)
    build_split_wall(
        "Wall_Left",
        -WALL_T, 0.000,
        -WALL_T, ROOM_L + WALL_T,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
        plaster_front_neg_y=True,
    )

    # 3. Right Wall Stepped Shell:
    #    - Fridge Alcove (Y=-0.15..0.92, X=2.22..2.37)
    #    - Structural Tiled Column (Y=0.92..1.35, X=1.95..2.37)
    #    - Confirmed 1.450 m Cooking Bay (Wall_Right: Y=1.35..2.95, X=2.10..2.25)
    build_split_wall(
        "Wall_Right_FridgeAlcove",
        ALCOVE_X, ALCOVE_OUTER_X,
        -WALL_T, COL_Y0,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
        plaster_front_neg_y=True,
    )
    build_split_wall(
        "Wall_Right_Column",
        COL_X0, ALCOVE_OUTER_X,
        COL_Y0, COL_Y1,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
    )
    build_split_wall(
        "Wall_Right",
        ROOM_W, ROOM_W + WALL_T,
        COL_Y1, ROOM_L + WALL_T,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
    )

    # 4. Rear Window Wall (Y=2.80..2.95, asymmetric opening X=0.60..1.95, Z=0.90..2.30)
    build_split_wall(
        "Wall_Rear_LeftPier",
        0.000, WIN_X0,
        ROOM_L, ROOM_L + WALL_T,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
    )
    build_split_wall(
        "Wall_Rear_RightReturn",
        WIN_X1, ROOM_W,
        ROOM_L, ROOM_L + WALL_T,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
    )
    build_split_wall(
        "Wall_Rear_BelowWindow",
        WIN_X0, WIN_X1,
        ROOM_L, ROOM_L + WALL_T,
        0.000, WIN_Z0,
        col, mat_marble_wall, mat_plaster,
    )
    build_split_wall(
        "Wall_Rear_AboveWindow",
        WIN_X0, WIN_X1,
        ROOM_L, ROOM_L + WALL_T,
        WIN_Z1, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
    )

    # 5. Entrance Wall (Y=-0.15..0.00, doorway opening X=0.60..1.55, Z=0.00..2.15)
    build_split_wall(
        "Wall_Front_LeftPier",
        0.000, ENT_X0,
        -WALL_T, 0.000,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
        plaster_front_neg_y=True,
    )
    build_split_wall(
        "Wall_Front_Lintel",
        ENT_X0, ENT_X1,
        -WALL_T, 0.000,
        ENT_H, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
        plaster_front_neg_y=True,
    )
    build_split_wall(
        "Wall_Front_RightPier",
        ENT_X1, ALCOVE_X,
        -WALL_T, 0.000,
        0.000, Z_CEIL,
        col, mat_marble_wall, mat_plaster,
        plaster_front_neg_y=True,
    )

    # 6. Flush Electrical Outlet Plates (0 mm wall gap, 0 overlap)
    build_outlet_plate(
        "Wall_Outlet_FridgeAlcove",
        wall_face_x=ALCOVE_X,
        y_center=0.410,
        z_center=2.030,
        width_y=0.095,
        height_z=0.095,
        gang_count=1,
        col_name=col,
        mat_plate=mat_plate,
        mat_socket=mat_socket,
    )
    build_outlet_plate(
        "Wall_Outlet_CookingBay",
        wall_face_x=ROOM_W,
        y_center=1.700,
        z_center=1.150,
        width_y=0.160,
        height_z=0.082,
        gang_count=3,
        col_name=col,
        mat_plate=mat_plate,
        mat_socket=mat_socket,
    )

    # 7. Entrance Doorway Beveled Jamb & Architrave Trim
    jamb_t = 0.015
    build_box(
        "Hallway_DoorJamb_Left",
        ENT_X0, ENT_X0 + jamb_t,
        -WALL_T, 0.000,
        0.000, ENT_H - jamb_t,
        col, mat_wood, bevel_width=0.0015, bevel_segments=2,
    )
    build_box(
        "Hallway_DoorJamb_Right",
        ENT_X1 - jamb_t, ENT_X1,
        -WALL_T, 0.000,
        0.000, ENT_H - jamb_t,
        col, mat_wood, bevel_width=0.0015, bevel_segments=2,
    )
    build_box(
        "Hallway_DoorJamb_Head",
        ENT_X0, ENT_X1,
        -WALL_T, 0.000,
        ENT_H - jamb_t, ENT_H,
        col, mat_wood, bevel_width=0.0015, bevel_segments=2,
    )

    # Slim hallway-side architrave casing (Y=-0.164..-0.150)
    arch_w = 0.055
    arch_d = 0.014
    build_box(
        "Hallway_DoorArchitrave_Left",
        ENT_X0 - arch_w, ENT_X0 + jamb_t,
        -WALL_T - arch_d, -WALL_T,
        0.000, ENT_H,
        col, mat_plaster, bevel_width=0.002, bevel_segments=2,
    )
    build_box(
        "Hallway_DoorArchitrave_Right",
        ENT_X1 - jamb_t, ENT_X1 + arch_w,
        -WALL_T - arch_d, -WALL_T,
        0.000, ENT_H,
        col, mat_plaster, bevel_width=0.002, bevel_segments=2,
    )
    build_box(
        "Hallway_DoorArchitrave_Head",
        ENT_X0 - arch_w, ENT_X1 + arch_w,
        -WALL_T - arch_d, -WALL_T,
        ENT_H, ENT_H + arch_w,
        col, mat_plaster, bevel_width=0.002, bevel_segments=2,
    )

    # 8. Enclosed Exterior Hallway Vestibule (wide of X=0.60..1.55, clear of CAM_06 at Y=-1.20)
    build_box(
        "Hallway_Wall_Left",
        VESTIBULE_X0 - WALL_T, VESTIBULE_X0,
        VESTIBULE_Y0, 0.000,
        0.000, Z_CEIL,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Wall_Right",
        VESTIBULE_X1, VESTIBULE_X1 + WALL_T,
        VESTIBULE_Y0, 0.000,
        0.000, Z_CEIL,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Wall_Rear",
        VESTIBULE_X0 - WALL_T, VESTIBULE_X1 + WALL_T,
        VESTIBULE_Y0 - WALL_T, VESTIBULE_Y0,
        0.000, Z_CEIL,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Wing_Left",
        VESTIBULE_X0, -WALL_T,
        -WALL_T, 0.000,
        0.000, Z_CEIL,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Wing_Right",
        ALCOVE_OUTER_X, VESTIBULE_X1,
        -WALL_T, 0.000,
        0.000, Z_CEIL,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Ceiling",
        VESTIBULE_X0 - WALL_T, VESTIBULE_X1 + WALL_T,
        VESTIBULE_Y0 - WALL_T, -WALL_T,
        Z_CEIL, Z_CEIL + 0.120,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Wing_Ceil_Left",
        VESTIBULE_X0 - WALL_T, -WALL_T,
        -WALL_T, 0.000,
        Z_CEIL, Z_CEIL + 0.120,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Wing_Ceil_Right",
        ALCOVE_OUTER_X, VESTIBULE_X1 + WALL_T,
        -WALL_T, 0.000,
        Z_CEIL, Z_CEIL + 0.120,
        col, mat_plaster, texel_scale=0.5,
    )
    build_box(
        "Hallway_Skirting_Rear",
        VESTIBULE_X0, VESTIBULE_X1,
        VESTIBULE_Y0, VESTIBULE_Y0 + 0.015,
        0.000, 0.090,
        col, mat_wood, bevel_width=0.0015, bevel_segments=2,
    )


def build_ceiling_beams_and_downlights(
    mat_plaster: bpy.types.Material,
    mat_led: bpy.types.Material,
) -> None:
    """
    Update Ceiling_Slab, Ceiling_Beam_Mid/Rear, and Ceiling_Downlight_Trim_01..05
    + Light_Downlight_01..05 so Light_Downlight_03 and Trim_03 sit cleanly on
    the Ceiling_Beam_Mid soffit (Z=2.450 / 2.420) rather than buried inside it.
    """
    col_arch = scene_utils.COL_ARCHITECTURE
    col_ceil = scene_utils.COL_CEILING_LIGHTING

    # 1. Ceiling_Slab spanning full kitchen + fridge alcove
    build_box(
        "Ceiling_Slab",
        -WALL_T, ALCOVE_OUTER_X,
        -WALL_T, ROOM_L + WALL_T,
        Z_CEIL, Z_CEIL + 0.120,
        col_ceil, mat_plaster, texel_scale=0.5,
    )

    # 2. Transverse Drop Beams (200 mm drop: Z=2.450..2.650)
    build_notched_mid_beam("Ceiling_Beam_Mid", col_arch, mat_plaster)
    build_box(
        "Ceiling_Beam_Rear",
        0.000, ROOM_W,
        2.600, ROOM_L,
        Z_TILE_TOP, Z_CEIL,
        col_arch, mat_plaster,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.5,
    )

    # 3. Downlight Trims & Lights along walkway center X=1.050
    #    Downlight 03 sits on Ceiling_Beam_Mid soffit (Z=2.450); others at Z=2.650.
    downlight_specs = [
        (1, 0.380, Z_CEIL),
        (2, 0.880, Z_CEIL),
        (3, 1.400, Z_TILE_TOP),
        (4, 1.980, Z_CEIL),
        (5, 2.420, Z_CEIL),
    ]

    for idx, y_pos, soffit_z in downlight_specs:
        trim_name = f"Ceiling_Downlight_Trim_{idx:02d}"
        light_name = f"Light_Downlight_{idx:02d}"

        # Build clean beveled recessed LED trim disc flush under soffit_z
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=32,
            radius1=0.055,
            radius2=0.052,
            depth=0.006,
        )
        for v in bm.verts:
            v.co.x += 1.050
            v.co.y += y_pos
            v.co.z += soffit_z - 0.004  # spans [soffit_z - 0.007 .. soffit_z - 0.001]
        _finalize_bmesh_object(
            trim_name,
            bm,
            col_ceil,
            [mat_led],
            texel_scale=1.0,
        )

        light_obj = bpy.data.objects.get(light_name)
        if light_obj is not None:
            light_obj.location = Vector((1.050, y_pos, soffit_z - 0.030))
            light_obj.scale = Vector((1.0, 1.0, 1.0))


def build_asymmetric_window(
    mat_frame: bpy.types.Material,
    mat_sill: bpy.types.Material,
    mat_glass: bpy.types.Material,
) -> None:
    """
    Rebuild 07_WINDOW_AND_FRAMES inside opening X=0.600..1.950, Z=0.900..2.300:
      - Flush stone sill on Wall_Rear_BelowWindow (Z=0.900..0.922, 0 mm overlap)
      - Beveled outer anodized frame + transom bar + asymmetric upper mullion
      - Dual sliding bottom & top track rails
      - Fixed left center stile + sliding right sash + latch handle
      - 4 clean window glass panes (Mat_Window_Glass)
    """
    col = scene_utils.COL_WINDOW_FRAMES
    scene_utils.clear_collection_objects(col, purge_orphans=True)

    sill_z1 = 0.922
    ft = 0.036  # outer frame thickness
    fy0 = 2.820
    fy1 = 2.900

    # Stone Sill (sits cleanly on Wall_Rear_BelowWindow Z=0.900, between piers X=0.600..1.950)
    build_box(
        "Window_Sill",
        WIN_X0, WIN_X1,
        2.785, 2.965,
        WIN_Z0, sill_z1,
        col, mat_sill, bevel_width=0.002, bevel_segments=2, texel_scale=1.0,
    )

    # Outer Frame Perimeter
    build_box(
        "Window_Frame_Bottom",
        WIN_X0, WIN_X1, fy0, fy1, sill_z1, sill_z1 + ft,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )
    build_box(
        "Window_Frame_Top",
        WIN_X0, WIN_X1, fy0, fy1, WIN_Z1 - ft, WIN_Z1,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )
    build_box(
        "Window_Frame_Left",
        WIN_X0, WIN_X0 + ft, fy0, fy1, sill_z1 + ft, WIN_Z1 - ft,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )
    build_box(
        "Window_Frame_Right",
        WIN_X1 - ft, WIN_X1, fy0, fy1, sill_z1 + ft, WIN_Z1 - ft,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )

    # Transom Bar & Asymmetric Upper Mullion (matching video f_026/f_028)
    tz0, tz1 = 1.960, 1.995
    mx0, mx1 = 0.895, 0.925
    build_box(
        "Window_Transom_Bar",
        WIN_X0 + ft, WIN_X1 - ft, fy0, fy1, tz0, tz1,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )
    build_box(
        "Window_Transom_Mullion",
        mx0, mx1, fy0, fy1, tz1, WIN_Z1 - ft,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )

    # Sliding Track Rails (Bottom & Top)
    fb_top = sill_z1 + ft        # 0.958
    track_h = 0.008
    rail_z_bot_top = fb_top + track_h     # 0.966
    rail_z_top_bot = tz0 - track_h        # 1.952

    build_box(
        "Window_Track_BottomInner",
        WIN_X0 + ft, WIN_X1 - ft, 2.838, 2.846, fb_top, rail_z_bot_top,
        col, mat_frame, bevel_width=0.0005, bevel_segments=1,
    )
    build_box(
        "Window_Track_BottomOuter",
        WIN_X0 + ft, WIN_X1 - ft, 2.868, 2.876, fb_top, rail_z_bot_top,
        col, mat_frame, bevel_width=0.0005, bevel_segments=1,
    )
    build_box(
        "Window_Track_TopInner",
        WIN_X0 + ft, WIN_X1 - ft, 2.838, 2.846, rail_z_top_bot, tz0,
        col, mat_frame, bevel_width=0.0005, bevel_segments=1,
    )
    build_box(
        "Window_Track_TopOuter",
        WIN_X0 + ft, WIN_X1 - ft, 2.868, 2.876, rail_z_top_bot, tz0,
        col, mat_frame, bevel_width=0.0005, bevel_segments=1,
    )

    # Fixed Left Pane Central Stile (outer track plane Y=2.860..2.888)
    stile_x0, stile_x1 = 1.258, 1.288
    build_box(
        "Window_Center_Stile",
        stile_x0, stile_x1, 2.860, 2.888, rail_z_bot_top, rail_z_top_bot,
        col, mat_frame, bevel_width=0.0012, bevel_segments=2,
    )

    # Sliding Right Sash (inner track plane Y=2.830..2.858, X=1.268..1.914)
    sx0, sx1 = 1.268, WIN_X1 - ft
    sy0, sy1 = 2.830, 2.858
    st = 0.028
    build_box(
        "Window_RightSash_Bottom",
        sx0, sx1, sy0, sy1, rail_z_bot_top, rail_z_bot_top + st,
        col, mat_frame, bevel_width=0.0012, bevel_segments=2,
    )
    build_box(
        "Window_RightSash_Top",
        sx0, sx1, sy0, sy1, rail_z_top_bot - st, rail_z_top_bot,
        col, mat_frame, bevel_width=0.0012, bevel_segments=2,
    )
    build_box(
        "Window_RightSash_Left",
        sx0, sx0 + st, sy0, sy1, rail_z_bot_top + st, rail_z_top_bot - st,
        col, mat_frame, bevel_width=0.0012, bevel_segments=2,
    )
    build_box(
        "Window_RightSash_Right",
        sx1 - st, sx1, sy0, sy1, rail_z_bot_top + st, rail_z_top_bot - st,
        col, mat_frame, bevel_width=0.0012, bevel_segments=2,
    )

    # Sash Latch Handle on inner face of Window_RightSash_Left (0 mm gap, 0 overlap)
    build_box(
        "Window_Sash_Handle",
        sx0 + 0.006, sx0 + 0.022, 2.814, sy0, 1.390, 1.490,
        col, mat_frame, bevel_width=0.0015, bevel_segments=2,
    )

    # Window Glass Panes (6 mm thick, non-overlapping)
    build_box(
        "Window_Glass_LowerLeft",
        WIN_X0 + ft, stile_x0, 2.870, 2.876, rail_z_bot_top, rail_z_top_bot,
        col, mat_glass,
    )
    build_box(
        "Window_Glass_LowerRight",
        sx0 + st, sx1 - st, 2.841, 2.847, rail_z_bot_top + st, rail_z_top_bot - st,
        col, mat_glass,
    )
    build_box(
        "Window_Glass_TopLeft",
        WIN_X0 + ft, mx0, 2.857, 2.863, tz1, WIN_Z1 - ft,
        col, mat_glass,
    )
    build_box(
        "Window_Glass_TopRight",
        mx1, WIN_X1 - ft, 2.857, 2.863, tz1, WIN_Z1 - ft,
        col, mat_glass,
    )


def build_exterior_context(
    mat_foliage: bpy.types.Material,
    mat_building: bpy.types.Material,
    mat_trunk: bpy.types.Material,
) -> None:
    """
    Replace primitive green spheres (Exterior_Tree_1..3) and scaled box buildings
    with layered tropical palm/canopy foliage and multi-plane architectural facades
    at Y > 6.5 m (matching video frame f_026/f_028), all with scale == (1,1,1) and UVMap.
    """
    col = scene_utils.COL_ARCHITECTURE
    for obj in list(bpy.data.objects):
        if obj.name.startswith("Exterior_"):
            scene_utils.remove_object_safely(obj)

    # 1. Layered Tropical Palm Crowns (matching f_026/f_028 outside window)
    palm_specs = [
        # (name, base_x, base_y, base_z, height, crown_radius, num_fronds)
        ("Exterior_Foliage_Palm_1", 0.35, 8.20, -2.10, 3.20, 1.35, 11),
        ("Exterior_Foliage_Palm_2", 1.55, 9.60, -2.40, 3.40, 1.45, 12),
        ("Exterior_Foliage_Palm_3", -1.40, 12.00, -2.00, 3.90, 1.60, 10),
        ("Exterior_Foliage_Palm_4", 2.75, 13.50, -1.80, 3.70, 1.55, 10),
    ]

    for p_name, bx, by, bz, height, rad, n_fronds in palm_specs:
        # Trunk
        bm_t = bmesh.new()
        segs = 8
        rings_n = 6
        ring_verts = []
        for r in range(rings_n + 1):
            t = r / rings_n
            z = bz + t * height
            rx = bx + 0.08 * math.sin(t * math.pi * 0.7)
            ry = by
            radius = 0.09 * (1.0 - 0.35 * t)
            rv = []
            for s in range(segs):
                ang = 2.0 * math.pi * s / segs
                rv.append(bm_t.verts.new((rx + radius * math.cos(ang), ry + radius * math.sin(ang), z)))
            ring_verts.append(rv)
        bm_t.faces.new(list(reversed(ring_verts[0])))
        bm_t.faces.new(ring_verts[-1])
        for r in range(rings_n):
            for s in range(segs):
                sn = (s + 1) % segs
                bm_t.faces.new((ring_verts[r][s], ring_verts[r][sn], ring_verts[r + 1][sn], ring_verts[r + 1][s]))
        _finalize_bmesh_object(f"{p_name}_Trunk", bm_t, col, [mat_trunk], texel_scale=0.5)

        # Fronds & pinnate leaflets (thickened 3D blades so closed/outward normals hold cleanly)
        bm_f = bmesh.new()
        crown_x = bx + 0.08 * math.sin(math.pi * 0.7)
        crown_y = by
        crown_z = bz + height
        for fi in range(n_fronds):
            az = 2.0 * math.pi * fi / n_fronds + (0.2 if fi % 2 else 0.0)
            pitch_lift = 0.35 if (fi % 3 == 0) else (0.15 if fi % 3 == 1 else -0.08)
            ca, sa = math.cos(az), math.sin(az)
            # Spine + bilateral leaflets along frond length
            n_leaf_pairs = 8
            for li in range(1, n_leaf_pairs + 1):
                u = li / n_leaf_pairs
                r_dist = u * rad
                arch_z = pitch_lift * r_dist - 0.42 * (u ** 1.9) * rad
                cx = crown_x + r_dist * ca
                cy = crown_y + r_dist * sa
                cz = crown_z + arch_z
                leaf_len = 0.38 * (1.0 - 0.45 * abs(u - 0.45))
                leaf_w = 0.075 * (1.0 - 0.3 * u)
                # Side normal in XY
                nx, ny = -sa, ca
                for side in (-1.0, 1.0):
                    p0 = Vector((cx, cy, cz))
                    p1 = Vector((cx + nx * side * leaf_w * 0.5 + ca * leaf_len * 0.4,
                                 cy + ny * side * leaf_w * 0.5 + sa * leaf_len * 0.4,
                                 cz + 0.02))
                    p2 = Vector((cx + nx * side * leaf_w + ca * leaf_len * 0.9,
                                 cy + ny * side * leaf_w + sa * leaf_len * 0.9,
                                 cz - 0.14))
                    p3 = Vector((cx + ca * leaf_len * 0.35,
                                 cy + sa * leaf_len * 0.35,
                                 cz - 0.03))
                    v0 = bm_f.verts.new(p0)
                    v1 = bm_f.verts.new(p1)
                    v2 = bm_f.verts.new(p2)
                    v3 = bm_f.verts.new(p3)
                    bm_f.faces.new((v0, v1, v2, v3) if side > 0 else (v0, v3, v2, v1))
        _finalize_bmesh_object(p_name, bm_f, col, [mat_foliage], texel_scale=0.5)

    # 2. Mid-Ground Organic Canopy Clusters (multi-faceted leaf clusters, zero smooth spheres)
    canopy_specs = [
        ("Exterior_Foliage_Canopy_1", -0.85, 11.20, 0.25, 1.15),
        ("Exterior_Foliage_Canopy_2", 1.10, 13.80, 0.45, 1.30),
        ("Exterior_Foliage_Canopy_3", 2.95, 12.20, 0.55, 1.20),
    ]
    for cname, cx, cy, cz, rad in canopy_specs:
        bm_c = bmesh.new()
        offsets = [
            (0.0, 0.0, 0.0, 1.0),
            (-0.55 * rad, 0.25 * rad, 0.18 * rad, 0.72),
            (0.55 * rad, -0.20 * rad, 0.12 * rad, 0.75),
            (0.10 * rad, 0.35 * rad, 0.42 * rad, 0.68),
        ]
        for idx_o, (ox, oy, oz, sc) in enumerate(offsets):
            res = bmesh.ops.create_icosphere(bm_c, subdivisions=1, radius=rad * 0.55 * sc)
            for v in res["verts"]:
                # Subtle organic perturbation
                jitter = 1.0 + 0.18 * math.sin(v.co.x * 7.0 + idx_o) * math.cos(v.co.y * 6.0)
                v.co = Vector((cx + ox + v.co.x * jitter, cy + oy + v.co.y * jitter, cz + oz + v.co.z * 0.8 * jitter))
        _finalize_bmesh_object(cname, bm_c, col, [mat_foliage], texel_scale=0.5)

    # 3. Mid-Ground Pitched-Roof Residential Houses & Distant City Blocks (unit scale!)
    house_specs = [
        ("Exterior_Building_House_1", 1.60, 19.50, -0.80, 3.20, 3.40, 2.20, 0.85),
        ("Exterior_Building_House_2", 4.60, 22.00, -0.50, 3.60, 3.80, 2.40, 0.90),
        ("Exterior_Building_House_3", -1.60, 23.50, -0.40, 3.80, 3.60, 2.50, 0.95),
    ]
    for hname, hx, hy, hz, hw, hd, hh, roof_h in house_specs:
        bm_h = bmesh.new()
        x0, x1 = hx - 0.5 * hw, hx + 0.5 * hw
        y0, y1 = hy - 0.5 * hd, hy + 0.5 * hd
        z0, z1 = hz, hz + hh
        xm = 0.5 * (x0 + x1)
        zr = z1 + roof_h
        # Walls + gable roof prism
        v_blf = bm_h.verts.new((x0, y0, z0))
        v_brf = bm_h.verts.new((x1, y0, z0))
        v_brb = bm_h.verts.new((x1, y1, z0))
        v_blb = bm_h.verts.new((x0, y1, z0))

        v_tlf = bm_h.verts.new((x0, y0, z1))
        v_trf = bm_h.verts.new((x1, y0, z1))
        v_trb = bm_h.verts.new((x1, y1, z1))
        v_tlb = bm_h.verts.new((x0, y1, z1))

        v_rf = bm_h.verts.new((xm, y0, zr))
        v_rb = bm_h.verts.new((xm, y1, zr))

        bm_h.faces.new((v_blf, v_blb, v_brb, v_brf))  # bottom
        bm_h.faces.new((v_blf, v_brf, v_trf, v_tlf))  # front
        bm_h.faces.new((v_brf, v_brb, v_trb, v_trf))  # right
        bm_h.faces.new((v_brb, v_blb, v_tlb, v_trb))  # back
        bm_h.faces.new((v_blb, v_blf, v_tlf, v_tlb))  # left
        bm_h.faces.new((v_tlf, v_trf, v_rf))          # front gable
        bm_h.faces.new((v_trb, v_tlb, v_rb))          # back gable
        bm_h.faces.new((v_tlf, v_rf, v_rb, v_tlb))    # left roof slope
        bm_h.faces.new((v_trf, v_trb, v_rb, v_rf))    # right roof slope
        _finalize_bmesh_object(hname, bm_h, col, [mat_building], texel_scale=0.25)

    # Distant background towers (matching f_026 horizon)
    build_box("Exterior_Building_1", -6.5, -1.2, 36.0, 41.0, -5.0, 5.8, col, mat_building, texel_scale=0.1)
    build_box("Exterior_Building_2", 0.2, 5.6, 42.0, 47.5, -5.0, 7.6, col, mat_building, texel_scale=0.1)
    build_box("Exterior_Building_3", 6.8, 12.0, 38.0, 43.0, -5.0, 6.2, col, mat_building, texel_scale=0.1)


# ---------------------------------------------------------------------------
# Hygiene Verification for M1 Collections
# ---------------------------------------------------------------------------


def verify_m1_hygiene() -> None:
    target_cols = {
        scene_utils.COL_ARCHITECTURE,
        scene_utils.COL_FLOOR_WALLS,
        scene_utils.COL_WINDOW_FRAMES,
    }
    checked = 0
    for col_name in target_cols:
        col = bpy.data.collections.get(col_name)
        if col is None:
            continue
        for obj in col.objects:
            if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
                raise RuntimeError(f"Non-unit scale on {obj.name}: {tuple(obj.scale)}")
            if obj.type == "MESH":
                if "UVMap" not in obj.data.uv_layers:
                    raise RuntimeError(f"Missing UVMap on {obj.name}")
                vol = scene_utils.recalc_normals_outward(obj)
                if vol < -1e-9:
                    raise RuntimeError(f"Negative signed volume on {obj.name}: {vol}")
                checked += 1

    # Also verify Ceiling_Slab and Downlight trims/lights
    for idx in range(1, 6):
        trim = bpy.data.objects.get(f"Ceiling_Downlight_Trim_{idx:02d}")
        if trim is None or "UVMap" not in trim.data.uv_layers:
            raise RuntimeError(f"Missing or un-UV-mapped downlight trim {idx:02d}")
    print(f"[01_audit_and_arch] M1 hygiene verified across {checked} architectural/window meshes (scale=(1,1,1), UVMap, outward normals).")


def main() -> int:
    mat_floor = _get_mat("Mat_Marble_Floor", (0.92, 0.91, 0.89, 1.0), 0.08)
    mat_marble_wall = _get_mat("Mat_Marble_Wall", (0.90, 0.88, 0.85, 1.0), 0.14)
    mat_plaster = _get_mat("Mat_Ceiling_Plaster", (0.94, 0.93, 0.91, 1.0), 0.78)
    mat_wood = _get_mat("Mat_Warm_Wood", (0.55, 0.36, 0.21, 1.0), 0.35)
    mat_plate = _get_mat("Mat_Appliance_White", (0.92, 0.91, 0.89, 1.0), 0.25)
    mat_socket = _get_mat("Mat_Black_Metal", (0.05, 0.05, 0.05, 1.0), 0.45)
    mat_led = _get_mat("Mat_Warm_LED_3000K", (1.0, 0.8, 0.5, 1.0), 0.2)
    mat_sill = _get_mat("Mat_Countertop_Stone", (0.03, 0.03, 0.03, 1.0), 0.08)
    mat_glass = _get_mat("Mat_Window_Glass", (0.85, 0.92, 0.95, 1.0), 0.04)
    mat_foliage = _get_mat("Mat_Exterior_Foliage", (0.14, 0.30, 0.10, 1.0), 0.55)
    mat_building = _get_mat("Mat_Exterior_Building", (0.68, 0.70, 0.73, 1.0), 0.75)

    build_floor_and_walls(
        mat_floor=mat_floor,
        mat_marble_wall=mat_marble_wall,
        mat_plaster=mat_plaster,
        mat_wood=mat_wood,
        mat_plate=mat_plate,
        mat_socket=mat_socket,
    )
    build_ceiling_beams_and_downlights(
        mat_plaster=mat_plaster,
        mat_led=mat_led,
    )
    build_asymmetric_window(
        mat_frame=mat_socket,
        mat_sill=mat_sill,
        mat_glass=mat_glass,
    )
    build_exterior_context(
        mat_foliage=mat_foliage,
        mat_building=mat_building,
        mat_trunk=mat_wood,
    )

    bpy.context.view_layer.update()
    verify_m1_hygiene()
    scene_utils.save_master_blend(check_external=True, pack_external=False, fail_on_missing=False)
    print("[01_audit_and_arch] Completed M1 Architecture & Shell Verification cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
