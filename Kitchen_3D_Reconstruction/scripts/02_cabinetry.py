#!/usr/bin/env python3
"""
02_cabinetry.py - M2: Cabinetry & Countertop Precision.

Rebuilds all cabinetry, countertops, open wood shelves, undermount sink, and
gooseneck faucet inside Kitchen_Final_Photorealistic.blend (`03_LEFT_CABINETRY`,
`04_RIGHT_CABINETRY`, `06_COUNTERTOPS`) using Blender 5.3.1 headless:

  1. Right Cooking Bay (CONFIRMED 1.450 m, Y=1.350..2.800) & Produce Cubby (Y=0.920..1.325):
     - R_Countertop_Main: EXACTLY 1.450 m (Y=1.350..2.800), X=1.485..2.100, Z=0.815..0.850,
       3 mm edge bevel, with clean drop-in cutout opening (X=1.545..2.015, Y=1.440..2.160)
       for M3's GasHob under-chassis, plus R_Countertop_Upstand (X=2.082..2.100, Z=0.850..0.900).
     - R_BaseCab_Hob_*: 3-drawer handleless hob unit (Y=1.350..2.250) with 3 mm shadow-gap
       reveals, recessed toe-kick, and open-top stretcher-rail carcass.
     - R_BaseCab_Rear_*: Rear base cabinet (Y=2.250..2.800), matching beveled door & toe-kick.
     - R_Countertop_Divider: Flush black granite vertical divider (X=1.495..1.950, Y=1.325..1.350, Z=0.000..0.850).
     - R_Produce_*: 2-tier open produce cubby (Y=0.920..1.325, X=1.500..1.950) clear of
       Wall_Right_Column (X>=1.950) and LG_Fridge (Y<=0.90), capped with flush
       R_Produce_Countertop (X=1.485..1.950, Y=0.920..1.325, Z=0.815..0.850).
  2. Right Upper Cabinetry & Open Walnut Shelf (`04_RIGHT_CABINETRY`):
     - R_OverFridge_*: Y=0.000..0.920, Z=1.860..2.600, X=1.420..2.205 (5 mm clear of alcove outlet).
     - R_UpperCab_Front_*: L-notched around Wall_Right_Column, Z=1.680..2.450 (under Ceiling_Beam_Mid).
     - R_UpperCab_Chimney_*: U-notched around chimney flue duct (X=1.835..2.100, Y=1.665..1.955)
       with >= 5 mm clearance, Z=1.680..2.450.
     - R_WoodShelf_Rear_*: Open hollow 18 mm walnut shelf box (Y=2.185..2.800, X=1.740..2.100,
       Z=1.500..1.680) with recessed top inner LED slot and zero overlap with R_UnderShelf_LED.
     - R_UpperCab_Rear_*: Y=2.185..2.800, Z=1.680..2.450 (under Ceiling_Beam_Rear).
  3. Left Cabinetry, Countertop, Sink/Faucet & Open Walnut Shelf (`03_LEFT_CABINETRY`, `06_COUNTERTOPS`):
     - Washer bay (Y=0.000..0.600) & Dishwasher bay (Y=1.100..1.700) cleanly open.
     - L_BaseCab1_* (Y=0.600..1.100) + L_SinkCab_* (Y=1.700..2.800).
     - L_Countertop_Main (X=0.000..0.615, Y=0.000..2.800, Z=0.815..0.850) with rounded-corner
       undermount sink cutout (X=0.080..0.520, Y=1.780..2.280) + L_Countertop_Upstand.
     - L_WoodShelf_* (open 5-board walnut shelf Z=1.420..1.680, zero self-overlap) +
       L_UpperCab_* (Z=1.680..2.450 cleanly under Ceiling_Beam_Mid/Rear).
     - L_Sink_Basin & L_Sink_Drain: Manifold beveled undermount sink (rounded inner corners).
     - L_Faucet_*: High-arc gooseneck pull-down mixer faucet (36 radial segments, MESH + UVMap).

Saves ONLY to Kitchen_Final_Photorealistic.blend via scene_utils.save_master_blend().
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
# Material Helpers
# ---------------------------------------------------------------------------


def _get_mat(name: str, fallback_rgba=(0.8, 0.8, 0.8, 1.0), roughness=0.5, metallic=0.0) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = scene_utils.create_principled_material(
            name, base_color=fallback_rgba, roughness=roughness, metallic=metallic
        )
    return mat


# ---------------------------------------------------------------------------
# BMesh Finalizer & Parametric Builders
# ---------------------------------------------------------------------------


def _finalize_bmesh(
    name: str,
    bm: bmesh.types.BMesh,
    col_name: str,
    mat: bpy.types.Material,
    bevel_width: float = 0.002,
    bevel_segments: int = 2,
    texel_scale: float = 1.0,
) -> bpy.types.Object:
    """Create unit-scale manifold MESH object with bevel, outward normals, and UVMap."""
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
    scene_utils.assign_material(obj, mat, slot_index=0)

    if bevel_width > 0.0:
        scene_utils.add_bevel(obj, width=bevel_width, segments=bevel_segments, apply_mod=True)

    scene_utils.recalc_normals_outward(obj)
    scene_utils.ensure_uv_map(obj, texel_scale=texel_scale, overwrite=True, use_world_space=True)
    return obj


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
    bevel_width: float = 0.002,
    bevel_segments: int = 2,
    texel_scale: float = 1.0,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
        v.co.y = y0 + (v.co.y + 0.5) * (y1 - y0)
        v.co.z = z0 + (v.co.z + 0.5) * (z1 - z0)
    return _finalize_bmesh(
        name, bm, col_name, mat,
        bevel_width=bevel_width, bevel_segments=bevel_segments, texel_scale=texel_scale,
    )


def build_prism_from_xy(
    name: str,
    pts_xy: list[tuple[float, float]],
    z0: float,
    z1: float,
    col_name: str,
    mat: bpy.types.Material,
    bevel_width: float = 0.0015,
    bevel_segments: int = 2,
    texel_scale: float = 1.0,
) -> bpy.types.Object:
    """Extrude a clean closed 2D polygon (CCW) from z0 to z1 into a manifold solid."""
    bm = bmesh.new()
    bot = [bm.verts.new((x, y, z0)) for x, y in pts_xy]
    top = [bm.verts.new((x, y, z1)) for x, y in pts_xy]
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    n = len(pts_xy)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    return _finalize_bmesh(
        name, bm, col_name, mat,
        bevel_width=bevel_width, bevel_segments=bevel_segments, texel_scale=texel_scale,
    )


def _rounded_rect_quadrants(
    cx0: float,
    cx1: float,
    cy0: float,
    cy1: float,
    radius: float,
    arc_segs: int = 6,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    """
    Return the 4 corner arcs (CCW) for a rounded rectangle [cx0..cx1, cy0..cy1].
    Each corner list includes its start and end tangent points.
    If radius <= 0, each corner list is just the single sharp corner point.
    """
    r = max(0.0, min(radius, 0.45 * (cx1 - cx0), 0.45 * (cy1 - cy0)))
    if r < 1e-5:
        return (
            [(cx0, cy0)],
            [(cx1, cy0)],
            [(cx1, cy1)],
            [(cx0, cy1)],
        )

    def arc(ox, oy, a0, a1):
        pts = []
        for s in range(arc_segs + 1):
            t = s / arc_segs
            ang = a0 + t * (a1 - a0)
            pts.append((ox + r * math.cos(ang), oy + r * math.sin(ang)))
        return pts

    # SW: pi -> 1.5*pi; SE: 1.5*pi -> 2*pi; NE: 0 -> 0.5*pi; NW: 0.5*pi -> pi
    sw = arc(cx0 + r, cy0 + r, math.pi, 1.5 * math.pi)
    se = arc(cx1 - r, cy0 + r, 1.5 * math.pi, 2.0 * math.pi)
    ne = arc(cx1 - r, cy1 - r, 0.0, 0.5 * math.pi)
    nw = arc(cx0 + r, cy1 - r, 0.5 * math.pi, math.pi)
    return sw, se, ne, nw


def build_countertop_with_cutout(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    cx0: float,
    cx1: float,
    cy0: float,
    cy1: float,
    col_name: str,
    mat: bpy.types.Material,
    corner_radius: float = 0.0,
    arc_segs: int = 6,
    bevel_width: float = 0.003,
    bevel_segments: int = 2,
    texel_scale: float = 1.0,
) -> bpy.types.Object:
    """
    Build a watertight manifold countertop slab [x0..x1, y0..y1, z0..z1] with a clean
    rectangular or rounded-corner through-cutout [cx0..cx1, cy0..cy1].
    """
    sw, se, ne, nw = _rounded_rect_quadrants(cx0, cx1, cy0, cy1, corner_radius, arc_segs)

    # 2D ring pairs mapped cleanly from outer perimeter to inner cutout loop:
    # Build top & bottom faces via clean corner fans + 4 straight edge quads.
    bm = bmesh.new()

    def make_ring_verts(z: float):
        # Outer 4 corners
        o_sw = bm.verts.new((x0, y0, z))
        o_se = bm.verts.new((x1, y0, z))
        o_ne = bm.verts.new((x1, y1, z))
        o_nw = bm.verts.new((x0, y1, z))
        # Inner cutout vertices in CCW order: sw + se + ne + nw
        i_sw = [bm.verts.new((px, py, z)) for px, py in sw]
        i_se = [bm.verts.new((px, py, z)) for px, py in se]
        i_ne = [bm.verts.new((px, py, z)) for px, py in ne]
        i_nw = [bm.verts.new((px, py, z)) for px, py in nw]
        inner_all = i_sw + i_se + i_ne + i_nw
        outer_4 = [o_sw, o_se, o_ne, o_nw]
        return outer_4, [i_sw, i_se, i_ne, i_nw], inner_all

    out_b, grp_b, in_b = make_ring_verts(z0)
    out_t, grp_t, in_t = make_ring_verts(z1)

    def add_cap_faces(outer_4, grps, reverse_winding: bool):
        o_sw, o_se, o_ne, o_nw = outer_4
        i_sw, i_se, i_ne, i_nw = grps

        def add_f(verts):
            bm.faces.new(list(reversed(verts)) if reverse_winding else verts)

        # 4 straight edge quads connecting outer corners to inner corner endpoints
        add_f((o_sw, o_se, i_se[0], i_sw[-1]))   # South
        add_f((o_se, o_ne, i_ne[0], i_se[-1]))   # East
        add_f((o_ne, o_nw, i_nw[0], i_ne[-1]))   # North
        add_f((o_nw, o_sw, i_sw[0], i_nw[-1]))   # West

        # Corner arc fans (when corner_radius > 0, len(grp) >= 2)
        for oc, grp in ((o_sw, i_sw), (o_se, i_se), (o_ne, i_ne), (o_nw, i_nw)):
            for idx in range(len(grp) - 1):
                add_f((oc, grp[idx + 1], grp[idx]))

    add_cap_faces(out_t, grp_t, reverse_winding=False)
    add_cap_faces(out_b, grp_b, reverse_winding=True)

    # Outer 4 side walls
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((out_b[i], out_b[j], out_t[j], out_t[i]))

    # Inner cutout walls
    ni = len(in_b)
    for i in range(ni):
        j = (i + 1) % ni
        bm.faces.new((in_b[j], in_b[i], in_t[i], in_t[j]))

    return _finalize_bmesh(
        name, bm, col_name, mat,
        bevel_width=bevel_width, bevel_segments=bevel_segments, texel_scale=texel_scale,
    )


def build_undermount_sink_basin(
    name: str,
    ix0: float,
    ix1: float,
    iy0: float,
    iy1: float,
    z_outer_bot: float,
    z_inner_bot: float,
    z_top: float,
    wall_t: float,
    flange_w: float,
    flange_t: float,
    col_name: str,
    mat: bpy.types.Material,
    corner_radius: float = 0.018,
    arc_segs: int = 6,
) -> bpy.types.Object:
    """
    Build a single watertight manifold beveled undermount sink basin with rounded inner
    corners, solid basin floor, outer wall, and undermount mounting flange.
    """
    sw_in, se_in, ne_in, nw_in = _rounded_rect_quadrants(ix0, ix1, iy0, iy1, corner_radius, arc_segs)
    in_pts = sw_in + se_in + ne_in + nw_in

    ox0, ox1 = ix0 - wall_t, ix1 + wall_t
    oy0, oy1 = iy0 - wall_t, iy1 + wall_t
    fx0, fx1 = ix0 - flange_w, ix1 + flange_w
    fy0, fy1 = iy0 - flange_w, iy1 + flange_w
    z_flange_bot = z_top - flange_t

    sw_out, se_out, ne_out, nw_out = _rounded_rect_quadrants(ox0, ox1, oy0, oy1, corner_radius + wall_t, arc_segs)
    out_pts = sw_out + se_out + ne_out + nw_out

    sw_fl, se_fl, ne_fl, nw_fl = _rounded_rect_quadrants(fx0, fx1, fy0, fy1, corner_radius + flange_w, arc_segs)
    fl_pts = sw_fl + se_fl + ne_fl + nw_fl

    n = len(in_pts)
    bm = bmesh.new()

    # Rings from bottom to top:
    # 0: outer bottom (z_outer_bot)
    # 1: outer wall at flange underside (z_flange_bot)
    # 2: flange outer bottom (z_flange_bot)
    # 3: flange outer top (z_top)
    # 4: inner lip top (z_top)
    # 5: inner floor perimeter (z_inner_bot)
    r_ob = [bm.verts.new((x, y, z_outer_bot)) for x, y in out_pts]
    r_om = [bm.verts.new((x, y, z_flange_bot)) for x, y in out_pts]
    r_fb = [bm.verts.new((x, y, z_flange_bot)) for x, y in fl_pts]
    r_ft = [bm.verts.new((x, y, z_top)) for x, y in fl_pts]
    r_it = [bm.verts.new((x, y, z_top)) for x, y in in_pts]
    r_ib = [bm.verts.new((x, y, z_inner_bot)) for x, y in in_pts]

    # Bottom cap (outer underside) & inner floor cap
    bm.faces.new(list(reversed(r_ob)))
    bm.faces.new(r_ib)

    # Connect rings around perimeter
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((r_ob[i], r_ob[j], r_om[j], r_om[i]))  # outer basin wall
        bm.faces.new((r_om[i], r_om[j], r_fb[j], r_fb[i]))  # flange underside
        bm.faces.new((r_fb[i], r_fb[j], r_ft[j], r_ft[i]))  # flange outer rim
        bm.faces.new((r_ft[i], r_ft[j], r_it[j], r_it[i]))  # top mounting rim
        bm.faces.new((r_it[i], r_it[j], r_ib[j], r_ib[i]))  # inner basin wall

    return _finalize_bmesh(
        name, bm, col_name, mat,
        bevel_width=0.002, bevel_segments=2, texel_scale=1.5,
    )


def build_cylinder(
    name: str,
    center_xyz: tuple[float, float, float],
    radius1: float,
    radius2: float,
    depth: float,
    col_name: str,
    mat: bpy.types.Material,
    segments: int = 36,
    bevel_width: float = 0.001,
    bevel_segments: int = 1,
    axis: str = "Z",
    texel_scale: float = 2.0,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    if axis == "X":
        bmesh.ops.rotate(bm, matrix=Matrix.Rotation(math.pi * 0.5, 3, "Y"), verts=bm.verts)
    elif axis == "Y":
        bmesh.ops.rotate(bm, matrix=Matrix.Rotation(math.pi * 0.5, 3, "X"), verts=bm.verts)
    cx, cy, cz = center_xyz
    for v in bm.verts:
        v.co.x += cx
        v.co.y += cy
        v.co.z += cz
    return _finalize_bmesh(
        name, bm, col_name, mat,
        bevel_width=bevel_width, bevel_segments=bevel_segments, texel_scale=texel_scale,
    )


def build_swept_tube(
    name: str,
    points: list[Vector],
    radii: list[float],
    col_name: str,
    mat: bpy.types.Material,
    radial_segs: int = 36,
    texel_scale: float = 2.0,
) -> bpy.types.Object:
    """Sweep a circular cross-section along 3D spine points using parallel transport frames."""
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []

    n_pts = len(points)
    prev_t = (points[1] - points[0]).normalized()
    # Choose initial normal perpendicular to prev_t (Y axis works cleanly for XZ gooseneck)
    ref = Vector((0.0, 1.0, 0.0)) if abs(prev_t.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    n_vec = prev_t.cross(ref).normalized()
    b_vec = prev_t.cross(n_vec).normalized()

    for i, p in enumerate(points):
        if i == 0:
            t = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            t = (points[-1] - points[-2]).normalized()
        else:
            t = (points[i + 1] - points[i - 1]).normalized()

        if i > 0:
            rot_q = prev_t.rotation_difference(t)
            n_vec = (rot_q @ n_vec).normalized()
            b_vec = t.cross(n_vec).normalized()
            prev_t = t

        r = radii[i]
        ring = []
        for s in range(radial_segs):
            ang = 2.0 * math.pi * s / radial_segs
            offset = n_vec * (r * math.cos(ang)) + b_vec * (r * math.sin(ang))
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    for i in range(n_pts - 1):
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))

    return _finalize_bmesh(
        name, bm, col_name, mat,
        bevel_width=0.0, bevel_segments=1, texel_scale=texel_scale,
    )


# ---------------------------------------------------------------------------
# Section 1 & 2: Right Cabinetry & Countertops
# ---------------------------------------------------------------------------


def build_right_cooking_bay_and_produce(
    mat_ivory: bpy.types.Material,
    mat_stone: bpy.types.Material,
) -> None:
    """
    Build CONFIRMED 1.450 m Right Cooking Bay (Y=1.350..2.800),
    flush Black Granite Divider (Y=1.325..1.350), and
    2-Tier Open Produce Cubby (Y=0.920..1.325).
    """
    col_cab = scene_utils.COL_RIGHT_CABINETRY
    col_ct = scene_utils.COL_COUNTERTOPS

    # 1. R_Countertop_Main: EXACTLY 1.450 m (Y=1.350..2.800), X=1.485..2.100, Z=0.815..0.850
    #    With clean drop-in hob cutout opening X=1.545..2.015, Y=2.040..2.760
    build_countertop_with_cutout(
        "R_Countertop_Main",
        x0=1.485, x1=2.100,
        y0=1.350, y1=2.800,
        z0=0.815, z1=0.850,
        cx0=1.545, cx1=2.015,
        cy0=2.040, cy1=2.760,
        col_name=col_ct,
        mat=mat_stone,
        corner_radius=0.005,
        arc_segs=3,
        bevel_width=0.003,
        bevel_segments=2,
        texel_scale=0.6,
    )

    # R_Countertop_Upstand: X=2.082..2.100, Y=1.350..2.800, Z=0.850..0.900
    build_box(
        "R_Countertop_Upstand",
        2.082, 2.100,
        1.350, 2.800,
        0.850, 0.900,
        col_ct, mat_stone,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.6,
    )

    # R_Countertop_Divider: Flush black granite vertical divider (X=1.495..1.950, Y=1.325..1.350, Z=0.000..0.850)
    build_box(
        "R_Countertop_Divider",
        1.495, 1.950,
        1.325, 1.350,
        0.000, 0.850,
        col_ct, mat_stone,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.6,
    )

    # R_Produce_Countertop: Flush granite cap over 2-tier produce cubby (Y=0.920..1.325)
    build_box(
        "R_Produce_Countertop",
        1.485, 1.950,
        0.920, 1.325,
        0.815, 0.850,
        col_ct, mat_stone,
        bevel_width=0.003, bevel_segments=2, texel_scale=0.6,
    )

    # 2. R_BaseCab_Hob_* (3-Drawer Hob Unit: Y=1.900..2.800, 0.900 m wide)
    build_box(
        "R_BaseCab_Hob_Toekick",
        1.560, 2.100,
        1.900, 2.800,
        0.000, 0.100,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )

    # Realistic open-top stretcher-rail carcass for hob drop-in chassis clearance:
    # Build as single watertight 3D mesh (bottom + 2 side panels + back + front/rear top rails)
    bm_hob = bmesh.new()
    hob_parts = [
        (1.520, 2.100, 1.900, 2.800, 0.100, 0.118),  # bottom board
        (1.520, 2.100, 1.900, 1.918, 0.118, 0.815),  # front gable
        (1.520, 2.100, 2.782, 2.800, 0.118, 0.815),  # rear gable
        (2.082, 2.100, 1.918, 2.782, 0.118, 0.815),  # back board
        (1.520, 1.545, 1.918, 2.782, 0.790, 0.815),  # front top stretcher rail
        (2.025, 2.082, 1.918, 2.782, 0.790, 0.815),  # rear top stretcher rail
    ]
    for px0, px1, py0, py1, pz0, pz1 in hob_parts:
        res = bmesh.ops.create_cube(bm_hob, size=1.0)
        for v in res["verts"]:
            v.co.x = px0 + (v.co.x + 0.5) * (px1 - px0)
            v.co.y = py0 + (v.co.y + 0.5) * (py1 - py0)
            v.co.z = pz0 + (v.co.z + 0.5) * (pz1 - pz0)
    _finalize_bmesh(
        "R_BaseCab_Hob_Carcass", bm_hob, col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )

    # 3 stacked handleless drawer fronts with 3 mm shadow-gap reveals
    drawer_z_ranges = [
        ("R_BaseCab_Hob_Drawer_01", 0.102, 0.340),
        ("R_BaseCab_Hob_Drawer_02", 0.343, 0.580),
        ("R_BaseCab_Hob_Drawer_03", 0.583, 0.813),
    ]
    for dname, dz0, dz1 in drawer_z_ranges:
        build_box(
            dname,
            1.500, 1.520,
            1.902, 2.798,
            dz0, dz1,
            col_cab, mat_ivory,
            bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
        )

    # 3. R_BaseCab_Rear_* (Front-Bay Base Cabinet: Y=1.350..1.900, 0.550 m wide)
    build_box(
        "R_BaseCab_Rear_Toekick",
        1.560, 2.100,
        1.350, 1.900,
        0.000, 0.100,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_BaseCab_Rear_Carcass",
        1.520, 2.100,
        1.350, 1.900,
        0.100, 0.815,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_BaseCab_Rear_Door",
        1.500, 1.520,
        1.352, 1.898,
        0.102, 0.813,
        col_cab, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )

    # 4. R_Produce_* (2-Tier Produce Open Cubby: Y=0.920..1.325, X=1.500..1.950)
    #    All panels strictly non-overlapping and clear of Wall_Right_Column (X>=1.950)
    build_box(
        "R_Produce_Toekick",
        1.550, 1.950,
        0.920, 1.325,
        0.000, 0.100,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_Produce_LeftPanel",
        1.500, 1.950,
        0.920, 0.940,
        0.100, 0.815,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_Produce_RightPanel",
        1.500, 1.950,
        1.305, 1.325,
        0.100, 0.815,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_Produce_BackPanel",
        1.930, 1.950,
        0.940, 1.305,
        0.100, 0.815,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_Produce_BottomShelf",
        1.500, 1.930,
        0.940, 1.305,
        0.100, 0.120,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_Produce_MidShelf",
        1.500, 1.930,
        0.940, 1.305,
        0.455, 0.475,
        col_cab, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )


def build_right_upper_cabinetry(
    mat_ivory: bpy.types.Material,
    mat_wood: bpy.types.Material,
) -> None:
    """
    Build right upper cabinets & open walnut shelf (`04_RIGHT_CABINETRY`):
      - R_OverFridge_* (Y=0.000..0.920, Z=1.860..2.600)
      - R_UpperCab_Front_* (Y=0.920..1.498, Z=1.680..2.450, L-notched around Wall_Right_Column)
      - R_UpperCab_Chimney_* (Y=1.500..2.185, Z=1.680..2.450, U-notched around chimney flue)
      - R_WoodShelf_Rear_* (Y=2.185..2.800, X=1.740..2.100, Z=1.500..1.680, open hollow 18 mm walnut box)
      - R_UpperCab_Rear_* (Y=2.185..2.800, Z=1.680..2.450)
    """
    col = scene_utils.COL_RIGHT_CABINETRY

    # 1. R_OverFridge_* (X=1.420..2.205, 5 mm clear of Wall_Outlet_FridgeAlcove at X=2.210..2.220)
    build_box(
        "R_OverFridge_Carcass",
        1.440, 2.205,
        0.000, 0.920,
        1.860, 2.600,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_OverFridge_Door_01",
        1.420, 1.440,
        0.003, 0.458,
        1.863, 2.597,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_OverFridge_Door_02",
        1.420, 1.440,
        0.462, 0.917,
        1.863, 2.597,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )

    # 2. R_UpperCab_Front_* (L-notched around Wall_Right_Column X=1.950..2.370, Y=0.920..1.350)
    #    Z=1.680..2.450 stops cleanly under Ceiling_Beam_Mid (Z=2.450..2.650)
    pts_front_carcass = [
        (1.760, 0.920),
        (1.950, 0.920),
        (1.950, 1.350),
        (2.100, 1.350),
        (2.100, 1.498),
        (1.760, 1.498),
    ]
    build_prism_from_xy(
        "R_UpperCab_Front_Carcass",
        pts_front_carcass,
        1.680, 2.450,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_UpperCab_Front_Door",
        1.740, 1.760,
        0.923, 1.496,
        1.683, 2.447,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )

    # 3. R_WoodShelf_Rear_*: Open hollow 18 mm walnut shelf box (Y=1.500..2.023, X=1.740..2.100, Z=1.500..1.680)
    #    Open toward walkway (-X), zero overlap with R_UnderShelf_LED (Z=1.495..1.500),
    #    recessed 4 mm LED slot carved on inner ceiling of top board (X=2.025..2.065, Z=1.662..1.666)
    t_wood = 0.018
    build_box(
        "R_WoodShelf_Rear_Bottom",
        1.740, 2.100,
        1.500, 2.023,
        1.500, 1.500 + t_wood,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    # Top board with clean stepped recessed inner LED groove on underside (X=2.025..2.065)
    bm_top = bmesh.new()
    top_segs = [
        (1.740, 2.025, 1.500, 2.023, 1.680 - t_wood, 1.680),  # front lip
        (2.025, 2.065, 1.500, 2.023, 1.680 - t_wood + 0.004, 1.680),  # recessed LED slot
        (2.065, 2.100, 1.500, 2.023, 1.680 - t_wood, 1.680),  # rear lip
    ]
    for px0, px1, py0, py1, pz0, pz1 in top_segs:
        res = bmesh.ops.create_cube(bm_top, size=1.0)
        for v in res["verts"]:
            v.co.x = px0 + (v.co.x + 0.5) * (px1 - px0)
            v.co.y = py0 + (v.co.y + 0.5) * (py1 - py0)
            v.co.z = pz0 + (v.co.z + 0.5) * (pz1 - pz0)
    bmesh.ops.remove_doubles(bm_top, verts=bm_top.verts, dist=1e-5)
    _finalize_bmesh(
        "R_WoodShelf_Rear_Top", bm_top, col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )

    build_box(
        "R_WoodShelf_Rear_EndFront",
        1.740, 2.100,
        1.500, 1.500 + t_wood,
        1.500 + t_wood, 1.680 - t_wood,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    build_box(
        "R_WoodShelf_Rear_EndRear",
        1.740, 2.100,
        2.023 - t_wood, 2.023,
        1.500 + t_wood, 1.680 - t_wood,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    build_box(
        "R_WoodShelf_Rear_Back",
        2.100 - t_wood, 2.100,
        1.500 + t_wood, 2.023 - t_wood,
        1.500 + t_wood, 1.680 - t_wood,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )

    # 4. R_UpperCab_Rear_* (Y=1.500..2.023, Z=1.680..2.450)
    build_box(
        "R_UpperCab_Rear_Carcass",
        1.760, 2.100,
        1.500, 2.023,
        1.680, 2.450,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_UpperCab_Rear_Door_01",
        1.740, 1.760,
        1.502, 1.760,
        1.683, 2.447,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_UpperCab_Rear_Door_02",
        1.740, 1.760,
        1.763, 2.021,
        1.683, 2.447,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )

    # 5. R_UpperCab_Chimney_* (Y=2.025..2.800, Z=1.680..2.450, under Ceiling_Beam_Rear)
    #    U-notched around flue duct clearance zone X=1.835..2.100, Y=2.265..2.555
    pts_chim_carcass = [
        (1.760, 2.025),
        (2.100, 2.025),
        (2.100, 2.265),
        (1.835, 2.265),
        (1.835, 2.555),
        (2.100, 2.555),
        (2.100, 2.800),
        (1.760, 2.800),
    ]
    build_prism_from_xy(
        "R_UpperCab_Chimney_Carcass",
        pts_chim_carcass,
        1.680, 2.450,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_UpperCab_Chimney_Door_01",
        1.740, 1.760,
        2.027, 2.411,
        1.683, 2.447,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "R_UpperCab_Chimney_Door_02",
        1.740, 1.760,
        2.414, 2.798,
        1.683, 2.447,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )


# ---------------------------------------------------------------------------
# Section 3: Left Cabinetry, Countertop, Sink & Faucet
# ---------------------------------------------------------------------------


def build_left_cabinetry_and_shelf(
    mat_ivory: bpy.types.Material,
    mat_wood: bpy.types.Material,
) -> None:
    """
    Build left base cabinets (preserving Washer Y=0.00..0.60 and Dishwasher Y=1.10..1.70 bays),
    open walnut wood shelf (Z=1.420..1.680), and upper cabinets (Z=1.680..2.450, clear of beams).
    """
    col = scene_utils.COL_LEFT_CABINETRY

    # 1. L_BaseCab1_* (Y=0.600..1.100 between LG_Washer and Dishwasher)
    build_box(
        "L_BaseCab1_Toekick",
        0.000, 0.520,
        0.600, 1.100,
        0.000, 0.080,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_BaseCab1_Carcass",
        0.000, 0.560,
        0.600, 1.100,
        0.080, 0.815,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_BaseCab1_DoorFront",
        0.560, 0.580,
        0.603, 1.097,
        0.083, 0.647,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_BaseCab1_DrawerFront",
        0.560, 0.580,
        0.603, 1.097,
        0.650, 0.812,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )

    # 2. L_SinkCab_* (Y=1.700..2.800: mid bay Y=1.700..2.150 + rear under-sink bay Y=2.150..2.800)
    build_box(
        "L_SinkCab_Toekick",
        0.000, 0.520,
        1.700, 2.800,
        0.000, 0.080,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_SinkCab_Carcass_Rear",
        0.000, 0.560,
        1.700, 2.150,
        0.080, 0.815,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_SinkCab_Carcass_Under",
        0.000, 0.560,
        2.150, 2.800,
        0.080, 0.610,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_SinkCab_Door_01",
        0.560, 0.580,
        1.703, 2.147,
        0.083, 0.812,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_SinkCab_Door_02",
        0.560, 0.580,
        2.153, 2.473,
        0.083, 0.812,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )
    build_box(
        "L_SinkCab_Door_03",
        0.560, 0.580,
        2.477, 2.797,
        0.083, 0.812,
        col, mat_ivory,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
    )

    # 3. L_WoodShelf_* (open 5-board walnut shelf Z=1.420..1.680, zero self-overlap)
    #    Bottom top=1.445 (supports SpiceJar_1..5 & shelf plant), Top bottom=1.655 (clears L_InShelf_LED)
    build_box(
        "L_WoodShelf_Bottom",
        0.000, 0.320,
        0.000, 2.800,
        1.420, 1.445,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    build_box(
        "L_WoodShelf_Top",
        0.000, 0.320,
        0.000, 2.800,
        1.655, 1.680,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    build_box(
        "L_WoodShelf_EndFront",
        0.000, 0.320,
        0.000, 0.018,
        1.445, 1.655,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    build_box(
        "L_WoodShelf_EndRear",
        0.000, 0.320,
        2.782, 2.800,
        1.445, 1.655,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )
    build_box(
        "L_WoodShelf_Back",
        0.000, 0.018,
        0.018, 2.782,
        1.445, 1.655,
        col, mat_wood,
        bevel_width=0.0015, bevel_segments=2, texel_scale=1.0,
    )

    # 4. L_UpperCab_* (Z=1.680..2.450 cleanly below Ceiling_Beam_Mid & Ceiling_Beam_Rear)
    build_box(
        "L_UpperCab_Carcass",
        0.000, 0.320,
        0.000, 2.800,
        1.680, 2.450,
        col, mat_ivory,
        bevel_width=0.0015, bevel_segments=2, texel_scale=0.8,
    )
    n_doors = 6
    gap = 0.004
    usable = 2.800 - (n_doors + 1) * gap
    door_w = usable / n_doors
    for idx in range(n_doors):
        dy0 = gap + idx * (door_w + gap)
        dy1 = dy0 + door_w
        build_box(
            f"L_UpperCab_Door_{idx + 1:02d}",
            0.320, 0.340,
            dy0, dy1,
            1.683, 2.447,
            col, mat_ivory,
            bevel_width=0.002, bevel_segments=2, texel_scale=0.8,
        )


def build_left_countertop_sink_and_faucet(
    mat_stone: bpy.types.Material,
    mat_sink: bpy.types.Material,
    mat_steel: bpy.types.Material,
) -> None:
    """
    Build L_Countertop_Main (X=0.000..0.615, Y=0.000..2.800, Z=0.815..0.850 with rounded-corner
    sink cutout X=0.080..0.520, Y=1.780..2.280), L_Countertop_Upstand, manifold beveled undermount
    L_Sink_Basin + L_Sink_Drain, and smooth 36-segment MESH gooseneck pull-down faucet L_Faucet_*.
    """
    col = scene_utils.COL_COUNTERTOPS

    # 1. L_Countertop_Main (single seamless manifold slab with rounded-corner sink cutout)
    #    Sink positioned 1 inch (0.025 m) from rear window wall Y=2.800 -> Y=2.275..2.775
    build_countertop_with_cutout(
        "L_Countertop_Main",
        x0=0.000, x1=0.615,
        y0=0.000, y1=2.800,
        z0=0.815, z1=0.850,
        cx0=0.080, cx1=0.520,
        cy0=2.275, cy1=2.775,
        col_name=col,
        mat=mat_stone,
        corner_radius=0.018,
        arc_segs=6,
        bevel_width=0.003,
        bevel_segments=2,
        texel_scale=0.6,
    )

    # L_Countertop_Upstand (X=0.000..0.018, Y=0.000..2.800, Z=0.850..0.900)
    build_box(
        "L_Countertop_Upstand",
        0.000, 0.018,
        0.000, 2.800,
        0.850, 0.900,
        col, mat_stone,
        bevel_width=0.002, bevel_segments=2, texel_scale=0.6,
    )

    # 2. L_Sink_Basin (manifold beveled undermount black composite sink, zero overlap with L_Countertop_Main)
    build_undermount_sink_basin(
        "L_Sink_Basin",
        ix0=0.080, ix1=0.520,
        iy0=2.275, iy1=2.775,
        z_outer_bot=0.620,
        z_inner_bot=0.635,
        z_top=0.815,
        wall_t=0.012,
        flange_w=0.022,
        flange_t=0.014,
        col_name=col,
        mat=mat_sink,
        corner_radius=0.018,
        arc_segs=6,
    )

    # L_Sink_Drain: beveled stainless drain basket resting flush on z_inner_bot=0.635
    build_cylinder(
        "L_Sink_Drain",
        center_xyz=(0.300, 2.525, 0.639),
        radius1=0.046,
        radius2=0.043,
        depth=0.008,
        col_name=col,
        mat=mat_steel,
        segments=36,
        bevel_width=0.001,
        bevel_segments=1,
    )

    # 3. L_Faucet_*: Wall-mounted stainless-steel mixer tap on Wall_Left (X=0.000) above sink
    fy = 2.525
    fz = 1.060

    # Sleek beveled wall escutcheon plate flush against Wall_Left (X=0.000..0.012)
    build_box(
        "L_Faucet_WallPlate",
        0.000, 0.012,
        fy - 0.085, fy + 0.035,
        fz - 0.028, fz + 0.028,
        col, mat_steel,
        bevel_width=0.002, bevel_segments=2, texel_scale=2.0,
    )

    # Mixer valve housing & single-lever handle on -Y side of spout
    build_cylinder(
        "L_Faucet_MixerBody",
        center_xyz=(0.030, fy - 0.055, fz),
        radius1=0.020,
        radius2=0.018,
        depth=0.036,
        col_name=col,
        mat=mat_steel,
        segments=36,
        bevel_width=0.0015,
        bevel_segments=2,
        axis="X",
    )
    build_cylinder(
        "L_Faucet_LeverBoss",
        center_xyz=(0.053, fy - 0.055, fz),
        radius1=0.012,
        radius2=0.011,
        depth=0.012,
        col_name=col,
        mat=mat_steel,
        segments=32,
        bevel_width=0.001,
        bevel_segments=1,
        axis="X",
    )
    build_cylinder(
        "L_Faucet_Lever",
        center_xyz=(0.062, fy - 0.055, fz + 0.034),
        radius1=0.0045,
        radius2=0.0038,
        depth=0.068,
        col_name=col,
        mat=mat_steel,
        segments=24,
        bevel_width=0.0008,
        bevel_segments=1,
        axis="Z",
    )

    # Spout wall collar at (X=0.021, Y=fy, Z=fz)
    build_cylinder(
        "L_Faucet_SpoutBase",
        center_xyz=(0.021, fy, fz),
        radius1=0.017,
        radius2=0.015,
        depth=0.018,
        col_name=col,
        mat=mat_steel,
        segments=36,
        bevel_width=0.0015,
        bevel_segments=2,
        axis="X",
    )

    # Smooth 36-segment wall-mounted swivel spout extending over sink center (X=0.265, Z=0.975)
    spine_pts: list[Vector] = []
    spine_radii: list[float] = []

    # Horizontal projection from X=0.028 to 0.215 at Z=fz
    for k in range(5):
        t = k / 4.0
        spine_pts.append(Vector((0.028 + t * (0.215 - 0.028), fy, fz)))
        spine_radii.append(0.011)

    # 90-degree downward bend centered at (X=0.215, Z=fz - 0.050), R=0.050
    bend_r = 0.050
    bend_cx = 0.215
    bend_cz = fz - bend_r
    n_arc = 14
    for k in range(1, n_arc + 1):
        ang = math.pi * 0.5 * (1.0 - k / n_arc)  # pi/2 -> 0
        px = bend_cx + bend_r * math.cos(ang)
        pz = bend_cz + bend_r * math.sin(ang)
        spine_pts.append(Vector((px, fy, pz)))
        spine_radii.append(0.011)

    # Flared aerator nozzle tip descending to Z=0.975 over sink
    tip_x = bend_cx + bend_r
    nozzle_steps = [
        (1.000, 0.011),
        (0.992, 0.0135),
        (0.982, 0.0150),
        (0.975, 0.0160),
    ]
    for nz, nr in nozzle_steps:
        spine_pts.append(Vector((tip_x, fy, nz)))
        spine_radii.append(nr)

    build_swept_tube(
        "L_Faucet_Spout",
        points=spine_pts,
        radii=spine_radii,
        col_name=col,
        mat=mat_steel,
        radial_segs=36,
        texel_scale=2.0,
    )


# ---------------------------------------------------------------------------
# Hygiene Verification for M2 Collections
# ---------------------------------------------------------------------------


def verify_m2_hygiene() -> None:
    target_cols = {
        scene_utils.COL_LEFT_CABINETRY,
        scene_utils.COL_RIGHT_CABINETRY,
        scene_utils.COL_COUNTERTOPS,
    }
    checked = 0
    for col_name in target_cols:
        col = bpy.data.collections.get(col_name)
        if col is None:
            raise RuntimeError(f"Missing expected collection '{col_name}'")
        for obj in col.objects:
            if obj.type in {"CURVE", "FONT"}:
                raise RuntimeError(f"Unconverted {obj.type} object '{obj.name}' in '{col_name}'")
            if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
                raise RuntimeError(f"Non-unit scale on '{obj.name}': {tuple(obj.scale)}")
            if obj.type == "MESH":
                if "UVMap" not in obj.data.uv_layers:
                    raise RuntimeError(f"Missing UVMap on '{obj.name}'")
                vol = scene_utils.recalc_normals_outward(obj)
                if vol < -1e-9:
                    raise RuntimeError(f"Negative signed volume on '{obj.name}': {vol}")
                checked += 1

    # Programmatically confirm 1.450 m right cooking bay dimensions
    bpy.context.view_layer.update()
    r_ct = bpy.data.objects.get("R_Countertop_Main")
    _, _, r_ct_dims, _ = scene_utils.world_bbox(r_ct)
    r_ct_min, r_ct_max, _, _ = scene_utils.world_bbox(r_ct)
    if abs(r_ct_dims.y - 1.450) > 0.002 or abs(r_ct_min.y - 1.350) > 0.002 or abs(r_ct_max.y - 2.800) > 0.002:
        raise RuntimeError(
            f"R_Countertop_Main Y-bounds [{r_ct_min.y:.4f}, {r_ct_max.y:.4f}] len={r_ct_dims.y:.4f} != 1.450 m"
        )

    r_base_objs = [
        o for o in bpy.data.collections[scene_utils.COL_RIGHT_CABINETRY].objects
        if o.name.startswith("R_BaseCab_")
    ]
    rb_min, rb_max, rb_dims, _ = scene_utils.world_bbox(r_base_objs)
    if abs(rb_dims.y - 1.450) > 0.002 or abs(rb_min.y - 1.350) > 0.002 or abs(rb_max.y - 2.800) > 0.002:
        raise RuntimeError(
            f"Combined R_BaseCab_* Y-bounds [{rb_min.y:.4f}, {rb_max.y:.4f}] len={rb_dims.y:.4f} != 1.450 m"
        )

    print(
        f"[02_cabinetry] M2 hygiene verified across {checked} meshes: "
        f"R_Countertop_Main Y=[{r_ct_min.y:.4f}, {r_ct_max.y:.4f}] ({r_ct_dims.y:.4f} m), "
        f"R_BaseCab_* Y=[{rb_min.y:.4f}, {rb_max.y:.4f}] ({rb_dims.y:.4f} m)."
    )


def main() -> int:
    # Clear and rebuild owned M2 collections cleanly & idempotently
    for col_name in (
        scene_utils.COL_LEFT_CABINETRY,
        scene_utils.COL_RIGHT_CABINETRY,
        scene_utils.COL_COUNTERTOPS,
    ):
        scene_utils.ensure_collection(col_name)
        scene_utils.clear_collection_objects(col_name, purge_orphans=True)

    mat_ivory = _get_mat("Mat_Cabinet_Ivory", (0.86, 0.79, 0.69, 1.0), roughness=0.10)
    mat_stone = _get_mat("Mat_Countertop_Stone", (0.03, 0.03, 0.03, 1.0), roughness=0.06)
    mat_wood = _get_mat("Mat_Warm_Wood", (0.55, 0.36, 0.21, 1.0), roughness=0.32)
    mat_sink = _get_mat("Mat_Black_Metal", (0.04, 0.04, 0.04, 1.0), roughness=0.40, metallic=0.2)
    mat_steel = _get_mat("Mat_Stainless_Steel", (0.76, 0.77, 0.79, 1.0), roughness=0.22, metallic=0.95)

    build_right_cooking_bay_and_produce(mat_ivory=mat_ivory, mat_stone=mat_stone)
    build_right_upper_cabinetry(mat_ivory=mat_ivory, mat_wood=mat_wood)
    build_left_cabinetry_and_shelf(mat_ivory=mat_ivory, mat_wood=mat_wood)
    build_left_countertop_sink_and_faucet(mat_stone=mat_stone, mat_sink=mat_sink, mat_steel=mat_steel)

    bpy.context.view_layer.update()
    verify_m2_hygiene()
    scene_utils.save_master_blend(check_external=True, pack_external=False, fail_on_missing=False)
    print("[02_cabinetry] Completed M2 Cabinetry & Countertop Precision cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
