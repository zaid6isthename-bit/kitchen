#!/usr/bin/env python3
"""
Gate 1 Automated QA Inspection Script for Kitchen 3D Reconstruction.

Runs inside Blender 5.3.1 headless mode:
    blender.exe --background Kitchen_Final_Photorealistic.blend --python scripts/qa_inspect.py
    blender.exe --background Kitchen_Final_Photorealistic.blend --python scripts/qa_inspect.py -- --stage pre_glb

Exits 0 on full PASS, non-zero (1) on any failure.
Never modifies scene data or product files.
"""

import argparse
import json
import os
import struct
import sys

import bmesh
import bpy
import mathutils


EXPORTABLE_COLLECTIONS = {
    "00_ARCHITECTURE",
    "01_FLOOR_AND_WALLS",
    "02_CEILING_AND_LIGHTING",
    "03_LEFT_CABINETRY",
    "04_RIGHT_CABINETRY",
    "05_APPLIANCES",
    "06_COUNTERTOPS",
    "07_WINDOW_AND_FRAMES",
    "08_DECOR_AND_ACCESSORIES",
}

ALLOWED_HISTORICAL_BLENDS = {
    "Kitchen_Final_Photorealistic.blend",
    "Kitchen_Final.blend",
    "Kitchen_Final_Pre_Phase2.blend",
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

MAX_GLB_TRIS = 120_000
MAX_GLB_BYTES = 25 * 1024 * 1024
EPS_OVERLAP = 0.002
EPS_GAP = 0.002
EPS_DIM = 0.002
EPS_SCALE = 1e-4


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Kitchen 3D QA Gate 1 Inspector")
    parser.add_argument(
        "--stage",
        choices=("pre_glb", "full"),
        default="full",
        help="Run 'pre_glb' before Milestone 8 or 'full' (default) including GLB checks.",
    )
    parser.add_argument(
        "--glb",
        default=None,
        help="Optional override path to kitchen_walkthrough.glb",
    )
    return parser.parse_args(argv)


def get_project_root():
    if bpy.data.filepath:
        return os.path.dirname(os.path.abspath(bpy.data.filepath))
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def obj_in_exportable_collection(obj):
    return any(c.name in EXPORTABLE_COLLECTIONS for c in obj.users_collection)


def get_eval_aabb(obj, depsgraph):
    """Return (min_xyz, max_xyz) in world space using evaluated mesh verts when available."""
    if obj.type == "MESH":
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            if len(me.vertices) > 0:
                mw = obj.matrix_world
                xs, ys, zs = [], [], []
                for v in me.vertices:
                    co = mw @ v.co
                    xs.append(co.x)
                    ys.append(co.y)
                    zs.append(co.z)
                return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))
        finally:
            eval_obj.to_mesh_clear()

    pts = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    return (
        (min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)),
        (max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)),
    )


def merge_aabbs(aabbs):
    return (
        (
            min(a[0][0] for a in aabbs),
            min(a[0][1] for a in aabbs),
            min(a[0][2] for a in aabbs),
        ),
        (
            max(a[1][0] for a in aabbs),
            max(a[1][1] for a in aabbs),
            max(a[1][2] for a in aabbs),
        ),
    )


def check_1_single_master_and_assets(project_root):
    errors = []
    warnings = []

    active_blend = os.path.basename(bpy.data.filepath) if bpy.data.filepath else ""
    if active_blend != "Kitchen_Final_Photorealistic.blend":
        errors.append(
            f"Active .blend is '{active_blend}', expected 'Kitchen_Final_Photorealistic.blend'."
        )

    extra_blends = []
    for entry in sorted(os.listdir(project_root)):
        if entry.lower().endswith(".blend"):
            if entry not in ALLOWED_HISTORICAL_BLENDS:
                extra_blends.append(entry)
    if extra_blends:
        errors.append(
            f"Conflicting duplicate master .blend files found in project root: {extra_blends}"
        )

    missing_images = []
    image_count = 0
    for img in bpy.data.images:
        if img.source in {"GENERATED", "VIEWER"} or img.name in {
            "Render Result",
            "Viewer Node",
        }:
            continue
        image_count += 1
        if img.packed_file is not None:
            continue
        raw_path = img.filepath
        if not raw_path:
            missing_images.append(f"{img.name} (<empty filepath>, unpacked)")
            continue
        abs_path = bpy.path.abspath(raw_path, library=img.library)
        if not os.path.exists(abs_path):
            missing_images.append(f"{img.name} -> {abs_path}")

    if missing_images:
        errors.append(f"Missing external image paths ({len(missing_images)}): {missing_images}")

    missing_fonts = []
    font_count = 0
    for fnt in bpy.data.fonts:
        if fnt.filepath == "<builtin>" or fnt.packed_file is not None:
            continue
        font_count += 1
        abs_path = bpy.path.abspath(fnt.filepath, library=fnt.library)
        if not abs_path or not os.path.exists(abs_path):
            missing_fonts.append(f"{fnt.name} -> {abs_path}")

    if missing_fonts:
        errors.append(f"Missing external font paths ({len(missing_fonts)}): {missing_fonts}")

    manifest_path = os.path.join(project_root, "assets", "ASSET_MANIFEST.md")
    manifest_rows = 0
    if not os.path.exists(manifest_path):
        errors.append(f"Missing asset manifest: {manifest_path}")
    else:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s.startswith("|"):
                    continue
                if s.startswith("| Asset Name") or set(s.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                    continue
                if len([c for c in s.split("|") if c.strip()]) >= 4:
                    manifest_rows += 1
        if manifest_rows == 0:
            errors.append(f"Asset manifest '{manifest_path}' contains 0 asset rows.")

    return {
        "passed": len(errors) == 0,
        "active_blend": active_blend,
        "extra_blends": extra_blends,
        "checked_images": image_count,
        "missing_images": missing_images,
        "checked_fonts": font_count,
        "missing_fonts": missing_fonts,
        "manifest_exists": os.path.exists(manifest_path),
        "manifest_asset_rows": manifest_rows,
        "errors": errors,
        "warnings": warnings,
    }


def check_2_dimensions_r7(depsgraph):
    errors = []

    def get_aabb_by_name(name):
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            return None
        return get_eval_aabb(obj, depsgraph)

    aabbs = {}
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj_in_exportable_collection(obj):
            aabbs[obj.name] = get_eval_aabb(obj, depsgraph)

    # 1) R_Countertop_Main == 1.880 m ± 0.002 m (Y=0.920..2.800, seamless one-piece right platform)
    r_ct = aabbs.get("R_Countertop_Main")
    r_ct_info = None
    if r_ct is None:
        errors.append("Missing object 'R_Countertop_Main'.")
    else:
        y_min, y_max = r_ct[0][1], r_ct[1][1]
        y_len = y_max - y_min
        r_ct_info = {
            "y_min": round(y_min, 4),
            "y_max": round(y_max, 4),
            "y_len": round(y_len, 4),
        }
        if abs(y_len - 1.880) > EPS_DIM:
            errors.append(
                f"CONFIRMED VIOLATION: R_Countertop_Main Y-length is {y_len:.4f} m "
                f"(Y={y_min:.4f}..{y_max:.4f}), expected 1.880 m ± {EPS_DIM:.3f} m."
            )
        if abs(y_min - 0.920) > EPS_DIM or abs(y_max - 2.800) > EPS_DIM:
            errors.append(
                f"CONFIRMED VIOLATION: R_Countertop_Main Y-span is [{y_min:.4f}, {y_max:.4f}], "
                f"expected [0.920, 2.800] ± {EPS_DIM:.3f} m."
            )

    # 2) Combined R_BaseCab (3-Drawer Hob + Rear Cab) Y-span == 1.450 m ± 0.002 m
    base_cab_objs = [
        name
        for name in aabbs
        if (name.startswith("R_BaseCab_") or name.startswith("R_Base_"))
        and not name.startswith("R_Produce_")
    ]
    r_base_info = None
    if not base_cab_objs:
        errors.append("Missing right base cabinetry objects ('R_BaseCab_*' / 'R_Base_*').")
    else:
        merged = merge_aabbs([aabbs[n] for n in base_cab_objs])
        y_min, y_max = merged[0][1], merged[1][1]
        y_len = y_max - y_min
        r_base_info = {
            "objects": sorted(base_cab_objs),
            "y_min": round(y_min, 4),
            "y_max": round(y_max, 4),
            "y_len": round(y_len, 4),
        }
        if abs(y_len - 1.450) > EPS_DIM:
            errors.append(
                f"CONFIRMED VIOLATION: Combined R_BaseCab Y-span is {y_len:.4f} m "
                f"(Y={y_min:.4f}..{y_max:.4f}), expected 1.450 m ± {EPS_DIM:.3f} m."
            )
        if abs(y_min - 1.350) > EPS_DIM or abs(y_max - 2.800) > EPS_DIM:
            errors.append(
                f"CONFIRMED VIOLATION: Combined R_BaseCab Y-bounds [{y_min:.4f}, {y_max:.4f}], "
                f"expected [1.350, 2.800] ± {EPS_DIM:.3f} m."
            )

    # 3) R_Produce distinct from 1.450 m cooking bay (Y=0.920..1.350)
    produce_objs = [name for name in aabbs if name.startswith("R_Produce_")]
    r_produce_info = None
    if not produce_objs:
        errors.append("Missing 'R_Produce_*' transition/produce cubby objects.")
    else:
        merged_p = merge_aabbs([aabbs[n] for n in produce_objs])
        py_min, py_max = merged_p[0][1], merged_p[1][1]
        r_produce_info = {
            "objects": sorted(produce_objs),
            "y_min": round(py_min, 4),
            "y_max": round(py_max, 4),
            "y_len": round(py_max - py_min, 4),
        }
        if py_min < 0.920 - EPS_DIM or py_max > 1.350 + EPS_DIM:
            errors.append(
                f"R_Produce Y-bounds [{py_min:.4f}, {py_max:.4f}] exceed expected distinct bay [0.920, 1.350] ± {EPS_DIM:.3f} m."
            )

    # 4) FABER gas hob logo at front-right (-Y) corner of GasHob_Deck when facing +X from walkway
    hob_deck = aabbs.get("GasHob_Deck")
    hob_logo = aabbs.get("GasHob_FaberLogo")
    hob_knob1 = aabbs.get("GasHob_Knob_1")
    faber_logo_info = None
    if hob_deck is None:
        errors.append("Missing object 'GasHob_Deck' for Faber hob logo check.")
    if hob_logo is None:
        errors.append("Missing object 'GasHob_FaberLogo'.")
    if hob_knob1 is None:
        errors.append("Missing object 'GasHob_Knob_1' for Faber hob logo clearance check.")
    if hob_deck is not None and hob_logo is not None and hob_knob1 is not None:
        hob_center_x = 0.5 * (hob_deck[0][0] + hob_deck[1][0])
        hob_center_y = 0.5 * (hob_deck[0][1] + hob_deck[1][1])
        logo_center_x = 0.5 * (hob_logo[0][0] + hob_logo[1][0])
        logo_center_y = 0.5 * (hob_logo[0][1] + hob_logo[1][1])
        knob1_y_min = hob_knob1[0][1]
        logo_y_max = hob_logo[1][1]
        clearance_to_knob1_m = knob1_y_min - logo_y_max
        faber_logo_info = {
            "hob_center_y": round(hob_center_y, 4),
            "logo_center_x": round(logo_center_x, 4),
            "logo_center_y": round(logo_center_y, 4),
            "logo_y_bounds": [round(hob_logo[0][1], 4), round(logo_y_max, 4)],
            "knob1_y_min": round(knob1_y_min, 4),
            "clearance_to_knob1_mm": round(clearance_to_knob1_m * 1000.0, 2),
        }
        if logo_center_x >= hob_center_x or hob_logo[0][0] < hob_deck[0][0] - EPS_DIM:
            errors.append(
                f"FABER HOB LOGO VIOLATION: GasHob_FaberLogo X-center {logo_center_x:.4f} m is not on front (-X) apron of GasHob_Deck (X=[{hob_deck[0][0]:.4f}, {hob_deck[1][0]:.4f}])."
            )
        if logo_center_y >= hob_center_y - 0.15 or hob_logo[0][1] < hob_deck[0][1] - EPS_DIM:
            errors.append(
                f"FABER HOB LOGO VIOLATION: GasHob_FaberLogo Y-center {logo_center_y:.4f} m is not at front-right (-Y) corner (< {hob_center_y - 0.15:.4f} m)."
            )
        if clearance_to_knob1_m < 0.005:
            errors.append(
                f"FABER HOB LOGO VIOLATION: GasHob_FaberLogo max_y ({logo_y_max:.4f} m) overlaps/crowds GasHob_Knob_1 min_y ({knob1_y_min:.4f} m), clearance {clearance_to_knob1_m*1000:.2f} mm < 5.0 mm."
            )

    # Estimated dimensions report (informational, flagged for site verification)
    floor = aabbs.get("Floor_Slab")
    ceil = aabbs.get("Ceiling_Slab")
    wall_l = aabbs.get("Wall_Left")
    wall_r = aabbs.get("Wall_Right")
    wall_fl = aabbs.get("Wall_Front_LeftPier")
    wall_rl = aabbs.get("Wall_Rear_LeftPier")
    l_ct = aabbs.get("L_Countertop_Main") or aabbs.get("L_Countertop_Front")

    estimated = {
        "kitchen_width_x_m": round((wall_r[0][0] - wall_l[1][0]), 4) if (wall_l and wall_r) else None,
        "kitchen_length_y_m": round((wall_rl[0][1] - wall_fl[1][1]), 4) if (wall_fl and wall_rl) else None,
        "ceiling_height_z_m": round((ceil[0][2] - floor[1][2]), 4) if (floor and ceil) else None,
        "left_counter_height_z_m": round(l_ct[1][2], 4) if l_ct else None,
        "left_counter_depth_x_m": round((l_ct[1][0] - l_ct[0][0]), 4) if l_ct else None,
        "right_counter_depth_x_m": round((r_ct[1][0] - r_ct[0][0]), 4) if r_ct else None,
        "note": "ESTIMATED — Flagged for on-site laser/tape verification before fabrication.",
    }

    return {
        "passed": len(errors) == 0,
        "confirmed": {
            "right_cooking_bay_target_m": 1.450,
            "right_cooking_bay_target_in": 57.0,
            "tolerance_m": EPS_DIM,
            "R_Countertop_Main": r_ct_info,
            "R_BaseCab_Combined": r_base_info,
            "R_Produce_Distinct_Bay": r_produce_info,
        },
        "faber_hob_logo": faber_logo_info,
        "estimated": estimated,
        "errors": errors,
    }


def is_excluded_overlap_pair(obj_a, obj_b):
    a, b = obj_a.name, obj_b.name

    # Same imported multi-mesh asset parent (e.g., PH_Plant_LeftFront_00..03 pot/soil/stems/leaves)
    if obj_a.parent is not None and obj_a.parent == obj_b.parent:
        return True

    pair = sorted((a, b))
    x, y = pair[0], pair[1]

    # Utensil_Holder <-> Utensil_*
    if (x == "Utensil_Holder" and y.startswith("Utensil_")) or (
        y == "Utensil_Holder" and x.startswith("Utensil_")
    ):
        return True

    # PH_WickerBasket_* <-> PH_Apple_* / PH_Potato_*
    if (
        (a.startswith("PH_WickerBasket_") and (b.startswith("PH_Apple_") or b.startswith("PH_Potato_")))
        or (b.startswith("PH_WickerBasket_") and (a.startswith("PH_Apple_") or a.startswith("PH_Potato_")))
    ):
        return True

    # L_WoodShelf_* <-> SpiceJar_*
    if (
        (a.startswith("L_WoodShelf_") and b.startswith("SpiceJar_"))
        or (b.startswith("L_WoodShelf_") and a.startswith("SpiceJar_"))
    ):
        return True

    # L_Countertop_* <-> L_Sink_*
    if (
        (a.startswith("L_Countertop_") and b.startswith("L_Sink_"))
        or (b.startswith("L_Countertop_") and a.startswith("L_Sink_"))
    ):
        return True

    # GasHob_GrateX_* <-> GasHob_GrateY_* (mating cross-bars)
    if (
        (a.startswith("GasHob_GrateX_") and b.startswith("GasHob_GrateY_"))
        or (b.startswith("GasHob_GrateX_") and a.startswith("GasHob_GrateY_"))
    ):
        return True

    # Nested jar contents inside jar glass (PastaJar_Glass_* <-> PastaJar_Contents_*, SpiceJar_Glass_* <-> SpiceJar_Contents_*)
    if (
        (a.startswith("PastaJar_Glass_") and b.startswith("PastaJar_Contents_"))
        or (b.startswith("PastaJar_Glass_") and a.startswith("PastaJar_Contents_"))
        or (a.startswith("SpiceJar_Glass_") and b.startswith("SpiceJar_Contents_"))
        or (b.startswith("SpiceJar_Glass_") and a.startswith("SpiceJar_Contents_"))
    ):
        return True

    return False


def point_inside_bvh(pt, bvh):
    """Odd-even ray parity test along +Z with tiny XY jitter to avoid edge hits."""
    direction = mathutils.Vector((0.037, 0.053, 1.0)).normalized()
    origin = mathutils.Vector(pt)
    hits = 0
    for _ in range(32):
        loc, _norm, _idx, _dist = bvh.ray_cast(origin, direction)
        if loc is None:
            break
        hits += 1
        origin = loc + direction * 1e-4
    return (hits % 2) == 1


def check_3_bvh_intersections(depsgraph):
    errors = []
    mesh_objs = [
        obj
        for obj in sorted(bpy.data.objects, key=lambda o: o.name)
        if obj.type == "MESH"
        and obj_in_exportable_collection(obj)
        and not obj.name.startswith("Exterior_")
    ]

    aabbs = {}
    bvh_raw = {}
    bvh_shrunk = {}
    centers = {}
    is_closed = {}

    for obj in mesh_objs:
        mn, mx = get_eval_aabb(obj, depsgraph)
        aabbs[obj.name] = (mn, mx)
        centers[obj.name] = (
            0.5 * (mn[0] + mx[0]),
            0.5 * (mn[1] + mx[1]),
            0.5 * (mn[2] + mx[2]),
        )

        # World-space unshrunk BVH (via evaluated mesh transformed by matrix_world)
        # Note: BVHTree.FromObject uses local object coordinates, so we transform to world space
        # whenever matrix_world is non-identity.
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        bm_raw = bmesh.new()
        bm_shrunk = bmesh.new()
        try:
            bm_raw.from_mesh(me)
            bmesh.ops.transform(bm_raw, matrix=obj.matrix_world, verts=bm_raw.verts)
            bm_raw.normal_update()
            is_closed[obj.name] = (
                len(bm_raw.verts) > 0
                and len(bm_raw.faces) >= 4
                and all(e.is_manifold for e in bm_raw.edges)
            )
            if obj.matrix_world == mathutils.Matrix.Identity(4):
                bvh_raw[obj.name] = mathutils.bvhtree.BVHTree.FromObject(obj, depsgraph)
            else:
                bvh_raw[obj.name] = mathutils.bvhtree.BVHTree.FromBMesh(bm_raw)

            # Inward-shrunk BVH (eps = 0.002 m tolerance so exact flush contact does not false-fail)
            bm_shrunk.from_mesh(me)
            bmesh.ops.transform(bm_shrunk, matrix=obj.matrix_world, verts=bm_shrunk.verts)
            bm_shrunk.normal_update()
            min_dim = min(mx[i] - mn[i] for i in range(3))
            shrink = min(EPS_OVERLAP, 0.25 * min_dim) if min_dim > 0.0005 else 0.0
            if shrink > 0.0:
                for v in bm_shrunk.verts:
                    v.co -= v.normal * shrink
            bvh_shrunk[obj.name] = mathutils.bvhtree.BVHTree.FromBMesh(bm_shrunk)
        finally:
            bm_raw.free()
            bm_shrunk.free()
            eval_obj.to_mesh_clear()

    intersections = []
    n = len(mesh_objs)
    for i in range(n):
        oa = mesh_objs[i]
        amn, amx = aabbs[oa.name]
        for j in range(i + 1, n):
            ob = mesh_objs[j]
            if is_excluded_overlap_pair(oa, ob):
                continue
            bmn, bmx = aabbs[ob.name]

            # Broadphase: AABBs must overlap by > EPS_OVERLAP on all 3 axes
            ox = min(amx[0], bmx[0]) - max(amn[0], bmn[0])
            oy = min(amx[1], bmx[1]) - max(amn[1], bmn[1])
            oz = min(amx[2], bmx[2]) - max(amn[2], bmn[2])
            if ox <= EPS_OVERLAP or oy <= EPS_OVERLAP or oz <= EPS_OVERLAP:
                continue

            # Primary surface overlap via BVHTree.FromObject
            raw_ov = bvh_raw[oa.name].overlap(bvh_raw[ob.name])
            if raw_ov:
                # Confirm penetration exceeds flush-contact tolerance using shrunk BVHs
                shrunk_ov = bvh_shrunk[oa.name].overlap(bvh_shrunk[ob.name])
                if shrunk_ov:
                    intersections.append(
                        {
                            "a": oa.name,
                            "b": ob.name,
                            "type": "surface_intersection",
                            "raw_pairs": len(raw_ov),
                            "shrunk_pairs": len(shrunk_ov),
                        }
                    )
                continue

            # Secondary check: full containment inside a closed solid mesh (e.g., trim buried inside beam)
            a_in_b = all(amn[k] >= bmn[k] + EPS_OVERLAP and amx[k] <= bmx[k] - EPS_OVERLAP for k in range(3))
            b_in_a = all(bmn[k] >= amn[k] + EPS_OVERLAP and bmx[k] <= amx[k] - EPS_OVERLAP for k in range(3))
            if a_in_b and is_closed[ob.name] and point_inside_bvh(centers[oa.name], bvh_raw[ob.name]):
                intersections.append(
                    {
                        "a": oa.name,
                        "b": ob.name,
                        "type": "contained_inside",
                        "raw_pairs": 0,
                        "shrunk_pairs": 0,
                    }
                )
            elif b_in_a and is_closed[oa.name] and point_inside_bvh(centers[ob.name], bvh_raw[oa.name]):
                intersections.append(
                    {
                        "a": ob.name,
                        "b": oa.name,
                        "type": "contained_inside",
                        "raw_pairs": 0,
                        "shrunk_pairs": 0,
                    }
                )

    # Also verify LIGHT objects are not buried inside solid architecture/cabinetry meshes
    buried_lights = []
    solid_names = [
        o.name
        for o in mesh_objs
        if is_closed[o.name]
        and (
            o.name.startswith("Ceiling_Beam")
            or o.name.startswith("Ceiling_Slab")
            or o.name.startswith("Wall_")
            or o.name.startswith("L_UpperCab")
            or o.name.startswith("R_UpperCab")
        )
    ]
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" and obj_in_exportable_collection(obj):
            loc = obj.matrix_world.translation
            for sname in solid_names:
                mn, mx = aabbs[sname]
                if (
                    mn[0] + 0.002 <= loc.x <= mx[0] - 0.002
                    and mn[1] + 0.002 <= loc.y <= mx[1] - 0.002
                    and mn[2] + 0.002 <= loc.z <= mx[2] - 0.002
                ):
                    if point_inside_bvh(loc, bvh_raw[sname]):
                        buried_lights.append({"light": obj.name, "inside": sname})

    if intersections:
        errors.append(f"Detected {len(intersections)} mesh intersection(s) (> {EPS_OVERLAP*1000:.1f} mm tolerance).")
    if buried_lights:
        errors.append(f"Detected {len(buried_lights)} light(s) buried inside solid geometry: {buried_lights}")

    return {
        "passed": len(errors) == 0,
        "checked_meshes": len(mesh_objs),
        "intersection_count": len(intersections),
        "intersections": intersections,
        "buried_lights": buried_lights,
        "errors": errors,
    }


def check_4_floating_geometry(depsgraph):
    errors = []

    all_meshes = [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH"
        and obj_in_exportable_collection(obj)
        and not obj.name.startswith("Exterior_")
    ]

    aabbs = {}
    bvhs = {}
    for obj in all_meshes:
        aabbs[obj.name] = get_eval_aabb(obj, depsgraph)
        if obj.matrix_world == mathutils.Matrix.Identity(4):
            bvhs[obj.name] = mathutils.bvhtree.BVHTree.FromObject(obj, depsgraph)
        else:
            eval_obj = obj.evaluated_get(depsgraph)
            me = eval_obj.to_mesh()
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
                bvhs[obj.name] = mathutils.bvhtree.BVHTree.FromBMesh(bm)
            finally:
                bm.free()
                eval_obj.to_mesh_clear()

    def build_resting_groups():
        groups = []

        # Logical multi-mesh appliance assemblies resting on floor
        for prefix in ("LG_Washer", "Dishwasher", "LG_Fridge"):
            members = [o.name for o in all_meshes if o.name.startswith(prefix)]
            if members:
                groups.append((f"{prefix}*", members, "floor_or_support"))
            else:
                errors.append(f"Missing required floor-resting appliance group '{prefix}*'.")

        # Plants grouped by Empty parent or name prefix
        plant_prefixes = (
            "PH_Plant_LeftFront",
            "PH_Plant_LeftRear",
            "PH_Plant_RightRear",
            "PH_Plant_LeftShelf",
        )
        for prefix in plant_prefixes:
            members = [o.name for o in all_meshes if o.name.startswith(prefix)]
            if members:
                groups.append((f"{prefix}*", members, "counter_or_shelf"))

        # Single-item or individual resting props (checked when present)
        tray = [o.name for o in all_meshes if o.name == "LeftCounter_WoodTray"]
        if tray:
            groups.append(("LeftCounter_WoodTray", tray, "counter"))

        holder = [o.name for o in all_meshes if o.name == "Utensil_Holder"]
        if holder:
            groups.append(("Utensil_Holder", holder, "counter"))

        pasta_jars = sorted(o.name for o in all_meshes if o.name.startswith("PastaJar_Glass_"))
        for name in pasta_jars:
            groups.append((name, [name], "tray_or_counter"))

        spice_jars = sorted(o.name for o in all_meshes if o.name.startswith("SpiceJar_Glass_"))
        for name in spice_jars:
            groups.append((name, [name], "shelf"))

        baskets = sorted(o.name for o in all_meshes if o.name.startswith("PH_WickerBasket_") and o.name.endswith("_00"))
        if not baskets:
            baskets = sorted(o.name for o in all_meshes if o.name.startswith("PH_WickerBasket_"))
        if not baskets:
            errors.append("Missing required props 'PH_WickerBasket_*'.")
        for name in baskets:
            groups.append((name, [name], "produce_shelf"))

        apples = sorted(o.name for o in all_meshes if o.name.startswith("PH_Apple_") and o.name.endswith("_00"))
        if not apples:
            apples = sorted(o.name for o in all_meshes if o.name.startswith("PH_Apple_"))
        if not apples:
            errors.append("Missing required props 'PH_Apple_*'.")
        for name in apples:
            groups.append((name, [name], "basket_interior"))

        potatoes = sorted(o.name for o in all_meshes if o.name.startswith("PH_Potato_") and o.name.endswith("_00"))
        if not potatoes:
            potatoes = sorted(o.name for o in all_meshes if o.name.startswith("PH_Potato_"))
        if not potatoes:
            errors.append("Missing required props 'PH_Potato_*'.")
        for name in potatoes:
            groups.append((name, [name], "basket_interior"))

        return groups

    groups = build_resting_groups()
    results = []
    failures = []

    for label, members, kind in groups:
        merged = merge_aabbs([aabbs[m] for m in members])
        mn, mx = merged
        item_min_z = mn[2]

        # Compute XY center of the lowest contact vertices (more accurate for curved/tapered objects)
        low_pts = []
        for mname in members:
            mobj = bpy.data.objects.get(mname)
            if mobj is None or mobj.type != "MESH":
                continue
            eval_obj = mobj.evaluated_get(depsgraph)
            me = eval_obj.to_mesh()
            try:
                mw = mobj.matrix_world
                for v in me.vertices:
                    wco = mw @ v.co
                    if wco.z <= item_min_z + 0.002:
                        low_pts.append(wco)
            finally:
                eval_obj.to_mesh_clear()

        if low_pts:
            cx = sum(p.x for p in low_pts) / len(low_pts)
            cy = sum(p.y for p in low_pts) / len(low_pts)
        else:
            cx = 0.5 * (mn[0] + mx[0])
            cy = 0.5 * (mn[1] + mx[1])

        if kind == "basket_interior":
            # Tight micro-grid around lowest contact point so we hit woven basket bottom, not side rim
            offsets = (-0.005, 0.0, 0.005)
            sample_xys = [(cx + ox, cy + oy) for ox in offsets for oy in offsets]
        else:
            dx = min(0.08, 0.22 * (mx[0] - mn[0]))
            dy = min(0.08, 0.22 * (mx[1] - mn[1]))
            sample_xys = [
                (cx, cy),
                (cx - dx, cy),
                (cx + dx, cy),
                (cx, cy - dy),
                (cx, cy + dy),
            ]

        # Exclude self-group and nested peer produce/utensils/contents from support candidates
        member_set = set(members)
        candidates = []
        for cname, (cmn, cmx) in aabbs.items():
            if cname in member_set:
                continue
            if kind == "basket_interior" and (
                cname.startswith("PH_Apple_") or cname.startswith("PH_Potato_")
            ):
                continue
            if kind == "produce_shelf" and (
                cname.startswith("PH_Apple_")
                or cname.startswith("PH_Potato_")
                or cname.startswith("PH_WickerBasket_")
            ):
                continue
            if cmx[0] < mn[0] - 0.02 or cmn[0] > mx[0] + 0.02:
                continue
            if cmx[1] < mn[1] - 0.02 or cmn[1] > mx[1] + 0.02:
                continue
            if cmn[2] > item_min_z + 0.03:
                continue
            candidates.append(cname)

        best_support_z = None
        best_support_name = None
        ray_start_z = item_min_z + 0.025
        down = mathutils.Vector((0.0, 0.0, -1.0))

        for sx, sy in sample_xys:
            origin = mathutils.Vector((sx, sy, ray_start_z))
            for cname in candidates:
                loc, norm, _idx, dist = bvhs[cname].ray_cast(origin, down, 0.40)
                if loc is None:
                    continue
                if norm.z <= 0.3:
                    continue
                if best_support_z is None or loc.z > best_support_z:
                    best_support_z = loc.z
                    best_support_name = cname

        if best_support_z is None:
            gap_mm = None
            status = "FAIL_NO_SUPPORT"
            failures.append({"item": label, "status": status, "min_z": round(item_min_z, 4)})
        else:
            gap = item_min_z - best_support_z
            gap_mm = round(gap * 1000.0, 2)
            if gap > EPS_GAP:
                status = f"FAIL_FLOATING ({gap_mm:+.2f} mm)"
                failures.append(
                    {
                        "item": label,
                        "support": best_support_name,
                        "gap_mm": gap_mm,
                        "status": status,
                    }
                )
            elif gap < -EPS_GAP:
                status = f"FAIL_SUNKEN ({gap_mm:+.2f} mm)"
                failures.append(
                    {
                        "item": label,
                        "support": best_support_name,
                        "gap_mm": gap_mm,
                        "status": status,
                    }
                )
            else:
                status = "PASS"

        results.append(
            {
                "item": label,
                "support": best_support_name,
                "item_min_z": round(item_min_z, 4),
                "support_z": round(best_support_z, 4) if best_support_z is not None else None,
                "gap_mm": gap_mm,
                "status": status,
            }
        )

    if failures:
        errors.append(
            f"{len(failures)} resting object(s) failed zero-floating/sunken check (±{EPS_GAP*1000:.1f} mm)."
        )

    return {
        "passed": len(errors) == 0,
        "checked_items": len(results),
        "failure_count": len(failures),
        "failures": failures,
        "items": results,
        "errors": errors,
    }


def check_5_mesh_curve_scale_uv(depsgraph):
    errors = []

    negative_volume_meshes = []
    missing_uv_meshes = []
    unconverted_curves_fonts = []
    non_unit_scale_objects = []

    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if not obj_in_exportable_collection(obj):
            continue

        # Scale check on all exportable objects
        if any(abs(s - 1.0) > EPS_SCALE for s in obj.scale):
            non_unit_scale_objects.append(
                {"name": obj.name, "scale": [round(s, 5) for s in obj.scale]}
            )

        if obj.type in {"FONT", "CURVE"}:
            unconverted_curves_fonts.append({"name": obj.name, "type": obj.type})
            continue

        if obj.type == "MESH":
            if "UVMap" not in obj.data.uv_layers:
                missing_uv_meshes.append(obj.name)

            eval_obj = obj.evaluated_get(depsgraph)
            me = eval_obj.to_mesh()
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                if (
                    len(bm.verts) > 0
                    and len(bm.faces) >= 4
                    and all(e.is_manifold for e in bm.edges)
                ):
                    vol = bm.calc_volume(signed=True)
                    if vol < -1e-9:
                        negative_volume_meshes.append(
                            {"name": obj.name, "signed_volume": round(vol, 8)}
                        )
            finally:
                bm.free()
                eval_obj.to_mesh_clear()

    if negative_volume_meshes:
        errors.append(
            f"Closed manifold meshes with negative signed volume (inverted normals): {len(negative_volume_meshes)}"
        )
    if missing_uv_meshes:
        errors.append(f"Exportable meshes missing 'UVMap' (UV0): {len(missing_uv_meshes)}")
    if unconverted_curves_fonts:
        errors.append(
            f"Unconverted FONT/CURVE objects in exportable collections: {unconverted_curves_fonts}"
        )
    if non_unit_scale_objects:
        errors.append(
            f"Exportable objects with non-unit/negative scale (abs(s-1) > {EPS_SCALE}): {len(non_unit_scale_objects)}"
        )

    return {
        "passed": len(errors) == 0,
        "negative_volume_meshes": negative_volume_meshes,
        "missing_uv_meshes": missing_uv_meshes,
        "unconverted_curves_fonts": unconverted_curves_fonts,
        "non_unit_scale_objects": non_unit_scale_objects,
        "errors": errors,
    }


def check_6_glb_integrity(glb_path):
    errors = []
    if not os.path.exists(glb_path):
        return {
            "passed": False,
            "glb_path": glb_path,
            "exists": False,
            "errors": [f"GLB file does not exist: {glb_path}"],
        }

    file_bytes = os.path.getsize(glb_path)
    if file_bytes > MAX_GLB_BYTES:
        errors.append(
            f"GLB file size {file_bytes / (1024*1024):.2f} MB exceeds 25.00 MB budget."
        )

    with open(glb_path, "rb") as fh:
        data = fh.read()

    if len(data) < 20:
        return {
            "passed": False,
            "glb_path": glb_path,
            "exists": True,
            "size_bytes": file_bytes,
            "errors": ["GLB file is truncated (< 20 bytes)."],
        }

    magic, version, total_len = struct.unpack("<4sII", data[:12])
    if magic != b"glTF":
        errors.append(f"Invalid GLB magic {magic!r}, expected b'glTF'.")
    if version != 2:
        errors.append(f"Invalid GLB version {version}, expected 2.")
    if total_len != len(data):
        errors.append(f"GLB header length {total_len} != actual file size {len(data)}.")

    # Parse JSON chunk
    offset = 12
    gltf = None
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack("<II", data[offset : offset + 8])
        chunk_data = data[offset + 8 : offset + 8 + chunk_len]
        offset += 8 + chunk_len
        if chunk_type == 0x4E4F534A:  # 'JSON'
            gltf = json.loads(chunk_data.decode("utf-8"))
            break

    if gltf is None:
        errors.append("GLB missing JSON chunk.")
        return {
            "passed": False,
            "glb_path": glb_path,
            "exists": True,
            "size_bytes": file_bytes,
            "errors": errors,
        }

    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    images = gltf.get("images", [])

    # Map mesh index -> node names
    mesh_to_names = {}
    for node in nodes:
        if "mesh" in node:
            mesh_to_names.setdefault(node["mesh"], []).append(node.get("name", ""))

    total_tris = 0
    missing_uv1_static = []
    invalid_primitives = []

    for mesh_idx, mesh in enumerate(meshes):
        mesh_name = mesh.get("name", f"mesh_{mesh_idx}")
        node_names = mesh_to_names.get(mesh_idx, [mesh_name])
        all_names = [mesh_name] + node_names

        is_static_target = any(
            n.startswith(STATIC_LIGHTMAP_PREFIXES)
            and not any(ex in n for ex in STATIC_LIGHTMAP_EXCLUDE_SUBSTRINGS)
            for n in all_names
        )

        for prim_idx, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                invalid_primitives.append(f"{mesh_name}[{prim_idx}] missing POSITION")
                continue

            mode = prim.get("mode", 4)
            if "indices" in prim:
                cnt = accessors[prim["indices"]]["count"]
            else:
                cnt = accessors[attrs["POSITION"]]["count"]

            if mode == 4:
                total_tris += cnt // 3
            elif mode in (5, 6):
                total_tris += max(0, cnt - 2)

            if is_static_target and "TEXCOORD_1" not in attrs:
                missing_uv1_static.append(f"{mesh_name}[{prim_idx}]")

    if total_tris > MAX_GLB_TRIS:
        errors.append(
            f"GLB triangle count {total_tris:,} exceeds budget {MAX_GLB_TRIS:,}."
        )
    if missing_uv1_static:
        errors.append(
            f"Static architectural/cabinetry/countertop GLB primitives missing TEXCOORD_1 (UVLightmap): {missing_uv1_static}"
        )
    if invalid_primitives:
        errors.append(f"Invalid GLB primitives: {invalid_primitives}")

    external_image_uris = []
    for idx, img in enumerate(images):
        uri = img.get("uri")
        if uri is not None:
            external_image_uris.append(f"image[{idx}] ({img.get('name', '')}): {uri}")
        elif "bufferView" not in img:
            external_image_uris.append(f"image[{idx}] ({img.get('name', '')}): missing bufferView")

    if external_image_uris:
        errors.append(
            f"GLB contains non-bufferView / external image URIs: {external_image_uris}"
        )

    return {
        "passed": len(errors) == 0,
        "glb_path": glb_path,
        "exists": True,
        "size_bytes": file_bytes,
        "size_mb": round(file_bytes / (1024 * 1024), 3),
        "total_triangles": total_tris,
        "mesh_count": len(meshes),
        "image_count": len(images),
        "missing_uv1_static": missing_uv1_static,
        "external_image_uris": external_image_uris,
        "errors": errors,
    }


def main():
    args = parse_args()
    project_root = get_project_root()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    glb_path = (
        os.path.abspath(args.glb)
        if args.glb
        else os.path.join(project_root, "web_walkthrough", "assets", "kitchen_walkthrough.glb")
    )

    c1 = check_1_single_master_and_assets(project_root)
    c2 = check_2_dimensions_r7(depsgraph)
    c3 = check_3_bvh_intersections(depsgraph)
    c4 = check_4_floating_geometry(depsgraph)
    c5 = check_5_mesh_curve_scale_uv(depsgraph)

    if args.stage == "pre_glb":
        c6 = {
            "passed": True,
            "skipped": True,
            "reason": "--stage pre_glb",
            "errors": [],
        }
    else:
        c6 = check_6_glb_integrity(glb_path)

    checks = {
        "1_single_master_and_assets": c1,
        "2_confirmed_dimensions_r7": c2,
        "3_mesh_intersections_bvh": c3,
        "4_zero_floating_geometry": c4,
        "5_mesh_curve_scale_uv": c5,
        "6_glb_integrity_and_budget": c6,
    }

    overall_passed = all(c["passed"] for c in checks.values())
    report = {
        "overall_status": "PASS" if overall_passed else "FAIL",
        "stage": args.stage,
        "project_root": project_root,
        "checks": checks,
    }

    print("=== QA_INSPECT_JSON_START ===")
    print(json.dumps(report, indent=2))
    print("=== QA_INSPECT_JSON_END ===")

    print("\n=== QA GATE 1 SUMMARY ===")
    for k, v in checks.items():
        status = "SKIP" if v.get("skipped") else ("PASS" if v["passed"] else "FAIL")
        print(f"  [{status}] {k}")
        for err in v.get("errors", []):
            print(f"         - {err}")
    print(f"OVERALL: {report['overall_status']}")

    sys.exit(0 if overall_passed else 1)


if __name__ == "__main__":
    main()
