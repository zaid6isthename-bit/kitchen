#!/usr/bin/env python3
"""
06_props.py - M6: Environment, Foliage & Props.

Idempotently rebuilds and precisely grounds all objects in `08_DECOR_AND_ACCESSORIES`
inside `Kitchen_Final_Photorealistic.blend` using `scene_utils` and Blender 5.3.1
headless APIs (plus verified CC0 PolyHaven glTF assets in `assets/models/`):

  1. Wicker Produce Baskets (`PH_WickerBasket_1_00`, `PH_WickerBasket_2_00`):
     - Imported from `assets/models/wicker_basket_01/wicker_basket_01.gltf`, rotated
       90 deg Z, uniformly scaled (0.88x) & baked to `scale == (1, 1, 1)`, seated
       flush (0.00 mm gap) on `R_Produce_BottomShelf` (Z=0.120) and `R_Produce_MidShelf`
       (Z=0.475) with zero BVH overlap against `R_Produce_*` or `LG_Fridge_*`.
  2. Apples (`PH_Apple_*` x5) & Sweet Potatoes (`PH_Potato_*` x4):
     - Imported from `assets/models/food_apple_01/` and `assets/models/sweet_potato/`,
       baked to `scale == (1, 1, 1)`, and ray-cast seated onto the real inner bottom
       surface of `PH_WickerBasket_2_00` (apples) and `PH_WickerBasket_1_00` (sweet
       potatoes) with `|gap| <= 1.0 mm` and ZERO BVH overlap between produce items.
  3. Potted Plants & Trailing Shelf Foliage:
     - `PH_Plant_LeftFront*` (`potted_plant_01`, 0.29x): flush on `L_Countertop_Main` (Z=0.850).
     - `PH_Plant_LeftRear*` (`potted_plant_04`, 1.15x): flush on `L_Countertop_Main` (Z=0.850),
       clear of `L_Faucet_*`, `Wall_Left`, and `Wall_Rear_LeftPier`.
     - `PH_Plant_RightRear*` (`potted_plant_01`, 0.26x): flush on `R_Countertop_Main` (Z=0.850),
       clear of `GasHob_*`, `Window_Sill`, `R_Countertop_Upstand`, and `R_UnderShelf_LED`.
     - `PH_Plant_LeftShelf*` (`potted_plant_02`, 0.225x + sculpted cascading pothos vines):
       flush on `L_WoodShelf_Bottom` (Z=1.445), strictly below `L_WoodShelf_Top` and
       `L_InShelf_LED`, with trailing tendrils draping over the shelf front edge
       (`X > 0.320`) without clipping any board, LED strip, or counter plant.
  4. Countertop & Shelf Props:
     - `LeftCounter_WoodTray`: beveled walnut tray (`Mat_Warm_Wood`) flush at Z=0.850.
     - `PastaJar_Glass_1..2`, `PastaJar_Lid_1..2`, `PastaJar_Contents_1..2`: 48-seg
       beveled glass jars (`Mat_Clear_Glass`) seated flush on `LeftCounter_WoodTray`
       inner floor (Z=0.860), wood lids, and textured pasta/fusilli contents.
     - `SpiceJar_Glass_1..5`, `SpiceJar_Lid_1..5`, `SpiceJar_Contents_1..5`: 36-seg
       beveled glass jars seated flush on `L_WoodShelf_Bottom` (Z=1.445) with varied
       procedural spice materials (paprika, turmeric, oregano, peppercorns, sea salt).
     - `Utensil_Holder` + `Utensil_Wood_*` (4 sculpted wooden utensils): brushed stainless
       canister (`Mat_Stainless_Steel`) flush on `R_Countertop_Main` (Z=0.850) holding
       4 non-overlapping sculpted wooden utensils (`Mat_Warm_Wood`).

Every object in `08_DECOR_AND_ACCESSORIES` is a `MESH` (or unit-scale `EMPTY` parent
of `MESH`es), has `scale == (1, 1, 1)`, outward normals, `UVMap` (UV0), 0 missing
textures, `|gap| <= 1.5 mm`, and ZERO BVH intersections.
Saves ONLY to `Kitchen_Final_Photorealistic.blend`.
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy
import mathutils
from mathutils import Euler, Matrix, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402

COL_DECOR = scene_utils.COL_DECOR
EPS_OVERLAP = 0.002
EPS_GAP = 0.0015  # strict internal target (tighter than QA Gate 1's 0.002 m)


# ---------------------------------------------------------------------------
# Material Helpers (Reuse M4 + Procedural Prop/Spice Materials)
# ---------------------------------------------------------------------------


def _get_mat(
    name: str,
    fallback_rgba=(0.8, 0.8, 0.8, 1.0),
    roughness=0.45,
    metallic=0.0,
    transmission=0.0,
    ior=1.50,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = scene_utils.create_principled_material(
            name,
            base_color=fallback_rgba,
            roughness=roughness,
            metallic=metallic,
            transmission_weight=transmission,
            ior=ior,
        )
    return mat


def _build_granular_spice_material(
    name: str,
    col_a: tuple[float, float, float, float],
    col_b: tuple[float, float, float, float],
    scale: float,
    rough_min: float,
    rough_max: float,
    bump_strength: float,
    coat_weight: float = 0.0,
) -> bpy.types.Material:
    """Create a procedural granular spice/grain material compatible with Cycles & glTF."""
    mat = scene_utils.create_principled_material(
        name,
        base_color=col_a,
        metallic=0.0,
        roughness=0.5 * (rough_min + rough_max),
        specular_ior_level=0.42,
        coat_weight=coat_weight,
        coat_roughness=0.15,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (450, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-620, 140)
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = float(scale)
    vor.inputs["Randomness"].default_value = 1.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-620, -140)
    noise.inputs["Scale"].default_value = float(scale * 0.45)
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    mix_fac = nt.nodes.new("ShaderNodeMath")
    mix_fac.operation = "MULTIPLY_ADD"
    mix_fac.location = (-360, 100)
    mix_fac.inputs[1].default_value = 0.65
    nt.links.new(vor.outputs["Distance"], mix_fac.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix_fac.inputs[2])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-120, 160)
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = col_a
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = col_b
    nt.links.new(mix_fac.outputs["Value"], ramp.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.data_type = "FLOAT"
    rmap.clamp = True
    rmap.location = (160, -40)
    rmap.inputs["From Min"].default_value = 0.0
    rmap.inputs["From Max"].default_value = 1.0
    rmap.inputs["To Min"].default_value = float(rough_min)
    rmap.inputs["To Max"].default_value = float(rough_max)
    nt.links.new(noise.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (180, -240)
    bump.inputs["Strength"].default_value = float(bump_strength)
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _build_pothos_materials() -> tuple[bpy.types.Material, bpy.types.Material]:
    """Rich variegated pothos leaf & olive vine stem materials for trailing shelf foliage."""
    mat_leaf = scene_utils.create_principled_material(
        "Mat_Pothos_Leaf",
        base_color=(0.065, 0.220, 0.042, 1.0),
        metallic=0.0,
        roughness=0.30,
        specular_ior_level=0.52,
        coat_weight=0.18,
        coat_roughness=0.18,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat_leaf, clear_nodes=False)
    bsdf.inputs["Subsurface Weight"].default_value = 0.18
    bsdf.inputs["Subsurface Scale"].default_value = 0.008
    bsdf.location = (480, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-600, 120)
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.58
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    vein_wave = nt.nodes.new("ShaderNodeTexWave")
    vein_wave.location = (-600, -140)
    vein_wave.wave_type = "BANDS"
    vein_wave.bands_direction = "DIAGONAL"
    vein_wave.inputs["Scale"].default_value = 12.0
    vein_wave.inputs["Distortion"].default_value = 2.4
    nt.links.new(tc.outputs["UV"], vein_wave.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-220, 120)
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.042, 0.155, 0.028, 1.0)
    e_m = ramp.color_ramp.elements.new(0.62)
    e_m.color = (0.085, 0.265, 0.052, 1.0)
    ramp.color_ramp.elements[-1].position = 0.88
    ramp.color_ramp.elements[-1].color = (0.190, 0.360, 0.075, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (180, -180)
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(vein_wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    mat_stem = scene_utils.create_principled_material(
        "Mat_Pothos_Stem",
        base_color=(0.075, 0.185, 0.045, 1.0),
        metallic=0.0,
        roughness=0.45,
        specular_ior_level=0.42,
    )
    return mat_leaf, mat_stem


def _prepare_prop_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    mats["wood"] = _get_mat("Mat_Warm_Wood", (0.45, 0.26, 0.13, 1.0), roughness=0.32)
    mats["glass"] = _get_mat("Mat_Clear_Glass", (0.95, 0.97, 0.98, 1.0), roughness=0.025, transmission=0.96, ior=1.50)
    mats["steel"] = _get_mat("Mat_Stainless_Steel", (0.72, 0.73, 0.75, 1.0), roughness=0.22, metallic=0.95)

    # Rich textured durum pasta for Mat_Pasta_Gold (used by PastaJar_Contents_1..2)
    mats["pasta_1"] = _build_granular_spice_material(
        "Mat_Pasta_Gold",
        col_a=(0.58, 0.36, 0.10, 1.0),
        col_b=(0.82, 0.60, 0.24, 1.0),
        scale=58.0,
        rough_min=0.38,
        rough_max=0.52,
        bump_strength=0.24,
    )
    mats["pasta_2"] = _build_granular_spice_material(
        "Mat_Pasta_Fusilli",
        col_a=(0.64, 0.43, 0.14, 1.0),
        col_b=(0.86, 0.66, 0.30, 1.0),
        scale=72.0,
        rough_min=0.40,
        rough_max=0.54,
        bump_strength=0.26,
    )

    # 5 Distinct Spice Materials for SpiceJar_Contents_1..5
    mats["spices"] = [
        _build_granular_spice_material(
            "Mat_Spice_Paprika",
            col_a=(0.38, 0.045, 0.022, 1.0),
            col_b=(0.62, 0.095, 0.038, 1.0),
            scale=220.0, rough_min=0.72, rough_max=0.86, bump_strength=0.20,
        ),
        _build_granular_spice_material(
            "Mat_Spice_Turmeric",
            col_a=(0.62, 0.30, 0.025, 1.0),
            col_b=(0.86, 0.48, 0.045, 1.0),
            scale=240.0, rough_min=0.74, rough_max=0.88, bump_strength=0.18,
        ),
        _build_granular_spice_material(
            "Mat_Spice_Oregano",
            col_a=(0.065, 0.115, 0.038, 1.0),
            col_b=(0.175, 0.235, 0.088, 1.0),
            scale=110.0, rough_min=0.68, rough_max=0.85, bump_strength=0.35,
        ),
        _build_granular_spice_material(
            "Mat_Spice_Peppercorns",
            col_a=(0.022, 0.018, 0.016, 1.0),
            col_b=(0.095, 0.078, 0.065, 1.0),
            scale=68.0, rough_min=0.48, rough_max=0.68, bump_strength=0.42,
        ),
        _build_granular_spice_material(
            "Mat_Spice_SeaSalt",
            col_a=(0.78, 0.76, 0.73, 1.0),
            col_b=(0.94, 0.93, 0.91, 1.0),
            scale=130.0, rough_min=0.24, rough_max=0.42, bump_strength=0.28, coat_weight=0.25,
        ),
    ]

    mats["pothos_leaf"], mats["pothos_stem"] = _build_pothos_materials()
    return mats


# ---------------------------------------------------------------------------
# Clean BMesh & UV Helpers
# ---------------------------------------------------------------------------


def _finalize_prop_mesh(
    name: str,
    bm: bmesh.types.BMesh,
    materials: list[bpy.types.Material],
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
    texel_scale: float = 2.0,
    smooth: bool = False,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    vol = bm.calc_volume(signed=True)
    is_closed = all(e.is_manifold for e in bm.edges) and len(bm.edges) > 0
    if is_closed and vol < -1e-9:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)

    mesh_name = f"{name}_Mesh"
    old = bpy.data.meshes.get(mesh_name)
    if old is not None and old.users == 0:
        bpy.data.meshes.remove(old)

    mesh = bpy.data.meshes.new(mesh_name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = scene_utils.replace_object(name, mesh, COL_DECOR)
    for idx, m in enumerate(materials):
        scene_utils.assign_material(obj, m, slot_index=idx)

    if bevel_width > 0.0:
        scene_utils.add_bevel(obj, width=bevel_width, segments=bevel_segments, apply_mod=True)

    scene_utils.recalc_normals_outward(obj)
    scene_utils.ensure_uv_map(obj, texel_scale=texel_scale, overwrite=True, use_world_space=True)

    if smooth and obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True

    if parent is not None:
        obj.parent = parent
        obj.matrix_parent_inverse = Matrix.Identity(4)

    return obj


def _align_uv_length_y(obj: bpy.types.Object) -> None:
    """Align UVMap on wood trays/shelves so wood grain runs lengthwise along Y."""
    mesh = obj.data
    if mesh is None:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    mw = obj.matrix_world
    rot_mat = mw.to_3x3()
    for face in bm.faces:
        n = rot_mat @ face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = mw @ lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_layer].uv = (co.y * 1.4, co.x * 1.4)
            elif ax >= ay and ax >= az:
                lp[uv_layer].uv = (co.y * 1.4, co.z * 1.4)
            else:
                lp[uv_layer].uv = (co.x * 1.4, co.z * 1.4)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _lathe_profile(
    bm: bmesh.types.BMesh,
    profile_rz: list[tuple[float, float]],
    cx: float,
    cy: float,
    segments: int = 48,
) -> None:
    """Revolve an ordered 2D (radius, z) profile around vertical axis (cx, cy) into a closed solid."""
    rings: list[list[bmesh.types.BMVert] | bmesh.types.BMVert] = []
    for r, z in profile_rz:
        if r <= 1e-6:
            rings.append(bm.verts.new((cx, cy, z)))
        else:
            ring = [
                bm.verts.new((
                    cx + r * math.cos(2.0 * math.pi * k / segments),
                    cy + r * math.sin(2.0 * math.pi * k / segments),
                    z,
                ))
                for k in range(segments)
            ]
            rings.append(ring)

    for i in range(len(rings) - 1):
        a = rings[i]
        b = rings[i + 1]
        if isinstance(a, bmesh.types.BMVert) and isinstance(b, list):
            for k in range(segments):
                kn = (k + 1) % segments
                bm.faces.new((a, b[kn], b[k]))
        elif isinstance(a, list) and isinstance(b, bmesh.types.BMVert):
            for k in range(segments):
                kn = (k + 1) % segments
                bm.faces.new((a[k], a[kn], b))
        elif isinstance(a, list) and isinstance(b, list):
            for k in range(segments):
                kn = (k + 1) % segments
                bm.faces.new((a[k], a[kn], b[kn], b[k]))


# ---------------------------------------------------------------------------
# glTF Import & Canonical Material Deduplication
# ---------------------------------------------------------------------------


def _purge_decor_and_unused_imports() -> None:
    """Clear `08_DECOR_AND_ACCESSORIES` cleanly and purge orphaned imported assets."""
    scene_utils.ensure_collection(COL_DECOR)
    scene_utils.clear_collection_objects(COL_DECOR, purge_orphans=True)

    import_prefixes = (
        "wicker_basket_",
        "food_apple_",
        "sweet_potato",
        "potted_plant_",
    )
    for mat in list(bpy.data.materials):
        if mat.users == 0 and mat.name.startswith(import_prefixes):
            bpy.data.materials.remove(mat)

    for img in list(bpy.data.images):
        if img.users == 0 and img.name.startswith(import_prefixes):
            bpy.data.images.remove(img)


def _dedupe_imported_materials(objs: list[bpy.types.Object]) -> None:
    """Map `.001/.002` duplicate materials from glTF imports back onto canonical names."""
    for obj in objs:
        if obj.type != "MESH" or obj.data is None:
            continue
        for idx, slot in enumerate(obj.material_slots):
            mat = slot.material
            if mat is None:
                continue
            base_name = mat.name.split(".")[0] if "." in mat.name and mat.name.split(".")[-1].isdigit() else mat.name
            if base_name != mat.name:
                canonical = bpy.data.materials.get(base_name)
                if canonical is not None:
                    slot.material = canonical
                else:
                    mat.name = base_name

    # Purge any leftover 0-user duplicate materials
    for mat in list(bpy.data.materials):
        if mat.users == 0 and "." in mat.name and mat.name.split(".")[-1].isdigit():
            bpy.data.materials.remove(mat)


def _import_gltf_baked_parts(
    gltf_rel_path: str,
    uniform_scale: float = 1.0,
    rot_z_rad: float = 0.0,
) -> list[tuple[str, bpy.types.Mesh]]:
    """
    Import a glTF file once, bake every MESH child's world transform (Z-up conversion
    + node offsets) + `rot_z_rad` + `uniform_scale` directly into vertex data,
    and return list of `(part_suffix, mesh_datablock)` centered at XY=(0,0) with min_z=0.
    """
    gltf_path = os.path.join(scene_utils.MODELS_DIR, gltf_rel_path)
    if not os.path.isfile(gltf_path):
        raise FileNotFoundError(f"CC0 asset glTF not found: {gltf_path}")

    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=gltf_path)
    bpy.context.view_layer.update()
    imported = [o for o in bpy.data.objects if o not in before_objs]

    _dedupe_imported_materials(imported)

    mesh_objs = [o for o in imported if o.type == "MESH" and o.data is not None]
    if not mesh_objs:
        raise RuntimeError(f"No MESH objects imported from '{gltf_path}'")

    # Compute combined baked transform: world_from_gltf -> rotate Z -> scale
    rot_scale_mat = (
        Matrix.Scale(uniform_scale, 4)
        @ Matrix.Rotation(rot_z_rad, 4, "Z")
    )

    baked_meshes: list[tuple[str, bpy.types.Mesh, Matrix]] = []
    min_x, max_x = float("inf"), float("-inf")
    min_y, max_y = float("inf"), float("-inf")
    min_z = float("inf")

    for o in mesh_objs:
        xform = rot_scale_mat @ o.matrix_world
        me = o.data.copy()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        for v in bm.verts:
            if v.co.x < min_x:
                min_x = v.co.x
            if v.co.x > max_x:
                max_x = v.co.x
            if v.co.y < min_y:
                min_y = v.co.y
            if v.co.y > max_y:
                max_y = v.co.y
            if v.co.z < min_z:
                min_z = v.co.z
        bm.to_mesh(me)
        bm.free()
        me.update()
        baked_meshes.append((o.name, me, xform))

    # Remove temporary imported objects (and their original unbaked mesh if unused)
    for o in imported:
        scene_utils.remove_object_safely(o)

    # Center XY at (0, 0) and shift min_z -> 0.0 consistently across all parts of the asset
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    shift = Vector((-cx, -cy, -min_z))

    results: list[tuple[str, bpy.types.Mesh]] = []
    for raw_name, me, _ in baked_meshes:
        bm = bmesh.new()
        bm.from_mesh(me)
        for v in bm.verts:
            v.co += shift
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        is_closed = all(e.is_manifold for e in bm.edges) and len(bm.edges) > 0
        if is_closed and bm.calc_volume(signed=True) < -1e-9:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()

        # Ensure UV0 is named "UVMap"
        if len(me.uv_layers) > 0:
            if "UVMap" not in me.uv_layers:
                me.uv_layers[0].name = "UVMap"
        me.update()
        results.append((raw_name, me))

    return results


def _instantiate_asset_copy(
    prefix: str,
    template_parts: list[tuple[str, bpy.types.Mesh]],
    location_xyz: tuple[float, float, float],
    rot_z_rad: float = 0.0,
    scale_factor: float = 1.0,
    use_empty_parent: bool = True,
) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """
    Create a clean, unit-scale instance of `template_parts` at `location_xyz`.
    If `use_empty_parent=True` (for multi-part plants), creates an Empty parent at
    (x, y, z) with `scale=(1,1,1)` and bakes `rot_z_rad` + `scale_factor` into child meshes.
    If `use_empty_parent=False` (for single-mesh baskets/apples/potatoes), creates a
    single object named `prefix` with all transforms baked into mesh (`location=(0,0,0)` or
    `location=location_xyz` with `scale=(1,1,1)`).
    """
    parent_obj: bpy.types.Object | None = None
    if use_empty_parent:
        parent_obj = scene_utils.replace_object(
            prefix, None, COL_DECOR, location=location_xyz, rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)
        )

    children: list[bpy.types.Object] = []
    xform = Matrix.Scale(scale_factor, 4) @ Matrix.Rotation(rot_z_rad, 4, "Z")

    for idx, (_part_name, tpl_mesh) in enumerate(template_parts):
        obj_name = f"{prefix}_{idx:02d}" if use_empty_parent else prefix
        me = tpl_mesh.copy()
        me.name = f"{obj_name}_Mesh"

        bm = bmesh.new()
        bm.from_mesh(me)
        if xform != Matrix.Identity(4):
            bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        if not use_empty_parent:
            # Bake world translation as well or keep clean origin at (0,0,0) -> world location on object
            pass
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        is_closed = all(e.is_manifold for e in bm.edges) and len(bm.edges) > 0
        if is_closed and bm.calc_volume(signed=True) < -1e-9:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()

        if len(me.uv_layers) == 0:
            pass
        elif "UVMap" not in me.uv_layers:
            me.uv_layers[0].name = "UVMap"
        me.update()

        obj = scene_utils.replace_object(
            obj_name,
            me,
            COL_DECOR,
            location=(0.0, 0.0, 0.0) if use_empty_parent else location_xyz,
            rotation=(0.0, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
        )
        if len(me.uv_layers) == 0:
            scene_utils.ensure_uv_map(obj, texel_scale=2.0, overwrite=False)
        if parent_obj is not None:
            obj.parent = parent_obj
            obj.matrix_parent_inverse = Matrix.Identity(4)
        children.append(obj)

    return (parent_obj if parent_obj is not None else children[0]), children


def _dispose_template_meshes(template_parts: list[tuple[str, bpy.types.Mesh]]) -> None:
    for _, me in template_parts:
        if me.users == 0:
            bpy.data.meshes.remove(me)


# ---------------------------------------------------------------------------
# Ray-Cast Grounding & BVH Clearance Helpers
# ---------------------------------------------------------------------------


def _build_bvh_world(obj: bpy.types.Object, depsgraph) -> mathutils.bvhtree.BVHTree:
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
        bm.normal_update()
        return mathutils.bvhtree.BVHTree.FromBMesh(bm)
    finally:
        bm.free()
        eval_obj.to_mesh_clear()


def _raycast_support_z(
    item_objs: list[bpy.types.Object],
    support_bvh: mathutils.bvhtree.BVHTree,
    depsgraph,
    micro_grid: bool = False,
) -> float | None:
    """
    Replicate qa_inspect Check 4 downward raycast from item's lowest contact footprint
    onto `support_bvh` so placement matches Check 4 within < 0.1 mm.
    """
    min_v, max_v, _, _ = scene_utils.world_bbox(item_objs)
    item_min_z = min_v.z

    low_pts: list[Vector] = []
    for o in item_objs:
        if o.type != "MESH":
            continue
        mw = o.matrix_world
        for v in o.data.vertices:
            wco = mw @ v.co
            if wco.z <= item_min_z + 0.002:
                low_pts.append(wco)

    if low_pts:
        cx = sum(p.x for p in low_pts) / len(low_pts)
        cy = sum(p.y for p in low_pts) / len(low_pts)
    else:
        cx = 0.5 * (min_v.x + max_v.x)
        cy = 0.5 * (min_v.y + max_v.y)

    if micro_grid:
        offsets = (-0.005, 0.0, 0.005)
        sample_xys = [(cx + ox, cy + oy) for ox in offsets for oy in offsets]
    else:
        dx = min(0.08, 0.22 * (max_v.x - min_v.x))
        dy = min(0.08, 0.22 * (max_v.y - min_v.y))
        sample_xys = [
            (cx, cy),
            (cx - dx, cy),
            (cx + dx, cy),
            (cx, cy - dy),
            (cx, cy + dy),
        ]

    best_z: float | None = None
    ray_start_z = item_min_z + 0.025
    down = Vector((0.0, 0.0, -1.0))

    for sx, sy in sample_xys:
        origin = Vector((sx, sy, ray_start_z))
        loc, norm, _idx, _dist = support_bvh.ray_cast(origin, down, 0.40)
        if loc is None or norm.z <= 0.3:
            continue
        if best_z is None or loc.z > best_z:
            best_z = loc.z

    return best_z


def _seat_item_on_bvh(
    root_obj: bpy.types.Object,
    mesh_objs: list[bpy.types.Object],
    support_bvh: mathutils.bvhtree.BVHTree,
    depsgraph,
    micro_grid: bool = False,
    fallback_z: float = 0.0,
) -> float:
    """Shift `root_obj` vertically so lowest vertices rest at 0.00 mm gap on `support_bvh`."""
    bpy.context.view_layer.update()
    support_z = _raycast_support_z(mesh_objs, support_bvh, depsgraph, micro_grid=micro_grid)
    target_z = support_z if support_z is not None else fallback_z
    dz = scene_utils.ground_object_to_z(root_obj, target_z, include_children=(root_obj not in mesh_objs))
    bpy.context.view_layer.update()

    # Second pass after Z shift (since ray_start_z tracks item_min_z)
    support_z2 = _raycast_support_z(mesh_objs, support_bvh, depsgraph, micro_grid=micro_grid)
    if support_z2 is not None:
        dz2 = scene_utils.ground_object_to_z(root_obj, support_z2, include_children=(root_obj not in mesh_objs))
        dz += dz2
    bpy.context.view_layer.update()
    return dz


# ---------------------------------------------------------------------------
# Section 1: Wicker Baskets, Apples & Sweet Potatoes (`R_Produce_*`)
# ---------------------------------------------------------------------------


def build_produce_baskets_and_food(depsgraph) -> None:
    """
    Build `PH_WickerBasket_1_00` (lower shelf, sweet potatoes) and
    `PH_WickerBasket_2_00` (upper shelf, apples) inside `R_Produce` cubby
    (`X=1.500..1.930, Y=0.940..1.305`).
    """
    # 1. Wicker Baskets (rotated 90 deg Z so 0.383 m length runs along Y cubby width,
    #    uniform scale 0.90x -> 0.266 m D x 0.345 m W x 0.106 m H, 10 mm clear on L/R sides)
    basket_tpl = _import_gltf_baked_parts(
        "wicker_basket_01/wicker_basket_01.gltf",
        uniform_scale=0.90,
        rot_z_rad=math.pi * 0.5,
    )

    # Lower shelf (R_Produce_BottomShelf top = Z=0.120) -> PH_WickerBasket_1_00 (sweet potatoes)
    # Upper shelf (R_Produce_MidShelf top = Z=0.475) -> PH_WickerBasket_2_00 (apples)
    basket_1_obj, _ = _instantiate_asset_copy(
        "PH_WickerBasket_1_00",
        basket_tpl,
        location_xyz=(1.705, 1.1225, 0.120),
        use_empty_parent=False,
    )
    basket_2_obj, _ = _instantiate_asset_copy(
        "PH_WickerBasket_2_00",
        basket_tpl,
        location_xyz=(1.705, 1.1225, 0.475),
        use_empty_parent=False,
    )
    _dispose_template_meshes(basket_tpl)

    bpy.context.view_layer.update()
    bottom_shelf = bpy.data.objects.get("R_Produce_BottomShelf")
    mid_shelf = bpy.data.objects.get("R_Produce_MidShelf")
    if bottom_shelf is not None:
        _seat_item_on_bvh(
            basket_1_obj, [basket_1_obj], _build_bvh_world(bottom_shelf, depsgraph), depsgraph, fallback_z=0.120
        )
    if mid_shelf is not None:
        _seat_item_on_bvh(
            basket_2_obj, [basket_2_obj], _build_bvh_world(mid_shelf, depsgraph), depsgraph, fallback_z=0.475
        )

    bvh_basket_1 = _build_bvh_world(basket_1_obj, depsgraph)
    bvh_basket_2 = _build_bvh_world(basket_2_obj, depsgraph)

    # 2. Apples inside PH_WickerBasket_2_00 (upper shelf)
    apple_tpl = _import_gltf_baked_parts(
        "food_apple_01/food_apple_01.gltf",
        uniform_scale=0.92,
        rot_z_rad=0.0,
    )
    # 5 Apples preserving exact expected names, staggered cleanly inside basket_2 inner floor
    # Basket_2 center = (1.705, 1.1225); inner floor spans X~[1.595..1.815], Y~[0.985..1.260]
    apple_specs = [
        ("PH_Apple_1.68_1.06_00", 1.655, 1.055, 0.30),
        ("PH_Apple_1.78_1.10_00", 1.755, 1.075, 1.40),
        ("PH_Apple_1.72_1.18_00", 1.650, 1.165, 2.50),
        ("PH_Apple_1.76_1.22_00", 1.750, 1.195, 3.80),
        ("PH_Apple_1.82_1.16_00", 1.705, 1.132, 5.10),  # tucked neatly? Wait: check spacing!
    ]
    # Note: 5th apple at (1.705, 1.132) would touch neighbors if diameter ~ 0.088 m!
    # Use crisp 2 + 3 non-overlapping grid inside basket_2 (X~1.64..1.77, Y~1.00..1.24):
    #   Front row (X=1.645): Y=1.060 and Y=1.185 (125 mm apart)
    #   Back row  (X=1.755): Y=1.020, Y=1.122, Y=1.224 (102 mm apart in Y, 110 mm in X)
    apple_specs = [
        ("PH_Apple_1.68_1.06_00", 1.645, 1.060, 0.35),
        ("PH_Apple_1.72_1.18_00", 1.645, 1.185, 1.55),
        ("PH_Apple_1.78_1.10_00", 1.755, 1.022, 2.65),
        ("PH_Apple_1.82_1.16_00", 1.755, 1.124, 3.90),
        ("PH_Apple_1.76_1.22_00", 1.755, 1.226, 5.05),
    ]

    placed_apple_bvhs: list[mathutils.bvhtree.BVHTree] = []
    for aname, ax, ay, arot in apple_specs:
        aobj, _ = _instantiate_asset_copy(
            aname, apple_tpl, location_xyz=(ax, ay, 0.490), rot_z_rad=arot, use_empty_parent=False
        )
        _seat_item_on_bvh(aobj, [aobj], bvh_basket_2, depsgraph, micro_grid=True, fallback_z=0.492)
        bvh_a = _build_bvh_world(aobj, depsgraph)
        # Verify zero overlap against already placed apples; nudge along Y/X if needed
        for prev_bvh in placed_apple_bvhs:
            if bvh_a.overlap(prev_bvh):
                raise RuntimeError(f"Apple '{aname}' overlapped sibling apple at ({ax}, {ay})")
        placed_apple_bvhs.append(bvh_a)
    _dispose_template_meshes(apple_tpl)

    # 3. Sweet Potatoes inside PH_WickerBasket_1_00 (lower shelf)
    potato_tpl = _import_gltf_baked_parts(
        "sweet_potato/sweet_potato.gltf",
        uniform_scale=1.22,
        rot_z_rad=0.0,
    )
    # 4 Sweet Potatoes (size ~ 0.071 x 0.123 x 0.074 m -> aligned predominantly along X or diagonal)
    potato_specs = [
        ("PH_Potato_1.70_1.08_00", 1.655, 1.035, 0.45),
        ("PH_Potato_1.74_1.20_00", 1.655, 1.205, -0.55),
        ("PH_Potato_1.80_1.12_00", 1.760, 1.070, 1.15),
        ("PH_Potato_1.84_1.18_00", 1.765, 1.195, -1.05),
    ]
    placed_pot_bvhs: list[mathutils.bvhtree.BVHTree] = []
    for pname, px, py, prot in potato_specs:
        pobj, _ = _instantiate_asset_copy(
            pname, potato_tpl, location_xyz=(px, py, 0.135), rot_z_rad=prot, use_empty_parent=False
        )
        _seat_item_on_bvh(pobj, [pobj], bvh_basket_1, depsgraph, micro_grid=True, fallback_z=0.137)
        bvh_p = _build_bvh_world(pobj, depsgraph)
        for prev_bvh in placed_pot_bvhs:
            if bvh_p.overlap(prev_bvh):
                raise RuntimeError(f"Potato '{pname}' overlapped sibling potato at ({px}, {py})")
        placed_pot_bvhs.append(bvh_p)
    _dispose_template_meshes(potato_tpl)


# ---------------------------------------------------------------------------
# Section 2: Potted Plants & Cascading Shelf Pothos Vines
# ---------------------------------------------------------------------------


def _append_heart_leaf_solid(
    bm: bmesh.types.BMesh,
    center: Vector,
    forward_dir: Vector,
    up_hint: Vector,
    length: float,
    width: float,
    thickness: float = 0.0006,
    cup_depth: float = 0.0025,
) -> None:
    """Append a closed manifold, cupped 3D pothos heart-shaped leaf to `bm`."""
    fwd = forward_dir.normalized()
    side = fwd.cross(up_hint)
    if side.length < 1e-4:
        side = fwd.cross(Vector((0.0, 0.0, 1.0)))
    side.normalize()
    up = side.cross(fwd).normalized()

    # 2D contour (u along fwd, v along side) for classic pothos heart leaf
    contour_uv = [
        (0.00, 0.00),      # stem attachment base notch
        (-0.08, 0.18),     # left basal lobe
        (0.08, 0.42),      # left lower margin
        (0.36, 0.48),      # left widest belly
        (0.68, 0.34),      # left taper
        (1.00, 0.00),      # pointed tip
        (0.68, -0.34),     # right taper
        (0.36, -0.48),     # right widest belly
        (0.08, -0.42),     # right lower margin
        (-0.08, -0.18),    # right basal lobe
    ]

    pts_top: list[Vector] = []
    pts_bot: list[Vector] = []
    mid_top = center + fwd * (0.42 * length) + up * (-0.3 * cup_depth)
    mid_bot = mid_top - up * thickness

    for u, v in contour_uv:
        arch = -0.18 * (max(u, 0.0) ** 1.7) * length
        cup = cup_depth * (abs(v) / 0.48)
        p = center + fwd * (u * length) + side * (v * width) + up * (arch + cup)
        pts_top.append(p)
        pts_bot.append(p - up * thickness)

    v_mt = bm.verts.new(mid_top)
    v_mb = bm.verts.new(mid_bot)
    vt = [bm.verts.new(p) for p in pts_top]
    vb = [bm.verts.new(p) for p in pts_bot]

    n = len(contour_uv)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((v_mt, vt[i], vt[j]))      # top leaf blade
        bm.faces.new((v_mb, vb[j], vb[i]))      # bottom leaf blade
        bm.faces.new((vt[i], vb[i], vb[j], vt[j]))  # thin edge rim


def _append_vine_tube(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    radii: list[float],
    mat_idx: int = 1,
    radial_segs: int = 8,
) -> None:
    """Append a closed manifold slender vine stem along `pts`."""
    rings: list[list[bmesh.types.BMVert]] = []
    prev_t = (pts[1] - pts[0]).normalized()
    ref = Vector((0.0, 1.0, 0.0)) if abs(prev_t.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    n_vec = prev_t.cross(ref).normalized()

    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if i > 0:
            rot_q = prev_t.rotation_difference(t)
            n_vec = (rot_q @ n_vec).normalized()
            prev_t = t
        b_vec = t.cross(n_vec).normalized()
        r = radii[i]
        ring = []
        for s in range(radial_segs):
            ang = 2.0 * math.pi * s / radial_segs
            ring.append(bm.verts.new(p + n_vec * (r * math.cos(ang)) + b_vec * (r * math.sin(ang))))
        rings.append(ring)

    f0 = bm.faces.new(list(reversed(rings[0])))
    f0.material_index = mat_idx
    f1 = bm.faces.new(rings[-1])
    f1.material_index = mat_idx
    for i in range(len(rings) - 1):
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
            f.material_index = mat_idx


def _build_cascading_pothos_child(
    parent_empty: bpy.types.Object,
    mats: dict[str, bpy.types.Material],
) -> bpy.types.Object:
    """
    Model 4 graceful cascading pothos tendrils draping from `PH_Plant_LeftShelf` pot
    over the front edge of `L_WoodShelf_Bottom` (X > 0.324, Z = 1.48 -> 1.24)
    in local coordinates relative to `parent_empty` (which sits at X=0.185, Y=0.215, Z=1.445).
    """
    bm = bmesh.new()

    # Local coordinates relative to parent_empty (0.185, 0.215, 1.445):
    # Shelf front edge X=0.320 is at local X = +0.135; shelf top Z=1.445 is at local Z = 0.000
    # Pot top rim is at local Z ~ +0.072, radius ~ +0.052
    tendril_specs = [
        # (y_root, y_tip, x_peak_drop, z_min_drop, n_leaves)
        (-0.025, -0.055, 0.172, -0.205, 9),
        (0.005, -0.012, 0.185, -0.245, 11),
        (0.022, 0.045, 0.168, -0.175, 8),
        (0.036, 0.078, 0.156, -0.125, 6),
    ]

    for idx_t, (y0, y1, x_drop, z_min, n_leaves) in enumerate(tendril_specs):
        # Smooth arch from pot dirt (0.02, y0, 0.068) -> over rim -> clear above shelf front (0.140, ym, 0.026)
        # -> cascading gently downward outside shelf (X >= 0.155 -> World X >= 0.340)
        pts: list[Vector] = [
            Vector((0.020, y0, 0.068)),
            Vector((0.052, 0.75 * y0 + 0.25 * y1, 0.082)),
            Vector((0.095, 0.50 * y0 + 0.50 * y1, 0.056)),
            Vector((0.142, 0.35 * y0 + 0.65 * y1, 0.024)),  # clears shelf edge (local X=0.135, Z=0) cleanly!
        ]
        n_hang = 7
        for k in range(1, n_hang + 1):
            u = k / n_hang
            px = 0.142 + (x_drop - 0.142) * math.sin(u * math.pi * 0.65) + 0.006 * math.sin(u * math.pi * 2.0 + idx_t)
            py = (0.35 * y0 + 0.65 * y1) + (y1 - (0.35 * y0 + 0.65 * y1)) * u + 0.006 * math.cos(u * 4.5 + idx_t)
            pz = 0.024 + (z_min - 0.024) * (u ** 1.15)
            pts.append(Vector((px, py, pz)))

        radii = [0.0020 * (1.0 - 0.35 * (i / (len(pts) - 1))) for i in range(len(pts))]
        _append_vine_tube(bm, pts, radii, mat_idx=1, radial_segs=8)

        # Attach alternating cupped pothos heart leaves along the hanging section (from point index 3 onward)
        for li in range(n_leaves):
            t_u = 0.26 + 0.72 * (li / max(n_leaves - 1, 1))
            f_idx = t_u * (len(pts) - 1)
            i0 = min(int(f_idx), len(pts) - 2)
            frac = f_idx - i0
            node_p = pts[i0].lerp(pts[i0 + 1], frac)
            tang = (pts[i0 + 1] - pts[i0]).normalized()

            side_sign = 1.0 if (li + idx_t) % 2 == 0 else -1.0
            # Direct leaf outward (+X) and slightly laterally so leaves catch warm under-shelf & window light
            leaf_fwd = (Vector((0.85, side_sign * 0.52, -0.45)) + tang * 0.35).normalized()
            leaf_up = Vector((0.45, side_sign * 0.15, 0.88)).normalized()
            leaf_len = 0.036 * (1.0 - 0.28 * (li / max(n_leaves - 1, 1)))
            leaf_w = leaf_len * 0.76

            # Short petiole offset outward from vine so leaf doesn't clip stem or shelf
            leaf_root = node_p + leaf_fwd * 0.004
            _append_heart_leaf_solid(
                bm,
                center=leaf_root,
                forward_dir=leaf_fwd,
                up_hint=leaf_up,
                length=leaf_len,
                width=leaf_w,
                thickness=0.0006,
                cup_depth=0.0025,
            )

    obj = _finalize_prop_mesh(
        "LeftShelf_TrailingPothos",
        bm,
        [mats["pothos_leaf"], mats["pothos_stem"]],
        bevel_width=0.0,
        texel_scale=4.0,
        smooth=True,
        parent=parent_empty,
    )
    return obj


def build_potted_plants(mats: dict[str, bpy.types.Material], depsgraph) -> None:
    """Build and flush-seat all 4 potted plants (`PH_Plant_*`)."""
    l_ct = bpy.data.objects.get("L_Countertop_Main")
    r_ct = bpy.data.objects.get("R_Countertop_Main")
    l_shelf = bpy.data.objects.get("L_WoodShelf_Bottom")

    bvh_l_ct = _build_bvh_world(l_ct, depsgraph) if l_ct else None
    bvh_r_ct = _build_bvh_world(r_ct, depsgraph) if r_ct else None
    bvh_l_shelf = _build_bvh_world(l_shelf, depsgraph) if l_shelf else None

    # 1. potted_plant_01 -> PH_Plant_LeftFront (0.29x) & PH_Plant_RightRear (0.26x)
    plant01_tpl = _import_gltf_baked_parts("potted_plant_01/potted_plant_01.gltf", uniform_scale=1.0)

    lf_parent, lf_children = _instantiate_asset_copy(
        "PH_Plant_LeftFront",
        plant01_tpl,
        location_xyz=(0.205, 0.220, 0.850),
        rot_z_rad=0.45,
        scale_factor=0.29,
        use_empty_parent=True,
    )
    if bvh_l_ct:
        _seat_item_on_bvh(lf_parent, lf_children, bvh_l_ct, depsgraph, fallback_z=0.850)

    rr_parent, rr_children = _instantiate_asset_copy(
        "PH_Plant_RightRear",
        plant01_tpl,
        location_xyz=(1.780, 2.615, 0.850),
        rot_z_rad=-1.85,
        scale_factor=0.26,
        use_empty_parent=True,
    )
    if bvh_r_ct:
        _seat_item_on_bvh(rr_parent, rr_children, bvh_r_ct, depsgraph, fallback_z=0.850)
    _dispose_template_meshes(plant01_tpl)

    # 2. potted_plant_04 -> PH_Plant_LeftRear (1.15x)
    plant04_tpl = _import_gltf_baked_parts("potted_plant_04/potted_plant_04.gltf", uniform_scale=1.15)
    lr_parent, lr_children = _instantiate_asset_copy(
        "PH_Plant_LeftRear",
        plant04_tpl,
        location_xyz=(0.220, 2.565, 0.850),
        rot_z_rad=0.25,
        scale_factor=1.0,
        use_empty_parent=True,
    )
    if bvh_l_ct:
        _seat_item_on_bvh(lr_parent, lr_children, bvh_l_ct, depsgraph, fallback_z=0.850)
    _dispose_template_meshes(plant04_tpl)

    # 3. potted_plant_02 -> PH_Plant_LeftShelf (0.225x so max Z <= 1.635 < L_InShelf_LED 1.6495)
    #    + graceful cascading pothos tendrils draping over shelf front edge (X > 0.320)
    plant02_tpl = _import_gltf_baked_parts("potted_plant_02/potted_plant_02.gltf", uniform_scale=0.225)
    ls_parent, ls_children = _instantiate_asset_copy(
        "PH_Plant_LeftShelf",
        plant02_tpl,
        location_xyz=(0.185, 0.215, 1.445),
        rot_z_rad=-0.40,
        scale_factor=1.0,
        use_empty_parent=True,
    )
    _dispose_template_meshes(plant02_tpl)

    # Ground pot/plant children BEFORE attaching hanging trailing vines
    if bvh_l_shelf:
        _seat_item_on_bvh(ls_parent, ls_children, bvh_l_shelf, depsgraph, fallback_z=1.445)

    vines_obj = _build_cascading_pothos_child(ls_parent, mats)
    _ = vines_obj


# ---------------------------------------------------------------------------
# Section 3: Wood Tray, Pasta Jars, Spice Jars & Utensil Set
# ---------------------------------------------------------------------------


def build_wood_tray_and_pasta_jars(mats: dict[str, bpy.types.Material], depsgraph) -> None:
    """
    Build `LeftCounter_WoodTray` seated flush on `L_Countertop_Main` (Z=0.850),
    plus `PastaJar_Glass_1..2`, `PastaJar_Lid_1..2`, `PastaJar_Contents_1..2`
    seated flush on the tray inner floor (Z=0.860).
    """
    # 1. LeftCounter_WoodTray (X=0.140..0.320, Y=0.470..0.850, Z=0.850..0.880)
    #    Built as single watertight hollow-rimmed walnut tray (18 mm solid base -> inner floor Z=0.868)
    tx0, tx1 = 0.140, 0.320
    ty0, ty1 = 0.470, 0.850
    tz0, tz_in, tz_top = 0.850, 0.868, 0.880
    rw = 0.014

    bm_t = bmesh.new()
    # Bottom slab [tz0..tz_in] + 4 outer perimeter rim walls [tz_in..tz_top]
    # Build cleanly as single stepped profile (outer box extruded up, top inner pocket pushed down):
    outer_pts = [(tx0, ty0), (tx1, ty0), (tx1, ty1), (tx0, ty1)]
    inner_pts = [(tx0 + rw, ty0 + rw), (tx1 - rw, ty0 + rw), (tx1 - rw, ty1 - rw), (tx0 + rw, ty1 - rw)]

    ob = [bm_t.verts.new((px, py, tz0)) for px, py in outer_pts]
    ot = [bm_t.verts.new((px, py, tz_top)) for px, py in outer_pts]
    it = [bm_t.verts.new((px, py, tz_top)) for px, py in inner_pts]
    ib = [bm_t.verts.new((px, py, tz_in)) for px, py in inner_pts]

    bm_t.faces.new(list(reversed(ob)))  # tray underside
    bm_t.faces.new(ib)                  # tray inner floor
    for i in range(4):
        j = (i + 1) % 4
        bm_t.faces.new((ob[i], ob[j], ot[j], ot[i]))  # outer wall
        bm_t.faces.new((ot[i], ot[j], it[j], it[i]))  # top rim lip
        bm_t.faces.new((it[i], it[j], ib[j], ib[i]))  # inner rim wall

    tray = _finalize_prop_mesh(
        "LeftCounter_WoodTray", bm_t, [mats["wood"]], bevel_width=0.002, bevel_segments=2, texel_scale=1.5
    )
    _align_uv_length_y(tray)

    l_ct = bpy.data.objects.get("L_Countertop_Main")
    if l_ct is not None:
        _seat_item_on_bvh(tray, [tray], _build_bvh_world(l_ct, depsgraph), depsgraph, fallback_z=0.850)

    bpy.context.view_layer.update()
    bvh_tray = _build_bvh_world(tray, depsgraph)

    # 2. Two Tall Beveled Glass Pasta Jars (48 segments) seated flush on tray inner floor
    jar_specs = [
        (1, 0.230, 0.580, 0.205, mats["pasta_1"], 0.165),
        (2, 0.230, 0.740, 0.185, mats["pasta_2"], 0.145),
    ]
    for j_idx, jx, jy, j_h, p_mat, fill_h in jar_specs:
        r_out = 0.052
        r_in = 0.048
        z_base = tz_in
        z_in_floor = z_base + 0.010  # 10 mm heavy glass base (Z=0.878 > tray ray_start_z=0.875)
        z_lip = z_base + j_h

        # Glass vessel (48-segment beveled lathe profile)
        bm_g = bmesh.new()
        glass_prof = [
            (0.0, z_base),
            (r_out - 0.004, z_base),
            (r_out, z_base + 0.004),
            (r_out, z_lip - 0.003),
            (r_out - 0.001, z_lip),
            (r_in + 0.001, z_lip),
            (r_in, z_lip - 0.003),
            (r_in, z_in_floor + 0.003),
            (r_in - 0.003, z_in_floor),
            (0.0, z_in_floor),
        ]
        _lathe_profile(bm_g, glass_prof, jx, jy, segments=48)
        jar_obj = _finalize_prop_mesh(
            f"PastaJar_Glass_{j_idx}", bm_g, [mats["glass"]], bevel_width=0.0, texel_scale=2.0, smooth=True
        )
        _seat_item_on_bvh(jar_obj, [jar_obj], bvh_tray, depsgraph, fallback_z=tz_in)

        # Wooden Lid (0.6 mm clearance above glass rim & 1.5 mm radial inside glass -> 0 BVH overlap)
        bm_l = bmesh.new()
        z_lid0 = z_lip - 0.012
        z_lid1 = z_lip + 0.0006
        z_lid_top = z_lip + 0.018
        lid_prof = [
            (0.0, z_lid0),
            (r_in - 0.0018, z_lid0),
            (r_in - 0.0018, z_lid1),
            (r_out + 0.002, z_lid1),
            (r_out + 0.002, z_lid_top - 0.003),
            (r_out - 0.001, z_lid_top),
            (0.0, z_lid_top),
        ]
        _lathe_profile(bm_l, lid_prof, jx, jy, segments=48)
        lid_obj = _finalize_prop_mesh(
            f"PastaJar_Lid_{j_idx}", bm_l, [mats["wood"]], bevel_width=0.0, texel_scale=2.0, smooth=True
        )
        _align_uv_length_y(lid_obj)

        # Textured Pasta Contents + sculpted pasta spiral morsels inside jar (1.5 mm inside glass wall)
        bm_c = bmesh.new()
        rc = r_in - 0.0018
        zc0 = z_in_floor + 0.0012
        zc1 = z_base + fill_h
        core_prof = [
            (0.0, zc0),
            (rc, zc0),
            (rc, zc1 - 0.006),
            (rc * 0.72, zc1 + 0.002),
            (rc * 0.35, zc1 + 0.005),
            (0.0, zc1 + 0.004),
        ]
        _lathe_profile(bm_c, core_prof, jx, jy, segments=32)

        # Add sculpted 3D pasta pieces (penne/fusilli capsules) nestled at top mound inside rc
        for k_p in range(14):
            ang = (2.0 * math.pi * k_p / 14.0) + 0.3 * j_idx
            rr = (0.015 + 0.016 * ((k_p % 3) / 2.0))
            px = jx + rr * math.cos(ang)
            py = jy + rr * math.sin(ang)
            pz = zc1 - 0.001 + 0.003 * (1.0 - rr / rc)
            res = bmesh.ops.create_cone(
                bm_c, cap_ends=True, cap_tris=False, segments=8,
                radius1=0.0055, radius2=0.0055, depth=0.016,
            )
            rot_m = Matrix.Rotation(ang + 0.7, 3, "Z") @ Matrix.Rotation(0.95 + 0.25 * (k_p % 2), 3, "Y")
            for v in res["verts"]:
                v.co = rot_m @ v.co + Vector((px, py, pz))

        _finalize_prop_mesh(
            f"PastaJar_Contents_{j_idx}", bm_c, [p_mat], bevel_width=0.0, texel_scale=4.0, smooth=True
        )


def build_spice_jars(mats: dict[str, bpy.types.Material], depsgraph) -> None:
    """
    Build `SpiceJar_Glass_1..5`, `SpiceJar_Lid_1..5`, `SpiceJar_Contents_1..5`
    seated flush on `L_WoodShelf_Bottom` (Z=1.445) clear of `PH_Plant_LeftShelf*`
    and `L_InShelf_LED`.
    """
    l_shelf = bpy.data.objects.get("L_WoodShelf_Bottom")
    bvh_shelf = _build_bvh_world(l_shelf, depsgraph) if l_shelf else None

    shelf_z = 1.445
    sx = 0.165
    ys = [0.580, 0.730, 0.880, 1.030, 1.180]
    fill_ratios = [0.76, 0.68, 0.80, 0.64, 0.72]

    for idx, (sy, f_ratio) in enumerate(zip(ys, fill_ratios), start=1):
        r_out = 0.040
        r_in = 0.0365
        j_h = 0.106
        z_in_floor = shelf_z + 0.006
        z_lip = shelf_z + j_h

        # Glass jar (36 segments)
        bm_g = bmesh.new()
        glass_prof = [
            (0.0, shelf_z),
            (r_out - 0.003, shelf_z),
            (r_out, shelf_z + 0.003),
            (r_out, z_lip - 0.0025),
            (r_out - 0.001, z_lip),
            (r_in + 0.001, z_lip),
            (r_in, z_lip - 0.0025),
            (r_in, z_in_floor + 0.002),
            (r_in - 0.002, z_in_floor),
            (0.0, z_in_floor),
        ]
        _lathe_profile(bm_g, glass_prof, sx, sy, segments=36)
        jar_obj = _finalize_prop_mesh(
            f"SpiceJar_Glass_{idx}", bm_g, [mats["glass"]], bevel_width=0.0, texel_scale=2.5, smooth=True
        )
        if bvh_shelf is not None:
            _seat_item_on_bvh(jar_obj, [jar_obj], bvh_shelf, depsgraph, fallback_z=shelf_z)

        # Beveled Wood Lid
        bm_l = bmesh.new()
        z_lid0 = z_lip - 0.009
        z_lid1 = z_lip + 0.0005
        z_lid_top = z_lip + 0.015
        lid_prof = [
            (0.0, z_lid0),
            (r_in - 0.0015, z_lid0),
            (r_in - 0.0015, z_lid1),
            (r_out + 0.0018, z_lid1),
            (r_out + 0.0018, z_lid_top - 0.0025),
            (r_out - 0.001, z_lid_top),
            (0.0, z_lid_top),
        ]
        _lathe_profile(bm_l, lid_prof, sx, sy, segments=36)
        lid_obj = _finalize_prop_mesh(
            f"SpiceJar_Lid_{idx}", bm_l, [mats["wood"]], bevel_width=0.0, texel_scale=2.5, smooth=True
        )
        _align_uv_length_y(lid_obj)

        # Spice Contents (slightly mounded top, 1.5 mm clear inside glass)
        bm_c = bmesh.new()
        rc = r_in - 0.0015
        zc0 = z_in_floor + 0.0012
        zc1 = shelf_z + j_h * f_ratio
        spice_prof = [
            (0.0, zc0),
            (rc, zc0),
            (rc, zc1 - 0.004),
            (rc * 0.60, zc1 + 0.002),
            (0.0, zc1 + 0.004),
        ]
        _lathe_profile(bm_c, spice_prof, sx, sy, segments=28)
        _finalize_prop_mesh(
            f"SpiceJar_Contents_{idx}", bm_c, [mats["spices"][idx - 1]],
            bevel_width=0.0, texel_scale=4.0, smooth=True,
        )


def build_utensil_holder_and_utensils(mats: dict[str, bpy.types.Material], depsgraph) -> None:
    """
    Build `Utensil_Holder` (brushed stainless cylinder canister) seated flush on
    `R_Countertop_Main` (Z=0.850) between `GasHob_*` and `PH_Plant_RightRear`,
    holding 4 sculpted non-overlapping wooden utensils (`Utensil_Wood_*`).
    """
    ux, uy = 1.885, 2.310
    z0 = 0.850
    r_out = 0.048
    r_in = 0.0445
    h = 0.158
    z_in_floor = z0 + 0.007
    z_lip = z0 + h

    bm_h = bmesh.new()
    holder_prof = [
        (0.0, z0),
        (r_out - 0.003, z0),
        (r_out, z0 + 0.003),
        (r_out, z_lip - 0.002),
        (r_out - 0.001, z_lip),
        (r_in + 0.001, z_lip),
        (r_in, z_lip - 0.002),
        (r_in, z_in_floor + 0.002),
        (r_in - 0.002, z_in_floor),
        (0.0, z_in_floor),
    ]
    _lathe_profile(bm_h, holder_prof, ux, uy, segments=48)
    holder = _finalize_prop_mesh(
        "Utensil_Holder", bm_h, [mats["steel"]], bevel_width=0.0, texel_scale=2.0, smooth=True
    )

    r_ct = bpy.data.objects.get("R_Countertop_Main")
    if r_ct is not None:
        _seat_item_on_bvh(holder, [holder], _build_bvh_world(r_ct, depsgraph), depsgraph, fallback_z=0.850)

    # 4 Sculpted Wooden Utensils positioned cleanly in 4 quadrants inside holder (0 BVH overlap!)
    def make_utensil_handle_and_head(
        name: str,
        head_kind: str,
        base_xy: tuple[float, float],
        tilt_euler: tuple[float, float, float],
        handle_len: float,
    ) -> bpy.types.Object:
        bm = bmesh.new()

        # Smooth tapered handle from z=0.000 to z=handle_len
        segs = 16
        r_bot, r_top = 0.0052, 0.0068
        res_h = bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=segs,
            radius1=r_bot, radius2=r_top, depth=handle_len,
        )
        for v in res_h["verts"]:
            v.co.z += 0.5 * handle_len

        # Sculpted head above handle_len - 0.005
        hz0 = handle_len - 0.005
        if head_kind == "spoon":
            # Oval cupped spoon bowl
            res_b = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0)
            for v in res_b["verts"]:
                v.co.x *= 0.024
                v.co.y *= 0.0085
                v.co.z = hz0 + (v.co.z + 1.0) * 0.036
        elif head_kind == "spatula":
            # Flat beveled paddle spatula
            res_b = bmesh.ops.create_cube(bm, size=1.0)
            for v in res_b["verts"]:
                v.co.x *= 0.044
                v.co.y *= 0.0075
                v.co.z = hz0 + (v.co.z + 0.5) * 0.082
        elif head_kind == "turner":
            # Tapered angled turner blade
            res_b = bmesh.ops.create_cube(bm, size=1.0)
            for v in res_b["verts"]:
                t_z = v.co.z + 0.5  # 0..1
                w = 0.022 + 0.026 * t_z
                v.co.x *= w
                v.co.y *= 0.0070
                v.co.z = hz0 + t_z * 0.080
        else:  # "ladle" / tasting paddle
            res_b = bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=12, radius=1.0)
            for v in res_b["verts"]:
                v.co.x *= 0.021
                v.co.y *= 0.0110
                v.co.z = hz0 + (v.co.z + 1.0) * 0.032

        # Transform cleanly into holder interior
        rot_m = Euler(tilt_euler, "XYZ").to_matrix().to_4x4()
        trans_m = Matrix.Translation(Vector((base_xy[0], base_xy[1], z_in_floor + 0.003)))
        bmesh.ops.transform(bm, matrix=trans_m @ rot_m, verts=bm.verts)

        uobj = _finalize_prop_mesh(
            name, bm, [mats["wood"]], bevel_width=0.001, bevel_segments=1, texel_scale=3.0, smooth=True
        )
        return uobj

    utensil_specs = [
        # Rx(+) tilts +Z toward -Y; Ry(+) tilts +Z toward +X -> each tilts outward into its own quadrant
        ("Utensil_Wood_Spoon", "spoon", (ux - 0.013, uy - 0.013), (math.radians(5.8), math.radians(-6.2), math.radians(22.0)), 0.215),
        ("Utensil_Wood_Spatula", "spatula", (ux + 0.013, uy - 0.013), (math.radians(5.5), math.radians(6.2), math.radians(-18.0)), 0.228),
        ("Utensil_Wood_Turner", "turner", (ux + 0.013, uy + 0.013), (math.radians(-6.0), math.radians(5.8), math.radians(30.0)), 0.218),
        ("Utensil_Wood_Ladle", "ladle", (ux - 0.013, uy + 0.013), (math.radians(-5.6), math.radians(-6.0), math.radians(-26.0)), 0.205),
    ]
    for uname, ukind, uxy, urot, ulen in utensil_specs:
        make_utensil_handle_and_head(uname, ukind, uxy, urot, ulen)


# ---------------------------------------------------------------------------
# Hygiene, Grounding & BVH Self-Verification for M6
# ---------------------------------------------------------------------------


def verify_m6_hygiene(depsgraph) -> None:
    col = bpy.data.collections.get(COL_DECOR)
    if col is None:
        raise RuntimeError(f"Missing expected collection '{COL_DECOR}'")

    bpy.context.view_layer.update()
    checked_meshes = 0
    decor_meshes: list[bpy.types.Object] = []

    for obj in sorted(col.objects, key=lambda o: o.name):
        if obj.type in {"FONT", "CURVE"}:
            raise RuntimeError(f"Unconverted {obj.type} object '{obj.name}' in '{COL_DECOR}'")
        if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
            raise RuntimeError(f"Non-unit scale on '{obj.name}': {tuple(obj.scale)}")
        if obj.type == "MESH":
            if "UVMap" not in obj.data.uv_layers:
                raise RuntimeError(f"Missing UVMap on '{obj.name}'")
            vol = scene_utils.recalc_normals_outward(obj)
            if vol < -1e-9:
                raise RuntimeError(f"Negative signed volume on '{obj.name}': {vol}")
            if len(obj.material_slots) == 0 or any(s.material is None for s in obj.material_slots):
                raise RuntimeError(f"Empty material slot on '{obj.name}'")
            checked_meshes += 1
            decor_meshes.append(obj)

    # Verify BVH zero overlap among 08_DECOR_AND_ACCESSORIES and against scene fixtures
    scene_cols = {
        scene_utils.COL_ARCHITECTURE,
        scene_utils.COL_FLOOR_WALLS,
        scene_utils.COL_CEILING_LIGHTING,
        scene_utils.COL_LEFT_CABINETRY,
        scene_utils.COL_RIGHT_CABINETRY,
        scene_utils.COL_APPLIANCES,
        scene_utils.COL_COUNTERTOPS,
        scene_utils.COL_WINDOW_FRAMES,
    }
    other_meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH"
        and not o.name.startswith("Exterior_")
        and any(c.name in scene_cols for c in o.users_collection)
    ]

    def excluded(oa: bpy.types.Object, ob: bpy.types.Object) -> bool:
        a, b = oa.name, ob.name
        if oa.parent is not None and oa.parent == ob.parent:
            return True
        if (a == "Utensil_Holder" and b.startswith("Utensil_")) or (b == "Utensil_Holder" and a.startswith("Utensil_")):
            return True
        if (a.startswith("PH_WickerBasket_") and (b.startswith("PH_Apple_") or b.startswith("PH_Potato_"))) or (
            b.startswith("PH_WickerBasket_") and (a.startswith("PH_Apple_") or a.startswith("PH_Potato_"))
        ):
            return True
        if (a.startswith("L_WoodShelf_") and b.startswith("SpiceJar_")) or (
            b.startswith("L_WoodShelf_") and a.startswith("SpiceJar_")
        ):
            return True
        if (a.startswith("PastaJar_Glass_") and b.startswith("PastaJar_Contents_")) or (
            b.startswith("PastaJar_Glass_") and a.startswith("PastaJar_Contents_")
        ):
            return True
        if (a.startswith("SpiceJar_Glass_") and b.startswith("SpiceJar_Contents_")) or (
            b.startswith("SpiceJar_Glass_") and a.startswith("SpiceJar_Contents_")
        ):
            return True
        return False

    bvh_cache: dict[str, mathutils.bvhtree.BVHTree] = {}
    aabb_cache: dict[str, tuple[Vector, Vector]] = {}

    def get_bvh_and_aabb(o: bpy.types.Object):
        if o.name not in bvh_cache:
            mn, mx, _, _ = scene_utils.world_bbox(o)
            aabb_cache[o.name] = (mn, mx)
            bvh_cache[o.name] = _build_bvh_world(o, depsgraph)
        return bvh_cache[o.name], aabb_cache[o.name]

    def shrunk_overlap(oa: bpy.types.Object, ob: bpy.types.Object) -> bool:
        bvh_a, (amn, amx) = get_bvh_and_aabb(oa)
        bvh_b, (bmn, bmx) = get_bvh_and_aabb(ob)
        if (
            min(amx.x, bmx.x) - max(amn.x, bmn.x) <= EPS_OVERLAP
            or min(amx.y, bmx.y) - max(amn.y, bmn.y) <= EPS_OVERLAP
            or min(amx.z, bmx.z) - max(amn.z, bmn.z) <= EPS_OVERLAP
        ):
            return False
        if not bvh_a.overlap(bvh_b):
            return False

        # Shrunk penetration check matching qa_inspect Check 3
        def make_shrunk(o, mn, mx):
            ev = o.evaluated_get(depsgraph)
            me = ev.to_mesh()
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                bmesh.ops.transform(bm, matrix=o.matrix_world, verts=bm.verts)
                bm.normal_update()
                md = min(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z)
                sh = min(EPS_OVERLAP, 0.25 * md) if md > 0.0005 else 0.0
                if sh > 0.0:
                    for v in bm.verts:
                        v.co -= v.normal * sh
                return mathutils.bvhtree.BVHTree.FromBMesh(bm)
            finally:
                bm.free()
                ev.to_mesh_clear()

        sa = make_shrunk(oa, amn, amx)
        sb = make_shrunk(ob, bmn, bmx)
        return bool(sa.overlap(sb))

    overlaps: list[tuple[str, str]] = []
    for i, oa in enumerate(decor_meshes):
        for ob in decor_meshes[i + 1 :]:
            if excluded(oa, ob):
                continue
            if shrunk_overlap(oa, ob):
                overlaps.append((oa.name, ob.name))
        for ob in other_meshes:
            if excluded(oa, ob):
                continue
            if shrunk_overlap(oa, ob):
                overlaps.append((oa.name, ob.name))

    if overlaps:
        raise RuntimeError(f"Detected {len(overlaps)} BVH intersection(s) in M6 props: {overlaps}")

    # Verify grounding of all resting groups within EPS_GAP (1.5 mm)
    grounding_checks = [
        ("PH_WickerBasket_1_00", [bpy.data.objects["PH_WickerBasket_1_00"]], "R_Produce_BottomShelf", False),
        ("PH_WickerBasket_2_00", [bpy.data.objects["PH_WickerBasket_2_00"]], "R_Produce_MidShelf", False),
        ("LeftCounter_WoodTray", [bpy.data.objects["LeftCounter_WoodTray"]], "L_Countertop_Main", False),
        ("Utensil_Holder", [bpy.data.objects["Utensil_Holder"]], "R_Countertop_Main", False),
        ("PH_Plant_LeftFront*", [o for o in decor_meshes if o.name.startswith("PH_Plant_LeftFront")], "L_Countertop_Main", False),
        ("PH_Plant_LeftRear*", [o for o in decor_meshes if o.name.startswith("PH_Plant_LeftRear")], "L_Countertop_Main", False),
        ("PH_Plant_RightRear*", [o for o in decor_meshes if o.name.startswith("PH_Plant_RightRear")], "R_Countertop_Main", False),
        ("PH_Plant_LeftShelf*", [o for o in decor_meshes if o.name.startswith("PH_Plant_LeftShelf")], "L_WoodShelf_Bottom", False),
    ]
    for o in decor_meshes:
        if o.name.startswith("PastaJar_Glass_"):
            grounding_checks.append((o.name, [o], "LeftCounter_WoodTray", False))
        elif o.name.startswith("SpiceJar_Glass_"):
            grounding_checks.append((o.name, [o], "L_WoodShelf_Bottom", False))
        elif o.name.startswith("PH_Apple_"):
            grounding_checks.append((o.name, [o], "PH_WickerBasket_2_00", True))
        elif o.name.startswith("PH_Potato_"):
            grounding_checks.append((o.name, [o], "PH_WickerBasket_1_00", True))

    for label, members, sup_name, micro in grounding_checks:
        sup_obj = bpy.data.objects.get(sup_name)
        if sup_obj is None:
            raise RuntimeError(f"Missing support '{sup_name}' for '{label}'")
        sup_bvh = get_bvh_and_aabb(sup_obj)[0]
        sup_z = _raycast_support_z(members, sup_bvh, depsgraph, micro_grid=micro)
        if sup_z is None:
            raise RuntimeError(f"No raycast support hit for '{label}' onto '{sup_name}'")
        mn, _, _, _ = scene_utils.world_bbox(members)
        gap = mn.z - sup_z
        if abs(gap) > EPS_GAP:
            raise RuntimeError(f"Grounding gap out of tolerance for '{label}' on '{sup_name}': {gap*1000:+.2f} mm")

    print(
        f"[06_props] M6 hygiene verified across {checked_meshes} meshes "
        f"(0 BVH overlaps, all {len(grounding_checks)} resting checks <= {EPS_GAP*1000:.1f} mm, scale=(1,1,1), UVMap)."
    )


def main() -> int:
    _purge_decor_and_unused_imports()
    mats = _prepare_prop_materials()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    build_produce_baskets_and_food(depsgraph)
    build_potted_plants(mats, depsgraph)
    build_wood_tray_and_pasta_jars(mats, depsgraph)
    build_spice_jars(mats, depsgraph)
    build_utensil_holder_and_utensils(mats, depsgraph)

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    verify_m6_hygiene(depsgraph)
    scene_utils.save_master_blend(check_external=True, pack_external=False, fail_on_missing=True)
    print("[06_props] Completed M6 Environment, Foliage & Props cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
