"""
scene_utils.py - Shared Blender 5.3.1 utilities for Kitchen_3D_Reconstruction.

Provides:
- Confirmed vs. Estimated architectural dimension constants & register (R7)
- Idempotent collection and object replacement helpers
- bmesh-based mesh construction, beveling, transform application, UV box/lightmap
  projection, and outward normal recalculation (safe in headless Blender 5.3.1)
- World-space bounding box calculation and Z-grounding helpers
- Blender 5.3.1 Principled BSDF v2 material helpers (zero Material.use_nodes warnings)
- Safe master-scene save helper locked strictly to Kitchen_Final_Photorealistic.blend
"""

from __future__ import annotations

import os
from typing import Iterable, Sequence
import bpy
import bmesh
from mathutils import Matrix, Vector

# ---------------------------------------------------------------------------
# Project Paths & Single Authoritative Master Scene
# ---------------------------------------------------------------------------

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPTS_DIR)
MASTER_BLEND = os.path.join(PROJECT_ROOT, "Kitchen_Final_Photorealistic.blend")
DIMENSIONS_REPORT = os.path.join(PROJECT_ROOT, "Kitchen_Dimensions_Report.txt")
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")
MODELS_DIR = os.path.join(ASSETS_DIR, "models")
TEXTURES_DIR = os.path.join(ASSETS_DIR, "textures")
HDRI_DIR = os.path.join(ASSETS_DIR, "hdri")
PHOTOREALISTIC_DIR = os.path.join(PROJECT_ROOT, "PHOTOREALISTIC_FINAL")
WEB_WALKTHROUGH_DIR = os.path.join(PROJECT_ROOT, "web_walkthrough")
WEB_ASSETS_DIR = os.path.join(WEB_WALKTHROUGH_DIR, "assets")
MASTER_GLB = os.path.join(WEB_ASSETS_DIR, "kitchen_walkthrough.glb")

# ---------------------------------------------------------------------------
# Architectural Constants — Confirmed vs. Estimated (R7)
# Coordinate System (Blender Metric):
#   Origin (0, 0, 0): Front-left interior floor corner
#   +X: Left wall (0.000) -> Right wall (2.100)
#   +Y: Entrance wall (0.000) -> Rear window wall (2.800)
#   +Z: Floor (0.000) -> Ceiling (2.650)
# ---------------------------------------------------------------------------

# CONFIRMED (direct tape-measure reading: 0" at rear wall to ~57" at black granite divider)
CONFIRMED_COOKING_BAY_LEN = 1.450
CONFIRMED_COOKING_BAY_Y0 = 1.350
CONFIRMED_COOKING_BAY_Y1 = 2.800

# ESTIMATED (derived from video frames & architectural proportions; flagged for site verification)
ROOM_W = 2.100
ROOM_L = 2.800
CEILING_H = 2.650
BEAM_SOFFIT_Z = 2.450

COUNTER_H = 0.850
COUNTER_D = 0.600
COUNTER_THICKNESS = 0.035
UPSTAND_H = 0.050
UPSTAND_THICKNESS = 0.018
WALKWAY_W = 0.900

WALL_THICKNESS = 0.150
WINDOW_X0 = 0.600
WINDOW_X1 = 1.950
WINDOW_Z0 = 0.900
WINDOW_Z1 = 2.300

ENTRANCE_X0 = 0.600
ENTRANCE_X1 = 1.550
ENTRANCE_H = 2.150

# Right-wall bay breakdown (Y = 0.000 -> 2.800)
FRIDGE_ALCOVE_X = 2.220
FRIDGE_BAY_Y0 = 0.000
FRIDGE_BAY_Y1 = 0.920
PRODUCE_BAY_Y0 = 0.920
PRODUCE_BAY_Y1 = CONFIRMED_COOKING_BAY_Y0  # 1.350 (0.430 m column/produce transition)

# Canonical collection names
COL_ARCHITECTURE = "00_ARCHITECTURE"
COL_FLOOR_WALLS = "01_FLOOR_AND_WALLS"
COL_CEILING_LIGHTING = "02_CEILING_AND_LIGHTING"
COL_LEFT_CABINETRY = "03_LEFT_CABINETRY"
COL_RIGHT_CABINETRY = "04_RIGHT_CABINETRY"
COL_APPLIANCES = "05_APPLIANCES"
COL_COUNTERTOPS = "06_COUNTERTOPS"
COL_WINDOW_FRAMES = "07_WINDOW_AND_FRAMES"
COL_DECOR = "08_DECOR_AND_ACCESSORIES"
COL_MATERIALS = "09_MATERIALS"
COL_CAMERAS = "10_CAMERAS"

DIMENSION_REGISTER = {
    "right_cooking_bay_length": {
        "value": CONFIRMED_COOKING_BAY_LEN,
        "unit": "m",
        "imperial": "57 in",
        "confidence": "CONFIRMED",
        "tolerance": 0.002,
        "notes": "Direct tape-measure reading (0 in rear wall edge to ~57 in black granite divider).",
    },
    "room_width": {
        "value": ROOM_W,
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.010,
        "notes": "Flagged for laser verification: 0.60 m left counter + 0.90 m walkway + 0.60 m right counter.",
    },
    "room_length": {
        "value": ROOM_L,
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.010,
        "notes": "Flagged for laser verification: 0.92 m fridge + 0.43 m produce/column + 1.45 m cooking bay.",
    },
    "ceiling_height": {
        "value": CEILING_H,
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.010,
        "notes": "Flagged for verification; beam soffits at Z = 2.450 m.",
    },
    "beam_soffit_z": {
        "value": BEAM_SOFFIT_Z,
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.010,
        "notes": "Flagged for verification; 2 transverse beams with centered downlights.",
    },
    "counter_height": {
        "value": COUNTER_H,
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.005,
        "notes": "Flagged for verification; standard under-counter washer clearance.",
    },
    "counter_depth": {
        "value": COUNTER_D,
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.005,
        "notes": "Flagged for verification; standard 60 cm counter depth.",
    },
    "window_opening": {
        "value": (WINDOW_X1 - WINDOW_X0, WINDOW_Z1 - WINDOW_Z0),
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.010,
        "notes": "Flagged for verification: 1.35 m W x 1.40 m H asymmetric (X=0.60..1.95, Z=0.90..2.30).",
    },
    "entrance_opening": {
        "value": (ENTRANCE_X1 - ENTRANCE_X0, ENTRANCE_H),
        "unit": "m",
        "confidence": "ESTIMATED",
        "tolerance": 0.010,
        "notes": "Flagged for verification: 0.95 m W x 2.15 m H (X=0.60..1.55, Y=0.00).",
    },
}

# Principled BSDF v2 canonical socket names in Blender 5.3.1
BSDF_V2_SOCKETS = (
    "Base Color",
    "Metallic",
    "Roughness",
    "IOR",
    "Alpha",
    "Thin Wall",
    "Normal",
    "Weight",
    "Diffuse Roughness",
    "Subsurface Weight",
    "Subsurface Radius",
    "Subsurface Scale",
    "Subsurface IOR",
    "Subsurface Anisotropy",
    "Specular IOR Level",
    "Specular Tint",
    "Anisotropic",
    "Anisotropic Rotation",
    "Tangent",
    "Transmission Weight",
    "Coat Weight",
    "Coat Roughness",
    "Coat IOR",
    "Coat Tint",
    "Coat Normal",
    "Sheen Weight",
    "Sheen Roughness",
    "Sheen Tint",
    "Emission Color",
    "Emission Strength",
)


# ---------------------------------------------------------------------------
# Collection & Object Management Helpers
# ---------------------------------------------------------------------------


def ensure_collection(
    name: str, parent: bpy.types.Collection | None = None
) -> bpy.types.Collection:
    """Return existing collection by name or create and link it under parent (or Scene Collection)."""
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    target_parent = parent if parent is not None else bpy.context.scene.collection
    if col.name not in {c.name for c in target_parent.children}:
        target_parent.children.link(col)
    return col


def link_object_to_collection(
    obj: bpy.types.Object, col: bpy.types.Collection | str, exclusive: bool = True
) -> bpy.types.Collection:
    """Link obj to target collection, optionally unlinking from all other collections."""
    target = ensure_collection(col) if isinstance(col, str) else col
    if exclusive:
        for existing in list(obj.users_collection):
            if existing != target:
                existing.objects.unlink(obj)
    if obj.name not in target.objects:
        target.objects.link(obj)
    return target


def _purge_datablock_if_unused(data_block) -> None:
    """Remove orphaned mesh/curve/text/light/camera datablock cleanly."""
    if data_block is None or getattr(data_block, "users", 1) > 0:
        return
    for pool in (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        try:
            if data_block.name in pool and pool[data_block.name] == data_block:
                pool.remove(data_block)
                return
        except ReferenceError:
            return


def remove_object_safely(obj_or_name: bpy.types.Object | str) -> bool:
    """Unlink and remove an object by reference or name, purging its data-block if unused."""
    obj = (
        bpy.data.objects.get(obj_or_name)
        if isinstance(obj_or_name, str)
        else obj_or_name
    )
    if obj is None:
        return False
    data_block = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    _purge_datablock_if_unused(data_block)
    return True


def clear_collection_objects(col_name: str, purge_orphans: bool = True) -> int:
    """Remove all objects in a collection and purge orphaned data-blocks."""
    col = bpy.data.collections.get(col_name)
    if col is None:
        return 0
    objs = list(col.objects)
    count = len(objs)
    for obj in objs:
        data_block = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if purge_orphans:
            _purge_datablock_if_unused(data_block)
    return count


def replace_object(
    name: str,
    data_block: bpy.types.ID | None,
    col_name: str | bpy.types.Collection,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation: Sequence[float] = (0.0, 0.0, 0.0),
    scale: Sequence[float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    """Idempotently replace an object of `name`, link into `col_name`, and set transforms."""
    old = bpy.data.objects.get(name)
    if old is not None:
        old_data = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if old_data is not None and old_data != data_block:
            _purge_datablock_if_unused(old_data)

    obj = bpy.data.objects.new(name, data_block)
    obj.location = Vector(location)
    obj.rotation_euler = tuple(rotation)
    obj.scale = Vector(scale)
    link_object_to_collection(obj, col_name, exclusive=True)
    return obj


# ---------------------------------------------------------------------------
# Mesh Construction, Bevel, Transform, UV & Normal Helpers
# ---------------------------------------------------------------------------


def create_box_mesh(
    name: str,
    size_xyz: Sequence[float],
    center: bool = False,
    origin_offset: Sequence[float] = (0.0, 0.0, 0.0),
    with_uv: bool = True,
    texel_scale: float = 1.0,
) -> bpy.types.Mesh:
    """
    Create a manifold box mesh with outward normals and optional box-projected UVMap.
    If center=False (default), vertices span [0..sx, 0..sy, 0..sz] + origin_offset.
    If center=True, vertices span [-sx/2..sx/2, -sy/2..sy/2, -sz/2..sz/2] + origin_offset.
    """
    sx, sy, sz = float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])
    ox, oy, oz = (
        float(origin_offset[0]),
        float(origin_offset[1]),
        float(origin_offset[2]),
    )

    old_mesh = bpy.data.meshes.get(name)
    if old_mesh is not None and old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)

    for v in bm.verts:
        v.co.x = (v.co.x * sx) + (0.0 if center else 0.5 * sx) + ox
        v.co.y = (v.co.y * sy) + (0.0 if center else 0.5 * sy) + oy
        v.co.z = (v.co.z * sz) + (0.0 if center else 0.5 * sz) + oz

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if with_uv:
        _project_box_uv_bmesh(bm, texel_scale=texel_scale, uv_name="UVMap")

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


def create_box_object(
    name: str,
    size_xyz: Sequence[float],
    col_name: str | bpy.types.Collection,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    center: bool = False,
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
    material: bpy.types.Material | None = None,
    texel_scale: float = 1.0,
) -> bpy.types.Object:
    """Create and place a manifold box mesh object cleanly in a target collection."""
    mesh = create_box_mesh(
        f"{name}_Mesh", size_xyz=size_xyz, center=center, with_uv=True, texel_scale=texel_scale
    )
    obj = replace_object(name, mesh, col_name, location=location)
    if bevel_width > 0.0:
        add_bevel(obj, width=bevel_width, segments=bevel_segments, apply_mod=True)
        ensure_uv_map(obj, texel_scale=texel_scale, overwrite=True)
    if material is not None:
        assign_material(obj, material)
    return obj


def add_bevel(
    obj: bpy.types.Object,
    width: float = 0.002,
    segments: int = 2,
    angle_limit_deg: float = 30.0,
    clamp_overlap: bool = True,
    apply_mod: bool = False,
) -> bpy.types.Modifier | None:
    """
    Add a chamfer/bevel to a MESH object.
    When apply_mod=True, applies cleanly using depsgraph evaluation (no mode-switch errors).
    """
    if obj.type != "MESH" or width <= 0.0:
        return None

    import math

    mod = obj.modifiers.get("Bevel")
    if mod is None:
        mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = float(width)
    mod.segments = int(segments)
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_limit_deg)
    mod.use_clamp_overlap = bool(clamp_overlap)
    mod.harden_normals = False

    if apply_mod:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(
            eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        old_mesh = obj.data
        new_name = old_mesh.name
        obj.modifiers.remove(mod)
        obj.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        new_mesh.name = new_name
        return None

    return mod


def apply_transforms(
    obj: bpy.types.Object,
    location: bool = False,
    rotation: bool = True,
    scale: bool = True,
) -> None:
    """
    Bake object rotation/scale (and optionally location) directly into mesh/curve data
    without relying on bpy.ops context selection state.
    """
    if obj.type == "MESH" and obj.data is not None:
        if obj.data.users > 1:
            obj.data = obj.data.copy()

        mat = Matrix.Identity(4)
        if location:
            mat = Matrix.Translation(obj.location) @ mat
            obj.location = Vector((0.0, 0.0, 0.0))
        if rotation:
            mat = mat @ obj.rotation_euler.to_matrix().to_4x4()
            obj.rotation_euler = (0.0, 0.0, 0.0)
        if scale:
            sx, sy, sz = obj.scale
            scale_mat = Matrix.Diagonal((sx, sy, sz, 1.0))
            mat = mat @ scale_mat
            obj.scale = Vector((1.0, 1.0, 1.0))

        if mat != Matrix.Identity(4):
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bmesh.ops.transform(bm, matrix=mat, verts=bm.verts)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
        return

    # Fallback for non-mesh objects
    if rotation:
        obj.rotation_euler = (0.0, 0.0, 0.0)
    if scale:
        obj.scale = Vector((1.0, 1.0, 1.0))
    if location:
        obj.location = Vector((0.0, 0.0, 0.0))


def convert_to_mesh(obj: bpy.types.Object) -> bpy.types.Object:
    """Convert a FONT, CURVE, or SURFACE object cleanly to a MESH in-place."""
    if obj.type == "MESH":
        return obj
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(
        eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
    )
    old_data = obj.data
    mesh_name = f"{obj.name}_Mesh"
    obj.data = new_mesh
    obj.data.name = mesh_name
    _purge_datablock_if_unused(old_data)
    return obj


def _project_box_uv_bmesh(
    bm: bmesh.types.BMesh,
    texel_scale: float = 1.0,
    uv_name: str = "UVMap",
    world_matrix: Matrix | None = None,
) -> None:
    """Deterministic triplanar/box UV projection in bmesh (no UI/view context required)."""
    uv_layer = bm.loops.layers.uv.get(uv_name)
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.new(uv_name)

    scale = float(texel_scale) if texel_scale > 0.0 else 1.0
    rot_mat = world_matrix.to_3x3() if world_matrix is not None else None

    for face in bm.faces:
        n = face.normal.copy()
        if rot_mat is not None:
            n = rot_mat @ n
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)

        for loop in face.loops:
            co = loop.vert.co
            if world_matrix is not None:
                co = world_matrix @ co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay and ax >= az:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u, v)


def ensure_uv_map(
    obj: bpy.types.Object,
    texel_scale: float = 1.0,
    uv_name: str = "UVMap",
    overwrite: bool = False,
    use_world_space: bool = False,
) -> bpy.types.MeshUVLoopLayer | None:
    """Ensure `obj` has a valid UV map; generate deterministic box projection if missing or overwrite=True."""
    if obj.type != "MESH" or obj.data is None:
        return None
    mesh = obj.data
    existing = mesh.uv_layers.get(uv_name)
    if existing is not None and not overwrite:
        return existing

    if mesh.users > 1:
        mesh = mesh.copy()
        obj.data = mesh

    bm = bmesh.new()
    bm.from_mesh(mesh)
    wmat = obj.matrix_world if use_world_space else None
    _project_box_uv_bmesh(bm, texel_scale=texel_scale, uv_name=uv_name, world_matrix=wmat)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh.uv_layers.get(uv_name)


def recalc_normals_outward(obj: bpy.types.Object) -> float:
    """
    Recalculate face normals consistently outward in bmesh.
    If the mesh is closed and has negative signed volume, flip normals so signed volume > 0.
    Returns the final signed volume.
    """
    if obj.type != "MESH" or obj.data is None:
        return 0.0
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    vol = bm.calc_volume(signed=True)
    is_closed = all(e.is_manifold for e in bm.edges) and len(bm.edges) > 0
    if is_closed and vol < -1e-9:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        vol = bm.calc_volume(signed=True)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return float(vol)


# ---------------------------------------------------------------------------
# World-Space Bounding Box & Grounding Helpers
# ---------------------------------------------------------------------------


def _iter_mesh_world_corners(obj: bpy.types.Object) -> Iterable[Vector]:
    """Yield world-space bounding corners (exact vertex coords for MESH, bound_box otherwise)."""
    if obj.type == "MESH" and obj.data is not None and len(obj.data.vertices) > 0:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            yield mw @ v.co
    else:
        mw = obj.matrix_world
        for corner in obj.bound_box:
            yield mw @ Vector(corner)


def world_bbox(
    obj_or_objs: bpy.types.Object | Sequence[bpy.types.Object],
) -> tuple[Vector, Vector, Vector, Vector]:
    """
    Compute exact world-space AABB for an object or sequence of objects.
    Returns: (min_vec, max_vec, dims_vec, center_vec)
    """
    objs = (
        [obj_or_objs]
        if isinstance(obj_or_objs, bpy.types.Object)
        else list(obj_or_objs)
    )
    if not objs:
        zero = Vector((0.0, 0.0, 0.0))
        return zero, zero, zero, zero

    min_v = Vector((float("inf"), float("inf"), float("inf")))
    max_v = Vector((float("-inf"), float("-inf"), float("-inf")))
    found = False

    for obj in objs:
        for wc in _iter_mesh_world_corners(obj):
            found = True
            if wc.x < min_v.x:
                min_v.x = wc.x
            if wc.y < min_v.y:
                min_v.y = wc.y
            if wc.z < min_v.z:
                min_v.z = wc.z
            if wc.x > max_v.x:
                max_v.x = wc.x
            if wc.y > max_v.y:
                max_v.y = wc.y
            if wc.z > max_v.z:
                max_v.z = wc.z

    if not found:
        zero = Vector((0.0, 0.0, 0.0))
        return zero, zero, zero, zero

    dims = max_v - min_v
    center = (min_v + max_v) * 0.5
    return min_v, max_v, dims, center


def collect_hierarchy(root_obj: bpy.types.Object) -> list[bpy.types.Object]:
    """Return root_obj plus all recursive children."""
    result = [root_obj]
    for child in root_obj.children:
        result.extend(collect_hierarchy(child))
    return result


def ground_object_to_z(
    obj: bpy.types.Object, z_target: float, include_children: bool = True
) -> float:
    """
    Shift `obj` in world Z so the lowest point of `obj` (and its children if include_children=True)
    rests flush at `z_target`. Updates depsgraph/view_layer cleanly. Returns the applied Z delta.
    """
    bpy.context.view_layer.update()
    targets = collect_hierarchy(obj) if include_children else [obj]
    mesh_targets = [o for o in targets if o.type == "MESH"] or targets
    min_v, _, _, _ = world_bbox(mesh_targets)
    dz = float(z_target) - min_v.z
    obj.location.z += dz
    bpy.context.view_layer.update()
    return dz


# ---------------------------------------------------------------------------
# Blender 5.3.1 Material & Shader Helpers (Principled BSDF v2)
# ---------------------------------------------------------------------------


def enable_material_nodes(mat: bpy.types.Material) -> bpy.types.NodeTree:
    """
    Ensure material node tree exists without triggering Blender 5.3 DeprecationWarning
    on Material.use_nodes (materials are node-enabled by default in Blender 5.3).
    """
    if mat.node_tree is None:
        mat.use_nodes = True  # fallback only for legacy pre-5.3 behavior
    return mat.node_tree


def enable_world_nodes(world: bpy.types.World) -> bpy.types.NodeTree:
    """Ensure world node tree exists without triggering unnecessary World.use_nodes warnings."""
    if world.node_tree is None:
        world.use_nodes = True
    return world.node_tree


def get_or_create_material(name: str, clear_nodes: bool = False) -> bpy.types.Material:
    """Return existing material or create a new one with node tree ready."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    nt = enable_material_nodes(mat)
    if clear_nodes:
        nt.nodes.clear()
    return mat


def ensure_principled_bsdf(
    mat: bpy.types.Material, clear_nodes: bool = False
) -> tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    """
    Ensure `mat` has a clean Principled BSDF connected to Material Output.
    Returns (node_tree, bsdf_node, output_node).
    """
    nt = enable_material_nodes(mat)
    if clear_nodes:
        nt.nodes.clear()

    output = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if output is None:
        output = nt.nodes.new("ShaderNodeOutputMaterial")
        output.location = (400, 0)

    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (0, 0)

    has_link = any(
        lk.from_node == bsdf and lk.to_node == output and lk.to_socket.name == "Surface"
        for lk in nt.links
    )
    if not has_link:
        nt.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    return nt, bsdf, output


def set_bsdf_inputs(bsdf: bpy.types.Node, **socket_values) -> None:
    """
    Set Principled BSDF v2 socket defaults safely by Blender 5.3 socket name.
    Example: set_bsdf_inputs(bsdf, **{"Base Color": (0.86, 0.79, 0.69, 1.0), "Coat Weight": 0.8})
    """
    for sock_name, val in socket_values.items():
        sock = bsdf.inputs.get(sock_name)
        if sock is None:
            raise KeyError(
                f"Principled BSDF socket '{sock_name}' not found on node '{bsdf.name}'. "
                f"Available: {[s.name for s in bsdf.inputs]}"
            )
        sock.default_value = val


def create_principled_material(
    name: str,
    base_color: Sequence[float] = (0.8, 0.8, 0.8, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    specular_ior_level: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.03,
    transmission_weight: float = 0.0,
    ior: float = 1.45,
    alpha: float = 1.0,
    emission_color: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    emission_strength: float = 0.0,
    clear_nodes: bool = True,
) -> bpy.types.Material:
    """Create or rebuild a Blender 5.3 Principled BSDF v2 material cleanly."""
    mat = get_or_create_material(name, clear_nodes=clear_nodes)
    _, bsdf, _ = ensure_principled_bsdf(mat, clear_nodes=False)
    rgba = tuple(base_color) if len(base_color) == 4 else (*base_color[:3], 1.0)
    em_rgba = (
        tuple(emission_color)
        if len(emission_color) == 4
        else (*emission_color[:3], 1.0)
    )
    set_bsdf_inputs(
        bsdf,
        **{
            "Base Color": rgba,
            "Metallic": float(metallic),
            "Roughness": float(roughness),
            "Specular IOR Level": float(specular_ior_level),
            "Coat Weight": float(coat_weight),
            "Coat Roughness": float(coat_roughness),
            "Transmission Weight": float(transmission_weight),
            "IOR": float(ior),
            "Alpha": float(alpha),
            "Emission Color": em_rgba,
            "Emission Strength": float(emission_strength),
        },
    )
    return mat


def assign_material(
    obj: bpy.types.Object, mat: bpy.types.Material, slot_index: int = 0
) -> None:
    """Assign material cleanly to object slot (creating slot 0 if empty)."""
    if obj.data is None or not hasattr(obj.data, "materials"):
        return
    mats = obj.data.materials
    if len(mats) == 0:
        mats.append(mat)
    elif slot_index < len(mats):
        mats[slot_index] = mat
    else:
        while len(mats) < slot_index:
            mats.append(None)
        mats.append(mat)


# ---------------------------------------------------------------------------
# External Asset Verification & Authoritative Master Save
# ---------------------------------------------------------------------------


def check_external_paths() -> list[str]:
    """
    Verify all non-packed external Image and Font filepaths resolve on disk.
    Returns a list of missing path descriptions (empty list == all clean).
    """
    missing: list[str] = []
    for img in bpy.data.images:
        if img.source in {"GENERATED", "VIEWER"}:
            continue
        if img.packed_file is not None:
            continue
        if not img.filepath:
            continue
        resolved = bpy.path.abspath(img.filepath)
        if not os.path.isfile(resolved):
            missing.append(f"Image '{img.name}': {resolved}")

    for fnt in bpy.data.fonts:
        if fnt.packed_file is not None:
            continue
        if not fnt.filepath or fnt.filepath == "<builtin>":
            continue
        resolved = bpy.path.abspath(fnt.filepath)
        if not os.path.isfile(resolved):
            missing.append(f"Font '{fnt.name}': {resolved}")

    return missing


def save_master_blend(
    filepath: str = MASTER_BLEND,
    check_external: bool = True,
    pack_external: bool = False,
    fail_on_missing: bool = False,
) -> str:
    """
    Safely save ONLY to the single authoritative Kitchen_Final_Photorealistic.blend.
    Prevents accidental duplicate master .blend creation.
    """
    target_abs = os.path.abspath(filepath)
    master_abs = os.path.abspath(MASTER_BLEND)
    if os.path.normcase(target_abs) != os.path.normcase(master_abs):
        raise ValueError(
            f"Refusing to write non-authoritative .blend '{target_abs}'. "
            f"Single authoritative master scene is '{master_abs}'."
        )

    if check_external:
        missing = check_external_paths()
        if missing:
            msg = "Missing external asset paths:\n  - " + "\n  - ".join(missing)
            if fail_on_missing:
                raise FileNotFoundError(msg)
            print(f"[scene_utils] WARNING: {msg}")

    if pack_external:
        bpy.ops.file.pack_all()

    bpy.ops.wm.save_as_mainfile(filepath=master_abs)
    print(f"[scene_utils] Saved authoritative master blend: {master_abs}")
    return master_abs
