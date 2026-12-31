#!/usr/bin/env python3
"""
05_lighting.py - M5: Lighting & Exposure Design.

Configures natural daylight, recessed ceiling downlights, 3000K shelf/under-cabinet/hood
LED channels, vestibule bounce fill, World HDRI, and AgX Color Management inside
`Kitchen_Final_Photorealistic.blend` (`02_CEILING_AND_LIGHTING` + `World` + `Color Management`):

  1. Natural Daylight & Exterior Sun/Sky (`World` + `Sun_Exterior` + `Light_Window_Daylight`):
     - Preserves `assets/hdri/puresky_2k.exr` in `Kitchen_World` with ShaderNodeMapping
       rotated cleanly so bright warm sky enters from +Y rear window (Strength ~ 1.0).
     - `Sun_Exterior` (SUN, ~5500K warm daylight, angle=2.0 deg) angled cleanly through
       the asymmetric rear window (X=0.60..1.95, Z=0.90..2.30) casting subtle diagonal
       daylight patches onto the walkway floor and countertops.
     - `Light_Window_Daylight` (AREA, 6000K soft cool-white sky bounce,
       visible_camera=False, visible_glossy=False so exterior view & window mullion
       reflections remain crisp).
  2. Recessed Ceiling Downlights (`Ceiling_Downlight_Trim_01..05`, `Ceiling_Downlight_Lens_01..05`,
     `Light_Downlight_01..05`):
     - 01, 02, 04, 05 flush on Ceiling_Slab soffit (Z=2.6435..2.6495 trim/lens, Z=2.620 light).
     - 03 flush on Ceiling_Beam_Mid soffit (Y=1.400, Z=2.4435..2.4495 trim/lens, Z=2.420 light;
       ZERO overlap with Ceiling_Beam_Mid and ZERO buried light).
     - Warm-neutral residential LED (3600K) focused DISK AREA (spread=75 deg) for clean
       circular highlights along the marble floor and glossy ivory upper doors.
  3. Warm 3000K Shelf, Under-Cabinet & Hood LED Channels:
     - `L_InShelf_LED`, `L_UnderShelf_LED`, `R_InShelf_LED` (inside M2's carved groove),
       `R_UnderShelf_LED`, and `Faber_Chimney_LightStrip` (seated flush under canopy behind
       baffle filters) with `Mat_Warm_LED_3000K`, UVMap, scale=(1,1,1), outward normals,
       and ZERO BVHTree overlap.
     - Paired warm 3000K AREA bounce lights (`visible_camera=False, visible_glossy=False`)
       so reflections show crisp physical LED strips rather than large rectangular cards.
  4. Vestibule Subtle Bounce Fill (`Light_Vestibule_Fill`):
     - Soft warm-neutral ~3500K AREA fill inside hallway vestibule (Y=-0.90, Z=2.40) facing
       down and slightly +Y so CAM_05_Rear_Perspective sees an inviting lit hallway.
  5. Color Management:
     - `AgX`, `AgX - Medium High Contrast`, calibrated `exposure` (-0.25).

Saves ONLY to `Kitchen_Final_Photorealistic.blend` via `scene_utils.save_master_blend()`.
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402

COL_LIGHTING = scene_utils.COL_CEILING_LIGHTING


# ---------------------------------------------------------------------------
# Color Temperature & Material Helpers
# ---------------------------------------------------------------------------


def _kelvin_approx_rgb(kelvin: int) -> tuple[float, float, float]:
    """Return calibrated linear-ish RGB tint for residential LED / daylight CCT."""
    table = {
        3000: (1.000, 0.775, 0.520),  # Warm golden-amber 3000K
        3500: (1.000, 0.870, 0.720),  # Warm-neutral 3500K
        3600: (1.000, 0.890, 0.760),  # Residential ceiling downlight 3600K
        5500: (1.000, 0.955, 0.895),  # Warm morning/midday sun 5500K
        6000: (0.910, 0.955, 1.000),  # Soft cool-white sky bounce 6000K
    }
    if kelvin in table:
        return table[kelvin]
    return (1.0, 0.95, 0.90)


def _ensure_lighting_materials() -> dict[str, bpy.types.Material]:
    """Configure emissive & trim materials for downlights and 3000K LED channels."""
    mats: dict[str, bpy.types.Material] = {}

    # Downlight bezel trim: clean satin white ceiling bezel
    mat_trim = scene_utils.create_principled_material(
        "Mat_Downlight_Trim_White",
        base_color=(0.88, 0.86, 0.83, 1.0),
        metallic=0.05,
        roughness=0.28,
        specular_ior_level=0.50,
        coat_weight=0.25,
        coat_roughness=0.12,
    )
    mats["trim"] = mat_trim

    # Downlight diffuser lens: 3600K warm-neutral glowing circle
    mat_dl_led = scene_utils.create_principled_material(
        "Mat_Downlight_LED_3600K",
        base_color=(1.0, 0.94, 0.86, 1.0),
        metallic=0.0,
        roughness=0.18,
        emission_color=(1.0, 0.90, 0.76, 1.0),
        emission_strength=18.0,
    )
    mats["downlight_led"] = mat_dl_led

    # 3000K shelf / under-cabinet / hood LED strips
    mat_warm_led = scene_utils.create_principled_material(
        "Mat_Warm_LED_3000K",
        base_color=(1.0, 0.84, 0.64, 1.0),
        metallic=0.0,
        roughness=0.20,
        emission_color=(1.0, 0.69, 0.35, 1.0),
        emission_strength=13.5,
    )
    mats["warm_led"] = mat_warm_led

    return mats


# ---------------------------------------------------------------------------
# Mesh Fixture Builders (Clean, Unit Scale, UVMap, Outward Normals, 0 Overlap)
# ---------------------------------------------------------------------------


def _finalize_fixture_mesh(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material,
    bevel_width: float = 0.0,
    bevel_segments: int = 1,
    texel_scale: float = 2.0,
) -> bpy.types.Object:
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

    obj = scene_utils.replace_object(name, mesh, COL_LIGHTING)
    scene_utils.assign_material(obj, mat, slot_index=0)

    if bevel_width > 0.0:
        scene_utils.add_bevel(obj, width=bevel_width, segments=bevel_segments, apply_mod=True)

    scene_utils.recalc_normals_outward(obj)
    scene_utils.ensure_uv_map(obj, texel_scale=texel_scale, overwrite=True, use_world_space=True)
    return obj


def _build_annular_trim_ring(
    name: str,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    r_inner: float,
    r_outer: float,
    mat: bpy.types.Material,
    segments: int = 40,
) -> bpy.types.Object:
    """Create a watertight hollow annular ceiling downlight bezel ring (0 overlap with lens/ceiling)."""
    bm = bmesh.new()
    ib = []
    ob = []
    it = []
    ot = []
    for k in range(segments):
        ang = 2.0 * math.pi * k / segments
        ca, sa = math.cos(ang), math.sin(ang)
        ib.append(bm.verts.new((cx + r_inner * ca, cy + r_inner * sa, z0)))
        ob.append(bm.verts.new((cx + r_outer * ca, cy + r_outer * sa, z0)))
        it.append(bm.verts.new((cx + r_inner * ca, cy + r_inner * sa, z1)))
        ot.append(bm.verts.new((cx + r_outer * ca, cy + r_outer * sa, z1)))

    for k in range(segments):
        kn = (k + 1) % segments
        bm.faces.new((ib[kn], ib[k], ob[k], ob[kn]))  # bottom face
        bm.faces.new((it[k], it[kn], ot[kn], ot[k]))  # top face
        bm.faces.new((ob[k], ob[kn], ot[kn], ot[k]))  # outer wall
        bm.faces.new((it[k], ib[k], ib[kn], it[kn]))  # inner bore wall

    return _finalize_fixture_mesh(name, bm, mat, bevel_width=0.0005, bevel_segments=1, texel_scale=4.0)


def _build_lens_disc(
    name: str,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
    mat: bpy.types.Material,
    segments: int = 40,
) -> bpy.types.Object:
    """Create a clean circular glowing diffuser disc nested inside the bezel ring."""
    bm = bmesh.new()
    depth = z1 - z0
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    cz = 0.5 * (z0 + z1)
    for v in bm.verts:
        v.co.x += cx
        v.co.y += cy
        v.co.z += cz
    return _finalize_fixture_mesh(name, bm, mat, bevel_width=0.0, texel_scale=4.0)


def _build_led_strip(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create a clean manifold LED diffuser strip with beveled edges and UVMap."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
        v.co.y = y0 + (v.co.y + 0.5) * (y1 - y0)
        v.co.z = z0 + (v.co.z + 0.5) * (z1 - z0)
    return _finalize_fixture_mesh(name, bm, mat, bevel_width=0.0004, bevel_segments=1, texel_scale=2.0)


# ---------------------------------------------------------------------------
# Light Object Builder
# ---------------------------------------------------------------------------


def _create_light(
    name: str,
    light_type: str,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float],
    visible_camera: bool = False,
    visible_glossy: bool = True,
    visible_diffuse: bool = True,
    size: float = 0.10,
    size_y: float = 0.10,
    shape: str = "RECTANGLE",
    spread_deg: float = 180.0,
    sun_angle_deg: float = 2.0,
) -> bpy.types.Object:
    """Idempotently create a Blender 5.3 LIGHT object inside `02_CEILING_AND_LIGHTING`."""
    old_data = bpy.data.lights.get(name)
    if old_data is not None and old_data.users == 0:
        bpy.data.lights.remove(old_data)

    ldata = bpy.data.lights.new(name=name, type=light_type)
    ldata.energy = float(energy)
    ldata.color = color

    if light_type == "AREA":
        ldata.shape = shape
        ldata.size = float(size)
        if shape == "RECTANGLE":
            ldata.size_y = float(size_y)
        ldata.spread = math.radians(spread_deg)
    elif light_type == "SUN":
        ldata.angle = math.radians(sun_angle_deg)

    obj = scene_utils.replace_object(
        name, ldata, COL_LIGHTING, location=location, rotation=rotation, scale=(1.0, 1.0, 1.0)
    )
    obj.visible_camera = bool(visible_camera)
    obj.visible_glossy = bool(visible_glossy)
    obj.visible_diffuse = bool(visible_diffuse)
    return obj


# ---------------------------------------------------------------------------
# World HDRI Setup (`assets/hdri/puresky_2k.exr`)
# ---------------------------------------------------------------------------


def configure_world_hdri() -> None:
    """
    Preserve `assets/hdri/puresky_2k.exr` in `Kitchen_World`, add ShaderNodeMapping
    rotated cleanly around Z so the bright warm sky azimuth shines into the +Y rear
    window, and calibrate World strength ~ 0.98 so exterior sky/foliage look natural.
    """
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.get("Kitchen_World")
    if world is None:
        world = bpy.data.worlds.new("Kitchen_World")
    scene.world = world

    nt = scene_utils.enable_world_nodes(world)

    # Preserve existing packed/valid puresky_2k.exr image or load from assets/hdri/
    hdri_img = None
    for img in bpy.data.images:
        if "puresky" in img.name.lower():
            if img.packed_file is not None or (img.filepath and os.path.isfile(bpy.path.abspath(img.filepath))):
                hdri_img = img
                break
    if hdri_img is None:
        hdri_path = os.path.join(scene_utils.HDRI_DIR, "puresky_2k.exr")
        if not os.path.isfile(hdri_path):
            raise FileNotFoundError(f"Required HDRI not found: {hdri_path}")
        hdri_img = bpy.data.images.load(hdri_path, check_existing=False)
        hdri_img.name = "puresky_2k.exr"

    nt.nodes.clear()
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-860, 0)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-640, 0)
    # Rotate clear blue-to-warm-daylight sky gradient cleanly behind +Y rear window
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-35.0))

    env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
    env_tex.location = (-380, 0)
    env_tex.image = hdri_img

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (-80, 0)
    bg.inputs["Strength"].default_value = 1.05

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (180, 0)

    nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
    nt.links.new(env_tex.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


# ---------------------------------------------------------------------------
# Color Management (`AgX`)
# ---------------------------------------------------------------------------


def configure_color_management(exposure: float = -0.35) -> None:
    """Set AgX / AgX - Medium High Contrast and calibrated exposure in Blender 5.3.1."""
    scene = bpy.context.scene
    vs = scene.view_settings
    vs.view_transform = "AgX"
    vs.look = "AgX - Medium High Contrast"
    vs.exposure = float(exposure)
    vs.gamma = 1.0


# ---------------------------------------------------------------------------
# Build All Fixtures & Lights in `02_CEILING_AND_LIGHTING`
# ---------------------------------------------------------------------------


def rebuild_lighting_and_fixtures(exposure: float = -0.35) -> None:
    col = scene_utils.ensure_collection(COL_LIGHTING)

    # Clear existing lights and lighting fixtures while strictly preserving Ceiling_Slab
    for obj in list(col.objects):
        if obj.name == "Ceiling_Slab":
            continue
        scene_utils.remove_object_safely(obj)

    # Also ensure no stale duplicate LIGHT objects live in other collections
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            scene_utils.remove_object_safely(obj)

    mats = _ensure_lighting_materials()

    # 1. Recessed Ceiling Downlights (X=1.050, Y=0.38, 0.88, 1.40, 1.98, 2.42)
    #    01,02,04,05 flush on Ceiling_Slab soffit (Z=2.650); 03 flush on Ceiling_Beam_Mid soffit (Z=2.450)
    downlight_specs = [
        (1, 0.380, scene_utils.CEILING_H, 14.0),
        (2, 0.880, scene_utils.CEILING_H, 14.0),
        (3, 1.400, scene_utils.BEAM_SOFFIT_Z, 13.0),
        (4, 1.980, scene_utils.CEILING_H, 14.0),
        (5, 2.420, scene_utils.CEILING_H, 13.0),
    ]
    dl_color = _kelvin_approx_rgb(3600)

    for idx, y_pos, soffit_z, energy in downlight_specs:
        # Outer white satin ceiling bezel ring (0.5 mm below soffit -> 0 BVH overlap)
        _build_annular_trim_ring(
            f"Ceiling_Downlight_Trim_{idx:02d}",
            cx=1.050, cy=y_pos,
            z0=soffit_z - 0.0065, z1=soffit_z - 0.0005,
            r_inner=0.0440, r_outer=0.0600,
            mat=mats["trim"],
        )
        # Inner glowing diffuser disc (0.5 mm radial & vertical clearance -> 0 BVH overlap)
        _build_lens_disc(
            f"Ceiling_Downlight_Lens_{idx:02d}",
            cx=1.050, cy=y_pos,
            z0=soffit_z - 0.0055, z1=soffit_z - 0.0015,
            radius=0.0435,
            mat=mats["downlight_led"],
        )
        # Focused 70-deg DISK area light below soffit (Z_soffit - 0.030)
        _create_light(
            f"Light_Downlight_{idx:02d}",
            light_type="AREA",
            location=(1.050, y_pos, soffit_z - 0.030),
            rotation=(0.0, 0.0, 0.0),
            energy=energy,
            color=dl_color,
            visible_camera=False,
            visible_glossy=True,
            size=0.086,
            shape="DISK",
            spread_deg=70.0,
        )

    # 2. Warm 3000K Shelf, Under-Cabinet & Hood LED Channels (0 overlap with shelves/canopy/baffles)
    led_warm_color = _kelvin_approx_rgb(3000)

    # Left Shelf In-Shelf & Under-Shelf LED strips
    _build_led_strip(
        "L_InShelf_LED",
        x0=0.024, x1=0.054,
        y0=0.024, y1=2.776,
        z0=1.6495, z1=1.6545,
        mat=mats["warm_led"],
    )
    _build_led_strip(
        "L_UnderShelf_LED",
        x0=0.024, x1=0.054,
        y0=0.024, y1=2.776,
        z0=1.4145, z1=1.4195,
        mat=mats["warm_led"],
    )

    # Right Shelf In-Shelf (seated inside M2's carved groove X=2.025..2.065, Z=1.662..1.666)
    # and Under-Shelf LED strips (cleanly bounded under R_WoodShelf_Rear_Bottom Y=0.920..2.023)
    _build_led_strip(
        "R_InShelf_LED",
        x0=2.028, x1=2.062,
        y0=0.940, y1=2.005,
        z0=1.6615, z1=1.6655,
        mat=mats["warm_led"],
    )
    _build_led_strip(
        "R_UnderShelf_LED",
        x0=2.028, x1=2.062,
        y0=0.932, y1=2.011,
        z0=1.4945, z1=1.4995,
        mat=mats["warm_led"],
    )

    # Faber Chimney Under-Hood Rear LED Strip (flush 0.5 mm under Canopy Z=1.502, clear behind baffles X<=2.020)
    _build_led_strip(
        "Faber_Chimney_LightStrip",
        x0=2.030, x1=2.065,
        y0=2.060, y1=2.740,
        z0=1.4965, z1=1.5015,
        mat=mats["warm_led"],
    )

    # Paired warm 3000K AREA bounce lights (visible_camera=False, visible_glossy=False so
    # specular reflections show the crisp physical LED strips/spots rather than large cards!)
    _create_light(
        "Light_LeftShelf_In",
        light_type="AREA",
        location=(0.085, 1.400, 1.635),
        rotation=(0.0, math.radians(-18.0), 0.0),
        energy=10.5,
        color=led_warm_color,
        visible_camera=False,
        visible_glossy=False,
        size=0.07,
        size_y=2.60,
        shape="RECTANGLE",
        spread_deg=105.0,
    )
    _create_light(
        "Light_LeftShelf_Under",
        light_type="AREA",
        location=(0.115, 1.400, 1.402),
        rotation=(0.0, math.radians(-12.0), 0.0),
        energy=14.0,
        color=led_warm_color,
        visible_camera=False,
        visible_glossy=False,
        size=0.10,
        size_y=2.62,
        shape="RECTANGLE",
        spread_deg=110.0,
    )
    _create_light(
        "Light_RightShelf_In",
        light_type="AREA",
        location=(2.005, 1.472, 1.648),
        rotation=(0.0, math.radians(18.0), 0.0),
        energy=10.5,
        color=led_warm_color,
        visible_camera=False,
        visible_glossy=False,
        size=0.06,
        size_y=0.96,
        shape="RECTANGLE",
        spread_deg=105.0,
    )
    _create_light(
        "Light_RightShelf_Under",
        light_type="AREA",
        location=(1.995, 1.472, 1.484),
        rotation=(0.0, math.radians(14.0), 0.0),
        energy=13.5,
        color=led_warm_color,
        visible_camera=False,
        visible_glossy=False,
        size=0.08,
        size_y=0.98,
        shape="RECTANGLE",
        spread_deg=105.0,
    )
    _create_light(
        "Light_Faber_Hood",
        light_type="AREA",
        location=(1.780, 2.400, 1.478),
        rotation=(0.0, math.radians(8.0), 0.0),
        energy=9.5,
        color=led_warm_color,
        visible_camera=False,
        visible_glossy=False,
        size=0.28,
        size_y=0.58,
        shape="RECTANGLE",
        spread_deg=85.0,
    )

    # 3. Natural Daylight: Sun_Exterior + Light_Window_Daylight
    # Sun shines from +Y, slightly +X (from upper rear-right sky) through rear window
    # (X=0.60..1.95, Y=2.80..2.95, Z=0.90..2.30) onto walkway floor & left/right countertops.
    sun_dir = Vector((-0.32, -0.52, -0.79)).normalized()
    sun_quat = sun_dir.to_track_quat("-Z", "Y")
    sun_euler = sun_quat.to_euler("XYZ")
    _create_light(
        "Sun_Exterior",
        light_type="SUN",
        location=(0.0, 0.0, 0.0),
        rotation=(sun_euler.x, sun_euler.y, sun_euler.z),
        energy=3.6,
        color=_kelvin_approx_rgb(5500),
        visible_camera=False,
        visible_glossy=True,
        sun_angle_deg=2.0,
    )

    # Window daylight sky bounce AREA portal just outside window opening (visible_camera=False
    # so it never blocks the exterior view; visible_glossy=False so floor reflects real window
    # mullions & sky rather than a solid rectangular light card).
    _create_light(
        "Light_Window_Daylight",
        light_type="AREA",
        location=(1.275, 2.980, 1.600),
        rotation=(math.radians(90.0), 0.0, 0.0),
        energy=64.0,
        color=_kelvin_approx_rgb(6000),
        visible_camera=False,
        visible_glossy=False,
        size=1.32,
        size_y=1.36,
        shape="RECTANGLE",
        spread_deg=120.0,
    )

    # 4. Vestibule Subtle Bounce Fill (Y=-0.90, Z=2.40 facing down and slightly +Y)
    _create_light(
        "Light_Vestibule_Fill",
        light_type="AREA",
        location=(1.050, -0.900, 2.400),
        rotation=(math.radians(14.0), 0.0, 0.0),
        energy=16.0,
        color=_kelvin_approx_rgb(3500),
        visible_camera=False,
        visible_glossy=False,
        size=0.70,
        size_y=0.70,
        shape="RECTANGLE",
        spread_deg=110.0,
    )

    configure_world_hdri()
    configure_color_management(exposure=exposure)


# ---------------------------------------------------------------------------
# Hygiene Verification for 02_CEILING_AND_LIGHTING
# ---------------------------------------------------------------------------


def verify_m5_hygiene() -> None:
    col = bpy.data.collections.get(COL_LIGHTING)
    if col is None:
        raise RuntimeError(f"Missing collection '{COL_LIGHTING}'")

    bpy.context.view_layer.update()
    mesh_count = 0
    light_count = 0

    for obj in col.objects:
        if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
            raise RuntimeError(f"Non-unit scale on '{obj.name}': {tuple(obj.scale)}")
        if obj.type == "MESH":
            if "UVMap" not in obj.data.uv_layers:
                raise RuntimeError(f"Missing UVMap on '{obj.name}'")
            vol = scene_utils.recalc_normals_outward(obj)
            if vol < -1e-9:
                raise RuntimeError(f"Negative signed volume on '{obj.name}': {vol}")
            mesh_count += 1
        elif obj.type == "LIGHT":
            light_count += 1

    # Assert Light_Downlight_03 is cleanly below Ceiling_Beam_Mid soffit (Z=2.450)
    dl3 = bpy.data.objects.get("Light_Downlight_03")
    if dl3 is None or dl3.location.z >= scene_utils.BEAM_SOFFIT_Z - 0.01:
        raise RuntimeError(f"Light_Downlight_03 invalid Z={dl3.location.z if dl3 else None}")

    # Assert exact AgX color management
    vs = bpy.context.scene.view_settings
    if vs.view_transform != "AgX" or vs.look != "AgX - Medium High Contrast":
        raise RuntimeError(f"Unexpected Color Management: {vs.view_transform} / {vs.look}")

    print(
        f"[05_lighting] Verified {mesh_count} lighting/ceiling meshes & {light_count} lights "
        f"(AgX='{vs.look}', exposure={vs.exposure:.2f})."
    )


def main() -> int:
    rebuild_lighting_and_fixtures(exposure=-0.35)
    verify_m5_hygiene()
    scene_utils.save_master_blend(check_external=True, pack_external=False, fail_on_missing=True)
    print("[05_lighting] Completed M5 Lighting & Exposure Design cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
