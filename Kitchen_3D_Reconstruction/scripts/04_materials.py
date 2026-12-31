#!/usr/bin/env python3
"""
04_materials.py - M4: Physically Realistic PBR Materials.

Upgrades all architectural, cabinetry, countertop, metal, wood, glass,
emissive, and exterior PBR materials inside `Kitchen_Final_Photorealistic.blend`
using Blender 5.3.1 Principled BSDF v2 sockets and `scene_utils.enable_material_nodes`
(zero Material.use_nodes deprecation warnings):

  - Mat_Cabinet_Ivory: Warm Ivory High-Gloss Lacquer (#EFE6D8, Coat=0.80, Rough=0.075)
  - Mat_Marble_Wall: Warm Off-White Calacatta Porcelain Tiles (60x120 cm courses,
    5 courses spanning Z=0.85..2.45 m, 2 mm warm-taupe grout, diagonal veining)
  - Mat_Marble_Floor: Polished White/Ivory Marble Floor Tiles (60x60 cm grid,
    Roughness=0.045, Coat=0.85)
  - Mat_Countertop_Stone: Polished Black Galaxy Granite (#070809, fine gold-copper
    & silver-mica micro-speckles, Roughness=0.055, Coat=0.85)
  - Mat_Warm_Wood: Honey-Walnut / Natural Oak using wood_Diffuse/Rough/nor_gl.png
    with HSV warmth calibration, Roughness 0.26..0.38, Coat=0.20, lengthwise shelf UVs
  - Mat_Stainless_Steel & Mat_Hob_Brushed_Steel: Brushed stainless steel with
    directional streaks running cleanly along hob length (Y)
  - Mat_Cast_Iron: Matte-black sand-cast iron (#161719, Metallic=0.65, Rough=0.68)
  - Mat_Black_Metal, Mat_Appliance_White, Mat_Black_Glass, Mat_Sink_Composite,
    Mat_Chrome, Mat_Ceiling_Plaster, Mat_Window_Frame, Mat_Window_Glass,
    Mat_Clear_Glass, Mat_Warm_LED_3000K, Mat_Exterior_Building,
    Mat_Exterior_Foliage, Mat_Pasta_Gold

Preserves M3 appliance UI/logo decal materials and PolyHaven CC0 prop materials
intact. Verifies zero empty/default material slots and zero missing textures,
then saves ONLY to `Kitchen_Final_Photorealistic.blend`.
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402

WOOD_TEX_DIR = os.path.join(scene_utils.TEXTURES_DIR, "wood")


# ---------------------------------------------------------------------------
# Node Graph Helpers (Blender 5.3.1 safe)
# ---------------------------------------------------------------------------


def _rgba_mix_node(nt: bpy.types.NodeTree, blend_type: str = "MIX", clamp: bool = True) -> bpy.types.Node:
    """Create a Blender 5.3 ShaderNodeMix configured for RGBA blending."""
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend_type
    node.clamp_result = clamp
    return node


def _mix_rgba_inputs(node: bpy.types.Node):
    """Return (Factor, A_RGBA, B_RGBA, Result_RGBA) sockets for an RGBA ShaderNodeMix."""
    fac = next(s for s in node.inputs if s.name == "Factor" and s.type == "VALUE")
    rgba_in = [s for s in node.inputs if s.type == "RGBA"]
    a_sock, b_sock = rgba_in[0], rgba_in[1]
    res = next(s for s in node.outputs if s.type == "RGBA")
    return fac, a_sock, b_sock, res


def _map_range_float(nt: bpy.types.NodeTree, fmin: float, fmax: float, tmin: float, tmax: float, clamp: bool = True) -> bpy.types.Node:
    node = nt.nodes.new("ShaderNodeMapRange")
    node.data_type = "FLOAT"
    node.clamp = clamp
    node.inputs["From Min"].default_value = float(fmin)
    node.inputs["From Max"].default_value = float(fmax)
    node.inputs["To Min"].default_value = float(tmin)
    node.inputs["To Max"].default_value = float(tmax)
    return node


def _srgb_hex_to_linear(hex_str: str) -> tuple[float, float, float, float]:
    """Convert #RRGGBB sRGB hex color to Blender linear RGBA."""
    h = hex_str.lstrip("#")
    sr, sg, sb = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0

    def to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (to_lin(sr), to_lin(sg), to_lin(sb), 1.0)


def _get_or_load_wood_image(filename: str, colorspace: str) -> bpy.types.Image:
    """Reuse existing packed/valid wood image or load cleanly from assets/textures/wood/."""
    existing = bpy.data.images.get(filename)
    filepath = os.path.join(WOOD_TEX_DIR, filename)
    if existing is not None:
        if existing.packed_file is not None or (existing.filepath and os.path.isfile(bpy.path.abspath(existing.filepath))):
            existing.colorspace_settings.name = colorspace
            return existing
        bpy.data.images.remove(existing, do_unlink=True)

    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Required wood texture not found: {filepath}")
    img = bpy.data.images.load(filepath, check_existing=False)
    img.name = filename
    img.colorspace_settings.name = colorspace
    return img


# ---------------------------------------------------------------------------
# Authoritative PBR Material Builders
# ---------------------------------------------------------------------------


def build_mat_cabinet_ivory() -> bpy.types.Material:
    """Warm Ivory High-Gloss Lacquer (#EFE6D8, Roughness=0.075, Coat=0.80)."""
    mat = scene_utils.create_principled_material(
        "Mat_Cabinet_Ivory",
        base_color=(0.86, 0.79, 0.69, 1.0),
        metallic=0.0,
        roughness=0.075,
        specular_ior_level=0.55,
        coat_weight=0.80,
        coat_roughness=0.04,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, -180)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-400, -180)
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 3.0
    noise.inputs["Roughness"].default_value = 0.5
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-180, -180)
    bump.inputs["Strength"].default_value = 0.005
    bump.inputs["Distance"].default_value = 0.0004
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_calacatta_vein_chain(
    nt: bpy.types.NodeTree,
    coord_socket: bpy.types.NodeSocket,
    base_col: tuple[float, float, float, float],
    soft_veil_col: tuple[float, float, float, float],
    vein_col: tuple[float, float, float, float],
    wave_scale: float = 0.62,
    y_offset: float = 0.0,
) -> bpy.types.NodeSocket:
    """Build crisp directional diagonal Calacatta/Statuario marble veining color chain."""
    # Diagonal mapping for flowing ~40-deg diagonal Calacatta streaks
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1150, y_offset)
    mp.inputs["Rotation"].default_value = (0.28, 0.22, 0.62)
    nt.links.new(coord_socket, mp.inputs["Vector"])

    # Primary Calacatta diagonal veins (moderate distortion keeps streaks linear & natural)
    wave_main = nt.nodes.new("ShaderNodeTexWave")
    wave_main.location = (-900, y_offset + 120)
    wave_main.wave_type = "BANDS"
    wave_main.bands_direction = "DIAGONAL"
    wave_main.wave_profile = "SIN"
    wave_main.inputs["Scale"].default_value = wave_scale
    wave_main.inputs["Distortion"].default_value = 3.2
    wave_main.inputs["Detail"].default_value = 6.0
    wave_main.inputs["Detail Scale"].default_value = 1.6
    wave_main.inputs["Detail Roughness"].default_value = 0.55
    nt.links.new(mp.outputs["Vector"], wave_main.inputs["Vector"])

    # Narrow main vein mask (only top ~16% of wave crest forms primary Calacatta streaks)
    ramp_main = nt.nodes.new("ShaderNodeValToRGB")
    ramp_main.location = (-640, y_offset + 120)
    ramp_main.color_ramp.interpolation = "EASE"
    ramp_main.color_ramp.elements[0].position = 0.78
    ramp_main.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    e_m = ramp_main.color_ramp.elements.new(0.90)
    e_m.color = (0.45, 0.45, 0.45, 1.0)
    ramp_main.color_ramp.elements[-1].position = 0.99
    ramp_main.color_ramp.elements[-1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(wave_main.outputs["Fac"], ramp_main.inputs["Factor"])

    # Secondary delicate feathering veinlets (orthogonal slight offset)
    wave_fine = nt.nodes.new("ShaderNodeTexWave")
    wave_fine.location = (-900, y_offset - 160)
    wave_fine.wave_type = "BANDS"
    wave_fine.bands_direction = "DIAGONAL"
    wave_fine.wave_profile = "SIN"
    wave_fine.inputs["Scale"].default_value = wave_scale * 1.95
    wave_fine.inputs["Distortion"].default_value = 4.5
    wave_fine.inputs["Detail"].default_value = 5.0
    wave_fine.inputs["Detail Scale"].default_value = 2.0
    wave_fine.inputs["Detail Roughness"].default_value = 0.58
    wave_fine.inputs["Phase Offset"].default_value = 2.1
    nt.links.new(mp.outputs["Vector"], wave_fine.inputs["Vector"])

    ramp_fine = nt.nodes.new("ShaderNodeValToRGB")
    ramp_fine.location = (-640, y_offset - 160)
    ramp_fine.color_ramp.interpolation = "EASE"
    ramp_fine.color_ramp.elements[0].position = 0.86
    ramp_fine.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_fine.color_ramp.elements[1].position = 0.99
    ramp_fine.color_ramp.elements[1].color = (0.52, 0.52, 0.52, 1.0)
    nt.links.new(wave_fine.outputs["Fac"], ramp_fine.inputs["Factor"])

    # Combine main streaks + delicate secondary veinlets
    comb = nt.nodes.new("ShaderNodeMath")
    comb.operation = "MAXIMUM"
    comb.location = (-400, y_offset)
    nt.links.new(ramp_main.outputs["Color"], comb.inputs[0])
    nt.links.new(ramp_fine.outputs["Color"], comb.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-200, y_offset)
    cr = ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = 0.00
    cr.elements[0].color = base_col
    e_mid = cr.elements.new(0.45)
    e_mid.color = soft_veil_col
    cr.elements[-1].position = 0.95
    cr.elements[-1].color = vein_col
    nt.links.new(comb.outputs["Value"], ramp.inputs["Factor"])
    return ramp.outputs["Color"]


def build_mat_marble_wall() -> bpy.types.Material:
    """
    Warm Off-White Calacatta/Statuario Porcelain Tiles (60 x 120 cm horizontal courses):
      - Wall-projected coordinates: U = X + Y, V = Z - 0.850 so 5 courses span Z=0.85..2.45 m
        (Row Height = 0.320 m, Brick Width = 1.200 m, Offset = 0.5, Mortar Size = 0.002 m)
      - Warm marble #F3EFE9 with warm gray/taupe Calacatta veins #B8AFA4
      - Crisp warm-taupe grout, Roughness=0.11 (grout 0.62), Coat Weight=0.35 (grout 0.0)
    """
    mat = scene_utils.create_principled_material(
        "Mat_Marble_Wall",
        base_color=_srgb_hex_to_linear("#F3EFE9"),
        metallic=0.0,
        roughness=0.11,
        specular_ior_level=0.52,
        coat_weight=0.35,
        coat_roughness=0.08,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (550, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1450, 0)

    # Separate Object XYZ to map wall-planar (U = X + Y, V = Z - 0.85) into Brick Texture XY
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1220, -280)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    add_u = nt.nodes.new("ShaderNodeMath")
    add_u.operation = "ADD"
    add_u.location = (-1020, -220)
    nt.links.new(sep.outputs["X"], add_u.inputs[0])
    nt.links.new(sep.outputs["Y"], add_u.inputs[1])

    sub_v = nt.nodes.new("ShaderNodeMath")
    sub_v.operation = "SUBTRACT"
    sub_v.location = (-1020, -380)
    sub_v.inputs[1].default_value = 0.850
    nt.links.new(sep.outputs["Z"], sub_v.inputs[0])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-820, -300)
    nt.links.new(add_u.outputs["Value"], comb.inputs["X"])
    nt.links.new(sub_v.outputs["Value"], comb.inputs["Y"])

    # Calacatta marble color + slight warm alternate tile tint
    marble_col = _build_calacatta_vein_chain(
        nt,
        coord_socket=tc.outputs["Object"],
        base_col=_srgb_hex_to_linear("#F3EFE9"),
        soft_veil_col=_srgb_hex_to_linear("#E4DDD3"),
        vein_col=_srgb_hex_to_linear("#B8AFA4"),
        wave_scale=0.82,
        y_offset=220,
    )

    alt_mix = _rgba_mix_node(nt, "MIX")
    alt_mix.location = (0, 120)
    fac_a, a_a, b_a, res_a = _mix_rgba_inputs(alt_mix)
    fac_a.default_value = 0.14
    b_a.default_value = _srgb_hex_to_linear("#EAE3D9")
    nt.links.new(marble_col, a_a)

    # Brick Texture: 1.20 m wide x 0.32 m tall (5 courses in 0.85..2.45 m), 2 mm grout
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (220, -120)
    brick.offset = 0.5
    brick.offset_frequency = 2
    brick.squash = 1.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.002
    brick.inputs["Mortar Smooth"].default_value = 0.12
    brick.inputs["Bias"].default_value = 0.0
    brick.inputs["Brick Width"].default_value = 1.200
    brick.inputs["Row Height"].default_value = 0.320
    brick.inputs["Mortar"].default_value = _srgb_hex_to_linear("#BEB4A8")
    nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(marble_col, brick.inputs["Color1"])
    nt.links.new(res_a, brick.inputs["Color2"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

    # Grout vs Tile Roughness (0.11 tile, 0.62 grout) & Coat (0.35 tile, 0.0 grout)
    rough_map = _map_range_float(nt, 0.0, 1.0, 0.11, 0.62)
    rough_map.location = (380, -240)
    nt.links.new(brick.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    coat_map = _map_range_float(nt, 0.0, 1.0, 0.35, 0.0)
    coat_map.location = (380, -420)
    nt.links.new(brick.outputs["Fac"], coat_map.inputs["Value"])
    nt.links.new(coat_map.outputs["Result"], bsdf.inputs["Coat Weight"])

    # Grout inset bump (invert Brick.Fac so mortar is recessed)
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.location = (220, -480)
    inv.inputs[0].default_value = 1.0
    nt.links.new(brick.outputs["Fac"], inv.inputs[1])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (380, -580)
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(inv.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_mat_marble_floor() -> bpy.types.Material:
    """
    Polished White/Ivory Marble Floor Tiles (60 x 60 cm stacked grid):
      - Crisp diagonal gray/warm veining + fine 2 mm grout grid
      - Roughness=0.045, Coat Weight=0.85, Coat Roughness=0.03
    """
    mat = scene_utils.create_principled_material(
        "Mat_Marble_Floor",
        base_color=_srgb_hex_to_linear("#F4F1EC"),
        metallic=0.0,
        roughness=0.045,
        specular_ior_level=0.58,
        coat_weight=0.85,
        coat_roughness=0.03,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (550, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1350, 0)

    marble_col = _build_calacatta_vein_chain(
        nt,
        coord_socket=tc.outputs["Object"],
        base_col=_srgb_hex_to_linear("#F5F2ED"),
        soft_veil_col=_srgb_hex_to_linear("#E7E2DA"),
        vein_col=_srgb_hex_to_linear("#B3AAA0"),
        wave_scale=0.90,
        y_offset=200,
    )

    alt_mix = _rgba_mix_node(nt, "MIX")
    alt_mix.location = (0, 120)
    fac_a, a_a, b_a, res_a = _mix_rgba_inputs(alt_mix)
    fac_a.default_value = 0.12
    b_a.default_value = _srgb_hex_to_linear("#EDE9E1")
    nt.links.new(marble_col, a_a)

    # Stacked 60 x 60 cm floor tiles aligned cleanly in X/Y
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (220, -100)
    brick.offset = 0.0
    brick.squash = 1.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.002
    brick.inputs["Mortar Smooth"].default_value = 0.10
    brick.inputs["Bias"].default_value = 0.0
    brick.inputs["Brick Width"].default_value = 0.600
    brick.inputs["Row Height"].default_value = 0.600
    brick.inputs["Mortar"].default_value = _srgb_hex_to_linear("#C8C1B8")
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(marble_col, brick.inputs["Color1"])
    nt.links.new(res_a, brick.inputs["Color2"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

    rough_map = _map_range_float(nt, 0.0, 1.0, 0.045, 0.55)
    rough_map.location = (380, -240)
    nt.links.new(brick.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    coat_map = _map_range_float(nt, 0.0, 1.0, 0.85, 0.0)
    coat_map.location = (380, -420)
    nt.links.new(brick.outputs["Fac"], coat_map.inputs["Value"])
    nt.links.new(coat_map.outputs["Result"], bsdf.inputs["Coat Weight"])

    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.location = (220, -480)
    inv.inputs[0].default_value = 1.0
    nt.links.new(brick.outputs["Fac"], inv.inputs[1])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (380, -580)
    bump.inputs["Strength"].default_value = 0.10
    bump.inputs["Distance"].default_value = 0.0015
    nt.links.new(inv.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_mat_countertop_stone() -> bpy.types.Material:
    """
    Polished Black Galaxy Granite:
      - Deep jet black (#070809) with subtle dark slate mineral noise
      - Fine high-frequency Voronoi gold/copper-mica & silver-quartz micro-speckles
      - Roughness=0.055, Specular IOR Level=0.60, Coat Weight=0.85, Coat Roughness=0.03
    """
    mat = scene_utils.create_principled_material(
        "Mat_Countertop_Stone",
        base_color=_srgb_hex_to_linear("#070809"),
        metallic=0.0,
        roughness=0.055,
        specular_ior_level=0.60,
        coat_weight=0.85,
        coat_roughness=0.03,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (600, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1150, 0)

    # Subtle dark granite matrix texture (#050607 .. #0F1113)
    noise_base = nt.nodes.new("ShaderNodeTexNoise")
    noise_base.location = (-880, 260)
    noise_base.inputs["Scale"].default_value = 48.0
    noise_base.inputs["Detail"].default_value = 8.0
    noise_base.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], noise_base.inputs["Vector"])

    ramp_base = nt.nodes.new("ShaderNodeValToRGB")
    ramp_base.location = (-620, 260)
    ramp_base.color_ramp.elements[0].position = 0.30
    ramp_base.color_ramp.elements[0].color = (0.0045, 0.0050, 0.0058, 1.0)
    ramp_base.color_ramp.elements[1].position = 0.80
    ramp_base.color_ramp.elements[1].color = (0.0110, 0.0120, 0.0135, 1.0)
    nt.links.new(noise_base.outputs["Fac"], ramp_base.inputs["Factor"])

    # Layer 1: Fine warm copper-gold mica speckles (high-frequency Voronoi F1)
    vor_gold = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_gold.location = (-880, 0)
    vor_gold.feature = "F1"
    vor_gold.inputs["Scale"].default_value = 175.0
    vor_gold.inputs["Randomness"].default_value = 1.0
    nt.links.new(tc.outputs["Object"], vor_gold.inputs["Vector"])

    ramp_gold = nt.nodes.new("ShaderNodeValToRGB")
    ramp_gold.location = (-620, 0)
    ramp_gold.color_ramp.interpolation = "LINEAR"
    ramp_gold.color_ramp.elements[0].position = 0.00
    ramp_gold.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    ramp_gold.color_ramp.elements[1].position = 0.14
    ramp_gold.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(vor_gold.outputs["Distance"], ramp_gold.inputs["Factor"])

    # Layer 2: Ultra-fine silver-quartz micro-speckles
    vor_silver = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_silver.location = (-880, -240)
    vor_silver.feature = "F1"
    vor_silver.inputs["Scale"].default_value = 340.0
    vor_silver.inputs["Randomness"].default_value = 1.0
    nt.links.new(tc.outputs["Object"], vor_silver.inputs["Vector"])

    ramp_silver = nt.nodes.new("ShaderNodeValToRGB")
    ramp_silver.location = (-620, -240)
    ramp_silver.color_ramp.interpolation = "LINEAR"
    ramp_silver.color_ramp.elements[0].position = 0.00
    ramp_silver.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    ramp_silver.color_ramp.elements[1].position = 0.12
    ramp_silver.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(vor_silver.outputs["Distance"], ramp_silver.inputs["Factor"])

    # Layer gold-copper mica onto black granite
    mix_gold = _rgba_mix_node(nt, "MIX")
    mix_gold.location = (-180, 180)
    f_g, a_g, b_g, res_g = _mix_rgba_inputs(mix_gold)
    b_g.default_value = (0.56, 0.36, 0.14, 1.0)
    nt.links.new(ramp_gold.outputs["Color"], f_g)
    nt.links.new(ramp_base.outputs["Color"], a_g)

    # Layer silver-quartz speckles on top
    mix_silver = _rgba_mix_node(nt, "MIX")
    mix_silver.location = (120, 120)
    f_s, a_s, b_s, res_s = _mix_rgba_inputs(mix_silver)
    b_s.default_value = (0.36, 0.34, 0.30, 1.0)
    nt.links.new(ramp_silver.outputs["Color"], f_s)
    nt.links.new(res_g, a_s)
    nt.links.new(res_s, bsdf.inputs["Base Color"])

    # Slight metallic glint strictly on gold/copper mica flakes
    met_map = _map_range_float(nt, 0.0, 1.0, 0.0, 0.42)
    met_map.location = (220, -100)
    nt.links.new(ramp_gold.outputs["Color"], met_map.inputs["Value"])
    nt.links.new(met_map.outputs["Result"], bsdf.inputs["Metallic"])

    # Very subtle stone micro-roughness variation (0.050..0.062)
    rough_map = _map_range_float(nt, 0.0, 1.0, 0.048, 0.065)
    rough_map.location = (220, -280)
    nt.links.new(noise_base.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    return mat


def build_mat_warm_wood() -> bpy.types.Material:
    """
    Warm Honey-Walnut / Natural Oak using wood_Diffuse.png, wood_Rough.png, wood_nor_gl.png:
      - UV-mapped lengthwise along shelves (paired with shelf UV alignment)
      - HSV warmth calibration matching Warm Ivory Gloss Kitchen with Wood Shelf.png
      - Roughness mapped cleanly around 0.26..0.38, Coat Weight=0.20
    """
    img_diff = _get_or_load_wood_image("wood_Diffuse.png", "sRGB")
    img_rough = _get_or_load_wood_image("wood_Rough.png", "Non-Color")
    img_nor = _get_or_load_wood_image("wood_nor_gl.png", "Non-Color")

    mat = scene_utils.create_principled_material(
        "Mat_Warm_Wood",
        base_color=(0.45, 0.26, 0.13, 1.0),
        metallic=0.0,
        roughness=0.32,
        specular_ior_level=0.50,
        coat_weight=0.20,
        coat_roughness=0.12,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (550, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1050, 0)

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-840, 0)
    mp.inputs["Scale"].default_value = (1.15, 2.25, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    tex_diff = nt.nodes.new("ShaderNodeTexImage")
    tex_diff.location = (-560, 260)
    tex_diff.image = img_diff
    nt.links.new(mp.outputs["Vector"], tex_diff.inputs["Vector"])

    # Calibrate wood tone toward rich golden honey-oak / walnut (avoiding terracotta shift)
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-220, 260)
    hsv.inputs["Hue"].default_value = 0.514
    hsv.inputs["Saturation"].default_value = 1.15
    hsv.inputs["Value"].default_value = 0.78
    nt.links.new(tex_diff.outputs["Color"], hsv.inputs["Color"])

    warm_tint = _rgba_mix_node(nt, "MULTIPLY")
    warm_tint.location = (60, 260)
    f_w, a_w, b_w, res_w = _mix_rgba_inputs(warm_tint)
    f_w.default_value = 0.30
    b_w.default_value = (0.94, 0.78, 0.48, 1.0)
    nt.links.new(hsv.outputs["Color"], a_w)
    nt.links.new(res_w, bsdf.inputs["Base Color"])

    # Roughness mapped cleanly into [0.26..0.38]
    tex_rough = nt.nodes.new("ShaderNodeTexImage")
    tex_rough.location = (-560, -40)
    tex_rough.image = img_rough
    nt.links.new(mp.outputs["Vector"], tex_rough.inputs["Vector"])

    rough_map = _map_range_float(nt, 0.15, 0.90, 0.26, 0.38)
    rough_map.location = (-180, -40)
    nt.links.new(tex_rough.outputs["Color"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Normal map
    tex_nor = nt.nodes.new("ShaderNodeTexImage")
    tex_nor.location = (-560, -340)
    tex_nor.image = img_nor
    nt.links.new(mp.outputs["Vector"], tex_nor.inputs["Vector"])

    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.location = (-180, -340)
    norm_map.space = "TANGENT"
    norm_map.uv_map = "UVMap"
    norm_map.inputs["Strength"].default_value = 0.35
    nt.links.new(tex_nor.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _build_brushed_steel_material(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float,
    grain_scale_xyz: tuple[float, float, float],
    rough_min: float,
    rough_max: float,
    bump_strength: float,
) -> bpy.types.Material:
    """Create directional brushed stainless steel material (grain stretched along low-scale axis)."""
    mat = scene_utils.create_principled_material(
        name,
        base_color=base_color,
        metallic=metallic,
        roughness=0.5 * (rough_min + rough_max),
        specular_ior_level=0.55,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (450, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-850, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-640, 0)
    mp.inputs["Scale"].default_value = grain_scale_xyz
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-400, 0)
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    rough_map = _map_range_float(nt, 0.25, 0.78, rough_min, rough_max)
    rough_map.location = (-120, 40)
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-120, -180)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_mat_cast_iron() -> bpy.types.Material:
    """Rough matte-black cast iron for the 3 Faber hob pan-support grids."""
    mat = scene_utils.create_principled_material(
        "Mat_Cast_Iron",
        base_color=_srgb_hex_to_linear("#161719"),
        metallic=0.65,
        roughness=0.68,
        specular_ior_level=0.45,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.location = (400, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, -80)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-380, -80)
    noise.inputs["Scale"].default_value = 460.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.68
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    rough_map = _map_range_float(nt, 0.25, 0.75, 0.63, 0.73)
    rough_map.location = (-140, 20)
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-140, -160)
    bump.inputs["Strength"].default_value = 0.10
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_mat_sink_composite() -> bpy.types.Material:
    """Matte dark granite composite for L_Sink_Basin."""
    mat = scene_utils.create_principled_material(
        "Mat_Sink_Composite",
        base_color=_srgb_hex_to_linear("#131416"),
        metallic=0.0,
        roughness=0.44,
        specular_ior_level=0.45,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, -80)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-380, -80)
    noise.inputs["Scale"].default_value = 340.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    rough_map = _map_range_float(nt, 0.25, 0.75, 0.40, 0.48)
    rough_map.location = (-140, 20)
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-140, -160)
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.0007
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_mat_ceiling_plaster() -> bpy.types.Material:
    """Warm matte plaster (#F2EDE4, Roughness=0.82)."""
    mat = scene_utils.create_principled_material(
        "Mat_Ceiling_Plaster",
        base_color=_srgb_hex_to_linear("#F2EDE4"),
        metallic=0.0,
        roughness=0.82,
        specular_ior_level=0.42,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, -120)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-360, -120)
    noise.inputs["Scale"].default_value = 140.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-140, -120)
    bump.inputs["Strength"].default_value = 0.025
    bump.inputs["Distance"].default_value = 0.001
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_cycles_architectural_glass(
    name: str,
    tint: tuple[float, float, float, float],
    roughness: float,
    ior: float,
) -> bpy.types.Material:
    """
    Clean transparent/refractive architectural glass for Cycles:
    Principled BSDF refractive glass mixed with Transparent BSDF on Is Shadow Ray
    so daylight & interior illumination pass cleanly without dark refractive shadows.
    (M8 converts glass to glTF BLEND on the export copy.)
    """
    mat = scene_utils.get_or_create_material(name, clear_nodes=True)
    nt = scene_utils.enable_material_nodes(mat)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (460, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-60, 120)
    scene_utils.set_bsdf_inputs(
        bsdf,
        **{
            "Base Color": tint,
            "Metallic": 0.0,
            "Roughness": float(roughness),
            "IOR": float(ior),
            "Specular IOR Level": 0.55,
            "Transmission Weight": 0.96,
            "Alpha": 1.0,
        },
    )

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (-60, -180)
    transp.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0)

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (-320, 260)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (220, 0)
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_mat_exterior_building() -> bpy.types.Material:
    """Warm sunlit stucco / concrete exterior building facade."""
    mat = scene_utils.create_principled_material(
        "Mat_Exterior_Building",
        base_color=_srgb_hex_to_linear("#C8BFB2"),
        metallic=0.0,
        roughness=0.78,
        specular_ior_level=0.40,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-720, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-500, 80)
    noise.inputs["Scale"].default_value = 0.65
    noise.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-260, 100)
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = _srgb_hex_to_linear("#B7ADA0")
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = _srgb_hex_to_linear("#D6CEC2")
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    stucco = nt.nodes.new("ShaderNodeTexNoise")
    stucco.location = (-500, -160)
    stucco.inputs["Scale"].default_value = 18.0
    stucco.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], stucco.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-220, -160)
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.005
    nt.links.new(stucco.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_mat_exterior_foliage() -> bpy.types.Material:
    """Natural multi-tone sunlit foliage greens with subtle subsurface translucency."""
    mat = scene_utils.create_principled_material(
        "Mat_Exterior_Foliage",
        base_color=_srgb_hex_to_linear("#568B3A"),
        metallic=0.0,
        roughness=0.45,
        specular_ior_level=0.45,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat, clear_nodes=False)
    bsdf.inputs["Subsurface Weight"].default_value = 0.12
    bsdf.inputs["Subsurface Scale"].default_value = 0.012

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-500, 80)
    noise.inputs["Scale"].default_value = 2.6
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.60
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-250, 100)
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = _srgb_hex_to_linear("#234818")
    e_mid = ramp.color_ramp.elements.new(0.55)
    e_mid.color = _srgb_hex_to_linear("#3F7028")
    ramp.color_ramp.elements[-1].position = 0.85
    ramp.color_ramp.elements[-1].color = _srgb_hex_to_linear("#639B3C")
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-220, -160)
    bump.inputs["Strength"].default_value = 0.07
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_all_m4_materials() -> dict[str, bpy.types.Material]:
    """Create/update all authoritative M4 materials while preserving M3 decals & CC0 prop mats."""
    mats: dict[str, bpy.types.Material] = {}

    mats["Mat_Cabinet_Ivory"] = build_mat_cabinet_ivory()
    mats["Mat_Marble_Wall"] = build_mat_marble_wall()
    mats["Mat_Marble_Floor"] = build_mat_marble_floor()
    mats["Mat_Countertop_Stone"] = build_mat_countertop_stone()
    mats["Mat_Warm_Wood"] = build_mat_warm_wood()

    # Brushed stainless steel (Y-lengthwise grain on hob & horizontal brushed grain on appliances)
    mats["Mat_Stainless_Steel"] = _build_brushed_steel_material(
        "Mat_Stainless_Steel",
        base_color=(0.72, 0.73, 0.75, 1.0),
        metallic=0.95,
        grain_scale_xyz=(200.0, 16.0, 200.0),
        rough_min=0.18,
        rough_max=0.26,
        bump_strength=0.030,
    )
    mats["Mat_Hob_Brushed_Steel"] = _build_brushed_steel_material(
        "Mat_Hob_Brushed_Steel",
        base_color=(0.73, 0.73, 0.72, 1.0),
        metallic=0.96,
        grain_scale_xyz=(240.0, 12.0, 240.0),
        rough_min=0.18,
        rough_max=0.25,
        bump_strength=0.032,
    )

    mats["Mat_Cast_Iron"] = build_mat_cast_iron()
    mats["Mat_Sink_Composite"] = build_mat_sink_composite()

    mats["Mat_Chrome"] = scene_utils.create_principled_material(
        "Mat_Chrome",
        base_color=(0.84, 0.85, 0.87, 1.0),
        metallic=1.0,
        roughness=0.045,
        specular_ior_level=0.55,
    )
    mats["Mat_Black_Metal"] = scene_utils.create_principled_material(
        "Mat_Black_Metal",
        base_color=(0.024, 0.026, 0.029, 1.0),
        metallic=0.72,
        roughness=0.30,
        specular_ior_level=0.50,
    )
    mats["Mat_Window_Frame"] = scene_utils.create_principled_material(
        "Mat_Window_Frame",
        base_color=(0.88, 0.89, 0.90, 1.0),
        metallic=0.05,
        roughness=0.25,
        specular_ior_level=0.50,
        coat_weight=0.25,
        coat_roughness=0.12,
    )
    mats["Mat_Appliance_White"] = scene_utils.create_principled_material(
        "Mat_Appliance_White",
        base_color=(0.89, 0.90, 0.91, 1.0),
        metallic=0.0,
        roughness=0.09,
        specular_ior_level=0.55,
        coat_weight=0.60,
        coat_roughness=0.04,
    )
    mats["Mat_Black_Glass"] = scene_utils.create_principled_material(
        "Mat_Black_Glass",
        base_color=(0.008, 0.009, 0.011, 1.0),
        metallic=0.0,
        roughness=0.025,
        specular_ior_level=0.60,
        ior=1.52,
        coat_weight=0.90,
        coat_roughness=0.02,
    )
    mats["Mat_Ceiling_Plaster"] = build_mat_ceiling_plaster()
    mats["Mat_Window_Glass"] = build_cycles_architectural_glass(
        "Mat_Window_Glass",
        tint=(0.93, 0.96, 0.98, 1.0),
        roughness=0.015,
        ior=1.51,
    )
    mats["Mat_Clear_Glass"] = build_cycles_architectural_glass(
        "Mat_Clear_Glass",
        tint=(0.95, 0.97, 0.98, 1.0),
        roughness=0.025,
        ior=1.50,
    )
    mats["Mat_Warm_LED_3000K"] = scene_utils.create_principled_material(
        "Mat_Warm_LED_3000K",
        base_color=(1.0, 0.85, 0.65, 1.0),
        metallic=0.0,
        roughness=0.20,
        emission_color=(1.0, 0.72, 0.40, 1.0),
        emission_strength=10.0,
    )
    mats["Mat_Exterior_Building"] = build_mat_exterior_building()
    mats["Mat_Exterior_Foliage"] = build_mat_exterior_foliage()
    mats["Mat_Pasta_Gold"] = scene_utils.create_principled_material(
        "Mat_Pasta_Gold",
        base_color=(0.76, 0.54, 0.22, 1.0),
        metallic=0.0,
        roughness=0.48,
        specular_ior_level=0.45,
    )

    return mats


# ---------------------------------------------------------------------------
# UV Alignment & Targeted Material Assignments
# ---------------------------------------------------------------------------


def align_shelf_wood_uvs() -> int:
    """
    Re-project UVMap on L_WoodShelf_* and R_WoodShelf_Rear_* so horizontal top/bottom
    boards have U aligned lengthwise along Y (matching horizontal grain in wood_Diffuse.png).
    """
    updated = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        if not (obj.name.startswith("L_WoodShelf_") or obj.name.startswith("R_WoodShelf_Rear_")):
            continue
        mesh = obj.data
        if mesh.users > 1:
            mesh = mesh.copy()
            obj.data = mesh

        bm = bmesh.new()
        bm.from_mesh(mesh)
        uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
        mw = obj.matrix_world
        rot_mat = mw.to_3x3()

        for face in bm.faces:
            n = rot_mat @ face.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for loop in face.loops:
                co = mw @ loop.vert.co
                if az >= ax and az >= ay:
                    # Horizontal shelf top/bottom: U along shelf length (Y), V along depth (X)
                    u, v = co.y, co.x
                elif ax >= ay and ax >= az:
                    # Front/back vertical faces: U along shelf length (Y), V along height (Z)
                    u, v = co.y, co.z
                else:
                    # Side end-caps: U along depth (X), V along height (Z)
                    u, v = co.x, co.z
                loop[uv_layer].uv = (u, v)

        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        updated += 1
    return updated


def apply_targeted_assignments(mats: dict[str, bpy.types.Material]) -> None:
    """Assign M4-specific specialized materials (Mat_Sink_Composite, Mat_Chrome, Mat_Window_Frame)."""
    # 1. Undermount Sink Basin -> Mat_Sink_Composite
    sink = bpy.data.objects.get("L_Sink_Basin")
    if sink is not None:
        scene_utils.assign_material(sink, mats["Mat_Sink_Composite"], slot_index=0)

    # 2. Faucet, Drain & Washer Chrome Trim -> Mat_Chrome
    chrome_prefixes = ("L_Faucet_", "L_Sink_Drain")
    chrome_exact = {"LG_Washer_DoorOuterRing", "LG_Washer_DrawerTrim", "LG_Washer_DialBase"}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if obj.name in chrome_exact or any(obj.name.startswith(p) for p in chrome_prefixes):
            scene_utils.assign_material(obj, mats["Mat_Chrome"], slot_index=0)

    # 3. Window Frames, Tracks, Sash & Handle -> Mat_Window_Frame
    win_col = bpy.data.collections.get(scene_utils.COL_WINDOW_FRAMES)
    if win_col is not None:
        for obj in win_col.objects:
            if obj.type != "MESH":
                continue
            if obj.name == "Window_Sill" or obj.name.startswith("Window_Glass_"):
                continue
            scene_utils.assign_material(obj, mats["Mat_Window_Frame"], slot_index=0)

    # 4. Ensure UVMap exists on any mesh in 00..08 missing UVs (without overwriting existing UVs)
    target_cols = {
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
    for col_name in target_cols:
        col = bpy.data.collections.get(col_name)
        if col is None:
            continue
        for obj in col.objects:
            if obj.type == "MESH" and obj.data is not None and len(obj.data.uv_layers) == 0:
                scene_utils.ensure_uv_map(obj, texel_scale=1.0, overwrite=False, use_world_space=True)


# ---------------------------------------------------------------------------
# M4 Material Coverage & Hygiene Audit
# ---------------------------------------------------------------------------


def verify_m4_hygiene() -> None:
    target_cols = (
        scene_utils.COL_ARCHITECTURE,
        scene_utils.COL_FLOOR_WALLS,
        scene_utils.COL_CEILING_LIGHTING,
        scene_utils.COL_LEFT_CABINETRY,
        scene_utils.COL_RIGHT_CABINETRY,
        scene_utils.COL_APPLIANCES,
        scene_utils.COL_COUNTERTOPS,
        scene_utils.COL_WINDOW_FRAMES,
        scene_utils.COL_DECOR,
    )
    checked_objs = 0
    empty_slots: list[str] = []
    default_mats: list[str] = []

    for col_name in target_cols:
        col = bpy.data.collections.get(col_name)
        if col is None:
            raise RuntimeError(f"Missing expected collection '{col_name}'")
        for obj in col.objects:
            if obj.type not in {"MESH", "CURVE", "FONT"}:
                continue
            checked_objs += 1
            if len(obj.material_slots) == 0:
                empty_slots.append(f"{obj.name} (0 material slots)")
                continue
            for idx, slot in enumerate(obj.material_slots):
                if slot.material is None:
                    empty_slots.append(f"{obj.name} (slot {idx} is None)")
                elif slot.material.name == "Material" or slot.material.name.startswith("Material."):
                    default_mats.append(f"{obj.name} -> {slot.material.name}")

    if empty_slots:
        raise RuntimeError(f"Objects with empty material slots: {empty_slots}")
    if default_mats:
        raise RuntimeError(f"Objects using unconfigured default Material: {default_mats}")

    # Verify M3 decal/appliance materials and CC0 prop materials remain intact
    preserved_required = (
        "Mat_Faber_Cap_Emblem",
        "Mat_Faber_Dial_Icons",
        "Mat_Faber_Hood_UI",
        "Mat_LG_Fridge_UI",
        "Mat_LG_Washer_UI",
        "Mat_Dishwasher_UI",
        "wicker_basket_01",
        "food_apple_01",
        "sweet_potato",
    )
    for mname in preserved_required:
        m = bpy.data.materials.get(mname)
        if m is None or m.users == 0:
            raise RuntimeError(f"Preserved material '{mname}' missing or has 0 users!")

    missing = scene_utils.check_external_paths()
    if missing:
        raise FileNotFoundError("Missing external texture paths:\n  " + "\n  ".join(missing))

    print(
        f"[04_materials] Verified {checked_objs} objects across 9 collections: "
        f"0 empty slots, 0 default Materials, 0 missing external paths."
    )


def main() -> int:
    mats = build_all_m4_materials()
    shelf_uvs = align_shelf_wood_uvs()
    apply_targeted_assignments(mats)
    verify_m4_hygiene()
    scene_utils.save_master_blend(check_external=True, pack_external=False, fail_on_missing=True)
    print(
        f"[04_materials] Completed M4 PBR Materials cleanly "
        f"({len(mats)} core materials rebuilt, {shelf_uvs} shelf UVs aligned)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
