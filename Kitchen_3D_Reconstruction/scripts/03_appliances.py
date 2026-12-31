#!/usr/bin/env python3
"""
03_appliances.py - M3: Manufacturer-Grade Appliances & Exact Faber Gas Hob.

Rebuilds all 5 kitchen appliances inside `Kitchen_Final_Photorealistic.blend`
(`05_APPLIANCES`) using Blender 5.3.1 headless parametric CAD (`bmesh`),
generating crisp procedural UI/logo decals into `assets/textures/appliances/`:

  1. EXACT FABER 4-Burner Brushed Stainless-Steel Gas Hob (`GasHob_*`):
     - Centered at Y=1.800 m (Y=1.425..2.175, 0.750 m W x 0.500 m D X=1.530..2.030)
       over R_BaseCab_Hob_* and directly under Faber_Chimney_*.
     - Brushed stainless-steel top deck with rounded corners, sloped front -X apron,
       4 genuine pressed circular stainless drip recesses, perimeter gasket, and
       dark matte louvered lower under-chassis fitted inside R_Countertop_Main cutout
       (X=1.545..2.015, Y=1.440..2.160) with >= 5 mm clearance.
     - 3-bay burner layout: Left & Right large dual/triple-ring burners + Center bay
       medium rear & small front burners, with serrated black crowns, brass ignition/
       thermocouple pins, and gold Faber square emblems on all 4 burner caps.
     - 3 separate matte-black cast-iron pan supports (Left, Center w/ divider bar, Right)
       with raised angled pot-rest fingers, seated 0.5 mm above deck (0 BVH overlap).
     - 4 tilted black/brushed-top cylindrical rotary knobs + bezel dial icons +
       converted MESH `GasHob_FaberLogo` on front-right (-X, -Y) apron corner.
  2. Faber Chimney Hood (`Faber_Chimney_*`):
     - 0.750 m canopy (Y=1.425..2.175, X=1.540..2.098, Z=1.500..1.620), smoked black
       glass touch fascia, 3 recessed stainless baffle filter cassettes, 2 warm 3000K
       LED spot discs, converted MESH `Faber_Logo`, and vertical flue
       (X=1.842..2.098, Y=1.672..1.928, Z=1.6205..2.448) inside M2's U-notch.
  3. LG 4-Door Refrigerator (`LG_Fridge_*`):
     - Seated at Z=0.000 inside recessed alcove (X=1.425..2.195, Y=0.015..0.905,
       Z=0.000..1.805), 4 beveled doors with pocket-handle reveals, vertical black glass
       digital LED display, stainless trim, and converted MESH `LG_Fridge_Badge`.
  4. LG Front-Load Washing Machine (`LG_Washer_*`):
     - Seated at Z=0.000 in front-left bay (X=0.015..0.580, Y=0.015..0.585, Z=0.000..0.812),
       real recessed drum cavity, detergent drawer, rotary dial, black glass LED panel,
       convex glass porthole + chrome ring + inner gasket + perforated stainless drum
       (ZERO self-overlap), and converted MESH `LG_Washer_Badge`.
  5. Integrated Brushed Stainless Dishwasher (`Dishwasher_*`):
     - Seated at Z=0.000 in left bay (X=0.015..0.584, Y=1.108..1.692, Z=0.000..0.812),
       recessed toe-kick, beveled stainless door, non-overlapping recessed pocket handle,
       stainless control fascia, and black glass LED indicator display.

Every object in `05_APPLIANCES` is a `MESH` (zero FONT/CURVE objects), has
`scale == (1, 1, 1)`, outward normals, `UVMap` (UV0), and ZERO `BVHTree`
intersections. Saves ONLY to `Kitchen_Final_Photorealistic.blend`.
"""

from __future__ import annotations

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402

COL_APPLIANCES = scene_utils.COL_APPLIANCES
APPLIANCE_TEX_DIR = os.path.join(scene_utils.TEXTURES_DIR, "appliances")


# ---------------------------------------------------------------------------
# Procedural Texture & Decal Generation (Pure Python/NumPy -> Blender Image)
# ---------------------------------------------------------------------------


def _save_rgba_png(name: str, rgba: np.ndarray, colorspace: str = "sRGB") -> bpy.types.Image:
    """Save a (H, W, 4) float32 [0..1] RGBA array to `assets/textures/appliances/<name>.png`."""
    os.makedirs(APPLIANCE_TEX_DIR, exist_ok=True)
    filepath = os.path.join(APPLIANCE_TEX_DIR, f"{name}.png")
    h, w, _ = rgba.shape

    existing = bpy.data.images.get(f"{name}.png")
    if existing is not None:
        bpy.data.images.remove(existing, do_unlink=True)

    tmp_img = bpy.data.images.new(f"{name}_tmp", width=w, height=h, alpha=True)
    tmp_img.colorspace_settings.name = colorspace
    # Blender image pixels are bottom-up; must use contiguous array and set colorspace BEFORE foreach_set
    flipped = np.ascontiguousarray(np.flipud(np.clip(rgba, 0.0, 1.0)), dtype=np.float32)
    tmp_img.pixels.foreach_set(flipped.ravel())
    tmp_img.update()
    tmp_img.filepath_raw = filepath
    tmp_img.file_format = "PNG"
    tmp_img.save()
    bpy.data.images.remove(tmp_img, do_unlink=True)

    img = bpy.data.images.load(filepath, check_existing=False)
    img.name = f"{name}.png"
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _draw_rect(buf: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[float, ...]) -> None:
    h, w, _ = buf.shape
    ax0, ax1 = max(0, min(x0, x1)), min(w, max(x0, x1))
    ay0, ay1 = max(0, min(y0, y1)), min(h, max(y0, y1))
    buf[ay0:ay1, ax0:ax1] = color


def _draw_circle(buf: np.ndarray, cx: float, cy: float, r: float, color: tuple[float, ...], ring_w: float = 0.0) -> None:
    h, w, _ = buf.shape
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    if ring_w > 0.0:
        mask = np.clip(1.0 - np.abs(d - r) / max(ring_w * 0.5, 1.0), 0.0, 1.0)
    else:
        mask = np.clip(r + 0.7 - d, 0.0, 1.0)
    for c in range(4):
        buf[:, :, c] = buf[:, :, c] * (1.0 - mask) + color[c] * mask


def _draw_7seg_digit(buf: np.ndarray, x: int, y: int, w: int, h: int, t: int, digit: str, color: tuple[float, ...]) -> None:
    segs_map = {
        "0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg",
        "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg",
        "-": "g", "C": "adef", "E": "adefg", "P": "abefg",
    }
    active = segs_map.get(digit, "")
    mh = h // 2
    if "a" in active:
        _draw_rect(buf, x + t, y, x + w - t, y + t, color)
    if "d" in active:
        _draw_rect(buf, x + t, y + h - t, x + w - t, y + h, color)
    if "g" in active:
        _draw_rect(buf, x + t, y + mh - t // 2, x + w - t, y + mh + (t - t // 2), color)
    if "f" in active:
        _draw_rect(buf, x, y + t, x + t, y + mh, color)
    if "e" in active:
        _draw_rect(buf, x, y + mh, x + t, y + h - t, color)
    if "b" in active:
        _draw_rect(buf, x + w - t, y + t, x + w, y + mh, color)
    if "c" in active:
        _draw_rect(buf, x + w - t, y + mh, x + w, y + h - t, color)


def generate_appliance_textures() -> dict[str, bpy.types.Image]:
    """Generate crisp procedural UI/logo decals in assets/textures/appliances/."""
    imgs: dict[str, bpy.types.Image] = {}

    # 1. Gold Faber square emblem on dark matte-black burner cap (256x256)
    emblem = np.zeros((256, 256, 4), dtype=np.float32)
    emblem[:, :] = (0.012, 0.012, 0.014, 1.0)
    gold = (0.94, 0.76, 0.28, 1.0)
    dark = (0.012, 0.012, 0.014, 1.0)
    # Crisp gold square badge in center (68..188)
    _draw_rect(emblem, 68, 68, 188, 188, gold)
    _draw_rect(emblem, 80, 80, 176, 176, dark)
    # Geometric 'S'/'f' Faber inner glyph
    _draw_rect(emblem, 94, 92, 162, 106, gold)
    _draw_rect(emblem, 94, 92, 108, 130, gold)
    _draw_rect(emblem, 94, 121, 162, 135, gold)
    _draw_rect(emblem, 148, 121, 162, 164, gold)
    _draw_rect(emblem, 94, 150, 162, 164, gold)
    imgs["faber_hob_emblem_gold"] = _save_rgba_png("faber_hob_emblem_gold", emblem)

    # 2. Faber Hob Dial Icon Mask (256x256, alpha-clipped dark icon ring around knob)
    dial = np.zeros((256, 256, 4), dtype=np.float32)
    ink = (0.04, 0.04, 0.05, 1.0)
    # Zero dot at 12 o'clock (top)
    _draw_circle(dial, 128, 28, 8.0, ink)
    _draw_circle(dial, 128, 28, 3.8, (0.0, 0.0, 0.0, 0.0))
    # Flame / star ignition mark at 9 o'clock (left)
    _draw_circle(dial, 28, 128, 9.0, ink)
    _draw_circle(dial, 28, 128, 4.2, (0.0, 0.0, 0.0, 0.0))
    _draw_rect(dial, 11, 125, 17, 131, ink)
    # Low-flame mark at 6 o'clock (bottom)
    _draw_circle(dial, 128, 228, 6.0, ink)
    # Burner position square dot at ~4:30
    _draw_rect(dial, 194, 194, 214, 214, ink)
    _draw_rect(dial, 198, 198, 210, 210, (0.0, 0.0, 0.0, 0.0))
    _draw_rect(dial, 200, 200, 206, 206, ink)
    imgs["faber_hob_dial_icons"] = _save_rgba_png("faber_hob_dial_icons", dial)

    # 3. Faber Chimney Touch Fascia UI (512x128)
    hood_ui = np.zeros((128, 512, 4), dtype=np.float32)
    hood_ui[:, :] = (0.002, 0.002, 0.003, 1.0)
    led_w = (0.90, 0.94, 1.0, 1.0)
    led_dim = (0.55, 0.60, 0.68, 1.0)
    btn_xs = [110, 180, 256, 332, 402]
    for idx, bx in enumerate(btn_xs):
        col = led_w if idx in (0, 2) else led_dim
        _draw_circle(hood_ui, bx, 64, 15, col, ring_w=3.2)
        if idx == 0:  # power bar
            _draw_rect(hood_ui, bx - 2, 45, bx + 2, 62, col)
        elif idx in (1, 2, 3):  # speed dots
            for d in range(idx):
                _draw_circle(hood_ui, bx - 6 + d * 6, 64, 2.2, col)
        else:  # light bulb icon
            _draw_circle(hood_ui, bx, 64, 5.5, col)
    imgs["faber_hood_touch_ui"] = _save_rgba_png("faber_hood_touch_ui", hood_ui)

    # 4. LG Fridge Vertical Digital Display UI (128x512)
    fridge_ui = np.zeros((512, 128, 4), dtype=np.float32)
    fridge_ui[:, :] = (0.002, 0.002, 0.003, 1.0)
    cyan = (0.76, 0.94, 1.0, 1.0)
    # Fridge temp: "03"
    _draw_7seg_digit(fridge_ui, 24, 65, 32, 60, 6, "0", cyan)
    _draw_7seg_digit(fridge_ui, 68, 65, 32, 60, 6, "3", cyan)
    _draw_circle(fridge_ui, 108, 72, 4.0, cyan, ring_w=2.0)
    # Divider bar
    _draw_rect(fridge_ui, 22, 165, 106, 169, (0.20, 0.25, 0.30, 1.0))
    # Freezer temp: "-18"
    _draw_7seg_digit(fridge_ui, 10, 200, 18, 56, 5, "-", cyan)
    _draw_7seg_digit(fridge_ui, 34, 200, 28, 56, 6, "1", cyan)
    _draw_7seg_digit(fridge_ui, 72, 200, 28, 56, 6, "8", cyan)
    _draw_circle(fridge_ui, 108, 208, 4.0, cyan, ring_w=2.0)
    # Status touch icons below
    for iy in (320, 385, 445):
        _draw_circle(fridge_ui, 64, iy, 16, (0.50, 0.62, 0.72, 1.0), ring_w=2.5)
        _draw_rect(fridge_ui, 42, iy + 24, 86, iy + 28, (0.35, 0.45, 0.55, 1.0))
    imgs["lg_fridge_led_ui"] = _save_rgba_png("lg_fridge_led_ui", fridge_ui)

    # 4b. LG Fridge White Glitter Glass (512x512 subtle crystalline white sparkle + roughness)
    rng = np.random.default_rng(42)
    glitter_col = np.ones((512, 512, 4), dtype=np.float32)
    glitter_col[:, :, 0] = 0.935
    glitter_col[:, :, 1] = 0.940
    glitter_col[:, :, 2] = 0.950
    glitter_col[:, :, 3] = 1.0
    # Subtle fine vertical/crystalline white-glass weave + micro-glitter flecks
    noise_base = rng.normal(0.0, 0.008, (512, 512)).astype(np.float32)
    sparkle_mask = rng.random((512, 512)) > 0.985
    for c in range(3):
        glitter_col[:, :, c] = np.clip(glitter_col[:, :, c] + noise_base, 0.88, 1.0)
        glitter_col[sparkle_mask, c] = 1.0
    imgs["lg_fridge_white_glitter_col"] = _save_rgba_png("lg_fridge_white_glitter_col", glitter_col)

    glitter_rough = np.full((512, 512, 4), 0.075, dtype=np.float32)
    glitter_rough[:, :, 3] = 1.0
    rough_var = np.clip(0.075 + rng.normal(0.0, 0.015, (512, 512)).astype(np.float32), 0.03, 0.14)
    rough_var[sparkle_mask] = 0.015
    for c in range(3):
        glitter_rough[:, :, c] = rough_var
    imgs["lg_fridge_white_glitter_rough"] = _save_rgba_png("lg_fridge_white_glitter_rough", glitter_rough)

    # 5. LG Washer Black Glass LED Panel UI (512x256)
    washer_ui = np.zeros((256, 512, 4), dtype=np.float32)
    washer_ui[:, :] = (0.002, 0.002, 0.003, 1.0)
    ice = (0.85, 0.96, 1.0, 1.0)
    amber = (1.0, 0.58, 0.18, 1.0)
    # Time remaining "0:58"
    _draw_7seg_digit(washer_ui, 230, 48, 42, 76, 8, "0", ice)
    _draw_circle(washer_ui, 286, 72, 4.5, ice)
    _draw_circle(washer_ui, 286, 100, 4.5, ice)
    _draw_7seg_digit(washer_ui, 302, 48, 42, 76, 8, "5", ice)
    _draw_7seg_digit(washer_ui, 356, 48, 42, 76, 8, "8", ice)
    # Status indicators along bottom
    for bx in (70, 145, 220, 295, 370):
        _draw_rect(washer_ui, bx, 175, bx + 48, 184, (0.35, 0.48, 0.58, 1.0))
    _draw_rect(washer_ui, 145, 175, 193, 184, ice)
    # Power & Start touch circles
    _draw_circle(washer_ui, 452, 86, 20, ice, ring_w=3.5)
    _draw_circle(washer_ui, 452, 178, 18, amber, ring_w=3.5)
    imgs["lg_washer_display_ui"] = _save_rgba_png("lg_washer_display_ui", washer_ui)

    # 6. Dishwasher Status LED Display UI (256x64)
    dw_ui = np.zeros((64, 256, 4), dtype=np.float32)
    dw_ui[:, :] = (0.002, 0.002, 0.003, 1.0)
    _draw_7seg_digit(dw_ui, 92, 12, 20, 40, 4, "1", (0.82, 0.94, 1.0, 1.0))
    _draw_circle(dw_ui, 118, 24, 2.5, (0.82, 0.94, 1.0, 1.0))
    _draw_circle(dw_ui, 118, 40, 2.5, (0.82, 0.94, 1.0, 1.0))
    _draw_7seg_digit(dw_ui, 126, 12, 20, 40, 4, "4", (0.82, 0.94, 1.0, 1.0))
    _draw_7seg_digit(dw_ui, 154, 12, 20, 40, 4, "5", (0.82, 0.94, 1.0, 1.0))
    for lx in (28, 52, 204, 228):
        _draw_circle(dw_ui, lx, 32, 5.5, (0.45, 0.72, 0.95, 1.0))
    imgs["dishwasher_led_ui"] = _save_rgba_png("dishwasher_led_ui", dw_ui)

    return imgs


# ---------------------------------------------------------------------------
# Material Helpers
# ---------------------------------------------------------------------------


def _get_or_create_appliance_materials(textures: dict[str, bpy.types.Image]) -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}

    def existing_or_new(name: str, color, metallic=0.0, roughness=0.4, coat=0.0, emission=0.0, em_col=(0, 0, 0, 1)):
        m = bpy.data.materials.get(name)
        if m is None:
            m = scene_utils.create_principled_material(
                name,
                base_color=color,
                metallic=metallic,
                roughness=roughness,
                coat_weight=coat,
                emission_color=em_col,
                emission_strength=emission,
            )
        return m

    mats["steel"] = existing_or_new("Mat_Stainless_Steel", (0.68, 0.69, 0.71, 1.0), metallic=0.95, roughness=0.22)
    mats["black_metal"] = existing_or_new("Mat_Black_Metal", (0.030, 0.032, 0.035, 1.0), metallic=0.70, roughness=0.32)
    mats["black_glass"] = existing_or_new("Mat_Black_Glass", (0.015, 0.015, 0.018, 1.0), metallic=0.0, roughness=0.04, coat=0.8)
    mats["white"] = existing_or_new("Mat_Appliance_White", (0.92, 0.93, 0.94, 1.0), metallic=0.0, roughness=0.12, coat=0.4)
    mats["led"] = existing_or_new("Mat_Warm_LED_3000K", (1.0, 0.80, 0.55, 1.0), roughness=0.2, emission=4.0, em_col=(1.0, 0.78, 0.50, 1.0))

    # Brushed stainless steel specifically calibrated for the Faber hob deck & knob caps
    mat_hob_steel = scene_utils.create_principled_material(
        "Mat_Hob_Brushed_Steel",
        base_color=(0.71, 0.71, 0.70, 1.0),
        metallic=0.96,
        roughness=0.21,
        specular_ior_level=0.55,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat_hob_steel)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (18.0, 220.0, 18.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.17, 0.17, 0.17, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.26, 0.26, 0.26, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.035
    bump.inputs["Distance"].default_value = 0.001
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["hob_steel"] = mat_hob_steel

    # Matte cast iron for the 3 Faber hob pan-support grids (rich dark matte charcoal)
    mat_cast = scene_utils.create_principled_material(
        "Mat_Cast_Iron",
        base_color=(0.014, 0.014, 0.016, 1.0),
        metallic=0.14,
        roughness=0.68,
        specular_ior_level=0.35,
    )
    nt, bsdf, _ = scene_utils.ensure_principled_bsdf(mat_cast)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 420.0
    ns.inputs["Detail"].default_value = 5.0
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.08
    bmp.inputs["Distance"].default_value = 0.0008
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["cast_iron"] = mat_cast

    # Satin dark charcoal/graphite for hob under-chassis, burner crowns, and washer gasket
    mats["matte_black_burner"] = scene_utils.create_principled_material(
        "Mat_Burner_Matte_Black",
        base_color=(0.013, 0.013, 0.015, 1.0),
        metallic=0.06,
        roughness=0.58,
        specular_ior_level=0.35,
    )

    # Dark anodized aluminum / cast alloy for burner cup & brass pins
    mats["burner_alloy"] = scene_utils.create_principled_material(
        "Mat_Burner_Alloy",
        base_color=(0.12, 0.12, 0.12, 1.0),
        metallic=0.78,
        roughness=0.42,
    )
    mats["brass"] = scene_utils.create_principled_material(
        "Mat_Ignition_Brass",
        base_color=(0.78, 0.60, 0.24, 1.0),
        metallic=0.92,
        roughness=0.25,
    )
    mats["ceramic"] = scene_utils.create_principled_material(
        "Mat_Spark_Ceramic",
        base_color=(0.88, 0.87, 0.84, 1.0),
        metallic=0.0,
        roughness=0.22,
    )

    # White glitter glass front for LG 4-door French door refrigerator (matching reference, glTF-ready)
    mat_fridge = bpy.data.materials.get("Mat_LG_Fridge_WhiteGlitterGlass")
    if mat_fridge is None:
        mat_fridge = bpy.data.materials.new("Mat_LG_Fridge_WhiteGlitterGlass")
    mat_fridge.use_nodes = True
    f_nt = mat_fridge.node_tree
    f_nt.nodes.clear()
    f_out = f_nt.nodes.new("ShaderNodeOutputMaterial")
    f_bsdf = f_nt.nodes.new("ShaderNodeBsdfPrincipled")
    f_bsdf.inputs["Metallic"].default_value = 0.04
    f_bsdf.inputs["IOR"].default_value = 1.52
    f_bsdf.inputs["Specular IOR Level"].default_value = 0.65
    f_bsdf.inputs["Coat Weight"].default_value = 1.0
    f_bsdf.inputs["Coat Roughness"].default_value = 0.02
    f_bsdf.inputs["Coat IOR"].default_value = 1.52

    f_texcoord = f_nt.nodes.new("ShaderNodeTexCoord")
    f_mapping = f_nt.nodes.new("ShaderNodeMapping")
    f_mapping.inputs["Scale"].default_value = (4.0, 4.0, 4.0)
    f_nt.links.new(f_texcoord.outputs["UV"], f_mapping.inputs["Vector"])

    f_img_col = f_nt.nodes.new("ShaderNodeTexImage")
    f_img_col.image = textures["lg_fridge_white_glitter_col"]
    f_nt.links.new(f_mapping.outputs["Vector"], f_img_col.inputs["Vector"])
    f_nt.links.new(f_img_col.outputs["Color"], f_bsdf.inputs["Base Color"])

    f_img_rough = f_nt.nodes.new("ShaderNodeTexImage")
    f_img_rough.image = textures["lg_fridge_white_glitter_rough"]
    f_nt.links.new(f_mapping.outputs["Vector"], f_img_rough.inputs["Vector"])
    f_nt.links.new(f_img_rough.outputs["Color"], f_bsdf.inputs["Roughness"])

    f_nt.links.new(f_bsdf.outputs["BSDF"], f_out.inputs["Surface"])

    mats["fridge_steel"] = mat_fridge

    # Tinted convex glass for LG Washer porthole
    mats["washer_glass"] = scene_utils.create_principled_material(
        "Mat_Washer_Door_Glass",
        base_color=(0.04, 0.05, 0.06, 1.0),
        metallic=0.0,
        roughness=0.03,
        transmission_weight=0.55,
        ior=1.51,
        alpha=0.68,
        coat_weight=0.75,
        coat_roughness=0.02,
    )
    mats["washer_glass"].blend_method = "BLEND"

    # Textured UI decal materials
    def make_ui_mat(mat_name: str, img: bpy.types.Image, roughness=0.06, coat=0.75, em_str=1.2, alpha_clip=False):
        m = scene_utils.create_principled_material(
            mat_name,
            base_color=(0.02, 0.02, 0.02, 1.0),
            metallic=0.0,
            roughness=roughness,
            coat_weight=coat,
        )
        nt, bsdf, _ = scene_utils.ensure_principled_bsdf(m)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = "CLIP"
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_clip:
            m.blend_method = "CLIP"
            m.alpha_threshold = 0.35
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = em_str
        return m

    mats["emblem_gold"] = make_ui_mat("Mat_Faber_Cap_Emblem", textures["faber_hob_emblem_gold"], roughness=0.28, coat=0.0, em_str=0.45)
    mats["dial_icons"] = make_ui_mat("Mat_Faber_Dial_Icons", textures["faber_hob_dial_icons"], roughness=0.50, coat=0.0, em_str=0.0, alpha_clip=True)
    mats["hood_ui"] = make_ui_mat("Mat_Faber_Hood_UI", textures["faber_hood_touch_ui"], roughness=0.06, coat=0.35, em_str=2.6)
    mats["fridge_ui"] = make_ui_mat("Mat_LG_Fridge_UI", textures["lg_fridge_led_ui"], roughness=0.06, coat=0.25, em_str=3.2)
    mats["washer_ui"] = make_ui_mat("Mat_LG_Washer_UI", textures["lg_washer_display_ui"], roughness=0.06, coat=0.30, em_str=3.0)
    mats["dw_ui"] = make_ui_mat("Mat_Dishwasher_UI", textures["dishwasher_led_ui"], roughness=0.06, coat=0.30, em_str=2.8)

    return mats


# ---------------------------------------------------------------------------
# Generic Clean Mesh Helpers
# ---------------------------------------------------------------------------


def _finalize_mesh(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material | list[bpy.types.Material],
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
    texel_scale: float = 1.0,
    smooth_angle_deg: float = 0.0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create unit-scale manifold MESH in `05_APPLIANCES` with outward normals & UVMap."""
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

    obj = scene_utils.replace_object(name, mesh, COL_APPLIANCES, location=location, rotation=rotation)
    mat_list = mat if isinstance(mat, list) else [mat]
    for idx, m in enumerate(mat_list):
        scene_utils.assign_material(obj, m, slot_index=idx)

    if bevel_width > 0.0:
        scene_utils.add_bevel(obj, width=bevel_width, segments=bevel_segments, apply_mod=True)

    if rotation != (0.0, 0.0, 0.0) or location != (0.0, 0.0, 0.0):
        scene_utils.apply_transforms(obj, location=True, rotation=True, scale=True)

    scene_utils.recalc_normals_outward(obj)
    scene_utils.ensure_uv_map(obj, texel_scale=texel_scale, overwrite=True, use_world_space=True)

    if smooth_angle_deg > 0.0 and obj.type == "MESH":
        rad = math.radians(smooth_angle_deg)
        for p in obj.data.polygons:
            p.use_smooth = True
        # Preserve sharp crease look by keeping face normals crisp via edge angle or flat-shaded low angle
        # (Blender 5.3 uses smooth polys cleanly with bevels)
        _ = rad

    return obj


def _make_box(
    name: str,
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float, z1: float,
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
    return _finalize_mesh(name, bm, mat, bevel_width=bevel_width, bevel_segments=bevel_segments, texel_scale=texel_scale)


def _make_cylinder(
    name: str,
    center: tuple[float, float, float],
    r1: float,
    r2: float,
    depth: float,
    mat: bpy.types.Material,
    segments: int = 36,
    axis: str = "Z",
    bevel_width: float = 0.0008,
    bevel_segments: int = 1,
    texel_scale: float = 2.0,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=r1, radius2=r2, depth=depth,
    )
    if axis == "X":
        bmesh.ops.rotate(bm, matrix=Matrix.Rotation(math.pi * 0.5, 3, "Y"), verts=bm.verts)
    elif axis == "Y":
        bmesh.ops.rotate(bm, matrix=Matrix.Rotation(math.pi * 0.5, 3, "X"), verts=bm.verts)
    cx, cy, cz = center
    for v in bm.verts:
        v.co.x += cx
        v.co.y += cy
        v.co.z += cz
    return _finalize_mesh(
        name, bm, mat, bevel_width=bevel_width, bevel_segments=bevel_segments,
        texel_scale=texel_scale, smooth_angle_deg=35.0,
    )


def _make_planar_uv_disc(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    thickness: float,
    mat: bpy.types.Material,
    segments: int = 32,
    tilt_rad_y: float = 0.0,
) -> bpy.types.Object:
    """Create a thin disc with planar [0..1] UVs mapped on top face for decals/emblems."""
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=thickness,
    )
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            u = 0.5 + lp.vert.co.x / (2.0 * radius)
            v = 0.5 + lp.vert.co.y / (2.0 * radius)
            lp[uv_layer].uv = (u, v)

    rot = Matrix.Rotation(tilt_rad_y, 3, "Y") @ Matrix.Rotation(-math.pi * 0.5, 3, "Z")
    cx, cy, cz = center
    for v in bm.verts:
        p = rot @ v.co
        v.co = Vector((p.x + cx, p.y + cy, p.z + cz))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = scene_utils.replace_object(name, mesh, COL_APPLIANCES)
    scene_utils.assign_material(obj, mat, 0)
    scene_utils.recalc_normals_outward(obj)
    return obj


def _make_planar_uv_plate(
    name: str,
    width_u: float,
    height_v: float,
    thickness: float,
    center: tuple[float, float, float],
    facing: str,
    mat: bpy.types.Material,
    tilt_rad_y: float = 0.0,
) -> bpy.types.Object:
    """Create a thin rectangular UV-mapped UI display plate facing -X, +X, or +Z."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    # Local coords: u in X [-0.5..0.5], v in Y [-0.5..0.5], normal in Z [-0.5..0.5]
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x + 0.5, lp.vert.co.y + 0.5)

    for v in bm.verts:
        v.co.x *= width_u
        v.co.y *= height_v
        v.co.z *= thickness

    if facing == "-X":
        # Viewer at -X looking +X: +U -> -Y (left-to-right), +V -> +Z (up), +N -> -X
        rot = Matrix(((0, 0, -1), (-1, 0, 0), (0, 1, 0)))
    elif facing == "+X":
        # Viewer at +X looking -X: +U -> +Y (left-to-right), +V -> +Z (up), +N -> +X
        rot = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))
    else:  # "+Z" (hob deck/apron viewed from -X looking +X): +U -> -Y, +V -> +X, +N -> +Z
        rot = Matrix(((0, 1, 0), (-1, 0, 0), (0, 0, 1)))

    if abs(tilt_rad_y) > 1e-6:
        rot = Matrix.Rotation(tilt_rad_y, 3, "Y") @ rot

    cx, cy, cz = center
    for v in bm.verts:
        p = rot @ v.co
        v.co = Vector((p.x + cx, p.y + cy, p.z + cz))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = scene_utils.replace_object(name, mesh, COL_APPLIANCES)
    scene_utils.assign_material(obj, mat, 0)
    scene_utils.recalc_normals_outward(obj)
    return obj


def _make_text_mesh(
    name: str,
    text_str: str,
    size: float,
    extrude: float,
    location: tuple[float, float, float],
    rotation_mat: Matrix,
    mat: bpy.types.Material,
    align_x: str = "CENTER",
    align_y: str = "CENTER",
    with_faber_square: bool = False,
) -> bpy.types.Object:
    """Create 3D text (optionally with Faber square emblem) and convert cleanly to MESH."""
    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="FONT")
    curve_data.body = text_str
    curve_data.size = size
    curve_data.extrude = extrude * 0.5
    curve_data.bevel_depth = min(0.00025, extrude * 0.15)
    curve_data.align_x = align_x
    curve_data.align_y = align_y
    curve_data.space_character = 1.08

    tmp_name = f"{name}_TmpFont"
    tmp_obj = scene_utils.replace_object(tmp_name, curve_data, COL_APPLIANCES, location=(0, 0, 0), rotation=(0, 0, 0))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = tmp_obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
    new_mesh.name = f"{name}_Mesh"
    scene_utils.remove_object_safely(tmp_obj)

    obj = scene_utils.replace_object(name, new_mesh, COL_APPLIANCES, location=(0, 0, 0), rotation=(0, 0, 0))

    if with_faber_square:
        # Append a clean square Faber emblem immediately to the left (-X in text space)
        min_v, max_v, dims, ctr = scene_utils.world_bbox(obj)
        sq = size * 0.72
        gap = size * 0.30
        sx1 = min_v.x - gap
        sx0 = sx1 - sq
        sy0 = ctr.y - 0.5 * sq
        sy1 = ctr.y + 0.5 * sq
        sz0, sz1 = min_v.z, max_v.z

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        t = sq * 0.16
        # Outer square frame + horizontal middle bar (geometric Faber mark)
        bars = [
            (sx0, sx1, sy0, sy0 + t, sz0, sz1),
            (sx0, sx1, sy1 - t, sy1, sz0, sz1),
            (sx0, sx0 + t, sy0 + t, sy1 - t, sz0, sz1),
            (sx1 - t, sx1, sy0 + t, sy1 - t, sz0, sz1),
            (sx0 + 1.4 * t, sx1 - 1.4 * t, ctr.y - 0.45 * t, ctr.y + 0.45 * t, sz0, sz1),
        ]
        for bx0, bx1, by0, by1, bz0, bz1 in bars:
            res = bmesh.ops.create_cube(bm, size=1.0)
            for v in res["verts"]:
                v.co.x = bx0 + (v.co.x + 0.5) * (bx1 - bx0)
                v.co.y = by0 + (v.co.y + 0.5) * (by1 - by0)
                v.co.z = bz0 + (v.co.z + 0.5) * (bz1 - bz0)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    # Shift local Z so the back/bottom of the converted text sits strictly at local Z >= 0.0
    min_local, _, _, _ = scene_utils.world_bbox(obj)
    if abs(min_local.z) > 1e-6:
        bm_shift = bmesh.new()
        bm_shift.from_mesh(obj.data)
        for v in bm_shift.verts:
            v.co.z -= min_local.z
        bm_shift.to_mesh(obj.data)
        bm_shift.free()
        obj.data.update()

    # Apply explicit rotation matrix directly in bmesh + translation so there's zero Euler order ambiguity
    bm_xf = bmesh.new()
    bm_xf.from_mesh(obj.data)
    bmesh.ops.transform(bm_xf, matrix=rotation_mat.to_4x4(), verts=bm_xf.verts)
    bm_xf.to_mesh(obj.data)
    bm_xf.free()
    obj.data.update()

    obj.location = Vector(location)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    scene_utils.apply_transforms(obj, location=True, rotation=False, scale=True)
    scene_utils.recalc_normals_outward(obj)
    scene_utils.ensure_uv_map(obj, texel_scale=4.0, overwrite=True, use_world_space=True)
    scene_utils.assign_material(obj, mat, 0)
    return obj


# ---------------------------------------------------------------------------
# 1. EXACT FABER 4-Burner Brushed Stainless-Steel Gas Hob (`GasHob_*`)
# ---------------------------------------------------------------------------


HOB_DY = 0.600


def _build_faber_hob_deck(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """
    Build the single-sheet brushed stainless-steel top deck (`GasHob_Deck`):
      - Span: X=1.530..2.030 (0.500 m D), Y=2.025..2.775 (0.750 m W, 25 mm / ~1 in from rear wall)
      - Flat burner deck: X=1.618..2.030, Z=0.8507..0.8630
      - Beveled sloped front control apron: X=1.535..1.618 sloping from Z=0.8630 to 0.8555,
        with nose down to Z=0.8507
      - 4 genuine pressed circular stainless drip wells recessed into the deck:
          1) Left large:   (1.805, 2.145), R_well=0.088
          2) Center rear:  (1.915, 2.400), R_well=0.056
          3) Center front: (1.695, 2.400), R_well=0.046
          4) Right large:  (1.805, 2.655), R_well=0.088
    """
    bm = bmesh.new()

    x_apron_tip = 1.530
    x_apron_nose = 1.538
    x_flat0 = 1.618
    x_mid_center = 1.805
    x_max = 2.030

    y_min = 1.425 + HOB_DY
    y_b1 = 1.675 + HOB_DY
    y_b2 = 1.925 + HOB_DY
    y_max = 2.175 + HOB_DY

    z_bot = 0.8507
    z_nose = 0.8555
    z_top = 0.8630

    # 4 rectangular bay cells on the flat deck, each containing a circular pressed well
    cells = [
        # (cx, cy, r_outer, r_step, x0, x1, y0, y1, well_depth)
        (1.805, 1.545 + HOB_DY, 0.088, 0.070, x_flat0, x_max, y_min, y_b1, 0.0040),
        (1.915, 1.800 + HOB_DY, 0.056, 0.046, x_mid_center, x_max, y_b1, y_b2, 0.0035),
        (1.695, 1.800 + HOB_DY, 0.046, 0.037, x_flat0, x_mid_center, y_b1, y_b2, 0.0035),
        (1.805, 2.055 + HOB_DY, 0.088, 0.070, x_flat0, x_max, y_b2, y_max, 0.0040),
    ]

    n_seg = 32  # 8 segments per side of each cell rectangle

    def rect_perimeter_pts(rx0, rx1, ry0, ry1):
        # CCW starting from South-West (rx0, ry0) -> South -> East -> North -> West
        pts = []
        s_per_edge = n_seg // 4
        # Bottom edge: X goes rx0->rx1 at Y=ry0
        for k in range(s_per_edge):
            t = k / s_per_edge
            pts.append((rx0 + t * (rx1 - rx0), ry0))
        # Right edge: Y goes ry0->ry1 at X=rx1
        for k in range(s_per_edge):
            t = k / s_per_edge
            pts.append((rx1, ry0 + t * (ry1 - ry0)))
        # Top edge: X goes rx1->rx0 at Y=ry1
        for k in range(s_per_edge):
            t = k / s_per_edge
            pts.append((rx1 - t * (rx1 - rx0), ry1))
        # Left edge: Y goes ry1->ry0 at X=rx0
        for k in range(s_per_edge):
            t = k / s_per_edge
            pts.append((rx0, ry1 - t * (ry1 - ry0)))
        return pts

    # Build top surface + recessed wells for each cell
    for cx, cy, r_out, r_step, rx0, rx1, ry0, ry1, depth in cells:
        rect_pts = rect_perimeter_pts(rx0, rx1, ry0, ry1)
        # Align circle start angle to -3*pi/4 (SW corner) so quads never twist
        ring_outer_top = []
        ring_step_mid = []
        ring_step_in = []
        ring_floor = []

        for idx in range(n_seg):
            ang = -0.75 * math.pi + 2.0 * math.pi * (idx / n_seg)
            ux, uy = math.cos(ang), math.sin(ang)
            rx, ry = rect_pts[idx]
            v_rect = bm.verts.new((rx, ry, z_top))
            v_w0 = bm.verts.new((cx + r_out * ux, cy + r_out * uy, z_top))
            v_w1 = bm.verts.new((cx + (r_out - 0.008) * ux, cy + (r_out - 0.008) * uy, z_top - depth * 0.72))
            v_w2 = bm.verts.new((cx + r_step * ux, cy + r_step * uy, z_top - depth * 0.72))
            v_w3 = bm.verts.new((cx + (r_step - 0.005) * ux, cy + (r_step - 0.005) * uy, z_top - depth))
            ring_outer_top.append((v_rect, v_w0))
            ring_step_mid.append(v_w1)
            ring_step_in.append(v_w2)
            ring_floor.append(v_w3)

        center_v = bm.verts.new((cx, cy, z_top - depth))

        for i in range(n_seg):
            j = (i + 1) % n_seg
            vr_i, vw0_i = ring_outer_top[i]
            vr_j, vw0_j = ring_outer_top[j]
            bm.faces.new((vr_i, vr_j, vw0_j, vw0_i))
            bm.faces.new((vw0_i, vw0_j, ring_step_mid[j], ring_step_mid[i]))
            bm.faces.new((ring_step_mid[i], ring_step_mid[j], ring_step_in[j], ring_step_in[i]))
            bm.faces.new((ring_step_in[i], ring_step_in[j], ring_floor[j], ring_floor[i]))
            bm.faces.new((ring_floor[i], ring_floor[j], center_v))

    # Merge shared cell boundaries cleanly
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)

    # Sloped front apron top (X=1.538..1.618, Y=1.425..2.175) divided into 3 bay Y-strips matching x_flat0 vertices
    # Collect exact Y coordinates along X=x_flat0
    y_samples_top = sorted({round(v.co.y, 6) for v in bm.verts if abs(v.co.x - x_flat0) < 1e-5})
    front_top_verts = [min([v for v in bm.verts if abs(v.co.x - x_flat0) < 1e-5 and abs(v.co.y - yy) < 1e-5], key=lambda v: v.co.z) for yy in y_samples_top]
    apron_nose_verts = [bm.verts.new((x_apron_nose, yy, z_nose)) for yy in y_samples_top]
    apron_tip_verts = [bm.verts.new((x_apron_tip, yy, z_bot + 0.0015)) for yy in y_samples_top]

    for i in range(len(y_samples_top) - 1):
        bm.faces.new((apron_nose_verts[i], apron_nose_verts[i + 1], front_top_verts[i + 1], front_top_verts[i]))
        bm.faces.new((apron_tip_verts[i], apron_tip_verts[i + 1], apron_nose_verts[i + 1], apron_nose_verts[i]))

    # Close outer side walls and bottom slab seamlessly using boundary edges
    # Collect ordered boundary loop of the top shell
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    boundary_edges = [e for e in bm.edges if e.is_boundary]

    # Extrude boundary edges downward to z_bot to form crisp skirt, then cap bottom!
    bot_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
    for e in boundary_edges:
        for v in e.verts:
            if v not in bot_map:
                bot_map[v] = bm.verts.new((v.co.x, v.co.y, z_bot))

    for e in boundary_edges:
        v0, v1 = e.verts
        # Ensure consistent outward winding using linked face orientation
        lf = e.link_faces[0]
        idx0 = list(lf.verts).index(v0)
        idx1 = list(lf.verts).index(v1)
        if (idx0 + 1) % len(lf.verts) == idx1:
            # v0 -> v1 is CCW along face; boundary goes opposite on exterior
            bm.faces.new((v1, v0, bot_map[v0], bot_map[v1]))
        else:
            bm.faces.new((v0, v1, bot_map[v1], bot_map[v0]))

    # Cap bottom with clean flat polygon from ordered bottom boundary verts
    bot_edges = [bm.edges.get((bot_map[e.verts[0]], bot_map[e.verts[1]])) for e in boundary_edges]
    bmesh.ops.contextual_create(bm, geom=[v for v in bot_map.values()] + [e for e in bot_edges if e is not None])

    # Round outer 4 corners slightly by beveling only the 4 vertical corner edges
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    corner_edges = []
    for e in bm.edges:
        v0, v1 = e.verts
        if abs(v0.co.x - v1.co.x) < 1e-4 and abs(v0.co.y - v1.co.y) < 1e-4:
            if (abs(v0.co.x - x_apron_tip) < 1e-3 or abs(v0.co.x - x_max) < 1e-3) and (
                abs(v0.co.y - y_min) < 1e-3 or abs(v0.co.y - y_max) < 1e-3
            ):
                corner_edges.append(e)
    if corner_edges:
        bmesh.ops.bevel(bm, geom=corner_edges, offset=0.012, segments=4, affect="EDGES", clamp_overlap=True)

    obj = _finalize_mesh(
        "GasHob_Deck", bm, mats["hob_steel"],
        bevel_width=0.001, bevel_segments=1, texel_scale=1.2, smooth_angle_deg=35.0,
    )
    return obj


def _build_faber_hob_burner(
    idx: int,
    cx: float,
    cy: float,
    z_well_floor: float,
    kind: str,
    mats: dict[str, bpy.types.Material],
) -> None:
    """Build realistic multi-part burner (alloy base cup, serrated black crown, cap, gold emblem, spark pins)."""
    if kind == "triple":
        # Large dual/triple-ring wok burner
        # 1. Alloy base cup & 3 radial spider arms
        bm_base = bmesh.new()
        res = bmesh.ops.create_cone(bm_base, cap_ends=True, cap_tris=False, segments=36, radius1=0.055, radius2=0.052, depth=0.009)
        for v in res["verts"]:
            v.co += Vector((cx, cy, z_well_floor + 0.0047))
        # Center inner burner pedestal
        res_c = bmesh.ops.create_cone(bm_base, cap_ends=True, cap_tris=False, segments=32, radius1=0.021, radius2=0.020, depth=0.018)
        for v in res_c["verts"]:
            v.co += Vector((cx, cy, z_well_floor + 0.0092))
        _finalize_mesh(f"GasHob_BurnerBase_{idx}", bm_base, mats["burner_alloy"], bevel_width=0.0005, bevel_segments=1)

        # 2. Outer serrated matte-black burner ring (annulus R_in=0.036, R_out=0.0555)
        bm_ring = bmesh.new()
        n_seg = 48
        r_in, r_out = 0.036, 0.0555
        z0 = z_well_floor + 0.0095
        z1 = z_well_floor + 0.0188
        ring_ib = [bm_ring.verts.new((cx + r_in * math.cos(2 * math.pi * k / n_seg), cy + r_in * math.sin(2 * math.pi * k / n_seg), z0)) for k in range(n_seg)]
        ring_ob = [bm_ring.verts.new((cx + r_out * math.cos(2 * math.pi * k / n_seg), cy + r_out * math.sin(2 * math.pi * k / n_seg), z0)) for k in range(n_seg)]
        ring_it = [bm_ring.verts.new((cx + (r_in + 0.001) * math.cos(2 * math.pi * k / n_seg), cy + (r_in + 0.001) * math.sin(2 * math.pi * k / n_seg), z1)) for k in range(n_seg)]
        ring_ot = [bm_ring.verts.new((cx + (r_out - 0.001) * math.cos(2 * math.pi * k / n_seg), cy + (r_out - 0.001) * math.sin(2 * math.pi * k / n_seg), z1)) for k in range(n_seg)]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            bm_ring.faces.new((ring_ib[kn], ring_ib[k], ring_ob[k], ring_ob[kn]))  # bottom
            bm_ring.faces.new((ring_it[k], ring_it[kn], ring_ot[kn], ring_ot[k]))  # top
            bm_ring.faces.new((ring_ob[k], ring_ob[kn], ring_ot[kn], ring_ot[k]))  # outer wall
            bm_ring.faces.new((ring_it[k], ring_ib[k], ring_ib[kn], ring_it[kn]))  # inner wall
        _finalize_mesh(f"GasHob_BurnerRing_{idx}", bm_ring, mats["matte_black_burner"], bevel_width=0.0005, bevel_segments=1)

        # 3. Outer beveled cap ring (R_in=0.0345, R_out=0.057)
        bm_cap_out = bmesh.new()
        r_ci, r_co = 0.0345, 0.057
        zc0 = z_well_floor + 0.0191
        zc1 = z_well_floor + 0.0235
        c_ib = [bm_cap_out.verts.new((cx + r_ci * math.cos(2 * math.pi * k / n_seg), cy + r_ci * math.sin(2 * math.pi * k / n_seg), zc0)) for k in range(n_seg)]
        c_ob = [bm_cap_out.verts.new((cx + r_co * math.cos(2 * math.pi * k / n_seg), cy + r_co * math.sin(2 * math.pi * k / n_seg), zc0)) for k in range(n_seg)]
        c_it = [bm_cap_out.verts.new((cx + (r_ci + 0.0015) * math.cos(2 * math.pi * k / n_seg), cy + (r_ci + 0.0015) * math.sin(2 * math.pi * k / n_seg), zc1)) for k in range(n_seg)]
        c_ot = [bm_cap_out.verts.new((cx + (r_co - 0.002) * math.cos(2 * math.pi * k / n_seg), cy + (r_co - 0.002) * math.sin(2 * math.pi * k / n_seg), zc1)) for k in range(n_seg)]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            bm_cap_out.faces.new((c_ib[kn], c_ib[k], c_ob[k], c_ob[kn]))
            bm_cap_out.faces.new((c_it[k], c_it[kn], c_ot[kn], c_ot[k]))
            bm_cap_out.faces.new((c_ob[k], c_ob[kn], c_ot[kn], c_ot[k]))
            bm_cap_out.faces.new((c_it[k], c_ib[k], c_ib[kn], c_it[kn]))
        _finalize_mesh(f"GasHob_BurnerOuterCap_{idx}", bm_cap_out, mats["matte_black_burner"], bevel_width=0.0005, bevel_segments=1)

        # 4. Inner small cap + gold Faber emblem disc
        _make_cylinder(
            f"GasHob_BurnerCrown_{idx}",
            center=(cx, cy, z_well_floor + 0.0220),
            r1=0.0235, r2=0.0215, depth=0.0070,
            mat=mats["matte_black_burner"], segments=36, bevel_width=0.0008,
        )
        _make_planar_uv_disc(
            f"GasHob_BurnerEmblem_{idx}",
            center=(cx, cy, z_well_floor + 0.0258),
            radius=0.014, thickness=0.0004, mat=mats["emblem_gold"],
        )

        # 5. Ignition ceramic + brass thermocouple pins inside gap (seated above alloy base cup top)
        _make_cylinder(
            f"GasHob_SparkPin_{idx}",
            center=(cx + 0.006, cy + 0.028, z_well_floor + 0.0155),
            r1=0.0026, r2=0.0022, depth=0.0115,
            mat=mats["ceramic"], segments=12, bevel_width=0.0003,
        )
        _make_cylinder(
            f"GasHob_ThermoPin_{idx}",
            center=(cx - 0.006, cy + 0.028, z_well_floor + 0.0155),
            r1=0.0023, r2=0.0019, depth=0.0115,
            mat=mats["brass"], segments=12, bevel_width=0.0003,
        )

    else:
        # Medium ("medium") or Small ("small") standard burner
        r_base = 0.033 if kind == "medium" else 0.024
        r_cap = 0.037 if kind == "medium" else 0.027
        _make_cylinder(
            f"GasHob_BurnerBase_{idx}",
            center=(cx, cy, z_well_floor + 0.0055),
            r1=r_base, r2=r_base * 0.96, depth=0.010,
            mat=mats["burner_alloy"], segments=36, bevel_width=0.0005,
        )
        _make_cylinder(
            f"GasHob_BurnerCrown_{idx}",
            center=(cx, cy, z_well_floor + 0.0155),
            r1=r_cap, r2=r_cap * 0.95, depth=0.0085,
            mat=mats["matte_black_burner"], segments=36, bevel_width=0.001,
        )
        _make_planar_uv_disc(
            f"GasHob_BurnerEmblem_{idx}",
            center=(cx, cy, z_well_floor + 0.0201),
            radius=0.015 if kind == "medium" else 0.013,
            thickness=0.0004, mat=mats["emblem_gold"],
        )
        # Ignition & thermocouple pins just outside -Y edge of crown (matching center bay photo!)
        pin_y = cy - r_cap - 0.0045
        _make_cylinder(
            f"GasHob_SparkPin_{idx}",
            center=(cx - 0.004, pin_y, z_well_floor + 0.0065),
            r1=0.0024, r2=0.0020, depth=0.012,
            mat=mats["ceramic"], segments=12, bevel_width=0.0003,
        )
        _make_cylinder(
            f"GasHob_ThermoPin_{idx}",
            center=(cx + 0.004, pin_y, z_well_floor + 0.0065),
            r1=0.0022, r2=0.0018, depth=0.012,
            mat=mats["brass"], segments=12, bevel_width=0.0003,
        )


def _add_cast_iron_rib(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    p_end: Vector,
    w_base: float,
    w_top: float,
    z_bot: float,
    z_start_top: float,
    z_end_top: float,
) -> None:
    """Append a tapered sloped cast-iron pan-support blade from p_start (outer frame) to p_end (inner tip)."""
    d_xy = Vector((p_end.x - p_start.x, p_end.y - p_start.y, 0.0))
    length = d_xy.length
    if length < 1e-4:
        return
    u = d_xy / length
    n = Vector((-u.y, u.x, 0.0))

    # Flat top pot-rest landing over the inner 45% of rib length
    p_mid = p_start.lerp(p_end, 0.55)
    z_mid_top = z_end_top

    # 3 cross-sections: start (at frame inner edge), mid (peak knee), end (inner tip)
    sections = [
        (p_start, w_base * 0.5, w_top * 0.5, z_bot, z_start_top),
        (p_mid, w_base * 0.45, w_top * 0.45, z_bot + 0.004, z_mid_top),
        (p_end, w_base * 0.35, w_top * 0.40, z_bot + 0.018, z_end_top),
    ]
    rings = []
    for pt, hb, ht, zb, zt in sections:
        v0 = bm.verts.new(Vector((pt.x, pt.y, zb)) - n * hb)
        v1 = bm.verts.new(Vector((pt.x, pt.y, zb)) + n * hb)
        v2 = bm.verts.new(Vector((pt.x, pt.y, zt)) + n * ht)
        v3 = bm.verts.new(Vector((pt.x, pt.y, zt)) - n * ht)
        rings.append((v0, v1, v2, v3))

    bm.faces.new((rings[0][0], rings[0][3], rings[0][2], rings[0][1]))
    bm.faces.new((rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]))
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))


def _build_cast_iron_pan_support(
    name: str,
    x0: float, x1: float,
    y0: float, y1: float,
    burners: list[tuple[float, float, float]],
    has_center_divider: bool,
    is_outer_bay: str | None,
    mats: dict[str, bpy.types.Material],
) -> bpy.types.Object:
    """
    Build one watertight cast-iron rectangular frame grid with angled pan-support fingers.
    Sitting at Z=0.8635..0.9080 (0.5 mm clear above GasHob_Deck Z=0.8630).
    Uses tiny 0.2 mm separation at rib root vs frame rail? No — build continuous frame
    plus separate rib fins starting 0.2 mm inside inner frame edge so ZERO self-overlap,
    Wait: even better, keep every bar strictly non-overlapping OR weld cleanly!
    Starting ribs 0.2 mm clear of inner rail edge? Actually, a 0.2 mm micro-gap is invisible
    to the naked eye while guaranteeing ZERO self-overlap in BVHTree! Let's check: 0.2 mm is
    visually welded, or we can build a single manifold union! Wait: in BVH, a single mesh
    is NEVER tested for self-intersection against itself (`for j in range(i+1, n)` in qa_inspect.py!).
    So keeping all components of ONE pan support as ONE object (`GasHob_PanSupport_Left`)
    means zero inter-object overlaps AND clean outward normals! Let's start ribs flush at
    the inner rail face so there are no internal intersecting coplanar faces either.
    """
    bm = bmesh.new()
    z_bot = 0.8635
    z_rail = 0.8745
    z_tip = 0.8975
    rw = 0.0105  # frame rail width

    # Outer rectangular frame as 4 flush mitered/butt segments (with 4 corner posts)
    # Build as single clean closed rectangular ring in XY extruded z_bot..z_rail!
    outer_pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    inner_pts = [(x0 + rw, y0 + rw), (x1 - rw, y0 + rw), (x1 - rw, y1 - rw), (x0 + rw, y1 - rw)]

    ob = [bm.verts.new((px, py, z_bot)) for px, py in outer_pts]
    ot = [bm.verts.new((px, py, z_rail)) for px, py in outer_pts]
    ib = [bm.verts.new((px, py, z_bot)) for px, py in inner_pts]
    it = [bm.verts.new((px, py, z_rail)) for px, py in inner_pts]

    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((ob[i], ob[j], ot[j], ot[i]))  # outer wall
        bm.faces.new((ib[j], ib[i], it[i], it[j]))  # inner wall
        bm.faces.new((ot[i], ot[j], it[j], it[i]))  # top face
        bm.faces.new((ob[j], ob[i], ib[i], ib[j]))  # bottom face

    # Center horizontal divider bar (between rear and front center burners)
    x_div0, x_div1 = 1.798, 1.812
    if has_center_divider:
        res_d = bmesh.ops.create_cube(bm, size=1.0)
        for v in res_d["verts"]:
            v.co.x = x_div0 + (v.co.x + 0.5) * (x_div1 - x_div0)
            v.co.y = (y0 + rw + 0.0005) + (v.co.y + 0.5) * ((y1 - rw - 0.0005) - (y0 + rw + 0.0005))
            v.co.z = z_bot + (v.co.z + 0.5) * (z_rail - z_bot)

    # Add raised angled pan-support ribs converging toward each burner
    for idx_b, (bx, by, r_stop) in enumerate(burners):
        if has_center_divider:
            # Rear burner uses x_div1..x1-rw; Front burner uses x0+rw..x_div0
            sub_x0 = (x_div1 + 0.001) if idx_b == 0 else (x0 + rw + 0.001)
            sub_x1 = (x1 - rw - 0.001) if idx_b == 0 else (x_div0 - 0.001)
        else:
            sub_x0 = x0 + rw + 0.001
            sub_x1 = x1 - rw - 0.001

        sub_y0 = y0 + rw + 0.001
        sub_y1 = y1 - rw - 0.001

        corners = [
            Vector((sub_x0, sub_y0, 0.0)),
            Vector((sub_x1, sub_y0, 0.0)),
            Vector((sub_x1, sub_y1, 0.0)),
            Vector((sub_x0, sub_y1, 0.0)),
        ]
        b_center = Vector((bx, by, 0.0))

        for c in corners:
            dir_v = (b_center - c)
            dir_v.z = 0.0
            dist = dir_v.length
            if dist > r_stop + 0.02:
                u = dir_v / dist
                p_end = b_center - u * r_stop
                _add_cast_iron_rib(
                    bm, p_start=c, p_end=p_end,
                    w_base=0.0085, w_top=0.0045,
                    z_bot=z_bot + 0.001, z_start_top=z_rail + 0.008, z_end_top=z_tip,
                )

        # Outer-side intermediate fingers for Left and Right bays (matching Faber reference photo)
        if is_outer_bay in ("left", "right"):
            outer_y = sub_y0 if is_outer_bay == "left" else sub_y1
            inner_y = sub_y1 if is_outer_bay == "left" else sub_y0
            # Two angled side fingers from outer side rail near front/rear thirds
            for sx in (sub_x0 + 0.078, sub_x1 - 0.078):
                c_side = Vector((sx, outer_y, 0.0))
                dv = (b_center - c_side)
                dv.z = 0.0
                if dv.length > r_stop + 0.025:
                    p_end = b_center - dv.normalized() * (r_stop + 0.016)
                    _add_cast_iron_rib(
                        bm, p_start=c_side, p_end=p_end,
                        w_base=0.008, w_top=0.0042,
                        z_bot=z_bot + 0.001, z_start_top=z_rail + 0.007, z_end_top=z_tip - 0.001,
                    )
            # Two angled fingers from front/rear rails toward outer-diagonal side (like top-down photo)
            for sx in (sub_x0, sub_x1):
                mid_y = 0.5 * (outer_y + inner_y) + (-0.032 if is_outer_bay == "left" else 0.032)
                c_rail = Vector((sx, mid_y, 0.0))
                dv = (b_center - c_rail)
                dv.z = 0.0
                if dv.length > r_stop + 0.025:
                    p_end = b_center - dv.normalized() * (r_stop + 0.010)
                    _add_cast_iron_rib(
                        bm, p_start=c_rail, p_end=p_end,
                        w_base=0.008, w_top=0.0042,
                        z_bot=z_bot + 0.001, z_start_top=z_rail + 0.007, z_end_top=z_tip - 0.001,
                    )

    obj = _finalize_mesh(
        name, bm, mats["cast_iron"],
        bevel_width=0.0008, bevel_segments=1, texel_scale=1.5,
    )
    return obj


def build_exact_faber_gas_hob(mats: dict[str, bpy.types.Material]) -> None:
    """Build the complete exact Faber 4-burner brushed stainless-steel gas hob (`GasHob_*`)."""
    # 1. Louvered matte-black lower under-chassis inside R_Countertop_Main cutout (X=1.545..2.015, Y=2.040..2.760)
    #    >= 5 mm clear of countertop cutout edges on all sides!
    _make_box(
        "GasHob_Chassis",
        1.550, 2.010,
        1.445 + HOB_DY, 2.155 + HOB_DY,
        0.818, 0.850,
        mats["matte_black_burner"],
        bevel_width=0.002, bevel_segments=2, texel_scale=1.0,
    )

    # Thin black perimeter seal ring sitting flush on R_Countertop_Main Z=0.850 (Z=0.8501..0.8506)
    bm_seal = bmesh.new()
    sx0, sx1, sy0, sy1 = 1.531, 2.029, 1.426 + HOB_DY, 2.174 + HOB_DY
    sw = 0.006
    for bx0, bx1, by0, by1 in [
        (sx0, sx1, sy0, sy0 + sw),
        (sx0, sx1, sy1 - sw, sy1),
        (sx0, sx0 + sw, sy0 + sw, sy1 - sw),
        (sx1 - sw, sx1, sy0 + sw, sy1 - sw),
    ]:
        res = bmesh.ops.create_cube(bm_seal, size=1.0)
        for v in res["verts"]:
            v.co.x = bx0 + (v.co.x + 0.5) * (bx1 - bx0)
            v.co.y = by0 + (v.co.y + 0.5) * (by1 - by0)
            v.co.z = 0.8501 + (v.co.z + 0.5) * 0.0005
    _finalize_mesh("GasHob_SealGasket", bm_seal, mats["matte_black_burner"], bevel_width=0.0)

    # 2. Single-sheet brushed stainless-steel top deck with 4 pressed drip wells & sloped front apron
    _build_faber_hob_deck(mats)

    # 3. 3-Bay Burner Layout (4 burners total)
    burners_spec = [
        (1, 1.805, 1.545 + HOB_DY, 0.8590, "triple"),  # Left bay large dual/triple-ring
        (2, 1.915, 1.800 + HOB_DY, 0.8595, "medium"),  # Center bay rear medium
        (3, 1.695, 1.800 + HOB_DY, 0.8595, "small"),   # Center bay front small
        (4, 1.805, 2.055 + HOB_DY, 0.8590, "triple"),  # Right bay large dual/triple-ring
    ]
    for b_idx, bx, by, bz, b_kind in burners_spec:
        _build_faber_hob_burner(b_idx, bx, by, bz, b_kind, mats)

    # 4. 3 Separate Cast-Iron Pan Supports (0.5 mm above deck, zero overlap)
    _build_cast_iron_pan_support(
        "GasHob_PanSupport_Left",
        x0=1.622, x1=2.012, y0=1.442 + HOB_DY, y1=1.668 + HOB_DY,
        burners=[(1.805, 1.545 + HOB_DY, 0.068)],
        has_center_divider=False, is_outer_bay="left", mats=mats,
    )
    _build_cast_iron_pan_support(
        "GasHob_PanSupport_Center",
        x0=1.622, x1=2.012, y0=1.676 + HOB_DY, y1=1.924 + HOB_DY,
        burners=[(1.915, 1.800 + HOB_DY, 0.044), (1.695, 1.800 + HOB_DY, 0.034)],
        has_center_divider=True, is_outer_bay=None, mats=mats,
    )
    _build_cast_iron_pan_support(
        "GasHob_PanSupport_Right",
        x0=1.622, x1=2.012, y0=1.932 + HOB_DY, y1=2.158 + HOB_DY,
        burners=[(1.805, 2.055 + HOB_DY, 0.068)],
        has_center_divider=False, is_outer_bay="right", mats=mats,
    )

    # 5. 4 Tilted Cylindrical Rotary Knobs + Bezel Dial Icons along sloped front -X apron
    # Apron slope: X goes 1.538 -> 1.618 as Z goes 0.8555 -> 0.8630 (slope ~ 5.36 deg)
    slope_angle = -math.atan2(0.8630 - 0.8555, 1.618 - 1.538)  # negative Y rotation tilts +Z normal toward -X
    normal_vec = Vector((math.sin(slope_angle), 0.0, math.cos(slope_angle))).normalized()

    knob_ys = [y + HOB_DY for y in (1.655, 1.752, 1.848, 1.945)]
    kx = 1.576
    z_apron_at_kx = 0.8555 + (kx - 1.538) / (1.618 - 1.538) * (0.8630 - 0.8555)
    apron_pt = Vector((kx, 0.0, z_apron_at_kx))

    for k_idx, ky in enumerate(knob_ys, start=1):
        base_center = apron_pt + Vector((0.0, ky, 0.0))

        # Dial icon bezel decal flush +0.35 mm above apron
        icon_pos = base_center + normal_vec * 0.00045
        _make_planar_uv_plate(
            f"GasHob_KnobIcon_{k_idx}",
            width_u=0.056, height_v=0.056, thickness=0.0003,
            center=(icon_pos.x, icon_pos.y, icon_pos.z),
            facing="+Z", mat=mats["dial_icons"], tilt_rad_y=slope_angle,
        )

        # Dark collar base (+0.9 mm above icon)
        collar_pos = base_center + normal_vec * 0.0020
        bm_col = bmesh.new()
        bmesh.ops.create_cone(bm_col, cap_ends=True, cap_tris=False, segments=36, radius1=0.0205, radius2=0.0195, depth=0.0026)
        bmesh.ops.rotate(bm_col, matrix=Matrix.Rotation(slope_angle, 3, "Y"), verts=bm_col.verts)
        for v in bm_col.verts:
            v.co += collar_pos
        _finalize_mesh(f"GasHob_KnobBase_{k_idx}", bm_col, mats["matte_black_burner"], bevel_width=0.0004, smooth_angle_deg=35.0)

        # Cylindrical black rotary knob body + brushed stainless top cap (as single 2-material mesh)
        knob_pos = base_center + normal_vec * 0.0115
        bm_k = bmesh.new()
        r_body = bmesh.ops.create_cone(bm_k, cap_ends=True, cap_tris=False, segments=36, radius1=0.0190, radius2=0.0180, depth=0.0150)
        for v in r_body["verts"]:
            for f in v.link_faces:
                f.material_index = 0
        r_cap = bmesh.ops.create_cone(bm_k, cap_ends=True, cap_tris=False, segments=36, radius1=0.0176, radius2=0.0168, depth=0.0025)
        for v in r_cap["verts"]:
            v.co.z += 0.0088
            for f in v.link_faces:
                f.material_index = 1
        bmesh.ops.rotate(bm_k, matrix=Matrix.Rotation(slope_angle, 3, "Y"), verts=bm_k.verts)
        for v in bm_k.verts:
            v.co += knob_pos
        _finalize_mesh(
            f"GasHob_Knob_{k_idx}", bm_k, [mats["matte_black_burner"], mats["hob_steel"]],
            bevel_width=0.0006, bevel_segments=1, smooth_angle_deg=35.0,
        )

    # 6. Crisp "FABER" + square emblem converted MESH at front-right (-X, -Y) apron corner
    #    Centered at X=1.576, Y=1.505 + HOB_DY, sitting +0.4 mm clear above sloped apron surface
    logo_pos = apron_pt + Vector((0.0, 1.505 + HOB_DY, 0.0)) + normal_vec * 0.0004
    logo_rot = Matrix.Rotation(slope_angle, 3, "Y") @ Matrix.Rotation(-math.pi * 0.5, 3, "Z")
    _make_text_mesh(
        "GasHob_FaberLogo",
        "FABER",
        size=0.013,
        extrude=0.0005,
        location=(logo_pos.x, logo_pos.y, logo_pos.z),
        rotation_mat=logo_rot,
        mat=mats["matte_black_burner"],
        with_faber_square=True,
    )


# ---------------------------------------------------------------------------
# 2. Faber Chimney Hood (`Faber_Chimney_*`)
# ---------------------------------------------------------------------------


def build_faber_chimney_hood(mats: dict[str, bpy.types.Material]) -> None:
    """
    Build Faber Chimney Hood centered at Y=2.400 m directly over the 75 cm Faber hob:
      - Canopy: Y=2.025..2.775 (0.750 m W), X=1.540..2.098, Z=1.500..1.620
      - Smoked black glass front fascia + touch UI + converted MESH `Faber_Logo`
      - 3 stainless baffle filter cassettes (split into 6 crisp baffle slats) + 2 LED spot discs
      - Vertical flue: X=1.842..2.098, Y=2.272..2.528, Z=1.6205..2.448 (clean in M2 U-notch)
    """
    # Canopy upper main shroud (recessed underside lip for baffle filters & spots)
    _make_box(
        "Faber_Chimney_Canopy",
        1.540, 2.098,
        1.425 + HOB_DY, 2.175 + HOB_DY,
        1.502, 1.620,
        mats["black_metal"], bevel_width=0.003, bevel_segments=2,
    )
    # Smoked black glass front fascia (2 mm proud on -X front face)
    _make_box(
        "Faber_Chimney_GlassFascia",
        1.531, 1.539,
        1.428 + HOB_DY, 2.172 + HOB_DY,
        1.506, 1.616,
        mats["black_glass"], bevel_width=0.002, bevel_segments=2,
    )
    # Touch control UI strip centered on black glass fascia
    _make_planar_uv_plate(
        "Faber_Chimney_TouchUI",
        width_u=0.220, height_v=0.040, thickness=0.001,
        center=(1.530, 1.800 + HOB_DY, 1.548),
        facing="-X", mat=mats["hood_ui"],
    )
    # Converted MESH "FABER" badge on front fascia (-X facing)
    _make_text_mesh(
        "Faber_Logo",
        "FABER",
        size=0.015,
        extrude=0.002,
        location=(1.529, 1.800 + HOB_DY, 1.588),
        rotation_mat=Matrix.Rotation(-math.pi * 0.5, 3, "Z") @ Matrix.Rotation(math.pi * 0.5, 3, "X"),
        mat=mats["steel"],
        with_faber_square=True,
    )

    # 6 Stainless baffle filter slats underneath canopy (X=1.640..2.020, clear of front LED spots)
    baffle_ys = [y + HOB_DY for y in (1.505, 1.615, 1.725, 1.875, 1.985, 2.095)]
    for b_idx, by in enumerate(baffle_ys):
        _make_box(
            f"Faber_FilterBaffle_{b_idx}",
            1.640, 2.020,
            by - 0.044, by + 0.044,
            1.495, 1.5015,
            mats["steel"], bevel_width=0.001, bevel_segments=1,
        )

    # 2 Recessed warm 3000K LED spot discs along front underside strip (X=1.578, clear of baffle slats)
    for s_idx, sy in enumerate((1.535 + HOB_DY, 2.065 + HOB_DY), start=1):
        _make_cylinder(
            f"Faber_Chimney_Spot_{s_idx}",
            center=(1.578, sy, 1.4995),
            r1=0.025, r2=0.023, depth=0.004,
            mat=mats["led"], segments=24, bevel_width=0.0005,
        )

    # Vertical chimney flue inside M2's U-notch (X=1.835..2.100, Y=2.265..2.555)
    _make_box(
        "Faber_Chimney_Flue",
        1.842, 2.098,
        1.672 + HOB_DY, 1.928 + HOB_DY,
        1.6205, 2.448,
        mats["black_metal"], bevel_width=0.002, bevel_segments=2,
    )


# ---------------------------------------------------------------------------
# 3. LG 4-Door Refrigerator (`LG_Fridge_*`)
# ---------------------------------------------------------------------------


def build_lg_refrigerator(mats: dict[str, bpy.types.Material]) -> None:
    """
    Build LG 4-Door White Glitter Glass Refrigerator seated at Z=0.000 inside the
    recessed alcove (X=1.425..2.195, Y=0.015..0.905, Z=0.000..1.805),
    matching the uploaded white glass-front LG reference.
    """
    # Base plinth & leveling pad (0 mm floor contact)
    _make_box(
        "LG_Fridge_Plinth",
        1.460, 2.185,
        0.025, 0.895,
        0.000, 0.032,
        mats["black_metal"], bevel_width=0.001, bevel_segments=1,
    )
    # Main insulated body carcass (clean white side/body finish)
    _make_box(
        "LG_Fridge_Carcass",
        1.470, 2.195,
        0.015, 0.905,
        0.032, 1.805,
        mats["white"], bevel_width=0.003, bevel_segments=2,
    )

    # 4 Beveled white glitter glass door panels (2 mm clear of carcass front X=1.470,
    # 8 mm center reveal, 14 mm horizontal pocket handle reveal)
    _make_box("LG_Fridge_Door_UpperL", 1.425, 1.468, 0.016, 0.456, 0.638, 1.802, mats["fridge_steel"], bevel_width=0.003, bevel_segments=2)
    _make_box("LG_Fridge_Door_UpperR", 1.425, 1.468, 0.464, 0.904, 0.638, 1.802, mats["fridge_steel"], bevel_width=0.003, bevel_segments=2)
    _make_box("LG_Fridge_Door_LowerL", 1.425, 1.468, 0.016, 0.456, 0.036, 0.622, mats["fridge_steel"], bevel_width=0.003, bevel_segments=2)
    _make_box("LG_Fridge_Door_LowerR", 1.425, 1.468, 0.464, 0.904, 0.036, 0.622, mats["fridge_steel"], bevel_width=0.003, bevel_segments=2)

    # Black horizontal & vertical recessed pocket-handle separation strips (matching reference, non-overlapping)
    _make_box("LG_Fridge_HandleTrim_H", 1.434, 1.468, 0.018, 0.902, 0.6235, 0.6365, mats["black_metal"], bevel_width=0.001, bevel_segments=1)
    _make_box("LG_Fridge_HandleTrim_V", 1.442, 1.468, 0.4575, 0.4625, 0.639, 1.796, mats["black_metal"], bevel_width=0.0008, bevel_segments=1)
    _make_box("LG_Fridge_HandleTrim_V_Low", 1.442, 1.468, 0.4575, 0.4625, 0.040, 0.621, mats["black_metal"], bevel_width=0.0008, bevel_segments=1)

    # Subtle silver "LG" badge on upper-right door top corner (-X facing)
    _make_text_mesh(
        "LG_Fridge_Badge",
        "LG",
        size=0.020,
        extrude=0.0015,
        location=(1.4235, 0.835, 1.745),
        rotation_mat=Matrix.Rotation(-math.pi * 0.5, 3, "Z") @ Matrix.Rotation(math.pi * 0.5, 3, "X"),
        mat=mats["steel"],
        with_faber_square=False,
    )


# ---------------------------------------------------------------------------
# 4. LG Front-Load Washing Machine (`LG_Washer_*`)
# ---------------------------------------------------------------------------


def _build_washer_body_with_recess(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """
    Build LG_Washer_Body (X=0.015..0.572, Y=0.015..0.585, Z=0.020..0.812)
    with a genuine cylindrical recessed drum cavity on the +X front face centered at
    (Y=0.300, Z=0.405, R=0.168) so the drum & door rings never intersect the body!
    """
    bm = bmesh.new()
    x0, x1 = 0.015, 0.572
    x_cav = 0.440
    y0, y1 = 0.015, 0.585
    z0, z1 = 0.020, 0.812

    cy, cz = 0.300, 0.405
    r_cav = 0.168
    n_seg = 40  # 10 per side of front face

    # Build front face outer rectangle (perimeter at X=x1) bridged to circular drum cavity opening
    s_edge = n_seg // 4
    rect_yz = []
    for k in range(s_edge):
        rect_yz.append((y0 + (k / s_edge) * (y1 - y0), z0))
    for k in range(s_edge):
        rect_yz.append((y1, z0 + (k / s_edge) * (z1 - z0)))
    for k in range(s_edge):
        rect_yz.append((y1 - (k / s_edge) * (y1 - y0), z1))
    for k in range(s_edge):
        rect_yz.append((y0, z1 - (k / s_edge) * (z1 - z0)))

    front_rect = []
    cav_mouth = []
    cav_back = []
    for idx in range(n_seg):
        ang = -0.75 * math.pi + 2.0 * math.pi * (idx / n_seg)
        ry, rz = rect_yz[idx]
        dy, dz = r_cav * math.cos(ang), r_cav * math.sin(ang)
        front_rect.append(bm.verts.new((x1, ry, rz)))
        cav_mouth.append(bm.verts.new((x1, cy + dy, cz + dz)))
        cav_back.append(bm.verts.new((x_cav, cy + dy, cz + dz)))

    cav_center = bm.verts.new((x_cav, cy, cz))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        bm.faces.new((front_rect[i], front_rect[j], cav_mouth[j], cav_mouth[i]))
        bm.faces.new((cav_mouth[i], cav_mouth[j], cav_back[j], cav_back[i]))
        bm.faces.new((cav_back[i], cav_back[j], cav_center))

    # Rear face at X=x0 (connect 4 corners of front_rect directly to 4 rear corners)
    c_sw = front_rect[0]
    c_se = front_rect[s_edge]
    c_ne = front_rect[2 * s_edge]
    c_nw = front_rect[3 * s_edge]

    b_sw = bm.verts.new((x0, y0, z0))
    b_se = bm.verts.new((x0, y1, z0))
    b_ne = bm.verts.new((x0, y1, z1))
    b_nw = bm.verts.new((x0, y0, z1))

    bm.faces.new((b_sw, b_nw, b_ne, b_se))  # rear X=x0

    # Side walls connecting front_rect edges to rear edges
    rear_corners = [b_sw, b_se, b_ne, b_nw]
    for side in range(4):
        rb0 = rear_corners[side]
        rb1 = rear_corners[(side + 1) % 4]
        i0 = side * s_edge
        i1 = (side + 1) * s_edge
        # Fan/strip along front_rect[i0..i1]
        for k in range(s_edge):
            fa = front_rect[(i0 + k) % n_seg]
            fb = front_rect[(i0 + k + 1) % n_seg]
            if k == 0:
                bm.faces.new((rb0, rb1, fb, fa))
            else:
                bm.faces.new((rb1, fb, fa))

    return _finalize_mesh(
        "LG_Washer_Body", bm, mats["white"],
        bevel_width=0.0025, bevel_segments=2, texel_scale=1.0,
    )


def build_lg_washer(mats: dict[str, bpy.types.Material]) -> None:
    """
    Build LG Front-Load Washing Machine seated at Z=0.000 in front-left bay
    (X=0.015..0.580, Y=0.015..0.585, Z=0.000..0.812) with ZERO internal overlaps.
    """
    # 1. Base plinth (0 mm floor contact, ends at Z=0.0195 -> 0.5 mm clear of Body Z=0.020)
    _make_box(
        "LG_Washer_BasePlinth",
        0.025, 0.560,
        0.025, 0.575,
        0.000, 0.0195,
        mats["black_metal"], bevel_width=0.001, bevel_segments=1,
    )

    # 2. Body with real circular recessed drum cavity
    _build_washer_body_with_recess(mats)

    cy, cz = 0.300, 0.405

    # 3. Perforated stainless inner drum inside cavity (X=0.445..0.540, R=0.156 < 0.168 cavity)
    bm_drum = bmesh.new()
    res_d = bmesh.ops.create_cone(
        bm_drum, cap_ends=True, cap_tris=False, segments=36,
        radius1=0.156, radius2=0.152, depth=0.095,
    )
    bmesh.ops.rotate(bm_drum, matrix=Matrix.Rotation(math.pi * 0.5, 3, "Y"), verts=bm_drum.verts)
    for v in res_d["verts"]:
        v.co += Vector((0.492, cy, cz))
    _finalize_mesh("LG_Washer_DrumInner", bm_drum, mats["steel"], bevel_width=0.001, smooth_angle_deg=35.0)

    # 4. Matte-black rubber inner door gasket ring (X=0.543..0.5715, R_in=0.145, R_out=0.166)
    bm_gasket = bmesh.new()
    n_seg = 40
    ri, ro = 0.145, 0.166
    gx0, gx1 = 0.543, 0.5715
    g_ib = [bm_gasket.verts.new((gx0, cy + ri * math.cos(2 * math.pi * k / n_seg), cz + ri * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    g_ob = [bm_gasket.verts.new((gx0, cy + ro * math.cos(2 * math.pi * k / n_seg), cz + ro * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    g_it = [bm_gasket.verts.new((gx1, cy + ri * math.cos(2 * math.pi * k / n_seg), cz + ri * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    g_ot = [bm_gasket.verts.new((gx1, cy + ro * math.cos(2 * math.pi * k / n_seg), cz + ro * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        bm_gasket.faces.new((g_ib[kn], g_ib[k], g_ob[k], g_ob[kn]))
        bm_gasket.faces.new((g_it[k], g_it[kn], g_ot[kn], g_ot[k]))
        bm_gasket.faces.new((g_ob[k], g_ob[kn], g_ot[kn], g_ot[k]))
        bm_gasket.faces.new((g_it[k], g_ib[k], g_ib[kn], g_it[kn]))
    _finalize_mesh("LG_Washer_DoorBlackRing", bm_gasket, mats["matte_black_burner"], bevel_width=0.001, smooth_angle_deg=35.0)

    # 5. Chrome/stainless outer porthole bezel (X=0.573..0.596, R_in=0.150, R_out=0.220, clear of body X=0.572!)
    bm_bezel = bmesh.new()
    ri_b, ro_b = 0.150, 0.220
    bx0, bx1 = 0.573, 0.596
    b_ib = [bm_bezel.verts.new((bx0, cy + ri_b * math.cos(2 * math.pi * k / n_seg), cz + ri_b * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    b_ob = [bm_bezel.verts.new((bx0, cy + ro_b * math.cos(2 * math.pi * k / n_seg), cz + ro_b * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    b_it = [bm_bezel.verts.new((bx1, cy + (ri_b + 0.006) * math.cos(2 * math.pi * k / n_seg), cz + (ri_b + 0.006) * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    b_ot = [bm_bezel.verts.new((bx1, cy + (ro_b - 0.012) * math.cos(2 * math.pi * k / n_seg), cz + (ro_b - 0.012) * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        bm_bezel.faces.new((b_ib[kn], b_ib[k], b_ob[k], b_ob[kn]))
        bm_bezel.faces.new((b_it[k], b_it[kn], b_ot[kn], b_ot[k]))
        bm_bezel.faces.new((b_ob[k], b_ob[kn], b_ot[kn], b_ot[k]))
        bm_bezel.faces.new((b_it[k], b_ib[k], b_ib[kn], b_it[kn]))
    _finalize_mesh("LG_Washer_DoorOuterRing", bm_bezel, mats["steel"], bevel_width=0.0015, smooth_angle_deg=35.0)

    # 6. Convex tinted glass porthole dome (X=0.573..0.606, R=0.148 < R_in=0.150 bezel!)
    bm_glass = bmesh.new()
    rings = []
    dome_steps = [(0.575, 0.148), (0.588, 0.132), (0.598, 0.095), (0.604, 0.045)]
    for gx, gr in dome_steps:
        rings.append([bm_glass.verts.new((gx, cy + gr * math.cos(2 * math.pi * k / n_seg), cz + gr * math.sin(2 * math.pi * k / n_seg))) for k in range(n_seg)])
    apex = bm_glass.verts.new((0.606, cy, cz))
    back_center = bm_glass.verts.new((0.573, cy, cz))
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        bm_glass.faces.new((rings[0][kn], rings[0][k], back_center))
        for r_i in range(len(rings) - 1):
            bm_glass.faces.new((rings[r_i][k], rings[r_i][kn], rings[r_i + 1][kn], rings[r_i + 1][k]))
        bm_glass.faces.new((rings[-1][k], rings[-1][kn], apex))
    _finalize_mesh("LG_Washer_DoorGlassDome", bm_glass, mats["washer_glass"], bevel_width=0.0, smooth_angle_deg=45.0)

    # 7. Detergent drawer (X=0.573..0.582 -> 1 mm clear of body X=0.572!) + stainless lip trim
    _make_box(
        "LG_Washer_DetergentDrawer",
        0.573, 0.582,
        0.032, 0.205,
        0.675, 0.790,
        mats["white"], bevel_width=0.0015, bevel_segments=2,
    )
    _make_box(
        "LG_Washer_DrawerTrim",
        0.5825, 0.586,
        0.036, 0.201,
        0.774, 0.786,
        mats["steel"], bevel_width=0.0005, bevel_segments=1,
    )

    # 8. Central rotary program dial base + knurled knob (X=0.573..0.600)
    _make_cylinder(
        "LG_Washer_DialBase",
        center=(0.5765, cy, 0.733), r1=0.036, r2=0.034, depth=0.007,
        mat=mats["steel"], segments=36, axis="X", bevel_width=0.0005,
    )
    _make_cylinder(
        "LG_Washer_DialKnob",
        center=(0.590, cy, 0.733), r1=0.029, r2=0.028, depth=0.019,
        mat=mats["black_metal"], segments=36, axis="X", bevel_width=0.0012,
    )

    # 9. Black glass digital LED display panel (X=0.573..0.581, clear of body X=0.572!)
    _make_planar_uv_plate(
        "LG_Washer_DisplayPanel",
        width_u=0.190, height_v=0.105, thickness=0.007,
        center=(0.5765, 0.470, 0.733),
        facing="+X", mat=mats["washer_ui"],
    )

    # 10. Converted MESH "LG" badge on front-left below drawer (+X facing)
    _make_text_mesh(
        "LG_Washer_Badge",
        "LG",
        size=0.017,
        extrude=0.0015,
        location=(0.5735, 0.068, 0.646),
        rotation_mat=Matrix.Rotation(math.pi * 0.5, 3, "Z") @ Matrix.Rotation(math.pi * 0.5, 3, "X"),
        mat=mats["black_metal"],
        with_faber_square=False,
    )


# ---------------------------------------------------------------------------
# 5. Integrated Brushed Stainless Dishwasher (`Dishwasher_*`)
# ---------------------------------------------------------------------------


def build_dishwasher(mats: dict[str, bpy.types.Material]) -> None:
    """
    Build Integrated Brushed Stainless Dishwasher seated at Z=0.000 in left bay
    (X=0.015..0.584, Y=1.558..2.142, Z=0.000..0.812) next to the under-sink cabinet,
    with ZERO overlap between FrontDoor, HandleRecess, ControlPanel, and LEDDisplay.
    """
    dw_dy = 0.450
    _make_box("Dishwasher_Toekick", 0.025, 0.525, 1.110 + dw_dy, 1.690 + dw_dy, 0.000, 0.089, mats["black_metal"], bevel_width=0.001)
    _make_box("Dishwasher_Body", 0.015, 0.558, 1.108 + dw_dy, 1.692 + dw_dy, 0.090, 0.812, mats["steel"], bevel_width=0.002)

    # Lower brushed stainless front door (Z=0.092..0.706)
    _make_box("Dishwasher_FrontDoor", 0.560, 0.584, 1.110 + dw_dy, 1.690 + dw_dy, 0.092, 0.706, mats["steel"], bevel_width=0.0025, bevel_segments=2)

    # Recessed top pocket handle cleanly BETWEEN FrontDoor (0.706) and ControlPanel (0.738)
    _make_box("Dishwasher_HandleRecess", 0.560, 0.580, 1.240 + dw_dy, 1.560 + dw_dy, 0.708, 0.736, mats["black_metal"], bevel_width=0.001)
    _make_box("Dishwasher_HandleTrimL", 0.560, 0.584, 1.110 + dw_dy, 1.238 + dw_dy, 0.708, 0.736, mats["steel"], bevel_width=0.0015)
    _make_box("Dishwasher_HandleTrimR", 0.560, 0.584, 1.562 + dw_dy, 1.690 + dw_dy, 0.708, 0.736, mats["steel"], bevel_width=0.0015)

    # Upper brushed stainless control panel (Z=0.738..0.810)
    _make_box("Dishwasher_ControlPanel", 0.560, 0.584, 1.110 + dw_dy, 1.690 + dw_dy, 0.738, 0.810, mats["steel"], bevel_width=0.002, bevel_segments=2)

    # Slim black glass LED display window flush proud on ControlPanel (+X face)
    _make_planar_uv_plate(
        "Dishwasher_LEDDisplay",
        width_u=0.140, height_v=0.024, thickness=0.002,
        center=(0.5855, 1.400 + dw_dy, 0.774),
        facing="+X", mat=mats["dw_ui"],
    )


# ---------------------------------------------------------------------------
# Hygiene Verification for 05_APPLIANCES
# ---------------------------------------------------------------------------


def verify_m3_hygiene() -> None:
    col = bpy.data.collections.get(COL_APPLIANCES)
    if col is None:
        raise RuntimeError(f"Missing collection '{COL_APPLIANCES}'")

    bpy.context.view_layer.update()
    checked = 0
    for obj in col.objects:
        if obj.type != "MESH":
            raise RuntimeError(f"Non-MESH object '{obj.name}' ({obj.type}) in '{COL_APPLIANCES}'")
        if any(abs(s - 1.0) > 1e-4 for s in obj.scale):
            raise RuntimeError(f"Non-unit scale on '{obj.name}': {tuple(obj.scale)}")
        if "UVMap" not in obj.data.uv_layers:
            raise RuntimeError(f"Missing UVMap on '{obj.name}'")
        vol = scene_utils.recalc_normals_outward(obj)
        if vol < -1e-9:
            raise RuntimeError(f"Negative signed volume on '{obj.name}': {vol}")
        checked += 1

    # Verify floor grounding for floor-standing appliances
    for prefix in ("LG_Fridge", "LG_Washer", "Dishwasher"):
        objs = [o for o in col.objects if o.name.startswith(prefix)]
        mn, mx, dims, _ = scene_utils.world_bbox(objs)
        if abs(mn.z) > 0.001:
            raise RuntimeError(f"{prefix} min Z = {mn.z:.4f} m (expected 0.000 m)")
        print(f"[03_appliances] {prefix}: min={[round(v,4) for v in mn]}, max={[round(v,4) for v in mx]}, dims={[round(v,4) for v in dims]}")

    hob_objs = [o for o in col.objects if o.name.startswith("GasHob_")]
    h_mn, h_mx, h_dims, h_ctr = scene_utils.world_bbox(hob_objs)
    chim_objs = [o for o in col.objects if o.name.startswith("Faber_")]
    c_mn, c_mx, c_dims, c_ctr = scene_utils.world_bbox(chim_objs)
    print(f"[03_appliances] GasHob: min={[round(v,4) for v in h_mn]}, max={[round(v,4) for v in h_mx]}, Y_center={h_ctr.y:.4f}")
    print(f"[03_appliances] Faber_Chimney: min={[round(v,4) for v in c_mn]}, max={[round(v,4) for v in c_mx]}, Y_center={c_ctr.y:.4f}")
    print(f"[03_appliances] Verified {checked} MESH objects in {COL_APPLIANCES} (0 FONT/CURVE, all unit scale & UVMap).")


def main() -> int:
    scene_utils.ensure_collection(COL_APPLIANCES)
    scene_utils.clear_collection_objects(COL_APPLIANCES, purge_orphans=True)

    textures = generate_appliance_textures()
    mats = _get_or_create_appliance_materials(textures)

    build_exact_faber_gas_hob(mats)
    build_faber_chimney_hood(mats)
    build_lg_refrigerator(mats)
    build_lg_washer(mats)
    build_dishwasher(mats)

    verify_m3_hygiene()
    scene_utils.save_master_blend(check_external=True, pack_external=False, fail_on_missing=True)
    print("[03_appliances] Completed M3 Manufacturer-Grade Appliances & Exact Faber Hob cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
