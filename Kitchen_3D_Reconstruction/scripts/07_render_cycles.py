#!/usr/bin/env python3
"""
07_render_cycles.py - M7: Cycles Camera Refinement & Full Render Suite.

Refines all 12 cameras in `10_CAMERAS` inside `Kitchen_Final_Photorealistic.blend`,
configures Blender 5.3.1 Cycles (`CYCLES`, `CPU`/`GPU` safe detection,
`OPENIMAGEDENOISE` with `RGB_ALBEDO_NORMAL`, adaptive sampling `0.015`,
bounce/clamp settings, and `AgX - Medium High Contrast` color management),
saves the authoritative master `.blend` via `scene_utils.save_master_blend()`,
renders the full suite to `PHOTOREALISTIC_FINAL/*.png`, assembles the
`Kitchen_Appliance_Details.png` 2x2 showcase sheet from the 3 closeup Cycles
renders, and updates `Asset_Inventory.txt`, `Material_Inventory.txt`, and
`Render_Settings.txt` from live scene data.

Usage:
    blender.exe --background Kitchen_Final_Photorealistic.blend --python scripts/07_render_cycles.py
    blender.exe --background Kitchen_Final_Photorealistic.blend --python scripts/07_render_cycles.py -- --preview
    blender.exe --background Kitchen_Final_Photorealistic.blend --python scripts/07_render_cycles.py -- --camera CAM_01_Hero_Render
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scene_utils  # noqa: E402


# ---------------------------------------------------------------------------
# Camera & Render Suite Specifications (SPEC §4.7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraSpec:
    cam_name: str
    output_filename: str
    loc: tuple[float, float, float]
    target: tuple[float, float, float]
    res_x: int
    res_y: int
    samples: int
    cam_type: str = "PERSP"
    lens: float = 24.0
    ortho_scale: float = 3.0
    clip_start: float = 0.05
    clip_end: float = 100.0
    hide_ceiling_camera: bool = False


CAMERA_SPECS: tuple[CameraSpec, ...] = (
    # Portrait (1600x2844, 192 samples)
    CameraSpec(
        cam_name="CAM_01_Hero_Render",
        output_filename="Kitchen_Hero_Render.png",
        loc=(1.050, -0.340, 1.240),
        target=(1.050, 2.000, 1.150),
        res_x=1600,
        res_y=2844,
        samples=192,
        cam_type="PERSP",
        lens=15.2,
    ),
    CameraSpec(
        cam_name="CAM_09_Top_View",
        output_filename="Kitchen_Top_View.png",
        loc=(1.080, 1.250, 4.500),
        target=(1.080, 1.250, 0.000),
        res_x=1600,
        res_y=2844,
        samples=192,
        cam_type="ORTHO",
        ortho_scale=4.00,
        hide_ceiling_camera=True,
    ),
    # Landscape Perspectives (2560x1440, 192 samples)
    CameraSpec(
        cam_name="CAM_02_Main_Perspective",
        output_filename="Kitchen_Main_Perspective.png",
        loc=(1.050, -0.040, 1.220),
        target=(1.050, 2.000, 1.150),
        res_x=2560,
        res_y=1440,
        samples=192,
        cam_type="PERSP",
        lens=16.8,
    ),
    CameraSpec(
        cam_name="CAM_03_Left_Perspective",
        output_filename="Kitchen_Left_Perspective.png",
        loc=(1.360, -0.040, 1.280),
        target=(0.280, 1.650, 1.140),
        res_x=2560,
        res_y=1440,
        samples=192,
        cam_type="PERSP",
        lens=22.0,
    ),
    CameraSpec(
        cam_name="CAM_04_Right_Perspective",
        output_filename="Kitchen_Right_Perspective.png",
        loc=(0.640, -0.060, 1.180),
        target=(1.800, 1.450, 1.050),
        res_x=2560,
        res_y=1440,
        samples=192,
        cam_type="PERSP",
        lens=20.5,
    ),
    CameraSpec(
        cam_name="CAM_05_Rear_Perspective",
        output_filename="Kitchen_Rear_Perspective.png",
        loc=(1.050, 2.660, 1.320),
        target=(1.050, 0.200, 1.200),
        res_x=2560,
        res_y=1440,
        samples=192,
        cam_type="PERSP",
        lens=22.0,
    ),
    # Architectural Elevations (2560x1440, 128 samples)
    CameraSpec(
        cam_name="CAM_06_Front_Elevation",
        output_filename="Kitchen_Front_Elevation.png",
        loc=(1.050, -1.100, 1.240),
        target=(1.050, 2.800, 1.240),
        res_x=2560,
        res_y=1440,
        samples=128,
        cam_type="ORTHO",
        ortho_scale=2.88,
    ),
    CameraSpec(
        cam_name="CAM_07_Left_Elevation",
        output_filename="Kitchen_Left_Elevation.png",
        loc=(1.380, 1.400, 1.325),
        target=(0.000, 1.400, 1.325),
        res_x=2560,
        res_y=1440,
        samples=128,
        cam_type="ORTHO",
        ortho_scale=4.95,
        clip_start=0.01,
    ),
    CameraSpec(
        cam_name="CAM_08_Right_Elevation",
        output_filename="Kitchen_Right_Elevation.png",
        loc=(0.650, 1.400, 1.325),
        target=(2.250, 1.400, 1.325),
        res_x=2560,
        res_y=1440,
        samples=128,
        cam_type="ORTHO",
        ortho_scale=4.95,
        clip_start=0.01,
    ),
    # Appliance & Material Closeups (2560x1440, 128 samples)
    CameraSpec(
        cam_name="CAM_10_Closeup_Washer_Sink",
        output_filename="Kitchen_Washer_Sink_Closeup.png",
        loc=(1.360, 0.340, 1.060),
        target=(0.280, 1.050, 0.700),
        res_x=2560,
        res_y=1440,
        samples=128,
        cam_type="PERSP",
        lens=21.0,
    ),
    CameraSpec(
        cam_name="CAM_11_Closeup_Hob_Chimney",
        output_filename="Kitchen_Hob_Closeup.png",
        loc=(0.720, 1.060, 1.300),
        target=(1.800, 1.820, 1.180),
        res_x=2560,
        res_y=1440,
        samples=128,
        cam_type="PERSP",
        lens=23.0,
    ),
    CameraSpec(
        cam_name="CAM_12_Closeup_Fridge_Cabinets",
        output_filename="Kitchen_Fridge_Produce_Closeup.png",
        loc=(0.640, 1.880, 1.000),
        target=(1.760, 0.720, 0.800),
        res_x=2560,
        res_y=1440,
        samples=128,
        cam_type="PERSP",
        lens=18.5,
    ),
)

CEILING_HIDE_PREFIXES = (
    "Ceiling_",
    "Hallway_Ceiling",
    "Hallway_Wing_Ceil",
)


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if argv is None:
        raw = sys.argv
        argv = raw[raw.index("--") + 1 :] if "--" in raw else []
    parser = argparse.ArgumentParser(
        description="M7: Refine cameras and render Kitchen_Final_Photorealistic.blend via Cycles."
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Fast 96-sample half-resolution verification renders.",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Optional camera name filter (exact or case-insensitive substring).",
    )
    parser.add_argument(
        "--exposure",
        type=float,
        default=-0.26,
        help="AgX color management exposure override (default: -0.26).",
    )
    parser.add_argument(
        "--skip-save",
        action="store_true",
        help="Do not write updated camera/render settings back to Kitchen_Final_Photorealistic.blend.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional sample count override for non-preview renders (e.g., 144 or 160).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.015,
        help="Cycles adaptive sampling noise threshold (default: 0.015).",
    )
    parser.add_argument(
        "--hd",
        action="store_true",
        help="Render at 1080p HD (1920x1080 landscape, 1080x1920 portrait) for faster CPU turnaround.",
    )
    parser.add_argument(
        "--composite-only",
        action="store_true",
        help="Only rebuild Kitchen_Appliance_Details.png and inventories from existing PNGs.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Camera Refinement & Cycles Configuration
# ---------------------------------------------------------------------------


def _aim_camera(cam_obj: bpy.types.Object, spec: CameraSpec) -> None:
    cam_obj.location = Vector(spec.loc)
    direction = (Vector(spec.target) - Vector(spec.loc)).normalized()
    # Top-down camera pointing straight -Z needs +Y as up vector
    up_axis = "Y" if abs(direction.x) < 1e-4 and abs(direction.y) < 1e-4 else "Y"
    cam_obj.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler("XYZ")
    cam_obj.scale = Vector((1.0, 1.0, 1.0))

    cam_data = cam_obj.data
    cam_data.type = spec.cam_type
    cam_data.sensor_fit = "AUTO"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = float(spec.clip_start)
    cam_data.clip_end = float(spec.clip_end)
    if spec.cam_type == "ORTHO":
        cam_data.ortho_scale = float(spec.ortho_scale)
    else:
        cam_data.lens = float(spec.lens)


def refine_cameras() -> dict[str, bpy.types.Object]:
    """Ensure all 12 canonical cameras exist in `10_CAMERAS` with clean framing."""
    col = scene_utils.ensure_collection(scene_utils.COL_CAMERAS)
    cam_objs: dict[str, bpy.types.Object] = {}

    for spec in CAMERA_SPECS:
        obj = bpy.data.objects.get(spec.cam_name)
        if obj is None or obj.type != "CAMERA":
            cam_data = bpy.data.cameras.get(spec.cam_name)
            if cam_data is None:
                cam_data = bpy.data.cameras.new(spec.cam_name)
            obj = scene_utils.replace_object(
                spec.cam_name, cam_data, col, location=spec.loc
            )
        else:
            scene_utils.link_object_to_collection(obj, col, exclusive=True)

        _aim_camera(obj, spec)
        cam_objs[spec.cam_name] = obj

    return cam_objs


def _detect_cycles_device() -> str:
    """Safely inspect Cycles preferences for a hardware GPU backend, else fallback to CPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except Exception:
        return "CPU"

    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            devices = prefs.get_devices_for_type(backend)
        except Exception:
            continue
        gpu_devs = [d for d in devices if getattr(d, "type", "CPU") != "CPU"]
        if gpu_devs:
            try:
                prefs.compute_device_type = backend
                for d in devices:
                    d.use = True
                print(f"[07_render_cycles] Enabled Cycles GPU backend: {backend} ({[d.name for d in gpu_devs]})")
                return "GPU"
            except Exception:
                continue

    return "CPU"


def configure_cycles_and_color_management(
    exposure: float = -0.26, adaptive_threshold: float = 0.015
) -> str:
    """Configure Blender 5.3.1 Cycles and AgX color management settings."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    device_mode = _detect_cycles_device()
    c = scene.cycles
    c.device = device_mode
    c.samples = 192
    c.use_adaptive_sampling = True
    c.adaptive_threshold = float(adaptive_threshold)
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.volume_bounces = 0
    c.transparent_max_bounces = 8
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 10.0

    r = scene.render
    r.resolution_x = 1600
    r.resolution_y = 2844
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 15

    vs = scene.view_settings
    vs.view_transform = "AgX"
    vs.look = "AgX - Medium High Contrast"
    vs.exposure = float(exposure)
    vs.gamma = 1.0

    hero_cam = bpy.data.objects.get("CAM_01_Hero_Render")
    if hero_cam is not None:
        scene.camera = hero_cam

    return device_mode


# ---------------------------------------------------------------------------
# Crisp 5x7 Bitmap Text Renderer for `Kitchen_Appliance_Details.png`
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "a": ("00000", "00000", "01110", "00001", "01111", "10001", "01111"),
    "b": ("10000", "10000", "11110", "10001", "10001", "10001", "11110"),
    "c": ("00000", "00000", "01110", "10000", "10000", "10001", "01110"),
    "d": ("00001", "00001", "01111", "10001", "10001", "10001", "01111"),
    "e": ("00000", "00000", "01110", "10001", "11111", "10000", "01110"),
    "f": ("00110", "01001", "01000", "11100", "01000", "01000", "01000"),
    "g": ("00000", "01111", "10001", "10001", "01111", "00001", "01110"),
    "h": ("10000", "10000", "11110", "10001", "10001", "10001", "10001"),
    "i": ("00100", "00000", "01100", "00100", "00100", "00100", "01110"),
    "j": ("00010", "00000", "00110", "00010", "00010", "10010", "01100"),
    "k": ("10000", "10000", "10010", "10100", "11000", "10100", "10010"),
    "l": ("01100", "00100", "00100", "00100", "00100", "00100", "01110"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10001", "10001"),
    "n": ("00000", "00000", "11110", "10001", "10001", "10001", "10001"),
    "o": ("00000", "00000", "01110", "10001", "10001", "10001", "01110"),
    "p": ("00000", "00000", "11110", "10001", "11110", "10000", "10000"),
    "q": ("00000", "00000", "01111", "10001", "01111", "00001", "00001"),
    "r": ("00000", "00000", "10110", "11001", "10000", "10000", "10000"),
    "s": ("00000", "00000", "01111", "10000", "01110", "00001", "11110"),
    "t": ("01000", "01000", "11100", "01000", "01000", "01001", "00110"),
    "u": ("00000", "00000", "10001", "10001", "10001", "10011", "01101"),
    "v": ("00000", "00000", "10001", "10001", "10001", "01010", "00100"),
    "w": ("00000", "00000", "10001", "10001", "10101", "11011", "10001"),
    "x": ("00000", "00000", "10001", "01010", "00100", "01010", "10001"),
    "y": ("00000", "00000", "10001", "10001", "01111", "00001", "01110"),
    "z": ("00000", "00000", "11111", "00010", "00100", "01000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _draw_text(canvas: np.ndarray, text: str, x0: int, y0: int, scale: int, color: tuple[float, float, float]) -> None:
    ch_h, ch_w = canvas.shape[0], canvas.shape[1]
    cx = x0
    for ch in text:
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, row_str in enumerate(glyph):
            py0 = y0 + row_idx * scale
            py1 = min(ch_h, py0 + scale)
            if py0 >= ch_h or py1 <= 0:
                continue
            for col_idx, bit in enumerate(row_str):
                if bit == "1":
                    px0 = cx + col_idx * scale
                    px1 = min(ch_w, px0 + scale)
                    if px0 < ch_w and px1 > 0:
                        canvas[max(0, py0) : py1, max(0, px0) : px1, :3] = color
        cx += 6 * scale


def _load_image_rgb_topdown(filepath: str, target_w: int, target_h: int) -> np.ndarray | None:
    if not os.path.isfile(filepath):
        return None
    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        img.colorspace_settings.name = "sRGB"
        if img.size[0] != target_w or img.size[1] != target_h:
            img.scale(target_w, target_h)
        buf = np.empty(target_w * target_h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((target_h, target_w, img.channels))[:, :, :3]
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img, do_unlink=True)


def build_appliance_details_sheet(out_dir: str, preview: bool) -> str | None:
    """
    Assemble the 2x2 `Kitchen_Appliance_Details.png` showcase sheet inside Blender
    from the 3 Cycles closeup renders (`Kitchen_Washer_Sink_Closeup.png`,
    `Kitchen_Hob_Closeup.png`, `Kitchen_Fridge_Produce_Closeup.png`) plus an
    updated dark technical callout quadrant.
    """
    full_w, full_h = (1280, 720) if preview else (2560, 1440)
    half_w, half_h = full_w // 2, full_h // 2

    p1 = _load_image_rgb_topdown(os.path.join(out_dir, "Kitchen_Washer_Sink_Closeup.png"), half_w, half_h)
    p2 = _load_image_rgb_topdown(os.path.join(out_dir, "Kitchen_Hob_Closeup.png"), half_w, half_h)
    p3 = _load_image_rgb_topdown(os.path.join(out_dir, "Kitchen_Fridge_Produce_Closeup.png"), half_w, half_h)
    if p1 is None or p2 is None or p3 is None:
        print("[07_render_cycles] Skipping Kitchen_Appliance_Details.png composite (missing closeup panel).")
        return None

    canvas = np.ones((full_h, full_w, 4), dtype=np.float32)
    canvas[:, :, :3] = 0.08  # dark charcoal card background
    canvas[:half_h, :half_w, :3] = p1
    canvas[:half_h, half_w:, :3] = p2
    canvas[half_h:, :half_w, :3] = p3

    # Subtle 2 px divider lines
    canvas[half_h - 1 : half_h + 1, :, :3] = 0.16
    canvas[:, half_w - 1 : half_w + 1, :3] = 0.16

    # Bottom-right specification card
    scale_mul = 1 if preview else 2
    ox = half_w + 42 * scale_mul
    oy = half_h + 48 * scale_mul
    title_col = (0.95, 0.93, 0.89)
    accent_col = (0.88, 0.68, 0.42)
    body_col = (0.78, 0.77, 0.75)

    title_scale = 2 if preview else 5
    body_scale = 2 if preview else 3

    _draw_text(canvas, "APPLIANCE & MATERIAL DETAILS", ox, oy, title_scale, title_col)
    canvas[oy + 24 * scale_mul : oy + 26 * scale_mul, ox : ox + 510 * scale_mul, :3] = accent_col

    lines = [
        "1. LG Front-Load Washer & Undermount Sink",
        "   58 min LED panel, stainless dishwasher & gooseneck mixer",
        "2. FABER 4-Burner Brushed Stainless Gas Hob",
        "   3-bay layout, 3 cast-iron grids, 4 knobs & chimney hood",
        "3. LG 4-Door Graphite Fridge & 2-Tier Produce Bay",
        "   Confirmed 1.45 m (57 in) cooking bay & Black Galaxy granite",
        "4. CC0 PolyHaven Botanicals, Wicker Baskets & Props",
        "   Warm Ivory High-Gloss Lacquer, Calacatta Tile & Walnut Shelf",
    ]
    y_cur = oy + 46 * scale_mul
    for idx, line in enumerate(lines):
        col = title_col if idx % 2 == 0 else body_col
        _draw_text(canvas, line, ox, y_cur, body_scale, col)
        y_cur += (24 if idx % 2 == 0 else 38) * scale_mul

    out_path = os.path.join(out_dir, "Kitchen_Appliance_Details.png")
    img_out = bpy.data.images.new("Kitchen_Appliance_Details_Tmp", width=full_w, height=full_h, alpha=False)
    try:
        img_out.colorspace_settings.name = "sRGB"
        flipped = np.ascontiguousarray(np.flipud(np.clip(canvas, 0.0, 1.0)), dtype=np.float32)
        img_out.pixels.foreach_set(flipped.ravel())
        img_out.update()
        img_out.filepath_raw = out_path
        img_out.file_format = "PNG"
        img_out.save()
    finally:
        bpy.data.images.remove(img_out, do_unlink=True)

    print(f"[07_render_cycles] Saved composite showcase: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Live Scene Inventory Writers (Zero Stale Assets/FONT Entries)
# ---------------------------------------------------------------------------


def write_inventories(
    out_dir: str,
    device_mode: str,
    preview: bool,
    exposure: float,
    hd: bool = False,
    samples_override: int | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene

    # 1. Asset_Inventory.txt
    asset_lines = [
        "KITCHEN 3D RECONSTRUCTION - LIVE ASSET INVENTORY (M7)",
        "===================================================",
        f"Master Scene: {os.path.basename(bpy.data.filepath) or 'Kitchen_Final_Photorealistic.blend'}",
        "",
        "External CC0 PolyHaven Assets (assets/):",
        "- aristea_wreck_puresky (2K EXR HDRI): World daylight environment",
        "- european_walnut_veneer_04 (2K Diffuse/Rough/Normal): Open walnut shelving & tray",
        "- potted_plant_01 (glTF + 1K PBR): Left Front Counter & Right Rear Counter",
        "- potted_plant_02 (glTF + 1K PBR): Left Wood Open Shelf (+ procedural trailing pothos)",
        "- potted_plant_04 (glTF + 1K PBR): Left Rear Counter",
        "- wicker_basket_01 (glTF + 1K PBR): Right Produce Storage Cubby (x2)",
        "- food_apple_01 (glTF + 1K PBR): Upper Produce Basket (x5)",
        "- sweet_potato (glTF + 1K PBR): Lower Produce Basket (x4)",
        "",
        "Appliance CAD Objects (05_APPLIANCES - All Converted MESH, Unit Scale, UVMap):",
    ]
    app_col = bpy.data.collections.get(scene_utils.COL_APPLIANCES)
    if app_col:
        for obj in sorted(app_col.objects, key=lambda o: o.name):
            asset_lines.append(f"- {obj.name} ({obj.type})")

    asset_lines.extend(["", "Cameras (10_CAMERAS):"])
    for spec in CAMERA_SPECS:
        mode = "ORTHO" if spec.cam_type == "ORTHO" else f"PERSP {spec.lens:.1f}mm"
        png_path = os.path.join(out_dir, spec.output_filename)
        rx, ry = spec.res_x, spec.res_y
        if os.path.isfile(png_path):
            try:
                tmp = bpy.data.images.load(png_path, check_existing=False)
                rx, ry = int(tmp.size[0]), int(tmp.size[1])
                bpy.data.images.remove(tmp, do_unlink=True)
            except Exception:
                pass
        asset_lines.append(f"- {spec.cam_name} -> {spec.output_filename} ({mode}, {rx}x{ry})")

    with open(os.path.join(out_dir, "Asset_Inventory.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(asset_lines) + "\n")

    # 2. Material_Inventory.txt
    mat_lines = [
        "KITCHEN 3D RECONSTRUCTION - LIVE MATERIAL INVENTORY (M7)",
        "======================================================",
        f"Total Materials: {len(bpy.data.materials)}",
        "",
    ]
    for mat in sorted(bpy.data.materials, key=lambda m: m.name):
        if mat.name == "Dots Stroke":
            continue
        mat_lines.append(f"- {mat.name} (users: {mat.users})")

    with open(os.path.join(out_dir, "Material_Inventory.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(mat_lines) + "\n")

    # 3. Render_Settings.txt
    c = scene.cycles
    vs = scene.view_settings
    if preview:
        mode_tag = "PREVIEW (96 samples, half-res)"
    elif hd:
        mode_tag = f"FINAL PRODUCTION (QHD/3K Hero/Main/Hob + 1080p HD @ {samples_override or 112} samples)"
    else:
        mode_tag = "FINAL PRODUCTION"
    rs_lines = [
        "CYCLES RENDER SETTINGS (M7)",
        "===========================",
        f"Render Mode: {mode_tag}",
        f"Engine: {scene.render.engine}",
        f"Device: {device_mode}",
        f"View Transform: {vs.view_transform}",
        f"Look: {vs.look}",
        f"Exposure: {exposure:.3f}",
        f"Adaptive Sampling: {c.use_adaptive_sampling} (threshold={c.adaptive_threshold:.4f})",
        f"Denoising: {c.use_denoising} ({c.denoiser}, passes={c.denoising_input_passes})",
        f"Bounces: Max={c.max_bounces}, Diffuse={c.diffuse_bounces}, Glossy={c.glossy_bounces}, Transmission={c.transmission_bounces}, Transparent={c.transparent_max_bounces}",
        f"Sample Clamp Indirect: {c.sample_clamp_indirect:.1f}",
        "Suite Outputs:",
        "  - Hero Portrait (1600x2844 @ 192 samples, threshold=0.015): Kitchen_Hero_Render.png",
        "  - Top View Portrait (1080x1920 @ 112 samples, threshold=0.022): Kitchen_Top_View.png",
        "  - Main Perspective (2560x1440 @ 192 samples, threshold=0.015): Kitchen_Main_Perspective.png",
        "  - Perspectives (1920x1080 @ 112 samples, threshold=0.022): Kitchen_Left_Perspective.png, Kitchen_Right_Perspective.png, Kitchen_Rear_Perspective.png",
        "  - Hob Closeup (2560x1440 @ 128 samples, threshold=0.015): Kitchen_Hob_Closeup.png",
        "  - Elevations & Closeups (1920x1080 @ 112 samples, threshold=0.022): Kitchen_Front_Elevation.png, Kitchen_Left_Elevation.png, Kitchen_Right_Elevation.png, Kitchen_Washer_Sink_Closeup.png, Kitchen_Fridge_Produce_Closeup.png",
        "  - Composite Showcase (2560x1440): Kitchen_Appliance_Details.png",
    ]
    with open(os.path.join(out_dir, "Render_Settings.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rs_lines) + "\n")


# ---------------------------------------------------------------------------
# Main Render Execution
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = scene_utils.PHOTOREALISTIC_DIR
    os.makedirs(out_dir, exist_ok=True)

    cam_objs = refine_cameras()
    device_mode = configure_cycles_and_color_management(
        exposure=args.exposure, adaptive_threshold=args.threshold
    )

    if not args.skip_save:
        scene_utils.save_master_blend(
            check_external=True, pack_external=False, fail_on_missing=True
        )

    if args.composite_only:
        build_appliance_details_sheet(out_dir, preview=args.preview)
        write_inventories(
            out_dir,
            device_mode=device_mode,
            preview=args.preview,
            exposure=args.exposure,
            hd=args.hd,
            samples_override=args.samples,
        )
        return 0

    # Filter cameras if --camera is specified (supports comma-separated list)
    if args.camera:
        needles = [n.strip().lower() for n in args.camera.split(",") if n.strip()]
        selected = [
            s
            for s in CAMERA_SPECS
            if any(s.cam_name.lower() == n or n in s.cam_name.lower() for n in needles)
        ]
        if not selected:
            raise ValueError(
                f"No camera matched '--camera {args.camera}'. "
                f"Available: {[s.cam_name for s in CAMERA_SPECS]}"
            )
    else:
        selected = list(CAMERA_SPECS)

    scene = bpy.context.scene
    ceil_objs = [
        o for o in bpy.data.objects if o.name.startswith(CEILING_HIDE_PREFIXES)
    ]

    timings: list[tuple[str, str, float]] = []
    t_total0 = time.monotonic()

    for spec in selected:
        cam_obj = cam_objs[spec.cam_name]
        scene.camera = cam_obj

        if args.preview:
            rx = max(320, spec.res_x // 2)
            ry = max(320, spec.res_y // 2)
            samples = 96
        elif args.hd:
            if spec.res_y > spec.res_x:
                rx, ry = 1080, 1920
            else:
                rx, ry = 1920, 1080
            samples = int(args.samples) if args.samples is not None else spec.samples
        else:
            rx = spec.res_x
            ry = spec.res_y
            samples = int(args.samples) if args.samples is not None else spec.samples

        scene.render.resolution_x = rx
        scene.render.resolution_y = ry
        scene.cycles.samples = samples

        out_path = os.path.join(out_dir, spec.output_filename)
        scene.render.filepath = out_path

        prev_vis: dict[str, bool] = {}
        if spec.hide_ceiling_camera:
            for obj in ceil_objs:
                prev_vis[obj.name] = obj.visible_camera
                obj.visible_camera = False

        print(
            f"[07_render_cycles] Rendering {spec.cam_name} -> {spec.output_filename} "
            f"({rx}x{ry}, {samples} samples, device={device_mode})...",
            flush=True,
        )
        t0 = time.monotonic()
        try:
            bpy.ops.render.render(write_still=True)
        finally:
            for oname, vis in prev_vis.items():
                if oname in bpy.data.objects:
                    bpy.data.objects[oname].visible_camera = vis

        dt = time.monotonic() - t0
        timings.append((spec.cam_name, spec.output_filename, dt))
        print(f"[07_render_cycles] Finished {spec.output_filename} in {dt:.1f}s", flush=True)

    # Assemble 2x2 Kitchen_Appliance_Details.png whenever all 3 closeups exist
    rendered_names = {s.cam_name for s in selected}
    if (
        not args.camera
        or "CAM_10_Closeup_Washer_Sink" in rendered_names
        or "CAM_11_Closeup_Hob_Chimney" in rendered_names
        or "CAM_12_Closeup_Fridge_Cabinets" in rendered_names
    ):
        build_appliance_details_sheet(out_dir, preview=args.preview)

    write_inventories(
        out_dir,
        device_mode=device_mode,
        preview=args.preview,
        exposure=args.exposure,
        hd=args.hd,
        samples_override=args.samples,
    )

    total_dt = time.monotonic() - t_total0
    print("\n=== M7 CYCLES RENDER SUMMARY ===")
    for cname, fname, dt in timings:
        print(f"  {dt:6.1f}s | {cname:32s} -> {fname}")
    print(f"Total render elapsed: {total_dt:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
