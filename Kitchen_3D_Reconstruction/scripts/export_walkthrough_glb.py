#!/usr/bin/env python3
"""
Cycles Lightmap + PBR Texture Baker & GLB Exporter for Kitchen Walkthrough.
Runs inside Blender 5.3.1 headless mode without altering Kitchen_Final_Photorealistic.blend.
"""

import os
import bpy

ROOT = r"c:\Users\Zaid Mohammed\Downloads\kitchen\Kitchen_3D_Reconstruction"
BLEND_PATH = os.path.join(ROOT, "Kitchen_Final_Photorealistic.blend")
OUT_GLB = os.path.join(ROOT, "web_walkthrough", "assets", "kitchen_walkthrough.glb")
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)

EXPORTABLE_COLS = {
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

STATIC_PREFIXES = (
    "Wall_", "Floor_", "Ceiling_",
    "L_BaseCab", "L_SinkCab", "L_UpperCab", "L_WoodShelf", "L_Countertop",
    "R_Base", "R_OverFridge", "R_Produce", "R_UpperCab", "R_WoodShelf", "R_Countertop",
    "Window_Frame", "Window_Sill", "Window_RightSash", "Window_Transom",
    "Hallway_",
)
STATIC_EXCLUDE = ("Glass", "LED", "LightStrip", "Downlight_Trim")

bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
scene = bpy.context.scene
depsgraph = bpy.context.evaluated_depsgraph_get()

# 1. Count triangles & decimate ultra-dense props (apples, potatoes, baskets, plants) to fit <120k budget
def total_export_tris():
    dg = bpy.context.evaluated_depsgraph_get()
    tot = 0
    for o in bpy.data.objects:
        if o.type == 'MESH' and any(c.name in EXPORTABLE_COLS for c in o.users_collection):
            eo = o.evaluated_get(dg)
            me = eo.to_mesh()
            tot += sum(max(0, len(p.vertices) - 2) for p in me.polygons)
            eo.to_mesh_clear()
    return tot

print("Initial exportable tris:", total_export_tris())

for o in bpy.data.objects:
    if o.type != 'MESH' or not any(c.name in EXPORTABLE_COLS for c in o.users_collection):
        continue
    ntris = sum(max(0, len(p.vertices) - 2) for p in o.data.polygons)
    if ntris > 2500 and any(k in o.name for k in ("PH_Apple", "PH_Potato", "PH_WickerBasket", "PH_Plant", "Exterior_")):
        mod = o.modifiers.new("WebDecimate", 'DECIMATE')
        mod.ratio = min(0.20, 900.0 / ntris)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier=mod.name)

print("Optimized exportable tris:", total_export_tris())

# 2. Identify static lightmapped objects & ensure unique materials where needed
static_objs = []
for o in bpy.data.objects:
    if o.type != 'MESH' or not any(c.name in EXPORTABLE_COLS for c in o.users_collection):
        continue
    if o.name.startswith(STATIC_PREFIXES) and not any(ex in o.name for ex in STATIC_EXCLUDE):
        static_objs.append(o)

print("Static lightmapped objects:", len(static_objs))

# Ensure every static object has UVLightmap as second UV layer and active for baking
bpy.ops.object.select_all(action='DESELECT')
for o in static_objs:
    uvs = o.data.uv_layers
    if len(uvs) == 0:
        uvs.new(name="UVMap")
    if "UVLightmap" not in uvs:
        uvs.new(name="UVLightmap")
    # Make UVLightmap active for unwrap & bake
    uvs.active = uvs["UVLightmap"]
    o.select_set(True)

bpy.context.view_layer.objects.active = static_objs[0]
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.015)
bpy.ops.object.mode_set(mode='OBJECT')

# Restore UV0 active for base color textures
for o in static_objs:
    o.data.uv_layers[0].active = True

# 3. Bake Cycles Diffuse Irradiance Lightmap (Direct + Indirect, no Color) -> 1024x1024
lm_img = bpy.data.images.new("Kitchen_Cycles_Lightmap", width=1024, height=1024, alpha=False)
lm_img.colorspace_settings.name = 'sRGB'

# Create or get glTF Material Output node group
gltf_grp = bpy.data.node_groups.get("glTF Material Output")
if gltf_grp is None:
    gltf_grp = bpy.data.node_groups.new("glTF Material Output", 'ShaderNodeTree')
    gltf_grp.interface.new_socket(name="Occlusion", in_out='INPUT', socket_type='NodeSocketFloat')

# Attach bake target Image Texture + glTF Material Output to static materials
static_mats = set()
for o in static_objs:
    for slot in o.material_slots:
        if slot.material:
            static_mats.add(slot.material)

temp_bake_nodes = []
saved_links = []
for mat in static_mats:
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    # Temporarily set clean 0.85 diffuse for pure GI irradiance bake
    bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        bc_inp = bsdf.inputs["Base Color"]
        orig_links = [(l.from_socket, l.to_socket) for l in bc_inp.links]
        orig_val = tuple(bc_inp.default_value)
        for l in list(bc_inp.links):
            links.remove(l)
        bc_inp.default_value = (0.85, 0.85, 0.85, 1.0)
        saved_links.append((mat, bc_inp, orig_links, orig_val))

    uv_node = nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVLightmap"

    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.image = lm_img
    tex_node.name = "Bake_Lightmap_Tex"
    links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])

    # Make tex_node active so Cycles bakes into it
    for n in nodes:
        n.select = False
    tex_node.select = True
    nodes.active = tex_node
    temp_bake_nodes.append((mat, tex_node))

    out_grp = nodes.new("ShaderNodeGroup")
    out_grp.node_tree = gltf_grp
    links.new(tex_node.outputs["Color"], out_grp.inputs["Occlusion"])

# Configure Cycles for fast, clean lightmap bake
scene.render.engine = 'CYCLES'
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.cycles.bake_type = 'DIFFUSE'
scene.render.bake.use_pass_direct = True
scene.render.bake.use_pass_indirect = True
scene.render.bake.use_pass_color = False
scene.render.bake.margin = 4
scene.render.bake.use_clear = True

bpy.ops.object.select_all(action='DESELECT')
for o in static_objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = static_objs[0]

print("Baking Cycles diffuse irradiance lightmap (1024x1024)...")
bpy.ops.object.bake(type='DIFFUSE')
lm_img.pack()
print("Lightmap bake complete.")

# Restore original Base Color links/values before procedural albedo bake
for mat, bc_inp, orig_links, orig_val in saved_links:
    bc_inp.default_value = orig_val
    for f_sock, t_sock in orig_links:
        mat.node_tree.links.new(f_sock, t_sock)

# 4. Bake procedural Base Color maps for Marble Floor, Marble Wall, and Countertop Stone
def bake_procedural_basecolor(mat_name, target_objs, res=1024):
    mat = bpy.data.materials.get(mat_name)
    if not mat or not target_objs:
        return
    img = bpy.data.images.new(f"{mat_name}_BakedColor", width=res, height=res, alpha=False)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    for n in nodes:
        n.select = False
    tex_node.select = True
    nodes.active = tex_node

    # Ensure UV0 is active
    for o in target_objs:
        if len(o.data.uv_layers) == 0:
            o.data.uv_layers.new(name="UVMap")
        o.data.uv_layers[0].active = True

    bpy.ops.object.select_all(action='DESELECT')
    for o in target_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = target_objs[0]

    scene.cycles.samples = 4
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.use_clear = True
    bpy.ops.object.bake(type='DIFFUSE')
    img.pack()

    # Wire baked Base Color into Principled BSDF for glTF export
    bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        for l in list(bsdf.inputs["Base Color"].links):
            links.remove(l)
        uv0 = nodes.new("ShaderNodeUVMap")
        uv0.uv_map = target_objs[0].data.uv_layers[0].name
        links.new(uv0.outputs["UV"], tex_node.inputs["Vector"])
        links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    print(f"Baked procedural Base Color for {mat_name}")

for mname in ["Mat_Marble_Floor", "Mat_Marble_Wall", "Mat_Countertop_Stone"]:
    mobjs = [o for o in static_objs if any(s.material and s.material.name == mname for s in o.material_slots)]
    if mobjs:
        # Smart project UV0 for clean non-overlapping albedo bake
        bpy.ops.object.select_all(action='DESELECT')
        for o in mobjs:
            o.data.uv_layers[0].active = True
            o.select_set(True)
        bpy.context.view_layer.objects.active = mobjs[0]
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.01)
        bpy.ops.object.mode_set(mode='OBJECT')
        bake_procedural_basecolor(mname, mobjs, res=1024)

# 5. Select exportable collections and export GLB
bpy.ops.object.select_all(action='DESELECT')
for o in bpy.data.objects:
    if any(c.name in EXPORTABLE_COLS for c in o.users_collection) and o.type in {'MESH', 'EMPTY'}:
        o.select_set(True)

print("Exporting GLB to:", OUT_GLB)
bpy.ops.export_scene.gltf(
    filepath=OUT_GLB,
    export_format='GLB',
    use_selection=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_materials='EXPORT',
    export_image_format='JPEG',
    export_jpeg_quality=88,
    export_lights=False,
    export_cameras=False,
)
print("GLB export complete! Size MB:", os.path.getsize(OUT_GLB) / (1024 * 1024))
