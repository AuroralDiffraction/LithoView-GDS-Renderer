#!/usr/bin/env python3
"""
Ultra-photorealistic Blender Cycles semiconductor macro & FIB-SEM renderer for LithoView.

Scenes:
  wirebonded  Diced silicon die (with optional real 3D top-metal/pad geometry) mounted in a
              black alumina ceramic CLCC cavity with silver-epoxy fillet and 19 um arched
              24K gold wirebonds landing on every bondpad from `lithoview query --layers pad`.
  bare_die    Bare diced silicon die (with optional real 3D top-metal overlay and micro-chipped
              diamond-sawn edges) resting on a CNC-turned dark anodized vacuum wafer chuck.
  real_alcu   Foundry BEOL materials: polycrystalline sputtered AlCu aluminum with TiN top-cap,
              CVD tungsten vias/contacts, doped poly, and partially etched translucent SiO2
              inter-layer dielectric glass encapsulating the lower metal layers.
  real_sem    FIB-SEM delayered micrograph with polycrystalline Voronoi grain, wet-etch surface
              roughness, secondary-electron edge emission, detector shot noise, and a physically
              calibrated scale bar footer.

Run with a Python environment that has `bpy`, `pillow`, and `numpy`, or via `blender -b -P ... --`.
"""

import argparse
import datetime
import json
import math
import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFont

from _common import (
    add_area_light,
    add_camera,
    classify_layer,
    clear_scene,
    cli_argv,
    compute_scene_bounds,
    crop_die_texture,
    ensure_parent_dir,
    layer_base_name,
    set_dark_world,
    setup_compositor,
    setup_cycles,
)


def _choose_sem_scale_bar(fov_x_um):
    """Pick a standard clean scale bar length targeting ~13-18% of image width."""
    target = fov_x_um * 0.145
    candidates = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    best = min(candidates, key=lambda c: abs(math.log(max(c, 1e-6) / max(target, 1e-6))))
    if best < 1.0:
        label = f"{int(round(best * 1000))} nm"
    else:
        label = f"{int(round(best))} µm"
    return best, label


def _format_mag(fov_x_um):
    """Approximate Zeiss Polaroid-equivalent magnification (114 mm display width)."""
    mag = 114000.0 / max(fov_x_um, 1e-3)
    if mag >= 1000.0:
        return f"Mag = {mag / 1000.0:.2f} KX"
    return f"Mag = {mag:.0f} X"


def apply_camera_post(png_path, grain_sigma=1.6, vignette=0.14, sem_bar=False,
                      fov_x_um=16.0, sem_info=None):
    """Apply subtle sensor/detector shot noise, natural macro vignette, and optional SEM footer bar."""
    img = Image.open(png_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    rng = np.random.default_rng(42)

    if vignette > 0.0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        r2 = nx * nx + ny * ny
        vig = np.clip(1.0 - vignette * (r2 ** 1.4), 0.55, 1.0)[..., None]
        arr *= vig

    if grain_sigma > 0.0:
        if sem_bar:
            lum = np.mean(arr, axis=2, keepdims=True) / 255.0
            noise = rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32)
            noise *= 0.55 + 0.9 * np.sqrt(np.clip(lum, 0.02, 1.0))
            arr = arr + noise
        else:
            luma_n = rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32)
            chroma_n = rng.normal(0.0, grain_sigma * 0.35, size=(h, w, 3)).astype(np.float32)
            arr = arr + luma_n + chroma_n

    out_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if sem_bar:
        bar_h = max(64, int(h * 0.052))
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(out_img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        y0 = h - bar_h
        draw.rectangle([0, y0, w, h], fill=(10, 10, 10))
        draw.line([0, y0, w, y0], fill=(120, 120, 120), width=2)

        font_sz = max(16, int(bar_h * 0.32))
        font = None
        for fp in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "C:\\Windows\\Fonts\\consola.ttf",
        ):
            if os.path.exists(fp):
                try:
                    font = ImageFont.truetype(fp, font_sz)
                    break
                except OSError:
                    pass
        if font is None:
            font = ImageFont.load_default()

        scale_um, scale_label = _choose_sem_scale_bar(fov_x_um)
        scale_px = max(24, min(int(w * 0.16), int(round(w * (scale_um / max(fov_x_um, 1e-6))))))
        sx0 = int(w * 0.03)
        sy = y0 + int(bar_h * 0.56)
        tick = int(bar_h * 0.14)
        draw.line([sx0, sy, sx0 + scale_px, sy], fill=(235, 235, 235), width=max(3, bar_h // 22))
        draw.line([sx0, sy - tick, sx0, sy + tick], fill=(235, 235, 235), width=max(2, bar_h // 28))
        draw.line(
            [sx0 + scale_px, sy - tick, sx0 + scale_px, sy + tick],
            fill=(235, 235, 235),
            width=max(2, bar_h // 28),
        )
        text_x = max(sx0, sx0 + scale_px // 2 - int(len(scale_label) * font_sz * 0.28))
        draw.text((text_x, y0 + int(bar_h * 0.10)), scale_label, fill=(235, 235, 235), font=font)

        info = sem_info or {}
        eht = info.get("eht", "EHT = 5.00 kV")
        wd = info.get("wd", "WD = 4.1 mm")
        sig = info.get("sig", "Signal A = SE2")
        mag = info.get("mag") or _format_mag(fov_x_um)
        label = info.get("id", "LithoView · Delayered Metal Stack")
        date_str = info.get("date") or datetime.date.today().strftime("%d %b %Y")

        col1 = int(w * 0.21)
        col2 = int(w * 0.38)
        col3 = int(w * 0.56)
        r1 = y0 + int(bar_h * 0.14)
        r2 = y0 + int(bar_h * 0.54)
        draw.text((col1, r1), eht, fill=(225, 225, 225), font=font)
        draw.text((col1, r2), wd, fill=(225, 225, 225), font=font)
        draw.text((col2, r1), sig, fill=(225, 225, 225), font=font)
        draw.text((col2, r2), mag, fill=(225, 225, 225), font=font)
        draw.text((col3, r1), label, fill=(235, 235, 235), font=font)
        draw.text((col3, r2), f"FIB-SEM  |  {date_str}", fill=(180, 180, 180), font=font)
        out_img = canvas

    out_img.save(png_path, optimize=False)


def _parse_pair(spec, flag_name):
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"{flag_name} must be 'X,Y', got {spec!r}")
    return float(parts[0]), float(parts[1])


def resolve_die_geometry(crop_size, info_json=None, die_size_um=None, die_origin_um=None):
    """Resolve die width/height (mm) and GDS center (um) from --info-json, --die-size, or image aspect."""
    cw, ch = crop_size
    aspect = cw / max(ch, 1)

    if info_json:
        with open(info_json, encoding="utf-8") as f:
            info = json.load(f)
        bbox = info.get("bbox_um")
        size = info.get("size_um")
        if bbox and len(bbox) == 4:
            x0, y0, x1, y1 = [float(v) for v in bbox]
            w_um, h_um = x1 - x0, y1 - y0
            return w_um * 0.001, h_um * 0.001, ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        if size and len(size) == 2:
            w_um, h_um = float(size[0]), float(size[1])
            return w_um * 0.001, h_um * 0.001, (w_um * 0.5, h_um * 0.5)

    if die_size_um:
        w_um, h_um = _parse_pair(die_size_um, "--die-size")
        ox, oy = _parse_pair(die_origin_um, "--die-origin") if die_origin_um else (0.0, 0.0)
        return w_um * 0.001, h_um * 0.001, (ox + w_um * 0.5, oy + h_um * 0.5)

    die_x = 2.4 if abs(aspect - 1.0) < 0.1 else 2.65
    die_y = die_x / aspect
    return die_x, die_y, None


def load_real_pads(pads_json_path, die_center_um=None, pad_min_um=35.0, pad_max_um=150.0):
    """Extract deduplicated bondpad centers (mm, centered at die origin) from `lithoview query` JSON."""
    with open(pads_json_path, encoding="utf-8") as f:
        d = json.load(f)

    candidates = []
    for poly in d.get("polygons", []):
        cell = str(poly.get("cell", "")).lower()
        if "sealring" in cell or "seal_ring" in cell:
            continue
        pts = poly.get("points_um", [])
        if not pts:
            continue
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w < pad_min_um or h < pad_min_um or w > pad_max_um or h > pad_max_um:
            continue
        if max(w, h) / max(min(w, h), 1e-6) > 1.6:
            continue
        cx, cy = (min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5
        candidates.append((cx, cy, w, h))

    if len(candidates) >= 4:
        med_w = float(np.median([c[2] for c in candidates]))
        med_h = float(np.median([c[3] for c in candidates]))
        filtered = [
            (cx, cy)
            for cx, cy, w, h in candidates
            if abs(w - med_w) <= 0.35 * med_w and abs(h - med_h) <= 0.35 * med_h
        ]
        pads = filtered if filtered else [(cx, cy) for cx, cy, _, _ in candidates]
    else:
        pads = [(cx, cy) for cx, cy, _, _ in candidates]

    uniq = []
    for p in sorted(pads):
        if not any(abs(p[0] - u[0]) < 5.0 and abs(p[1] - u[1]) < 5.0 for u in uniq):
            uniq.append(p)

    if not uniq:
        raise ValueError(
            f"No bondpads within [{pad_min_um}, {pad_max_um}] um found in {pads_json_path!r}"
        )

    if die_center_um is None:
        xs = [p[0] for p in uniq]
        ys = [p[1] for p in uniq]
        cx0 = (min(xs) + max(xs)) * 0.5
        cy0 = (min(ys) + max(ys)) * 0.5
    else:
        cx0, cy0 = die_center_um

    return [((cx - cx0) * 0.001, (cy - cy0) * 0.001) for cx, cy in uniq]


def build_die_slab_with_topmetals(albedo_png, bump_png, die_x=2.4, die_y=2.4, die_h=0.30,
                                  topmetals_glb=None, micro_chipping=True, z_base=0.0):
    """Build a diced silicon slab with diamond-saw striated edges and optional 3D top-metal/pad overlay."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z_base + die_h * 0.5))
    die = bpy.context.active_object
    die.name = "SiliconDie"
    die.scale = (die_x, die_y, die_h)
    bpy.ops.object.transform_apply(scale=True)

    bev = die.modifiers.new("Chamfer", type="BEVEL")
    bev.width = min(0.013, die_h * 0.05)
    bev.segments = 3
    bpy.ops.object.modifier_apply(modifier="Chamfer")

    side_mat = bpy.data.materials.new("SawnCrystallineSilicon")
    side_mat.use_nodes = True
    nt = side_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf_s = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_s.inputs["Base Color"].default_value = (0.085, 0.098, 0.118, 1.0)
    bsdf_s.inputs["Metallic"].default_value = 0.74
    bsdf_s.inputs["Roughness"].default_value = 0.27
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (120.0, 120.0, 6.0)
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 2.8
    ns.inputs["Detail"].default_value = 10.0
    ns.inputs["Roughness"].default_value = 0.65

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 95.0 if micro_chipping else 30.0
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    mix_h = nt.nodes.new("ShaderNodeMix")
    mix_h.data_type = "FLOAT"
    mix_h.inputs["Factor"].default_value = 0.28 if micro_chipping else 0.10
    nt.links.new(ns.outputs["Fac"], mix_h.inputs["A"])
    nt.links.new(vor.outputs["Distance"], mix_h.inputs["B"])

    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.22
    bp.inputs["Distance"].default_value = 0.008
    nt.links.new(mix_h.outputs["Result"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf_s.inputs["Normal"])
    nt.links.new(bsdf_s.outputs["BSDF"], out_n.inputs["Surface"])

    top_mat = bpy.data.materials.new("ActiveDieSurface")
    top_mat.use_nodes = True
    nt = top_mat.node_tree
    nt.nodes.clear()
    out_t = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf_t = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_t.inputs["IOR"].default_value = 1.80
    if "Coat Weight" in bsdf_t.inputs:
        bsdf_t.inputs["Coat Weight"].default_value = 0.50
        bsdf_t.inputs["Coat Roughness"].default_value = 0.065
        bsdf_t.inputs["Coat IOR"].default_value = 1.60

    img_albedo = bpy.data.images.load(albedo_png)
    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.image = img_albedo
    tex_albedo.interpolation = "Cubic"

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.12
    hsv.inputs["Value"].default_value = 1.08
    nt.links.new(tex_albedo.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf_t.inputs["Base Color"])

    img_bump = bpy.data.images.load(bump_png)
    img_bump.colorspace_settings.name = "Non-Color"
    tex_bump = nt.nodes.new("ShaderNodeTexImage")
    tex_bump.image = img_bump
    tex_bump.interpolation = "Cubic"

    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.inputs["From Min"].default_value = 0.0
    mr_r.inputs["From Max"].default_value = 1.0
    mr_r.inputs["To Min"].default_value = 0.28
    mr_r.inputs["To Max"].default_value = 0.14
    nt.links.new(tex_bump.outputs["Color"], mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf_t.inputs["Roughness"])

    mr_m = nt.nodes.new("ShaderNodeMapRange")
    mr_m.inputs["From Min"].default_value = 0.08
    mr_m.inputs["From Max"].default_value = 0.55
    mr_m.inputs["To Min"].default_value = 0.22
    mr_m.inputs["To Max"].default_value = 0.72
    nt.links.new(tex_bump.outputs["Color"], mr_m.inputs["Value"])
    nt.links.new(mr_m.outputs["Result"], bsdf_t.inputs["Metallic"])

    bump_t = nt.nodes.new("ShaderNodeBump")
    bump_t.inputs["Strength"].default_value = 0.16
    bump_t.inputs["Distance"].default_value = 0.005
    nt.links.new(tex_bump.outputs["Color"], bump_t.inputs["Height"])
    nt.links.new(bump_t.outputs["Normal"], bsdf_t.inputs["Normal"])

    nt.links.new(bsdf_t.outputs["BSDF"], out_t.inputs["Surface"])

    die.data.materials.append(side_mat)
    die.data.materials.append(top_mat)

    mesh = die.data
    uv_layer = mesh.uv_layers.new(name="UVMap") if not mesh.uv_layers else mesh.uv_layers.active
    for poly in mesh.polygons:
        if poly.normal.z > 0.98:
            poly.material_index = 1
            for loop_idx in poly.loop_indices:
                v = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
                u = (v.x + die_x * 0.5) / die_x
                w = (v.y + die_y * 0.5) / die_y
                uv_layer.data[loop_idx].uv = (u, w)
        else:
            poly.material_index = 0

    z_pad_top = z_base + die_h
    top_root = None

    if topmetals_glb:
        existing = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=topmetals_glb)
        imported = [o for o in bpy.data.objects if o not in existing]
        imported_meshes = [o for o in imported if o.type == "MESH"]

        al_pad_mat = bpy.data.materials.new("RealAlCuPad")
        al_pad_mat.use_nodes = True
        nt = al_pad_mat.node_tree
        nt.nodes.clear()
        out_p = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_p = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_p.inputs["Base Color"].default_value = (0.78, 0.80, 0.83, 1.0)
        bsdf_p.inputs["Metallic"].default_value = 0.98
        bsdf_p.inputs["Roughness"].default_value = 0.22
        vor_p = nt.nodes.new("ShaderNodeTexVoronoi")
        vor_p.inputs["Scale"].default_value = 600.0
        bp_p = nt.nodes.new("ShaderNodeBump")
        bp_p.inputs["Strength"].default_value = 0.08
        bp_p.inputs["Distance"].default_value = 0.002
        tc_p = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc_p.outputs["Object"], vor_p.inputs["Vector"])
        nt.links.new(vor_p.outputs["Distance"], bp_p.inputs["Height"])
        nt.links.new(bp_p.outputs["Normal"], bsdf_p.inputs["Normal"])
        nt.links.new(bsdf_p.outputs["BSDF"], out_p.inputs["Surface"])

        tm_mat = bpy.data.materials.new("RealTopMetal")
        tm_mat.use_nodes = True
        nt = tm_mat.node_tree
        nt.nodes.clear()
        out_m = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_m = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_m.inputs["Base Color"].default_value = (0.76, 0.72, 0.60, 1.0)
        bsdf_m.inputs["Metallic"].default_value = 0.95
        bsdf_m.inputs["Roughness"].default_value = 0.24
        if "Coat Weight" in bsdf_m.inputs:
            bsdf_m.inputs["Coat Weight"].default_value = 0.6
            bsdf_m.inputs["Coat Roughness"].default_value = 0.06
        nt.links.new(bsdf_m.outputs["BSDF"], out_m.inputs["Surface"])

        # Keep pad openings and the single highest metal layer visible so lower routing doesn't hide the optical map
        metal_z = []
        for o in imported_meshes:
            lname = layer_base_name(o.name)
            kind, _ = classify_layer(lname)
            if kind == "metal":
                _, o_max = compute_scene_bounds([o])
                metal_z.append((o_max.z, o))
        highest_metal = max(metal_z, key=lambda x: x[0])[1] if metal_z else None

        visible_meshes = []
        for o in imported_meshes:
            o.data.polygons.foreach_set("use_smooth", [False] * len(o.data.polygons))
            o.data.update()
            lname = layer_base_name(o.name)
            o.data.materials.clear()
            if "pad" in lname:
                o.data.materials.append(al_pad_mat)
                visible_meshes.append(o)
            elif o is highest_metal:
                o.data.materials.append(tm_mat)
                visible_meshes.append(o)
            else:
                o.hide_render = True
                o.hide_viewport = True

        top_root = bpy.data.objects.new("TopMetalsRoot", None)
        bpy.context.collection.objects.link(top_root)
        z_scale = 0.00105
        if visible_meshes:
            vis_min, vis_max = compute_scene_bounds(visible_meshes)
            # Seat the bottom of the visible top metal flush on the die top face (+0.5 um anti-z-fighting)
            top_root.location = (0.0, 0.0, z_base + die_h - vis_min.z * z_scale + 0.0005)
            z_pad_top = top_root.location.z + vis_max.z * z_scale
        else:
            top_root.location = (0.0, 0.0, z_base + die_h)
        top_root.scale = (0.001, 0.001, z_scale)

        for o in imported:
            if o.parent is None:
                o.parent = top_root

    return die, top_root, z_pad_top


def make_gold_material(name="Gold24K", rough=0.14, color=(0.98, 0.76, 0.28)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 180.0
    ns.inputs["Detail"].default_value = 6.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.25
    mr.inputs["From Max"].default_value = 0.75
    mr.inputs["To Min"].default_value = max(0.06, rough - 0.04)
    mr.inputs["To Max"].default_value = rough + 0.06
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_ceramic_material(name="BlackAluminaCeramic"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.024, 0.025, 0.029, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.05
    bsdf.inputs["Roughness"].default_value = 0.56
    bsdf.inputs["IOR"].default_value = 1.65
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 340.0
    ns.inputs["Detail"].default_value = 12.0
    ns.inputs["Roughness"].default_value = 0.75
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.14
    bp.inputs["Distance"].default_value = 0.004
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def render_wirebonded_package(flat_png, pads_json, out_path, topmetals_glb=None,
                              info_json=None, die_size_um=None, die_origin_um=None,
                              pad_min_um=25.0, pad_max_um=160.0,
                              width=3840, height=2160, samples=256,
                              azim_deg=31.0, elev_deg=34.5, dist_mult=2.16,
                              lens_mm=105.0, fstop=5.0, device="auto"):
    """Render a macro photo of a silicon die wirebonded in a black alumina ceramic CLCC cavity."""
    t0 = time.time()
    ensure_parent_dir(out_path)

    with tempfile.TemporaryDirectory(prefix="lithoview_wirebond_") as tmp_dir:
        albedo_png = os.path.join(tmp_dir, "albedo.png")
        bump_png = os.path.join(tmp_dir, "bump.png")
        crop_sz = crop_die_texture(flat_png, albedo_png, bump_png, gamma=0.78)
        die_x, die_y, die_center_um = resolve_die_geometry(
            crop_sz, info_json=info_json, die_size_um=die_size_um, die_origin_um=die_origin_um
        )
        pads = load_real_pads(
            pads_json, die_center_um=die_center_um, pad_min_um=pad_min_um, pad_max_um=pad_max_um
        )
        print(
            f"[Wirebond] Die {die_x:.3f} x {die_y:.3f} mm, {len(pads)} bondpads",
            flush=True,
        )

        clear_scene()
        scene = bpy.context.scene
        setup_cycles(
            scene, width, height, samples=samples, device=device,
            adaptive_threshold=0.012, max_bounces=10, transmission_bounces=8,
            sample_clamp_indirect=12.0,
        )
        set_dark_world(scene, strength=0.04, color=(0.008, 0.010, 0.014, 1.0))
        setup_compositor(
            scene, glare_mix=-0.78, glare_threshold=1.20, dispersion=0.0022, distortion=-0.004
        )

        gold_wire_mat = make_gold_material("GoldWire24K", rough=0.11, color=(1.0, 0.79, 0.30))
        gold_finger_mat = make_gold_material("NiAuFinger", rough=0.18, color=(0.94, 0.74, 0.32))
        ceramic_mat = make_ceramic_material()

        hx, hy = die_x * 0.5, die_y * 0.5
        die_span = max(die_x, die_y)
        cavity_gap = max(0.28, die_span * 0.145)
        shelf_w = max(0.65, die_span * 0.35)
        rim_in_x = hx + cavity_gap + shelf_w * 0.82
        rim_in_y = hy + cavity_gap + shelf_w * 0.82
        rim_out_x = rim_in_x + max(1.6, die_span * 0.82)
        rim_out_y = rim_in_y + max(1.6, die_span * 0.82)

        # 1. Gold-plated cavity floor (die paddle)
        bpy.ops.mesh.primitive_plane_add(size=max(rim_out_x, rim_out_y) * 2.1, location=(0.0, 0.0, 0.0))
        paddle = bpy.context.active_object
        paddle.name = "GoldDiePaddle"
        paddle.data.materials.append(make_gold_material("CavityGoldFloor", rough=0.28, color=(0.86, 0.68, 0.32)))

        # 2. Silver-filled die-attach epoxy fillet around the die base
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.032))
        epoxy = bpy.context.active_object
        epoxy.name = "DieAttachEpoxy"
        epoxy.scale = (die_x + 0.16, die_y + 0.16, 0.064)
        bpy.ops.object.transform_apply(scale=True)
        bev_e = epoxy.modifiers.new("Fillet", type="BEVEL")
        bev_e.width = 0.045
        bev_e.segments = 4
        bpy.ops.object.modifier_apply(modifier="Fillet")
        emat = bpy.data.materials.new("ConductiveEpoxy")
        emat.use_nodes = True
        bsdf_e = emat.node_tree.nodes["Principled BSDF"]
        bsdf_e.inputs["Base Color"].default_value = (0.04, 0.042, 0.046, 1.0)
        bsdf_e.inputs["Metallic"].default_value = 0.35
        bsdf_e.inputs["Roughness"].default_value = 0.22
        if "Coat Weight" in bsdf_e.inputs:
            bsdf_e.inputs["Coat Weight"].default_value = 0.75
            bsdf_e.inputs["Coat Roughness"].default_value = 0.12
        epoxy.data.materials.append(emat)

        # 3. Physical silicon die sitting on epoxy
        z_die_base = 0.025
        die_h = 0.30
        _, _, z_pad_top = build_die_slab_with_topmetals(
            albedo_png, bump_png, die_x=die_x, die_y=die_y, die_h=die_h,
            topmetals_glb=topmetals_glb, micro_chipping=True, z_base=z_die_base,
        )

        # 4. Black alumina ceramic stepped cavity walls (inner shelf + outer seal rim)
        def add_hollow_frame(name, in_hx, in_hy, out_hx, out_hy, z0, z1, mat):
            tx = out_hx - in_hx
            ty = out_hy - in_hy
            h = z1 - z0
            zc = (z0 + z1) * 0.5
            mid_x = (in_hx + out_hx) * 0.5
            mid_y = (in_hy + out_hy) * 0.5
            specs = [
                ((0.0, mid_y, zc), (out_hx * 2.0, ty, h)),
                ((0.0, -mid_y, zc), (out_hx * 2.0, ty, h)),
                ((-mid_x, 0.0, zc), (tx, in_hy * 2.0, h)),
                ((mid_x, 0.0, zc), (tx, in_hy * 2.0, h)),
            ]
            for idx, (loc, sc) in enumerate(specs):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
                b = bpy.context.active_object
                b.name = f"{name}_{idx}"
                b.scale = sc
                bpy.ops.object.transform_apply(scale=True)
                bv = b.modifiers.new("Bevel", type="BEVEL")
                bv.width = 0.018
                bv.segments = 2
                bpy.ops.object.modifier_apply(modifier="Bevel")
                b.data.materials.append(mat)

        z_shelf = 0.24
        shelf_in_x, shelf_in_y = hx + cavity_gap, hy + cavity_gap
        shelf_out_x, shelf_out_y = shelf_in_x + shelf_w, shelf_in_y + shelf_w
        add_hollow_frame("CeramicShelf", shelf_in_x, shelf_in_y, shelf_out_x, shelf_out_y, 0.0, z_shelf, ceramic_mat)
        add_hollow_frame("CeramicRim", rim_in_x, rim_in_y, rim_out_x, rim_out_y, 0.0, 0.78, ceramic_mat)

        # 5. Gold bond fingers and 19 um arched 24K gold wirebonds
        rng = random.Random(2026)
        curve_data = bpy.data.curves.new("GoldBondWires", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 18
        curve_data.bevel_depth = 0.0095  # 19 um wire diameter
        curve_data.bevel_resolution = 6

        bm_balls = bmesh.new()
        bm_fingers = bmesh.new()
        finger_in_margin = 0.05
        finger_len = min(0.60, shelf_w * 0.72)

        for px, py in pads:
            if abs(px) / max(hx, 1e-6) > abs(py) / max(hy, 1e-6):
                sx = 1.0 if px > 0 else -1.0
                fx_in = sx * (shelf_in_x + finger_in_margin)
                fx_out = sx * (shelf_in_x + finger_in_margin + finger_len)
                fy = py * 1.24
                stitch = Vector((sx * (shelf_in_x + finger_in_margin + finger_len * 0.36), fy, z_shelf + 0.012))
                m = Matrix.Translation(((fx_in + fx_out) * 0.5, fy, z_shelf + 0.008)) @ Matrix.Diagonal(
                    (abs(fx_out - fx_in), 0.062, 0.016, 1.0)
                )
                bmesh.ops.create_cube(bm_fingers, size=1.0, matrix=m)
            else:
                sy = 1.0 if py > 0 else -1.0
                fy_in = sy * (shelf_in_y + finger_in_margin)
                fy_out = sy * (shelf_in_y + finger_in_margin + finger_len)
                fx = px * 1.24
                stitch = Vector((fx, sy * (shelf_in_y + finger_in_margin + finger_len * 0.36), z_shelf + 0.012))
                m = Matrix.Translation((fx, (fy_in + fy_out) * 0.5, z_shelf + 0.008)) @ Matrix.Diagonal(
                    (0.062, abs(fy_out - fy_in), 0.016, 1.0)
                )
                bmesh.ops.create_cube(bm_fingers, size=1.0, matrix=m)

            jx = rng.uniform(-0.003, 0.003)
            jy = rng.uniform(-0.003, 0.003)
            p0 = Vector((px + jx, py + jy, z_pad_top))
            ball_m = Matrix.Translation((p0.x, p0.y, p0.z + 0.008)) @ Matrix.Diagonal((0.022, 0.022, 0.011, 1.0))
            bmesh.ops.create_uvsphere(bm_balls, u_segments=12, v_segments=8, radius=1.0, matrix=ball_m)

            loop_h = 0.235 + rng.uniform(-0.012, 0.014)
            p1 = Vector((p0.x, p0.y, p0.z + 0.095))
            p2 = p0.lerp(stitch, 0.24)
            p2.z = z_pad_top + loop_h
            p3 = p0.lerp(stitch, 0.65)
            p3.z = z_pad_top + loop_h * 0.68
            p4 = Vector((stitch.x, stitch.y, stitch.z + 0.005))

            sp = curve_data.splines.new("NURBS")
            pts = [p0, p1, p2, p3, p4]
            sp.points.add(len(pts) - 1)
            for i, pt in enumerate(pts):
                sp.points[i].co = (pt.x, pt.y, pt.z, 1.0)
            sp.use_endpoint_u = True
            sp.order_u = 4

        wire_obj = bpy.data.objects.new("GoldBondWires", curve_data)
        bpy.context.collection.objects.link(wire_obj)
        wire_obj.data.materials.append(gold_wire_mat)

        mesh_balls = bpy.data.meshes.new("GoldBallBonds")
        bm_balls.to_mesh(mesh_balls)
        bm_balls.free()
        obj_balls = bpy.data.objects.new("GoldBallBonds", mesh_balls)
        bpy.context.collection.objects.link(obj_balls)
        obj_balls.data.materials.append(gold_wire_mat)

        mesh_fingers = bpy.data.meshes.new("GoldLeadFingers")
        bm_fingers.to_mesh(mesh_fingers)
        bm_fingers.free()
        obj_fingers = bpy.data.objects.new("GoldLeadFingers", mesh_fingers)
        bpy.context.collection.objects.link(obj_fingers)
        obj_fingers.data.materials.append(gold_finger_mat)

        # 6. Camera and studio lighting scaled to die span
        scale_f = die_span / 2.4
        target = Vector((0.0, 0.0, z_pad_top + 0.02))
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        dist = die_span * dist_mult * (lens_mm / 50.0)
        cam_pos = target + Vector((
            dist * math.cos(el) * math.sin(az),
            -dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        ))
        add_camera(scene, cam_pos, target, lens_mm=lens_mm, fstop=fstop, focus_point=target, use_dof=True)

        e2 = scale_f ** 2
        add_area_light("KeySoftbox", target + Vector((-6.5 * scale_f, -3.5 * scale_f, 6.2 * scale_f)), target, 72.0 * e2, 6.5 * scale_f, 4.5 * scale_f, (1.0, 0.97, 0.92), 90.0)
        add_area_light("WarmGoldRim", target + Vector((6.2 * scale_f, 4.5 * scale_f, 3.0 * scale_f)), target, 75.0 * e2, 5.5 * scale_f, 1.5 * scale_f, (1.0, 0.90, 0.74), 65.0)
        add_area_light("CoolFillStrip", target + Vector((-4.2 * scale_f, 6.5 * scale_f, 4.8 * scale_f)), target, 14.0 * e2, 7.0 * scale_f, 2.5 * scale_f, (0.80, 0.90, 1.0), 75.0)
        add_area_light("LowSideAccent", target + Vector((-5.5 * scale_f, -5.0 * scale_f, 1.4 * scale_f)), target, 34.0 * e2, 3.5 * scale_f, 1.0 * scale_f, (1.0, 0.92, 0.84), 70.0)

        scene.render.filepath = os.path.abspath(out_path)
        bpy.ops.render.render(write_still=True)

    apply_camera_post(out_path, grain_sigma=1.5, vignette=0.14, sem_bar=False)
    print(f"[Done] wirebonded {out_path} in {time.time() - t0:.1f}s", flush=True)


def render_bare_die_on_chuck(flat_png, out_path, topmetals_glb=None,
                             info_json=None, die_size_um=None, die_origin_um=None,
                             width=3840, height=2160, samples=256,
                             azim_deg=26.0, elev_deg=31.0, dist_mult=1.65,
                             lens_mm=105.0, fstop=4.8, die_rot_deg=-6.5, device="auto"):
    """Render a cleanroom macro photograph of a bare diced silicon die on a CNC-turned vacuum chuck."""
    t0 = time.time()
    ensure_parent_dir(out_path)

    with tempfile.TemporaryDirectory(prefix="lithoview_baredie_") as tmp_dir:
        albedo_png = os.path.join(tmp_dir, "albedo.png")
        bump_png = os.path.join(tmp_dir, "bump.png")
        crop_sz = crop_die_texture(flat_png, albedo_png, bump_png, gamma=0.78)
        die_x, die_y, _ = resolve_die_geometry(
            crop_sz, info_json=info_json, die_size_um=die_size_um, die_origin_um=die_origin_um
        )
        aspect = die_x / max(die_y, 1e-6)
        if not topmetals_glb:
            # Normalize macro blocks without 3D overlays to studio display scale while preserving exact aspect ratio
            long_side = 2.4 if abs(aspect - 1.0) < 0.1 else 2.65
            if aspect >= 1.0:
                die_x, die_y = long_side, long_side / aspect
            else:
                die_x, die_y = long_side * aspect, long_side
        die_span = max(die_x, die_y)
        base_h = 0.30 if abs(aspect - 1.0) < 0.1 else 0.24
        die_h = min(base_h, die_span * 0.14)
        scale_f = die_span / 2.4

        clear_scene()
        scene = bpy.context.scene
        setup_cycles(
            scene, width, height, samples=samples, device=device,
            adaptive_threshold=0.012, max_bounces=10, transmission_bounces=8,
            sample_clamp_indirect=12.0,
        )
        set_dark_world(scene, strength=0.04, color=(0.008, 0.011, 0.016, 1.0))
        setup_compositor(
            scene, glare_mix=-0.80, glare_threshold=1.22, dispersion=0.0020, distortion=-0.004
        )

        die, top_root, _ = build_die_slab_with_topmetals(
            albedo_png, bump_png, die_x=die_x, die_y=die_y, die_h=die_h,
            topmetals_glb=topmetals_glb, micro_chipping=True, z_base=0.0,
        )
        rot_z = math.radians(die_rot_deg)
        die.rotation_euler.z = rot_z
        if top_root is not None:
            top_root.rotation_euler.z = rot_z

        bpy.ops.mesh.primitive_cylinder_add(
            vertices=128, radius=18.0 * scale_f, depth=1.0 * scale_f, location=(0.0, 0.0, -0.5 * scale_f)
        )
        chuck = bpy.context.active_object
        chuck.name = "VacuumChuck"

        cmat = bpy.data.materials.new("TurnedAnodizedChuck")
        cmat.use_nodes = True
        nt = cmat.node_tree
        nt.nodes.clear()
        out_c = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_c = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_c.inputs["Base Color"].default_value = (0.018, 0.020, 0.025, 1.0)
        bsdf_c.inputs["Metallic"].default_value = 0.78
        bsdf_c.inputs["Roughness"].default_value = 0.30

        tc = nt.nodes.new("ShaderNodeTexCoord")
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.wave_type = "RINGS"
        wave.rings_direction = "Z"
        wave.inputs["Scale"].default_value = 28.0 / max(scale_f, 0.2)
        wave.inputs["Distortion"].default_value = 0.4
        wave.inputs["Detail"].default_value = 3.0

        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 220.0 / max(scale_f, 0.2)
        ns.inputs["Detail"].default_value = 8.0

        mix_b = nt.nodes.new("ShaderNodeMix")
        mix_b.data_type = "FLOAT"
        mix_b.inputs["Factor"].default_value = 0.35
        nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
        nt.links.new(wave.outputs["Fac"], mix_b.inputs["A"])
        nt.links.new(ns.outputs["Fac"], mix_b.inputs["B"])

        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.07
        bp.inputs["Distance"].default_value = 0.004
        nt.links.new(mix_b.outputs["Result"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf_c.inputs["Normal"])
        nt.links.new(bsdf_c.outputs["BSDF"], out_c.inputs["Surface"])
        chuck.data.materials.append(cmat)

        groove_r = math.hypot(die_x, die_y) * 0.78
        bpy.ops.mesh.primitive_torus_add(
            major_radius=groove_r,
            minor_radius=0.05 * scale_f,
            major_segments=128,
            minor_segments=16,
            location=(0.0, 0.0, -0.025 * scale_f),
        )
        groove = bpy.context.active_object
        groove.name = "VacuumGrooveRim"
        gmat = bpy.data.materials.new("MachinedRim")
        gmat.use_nodes = True
        bsdf_g = gmat.node_tree.nodes["Principled BSDF"]
        bsdf_g.inputs["Base Color"].default_value = (0.010, 0.011, 0.014, 1.0)
        bsdf_g.inputs["Metallic"].default_value = 0.85
        bsdf_g.inputs["Roughness"].default_value = 0.25
        groove.data.materials.append(gmat)

        target = Vector((0.0, 0.0, die_h * 0.80))
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        dist = die_span * dist_mult * (lens_mm / 50.0)
        cam_pos = target + Vector((
            dist * math.cos(el) * math.sin(az),
            -dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        ))
        add_camera(scene, cam_pos, target, lens_mm=lens_mm, fstop=fstop,
                   focus_point=Vector((0.0, 0.0, die_h)), use_dof=True)

        e2 = scale_f ** 2
        add_area_light("KeySoftbox", target + Vector((-6.2 * scale_f, -3.2 * scale_f, 5.8 * scale_f)), target, 66.0 * e2, 6.0 * scale_f, 4.5 * scale_f, (1.0, 0.97, 0.93), 90.0)
        add_area_light("SheenStrip", target + Vector((-3.6 * scale_f, 6.2 * scale_f, 4.6 * scale_f)), target, 7.5 * e2, 7.0 * scale_f, 2.8 * scale_f, (0.86, 0.93, 1.0), 70.0)
        add_area_light("CoolRimStrip", target + Vector((6.0 * scale_f, 4.0 * scale_f, 2.0 * scale_f)), target, 50.0 * e2, 4.5 * scale_f, 1.1 * scale_f, (0.74, 0.87, 1.0), 65.0)
        add_area_light("SideRakingLight", target + Vector((-5.5 * scale_f, -4.5 * scale_f, 1.0 * scale_f)), target, 34.0 * e2, 3.2 * scale_f, 0.8 * scale_f, (1.0, 0.90, 0.80), 70.0)

        scene.render.filepath = os.path.abspath(out_path)
        bpy.ops.render.render(write_still=True)

    apply_camera_post(out_path, grain_sigma=1.6, vignette=0.14, sem_bar=False)
    print(f"[Done] bare_die {out_path} in {time.time() - t0:.1f}s", flush=True)


def make_foundry_alcu_material(name, top_tint=(0.82, 0.78, 0.70), side_tint=(0.74, 0.77, 0.81),
                               grain_scale=18.0, bevel_radius=0.022, rough_base=0.22):
    """Sputtered polycrystalline AlCu aluminum with TiN anti-reflective top-cap and RIE sidewalls."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 1.0

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])

    top_mask = nt.nodes.new("ShaderNodeMapRange")
    top_mask.inputs["From Min"].default_value = 0.55
    top_mask.inputs["From Max"].default_value = 0.85
    nt.links.new(sep.outputs["Z"], top_mask.inputs["Value"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = grain_scale
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    grain_r = nt.nodes.new("ShaderNodeMapRange")
    grain_r.inputs["From Min"].default_value = 0.0
    grain_r.inputs["From Max"].default_value = 1.0
    grain_r.inputs["To Min"].default_value = max(0.08, rough_base - 0.04)
    grain_r.inputs["To Max"].default_value = rough_base + 0.07
    nt.links.new(vor.outputs["Color"], grain_r.inputs["Value"])
    nt.links.new(grain_r.outputs["Result"], bsdf.inputs["Roughness"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs["A"].default_value = (*side_tint, 1.0)
    col_mix.inputs["B"].default_value = (*top_tint, 1.0)
    nt.links.new(top_mask.outputs["Result"], col_mix.inputs["Factor"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 2.0
    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.7
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.55
    nt.links.new(col_mix.outputs["Result"], ao_mix.inputs["A"])
    nt.links.new(ao_pow.outputs["Value"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

    bevel = nt.nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = bevel_radius

    mp_rie = nt.nodes.new("ShaderNodeMapping")
    mp_rie.inputs["Scale"].default_value = (42.0, 42.0, 4.0)
    ns_rie = nt.nodes.new("ShaderNodeTexNoise")
    ns_rie.inputs["Scale"].default_value = 1.0
    ns_rie.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], mp_rie.inputs["Vector"])
    nt.links.new(mp_rie.outputs["Vector"], ns_rie.inputs["Vector"])

    mix_bump = nt.nodes.new("ShaderNodeMix")
    mix_bump.data_type = "FLOAT"
    mix_bump.inputs["Factor"].default_value = 0.45
    nt.links.new(vor.outputs["Distance"], mix_bump.inputs["A"])
    nt.links.new(ns_rie.outputs["Fac"], mix_bump.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.09
    bump.inputs["Distance"].default_value = 0.018
    nt.links.new(mix_bump.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def render_real_foundry_alcu(glb_path, out_path, width=3840, height=2160, samples=256,
                             azim_deg=36.0, elev_deg=24.0, dist_mult=1.40,
                             lens_mm=85.0, fstop=3.2, z_exag=1.0, ild_height=None, device="auto"):
    """Render foundry AlCu + tungsten vias + partially-etched translucent SiO2 dielectric."""
    t0 = time.time()
    ensure_parent_dir(out_path)
    clear_scene()
    scene = bpy.context.scene
    setup_cycles(
        scene, width, height, samples=samples, device=device,
        adaptive_threshold=0.012, max_bounces=10, transmission_bounces=8,
        sample_clamp_indirect=12.0,
    )
    set_dark_world(scene, strength=0.10, color=(0.010, 0.013, 0.018, 1.0))
    setup_compositor(
        scene, glare_mix=-0.82, glare_threshold=1.20, dispersion=0.0020, distortion=-0.004
    )

    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in mesh_objs:
        o.data.polygons.foreach_set("use_smooth", [False] * len(o.data.polygons))
        o.data.update()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bm.to_mesh(o.data)
        bm.free()
    if abs(z_exag - 1.0) > 1e-4:
        for o in bpy.data.objects:
            if o.parent is None:
                o.scale.z *= z_exag
        bpy.context.view_layer.update()

    mat_tm2 = make_foundry_alcu_material("AlCu_Top2", (0.86, 0.80, 0.68), (0.78, 0.80, 0.84), grain_scale=28.0, bevel_radius=0.050, rough_base=0.22)
    mat_tm1 = make_foundry_alcu_material("AlCu_Top1", (0.83, 0.80, 0.74), (0.76, 0.79, 0.83), grain_scale=30.0, bevel_radius=0.042, rough_base=0.22)
    mat_m_hi = make_foundry_alcu_material("AlCu_Hi", (0.80, 0.78, 0.75), (0.74, 0.77, 0.82), grain_scale=34.0, bevel_radius=0.024, rough_base=0.20)
    mat_m_lo = make_foundry_alcu_material("AlCu_Lo", (0.77, 0.79, 0.83), (0.70, 0.74, 0.80), grain_scale=38.0, bevel_radius=0.016, rough_base=0.19)
    mat_w = make_foundry_alcu_material("CVD_Tungsten", (0.40, 0.41, 0.44), (0.36, 0.37, 0.40), grain_scale=32.0, bevel_radius=0.012, rough_base=0.34)
    mat_poly = make_foundry_alcu_material("DopedPoly", (0.28, 0.24, 0.22), (0.24, 0.21, 0.20), grain_scale=40.0, bevel_radius=0.008, rough_base=0.28)
    mat_si = make_foundry_alcu_material("MonocrystallineSi", (0.07, 0.085, 0.10), (0.06, 0.07, 0.085), grain_scale=8.0, bevel_radius=0.02, rough_base=0.09)

    for o in mesh_objs:
        lname = layer_base_name(o.name)
        kind, level = classify_layer(lname)
        o.data.materials.clear()
        if kind == "metal":
            if level >= 7:
                o.data.materials.append(mat_tm2)
            elif level == 6:
                o.data.materials.append(mat_tm1)
            elif level >= 4:
                o.data.materials.append(mat_m_hi)
            else:
                o.data.materials.append(mat_m_lo)
        elif kind in ("via", "contact"):
            o.data.materials.append(mat_w)
        elif kind == "mim":
            o.data.materials.append(mat_m_hi)
        elif kind == "poly":
            o.data.materials.append(mat_poly)
        else:
            o.data.materials.append(mat_si)

    mins, maxs = compute_scene_bounds(mesh_objs)
    center = (mins + maxs) * 0.5
    size = maxs - mins
    span = max(size.x, size.y, size.z)

    # Partially-etched translucent SiO2 inter-layer dielectric encapsulating lower layers
    if ild_height is None:
        ild_h = min(max(maxs.z * 0.20, 0.8), 2.2) if maxs.z > 1.2 else 0.0
    else:
        ild_h = max(0.0, float(ild_height))

    if ild_h > 0.0 and size.x > 0.4 and size.y > 0.4:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(center.x, center.y, ild_h * 0.5))
        ild = bpy.context.active_object
        ild.name = "EtchedSiO2Dielectric"
        ild.scale = (size.x - 0.15, size.y - 0.15, ild_h)
        bpy.ops.object.transform_apply(scale=True)

        sio2_mat = bpy.data.materials.new("SiO2_Glass_ILD")
        sio2_mat.use_nodes = True
        nt = sio2_mat.node_tree
        nt.nodes.clear()
        out_g = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_g = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_g.inputs["Base Color"].default_value = (0.78, 0.90, 0.92, 1.0)
        bsdf_g.inputs["IOR"].default_value = 1.46
        bsdf_g.inputs["Roughness"].default_value = 0.14
        if "Transmission Weight" in bsdf_g.inputs:
            bsdf_g.inputs["Transmission Weight"].default_value = 0.88
        tc_g = nt.nodes.new("ShaderNodeTexCoord")
        ns_g = nt.nodes.new("ShaderNodeTexNoise")
        ns_g.inputs["Scale"].default_value = 12.0
        ns_g.inputs["Detail"].default_value = 6.0
        bp_g = nt.nodes.new("ShaderNodeBump")
        bp_g.inputs["Strength"].default_value = 0.06
        bp_g.inputs["Distance"].default_value = 0.02
        nt.links.new(tc_g.outputs["Object"], ns_g.inputs["Vector"])
        nt.links.new(ns_g.outputs["Fac"], bp_g.inputs["Height"])
        nt.links.new(bp_g.outputs["Normal"], bsdf_g.inputs["Normal"])
        nt.links.new(bsdf_g.outputs["BSDF"], out_g.inputs["Surface"])
        ild.data.materials.append(sio2_mat)

    bpy.ops.mesh.primitive_plane_add(size=span * 12.0, location=(center.x, center.y, mins.z - 0.02))
    floor = bpy.context.active_object
    floor.data.materials.append(mat_si)

    target = Vector((center.x, center.y, mins.z + size.z * 0.50))
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    dist = span * dist_mult * (lens_mm / 50.0)
    cam_pos = target + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    add_camera(scene, cam_pos, target, lens_mm=lens_mm, fstop=fstop, focus_point=target, use_dof=True)

    s = span
    add_area_light("HalogenKey", target + Vector((-s * 1.2, -s * 1.1, s * 1.6)), target, 32.0 * (s ** 2), s * 1.8, s * 1.1, (1.0, 0.93, 0.82), 80.0)
    add_area_light("DarkfieldRim", target + Vector((s * 1.6, s * 1.4, s * 0.85)), target, 42.0 * (s ** 2), s * 2.4, s * 0.45, (0.72, 0.86, 1.0), 65.0)
    add_area_light("CoolFill", target + Vector((s * 1.4, -s * 1.2, s * 0.9)), target, 9.0 * (s ** 2), s * 2.0, s * 1.5, (0.85, 0.92, 1.0), 115.0)
    add_area_light("OverheadStrip", target + Vector((0.0, s * 0.3, s * 2.3)), target, 12.0 * (s ** 2), s * 2.5, s * 0.20, (1.0, 0.98, 0.95), 50.0)

    scene.render.filepath = os.path.abspath(out_path)
    bpy.ops.render.render(write_still=True)
    apply_camera_post(out_path, grain_sigma=1.5, vignette=0.12, sem_bar=False)
    print(f"[Done] real_alcu {out_path} in {time.time() - t0:.1f}s", flush=True)


def make_ultra_sem_material(name, base_gray=0.22, edge_boost=0.92, bevel_radius=0.022, grain_scale=28.0):
    """FIB-SEM shader with polycrystalline Voronoi grain, grazing SE2 edge emission, and trench AO."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")

    bevel = nt.nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = bevel_radius

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = grain_scale
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 65.0
    ns.inputs["Detail"].default_value = 12.0
    ns.inputs["Roughness"].default_value = 0.75
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    h_mix = nt.nodes.new("ShaderNodeMix")
    h_mix.data_type = "FLOAT"
    h_mix.inputs["Factor"].default_value = 0.55
    nt.links.new(vor.outputs["Distance"], h_mix.inputs["A"])
    nt.links.new(ns.outputs["Fac"], h_mix.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.24
    bump.inputs["Distance"].default_value = 0.028
    nt.links.new(h_mix.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bevel.outputs["Normal"], bump.inputs["Normal"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.45
    nt.links.new(bump.outputs["Normal"], lw.inputs["Normal"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.12
    ramp.color_ramp.elements[0].color = (base_gray, base_gray, base_gray, 1.0)
    ramp.color_ramp.elements[1].position = 0.84
    ramp.color_ramp.elements[1].color = (edge_boost, edge_boost, edge_boost, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 3.2
    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 2.4
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 0.94
    nt.links.new(ramp.outputs["Color"], mul.inputs["A"])
    nt.links.new(ao_pow.outputs["Value"], mul.inputs["B"])

    grain_ov = nt.nodes.new("ShaderNodeMix")
    grain_ov.data_type = "RGBA"
    grain_ov.blend_type = "OVERLAY"
    grain_ov.inputs["Factor"].default_value = 0.26
    nt.links.new(mul.outputs["Result"], grain_ov.inputs["A"])
    nt.links.new(vor.outputs["Color"], grain_ov.inputs["B"])

    nt.links.new(grain_ov.outputs["Result"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.08
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def render_ultra_sem(glb_path, out_path, width=3840, height=2160, samples=192,
                     azim_deg=38.0, elev_deg=28.0, dist_mult=1.02,
                     lens_mm=85.0, fstop=5.6, z_exag=1.35,
                     sem_bar=True, sem_info=None, device="auto"):
    """Render a delayered FIB-SEM micrograph with polycrystalline grain, shot noise, and calibrated scale bar."""
    t0 = time.time()
    ensure_parent_dir(out_path)
    clear_scene()
    scene = bpy.context.scene
    setup_cycles(
        scene, width, height, samples=samples, device=device,
        adaptive_threshold=0.012, max_bounces=8,
    )
    set_dark_world(scene, strength=0.04, color=(0.035, 0.035, 0.035, 1.0))
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass

    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in mesh_objs:
        o.data.polygons.foreach_set("use_smooth", [False] * len(o.data.polygons))
        o.data.update()
    if abs(z_exag - 1.0) > 1e-4:
        for o in bpy.data.objects:
            if o.parent is None:
                o.scale.z *= z_exag
        bpy.context.view_layer.update()

    m_al_hi = make_ultra_sem_material("SEM_Al_Hi", 0.28, 0.96, 0.026, 22.0)
    m_al_lo = make_ultra_sem_material("SEM_Al_Lo", 0.24, 0.92, 0.018, 30.0)
    m_w = make_ultra_sem_material("SEM_W", 0.20, 0.80, 0.014, 40.0)
    m_si = make_ultra_sem_material("SEM_Si", 0.05, 0.16, 0.018, 18.0)

    for o in mesh_objs:
        lname = layer_base_name(o.name)
        kind, level = classify_layer(lname)
        o.data.materials.clear()
        if kind == "metal":
            o.data.materials.append(m_al_hi if level >= 4 else m_al_lo)
        elif kind == "mim":
            o.data.materials.append(m_al_hi)
        elif kind in ("via", "contact", "poly"):
            o.data.materials.append(m_w)
        else:
            o.data.materials.append(m_si)

    mins, maxs = compute_scene_bounds(mesh_objs)
    center = (mins + maxs) * 0.5
    size = maxs - mins
    span = max(size.x, size.y, size.z)

    sensor_width = 36.0
    target = Vector((center.x, center.y, mins.z + size.z * 0.54))
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    dist = span * dist_mult * (lens_mm / 50.0)
    cam_pos = target + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    add_camera(scene, cam_pos, target, lens_mm=lens_mm, fstop=fstop,
               focus_point=target, use_dof=True, sensor_width=sensor_width)

    # Physical horizontal field-of-view at the focal plane (GLB coordinates are in um)
    fov_x_um = dist * (sensor_width / lens_mm)

    scene.render.filepath = os.path.abspath(out_path)
    bpy.ops.render.render(write_still=True)
    apply_camera_post(
        out_path, grain_sigma=4.8, vignette=0.10, sem_bar=sem_bar,
        fov_x_um=fov_x_um, sem_info=sem_info,
    )
    print(f"[Done] ultra_sem {out_path} (FOV ~{fov_x_um:.1f} um) in {time.time() - t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(
        description="Render ultra-photorealistic packaged/bare die macros, foundry AlCu+SiO2 stacks, and FIB-SEM micrographs."
    )
    p.add_argument("--scene", required=True, choices=["wirebonded", "bare_die", "real_alcu", "real_sem"])
    p.add_argument("--output", required=True, help="Output .png path")
    p.add_argument("-W", "--width", type=int, default=3840)
    p.add_argument("-H", "--height", type=int, default=2160)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "optix", "cuda", "hip", "metal", "oneapi", "cpu"])

    # Die-level scene inputs
    p.add_argument("--flat-png", help="Straight-on optical map from `lithoview shot --background '#000000'`")
    p.add_argument("--topmetals-glb", help="Optional 3D top-metal/pad overlay from `lithoview export`")
    p.add_argument("--pads-json", help="Bondpad query JSON from `lithoview query --layers pad` (wirebonded)")
    p.add_argument("--info-json", help="Optional layout metadata from `lithoview info --json`")
    p.add_argument("--die-size", help="Override die width,height in um (e.g. 2400,2400)")
    p.add_argument("--die-origin", help="Override die origin x0,y0 in um (default: 0,0)")
    p.add_argument("--pad-size-min", type=float, default=35.0, help="Minimum bondpad opening width/height in um")
    p.add_argument("--pad-size-max", type=float, default=150.0, help="Maximum bondpad opening width/height in um")
    p.add_argument("--die-rot", type=float, default=-6.5, help="Die placement rotation on chuck in degrees (bare_die)")

    # 3D close-up inputs
    p.add_argument("--glb", help="3D region mesh from `lithoview export --instancing merged --substrate`")
    p.add_argument("--ild-height", type=float, default=None, help="SiO2 ILD glass height in um (0 disables; default: auto)")

    # Camera overrides
    p.add_argument("--azim", type=float, default=None)
    p.add_argument("--elev", type=float, default=None)
    p.add_argument("--dist", type=float, default=None)
    p.add_argument("--lens", type=float, default=None)
    p.add_argument("--fstop", type=float, default=None)
    p.add_argument("--z-exag", type=float, default=None)

    # SEM footer bar metadata
    p.add_argument("--no-sem-bar", action="store_true", help="Omit SEM footer bar in real_sem")
    p.add_argument("--sem-label", default="LithoView · Delayered Metal Stack")
    p.add_argument("--sem-eht", default="EHT = 5.00 kV")
    p.add_argument("--sem-wd", default="WD = 4.1 mm")
    p.add_argument("--sem-signal", default="Signal A = SE2")
    p.add_argument("--sem-date", default=None)

    args = p.parse_args(cli_argv())

    if args.scene == "wirebonded":
        if not args.flat_png or not args.pads_json:
            p.error("--scene wirebonded requires --flat-png and --pads-json")
        render_wirebonded_package(
            args.flat_png,
            args.pads_json,
            args.output,
            topmetals_glb=args.topmetals_glb,
            info_json=args.info_json,
            die_size_um=args.die_size,
            die_origin_um=args.die_origin,
            pad_min_um=args.pad_size_min,
            pad_max_um=args.pad_size_max,
            width=args.width,
            height=args.height,
            samples=args.samples,
            azim_deg=31.0 if args.azim is None else args.azim,
            elev_deg=34.5 if args.elev is None else args.elev,
            dist_mult=2.16 if args.dist is None else args.dist,
            lens_mm=105.0 if args.lens is None else args.lens,
            fstop=5.0 if args.fstop is None else args.fstop,
            device=args.device,
        )
    elif args.scene == "bare_die":
        if not args.flat_png:
            p.error("--scene bare_die requires --flat-png")
        render_bare_die_on_chuck(
            args.flat_png,
            args.output,
            topmetals_glb=args.topmetals_glb,
            info_json=args.info_json,
            die_size_um=args.die_size,
            die_origin_um=args.die_origin,
            width=args.width,
            height=args.height,
            samples=args.samples,
            azim_deg=26.0 if args.azim is None else args.azim,
            elev_deg=31.0 if args.elev is None else args.elev,
            dist_mult=1.65 if args.dist is None else args.dist,
            lens_mm=105.0 if args.lens is None else args.lens,
            fstop=4.8 if args.fstop is None else args.fstop,
            die_rot_deg=args.die_rot,
            device=args.device,
        )
    elif args.scene == "real_alcu":
        if not args.glb:
            p.error("--scene real_alcu requires --glb")
        render_real_foundry_alcu(
            args.glb,
            args.output,
            width=args.width,
            height=args.height,
            samples=args.samples,
            azim_deg=36.0 if args.azim is None else args.azim,
            elev_deg=24.0 if args.elev is None else args.elev,
            dist_mult=1.40 if args.dist is None else args.dist,
            lens_mm=85.0 if args.lens is None else args.lens,
            fstop=3.2 if args.fstop is None else args.fstop,
            z_exag=1.0 if args.z_exag is None else args.z_exag,
            ild_height=args.ild_height,
            device=args.device,
        )
    elif args.scene == "real_sem":
        if not args.glb:
            p.error("--scene real_sem requires --glb")
        sem_info = {
            "eht": args.sem_eht,
            "wd": args.sem_wd,
            "sig": args.sem_signal,
            "id": args.sem_label,
            "date": args.sem_date,
        }
        render_ultra_sem(
            args.glb,
            args.output,
            width=args.width,
            height=args.height,
            samples=args.samples,
            azim_deg=38.0 if args.azim is None else args.azim,
            elev_deg=28.0 if args.elev is None else args.elev,
            dist_mult=1.02 if args.dist is None else args.dist,
            lens_mm=85.0 if args.lens is None else args.lens,
            fstop=5.6 if args.fstop is None else args.fstop,
            z_exag=1.35 if args.z_exag is None else args.z_exag,
            sem_bar=not args.no_sem_bar,
            sem_info=sem_info,
            device=args.device,
        )


if __name__ == "__main__":
    main()
