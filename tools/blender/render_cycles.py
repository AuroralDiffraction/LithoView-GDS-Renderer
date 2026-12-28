#!/usr/bin/env python3
"""
Photorealistic Blender Cycles renderer for LithoView GDSII exports.

Tasks:
  --task die  Studio macro photograph of a diced silicon die on an anodized wafer
              chuck, textured from a straight-on `lithoview shot --background "#000000"`
              optical map. Auto-crops the black border and matches any die aspect ratio.
  --task glb  3D close-up of a `lithoview export --instancing merged` `.glb` mesh in
              either brushed metallic keynote style (`--mode keynote`) or delayered
              secondary-electron microscope style (`--mode sem`).

Run with a Python environment that has `bpy`, `pillow`, and `numpy`:
  python tools/blender/render_cycles.py --task die --input flat.png --output die_4k.png
Or through a system Blender installation:
  blender -b -P tools/blender/render_cycles.py -- --task glb --input core.glb --output stack.png
"""

import argparse
import math
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy
from mathutils import Vector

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


def make_pbr_metal_material(name, base_color, metallic=1.0, rough_min=0.16, rough_max=0.30,
                            bevel_radius=0.025, ao_dist=1.4, ao_strength=0.45,
                            noise_scale=25.0, coat=0.0, coat_rough=0.05, ior=1.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough

    # Ambient occlusion mixed into base color for micro-crevice shadows
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = ao_dist
    ao.inputs["Color"].default_value = (*base_color, 1.0)

    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.8

    dark_color = tuple(c * (1.0 - ao_strength) for c in base_color)
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.inputs["A"].default_value = (*dark_color, 1.0)
    mix_ao.inputs["B"].default_value = (*base_color, 1.0)

    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])
    nt.links.new(ao_pow.outputs["Value"], mix_ao.inputs["Factor"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Procedural brushed micro-roughness and subtle surface bump
    texcoord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (noise_scale, noise_scale * 0.25, noise_scale)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = 0.25
    map_r.inputs["From Max"].default_value = 0.75
    map_r.inputs["To Min"].default_value = rough_min
    map_r.inputs["To Max"].default_value = rough_max

    nt.links.new(texcoord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Bevel shader so metal edges catch crisp specular glints
    bevel = nt.nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = bevel_radius

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_sem_material(name, base_gray=0.22, edge_boost=0.88, bevel_radius=0.018):
    """Scanning Electron Microscope secondary-electron edge emission shader."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")

    bevel = nt.nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = bevel_radius

    texcoord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 45.0
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.7

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(texcoord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bevel.outputs["Normal"], bump.inputs["Normal"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42
    nt.links.new(bump.outputs["Normal"], lw.inputs["Normal"])

    # Grazing edges emit strongly in SEM (secondary electrons escape steep sidewalls)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.15
    ramp.color_ramp.elements[0].color = (base_gray, base_gray, base_gray, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (edge_boost, edge_boost, edge_boost, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 2.8

    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 2.2
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])

    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 0.92
    nt.links.new(ramp.outputs["Color"], mul.inputs["A"])
    nt.links.new(ao_pow.outputs["Value"], mul.inputs["B"])

    grain_mix = nt.nodes.new("ShaderNodeMix")
    grain_mix.data_type = "RGBA"
    grain_mix.blend_type = "OVERLAY"
    grain_mix.inputs["Factor"].default_value = 0.18
    nt.links.new(mul.outputs["Result"], grain_mix.inputs["A"])
    nt.links.new(noise.outputs["Fac"], grain_mix.inputs["B"])

    nt.links.new(grain_mix.outputs["Result"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.05
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


_SEM_PALETTE = {
    "met7": (0.36, 0.96, 0.040),
    "met6": (0.34, 0.95, 0.035),
    "met5": (0.30, 0.92, 0.025),
    "met4": (0.28, 0.90, 0.022),
    "met3": (0.26, 0.88, 0.020),
    "met2": (0.25, 0.86, 0.018),
    "met1": (0.24, 0.85, 0.015),
    "li": (0.22, 0.82, 0.012),
    "via6": (0.22, 0.78, 0.020),
    "via5": (0.22, 0.78, 0.018),
    "via4": (0.20, 0.74, 0.012),
    "via3": (0.20, 0.74, 0.012),
    "via2": (0.20, 0.74, 0.012),
    "via1": (0.20, 0.74, 0.012),
    "mcon": (0.19, 0.73, 0.010),
    "contact": (0.18, 0.72, 0.010),
    "poly": (0.16, 0.68, 0.010),
    "substrate": (0.04, 0.14, 0.020),
    "dnwell": (0.05, 0.16, 0.010),
    "nwell": (0.06, 0.18, 0.010),
    "pwell": (0.05, 0.15, 0.010),
}

_PBR_PALETTE = {
    # Top thick metals: champagne gold and warm brushed aluminum
    "met7": ((0.88, 0.72, 0.44), 1.0, 0.14, 0.25, 0.050, 1.8, 0.40, 18.0, 0.0, 0.05),
    "met6": ((0.82, 0.78, 0.68), 1.0, 0.15, 0.27, 0.042, 1.6, 0.42, 22.0, 0.0, 0.05),
    # Intermediate and lower metals: distinct noble-metal and anodized hues
    "met5": ((0.64, 0.78, 0.86), 1.0, 0.16, 0.26, 0.026, 1.4, 0.45, 28.0, 0.0, 0.05),
    "met4": ((0.82, 0.56, 0.36), 1.0, 0.17, 0.28, 0.022, 1.2, 0.48, 30.0, 0.0, 0.05),
    "met3": ((0.38, 0.54, 0.78), 1.0, 0.18, 0.28, 0.020, 1.1, 0.48, 32.0, 0.0, 0.05),
    "met2": ((0.76, 0.42, 0.52), 1.0, 0.18, 0.28, 0.018, 1.0, 0.50, 35.0, 0.0, 0.05),
    "met1": ((0.76, 0.82, 0.88), 1.0, 0.15, 0.24, 0.015, 0.9, 0.50, 38.0, 0.0, 0.05),
    "li": ((0.68, 0.74, 0.82), 0.98, 0.16, 0.26, 0.012, 0.8, 0.50, 40.0, 0.0, 0.05),
    # Tungsten plugs (vias and contacts)
    "via6": ((0.46, 0.44, 0.42), 0.96, 0.26, 0.38, 0.022, 1.2, 0.55, 35.0, 0.0, 0.05),
    "via5": ((0.44, 0.44, 0.46), 0.96, 0.26, 0.38, 0.018, 1.1, 0.55, 35.0, 0.0, 0.05),
    "via4": ((0.42, 0.43, 0.46), 0.95, 0.28, 0.40, 0.012, 0.9, 0.55, 40.0, 0.0, 0.05),
    "via3": ((0.42, 0.43, 0.46), 0.95, 0.28, 0.40, 0.012, 0.9, 0.55, 40.0, 0.0, 0.05),
    "via2": ((0.42, 0.43, 0.46), 0.95, 0.28, 0.40, 0.012, 0.9, 0.55, 40.0, 0.0, 0.05),
    "via1": ((0.42, 0.43, 0.46), 0.95, 0.28, 0.40, 0.012, 0.9, 0.55, 40.0, 0.0, 0.05),
    "mcon": ((0.50, 0.49, 0.46), 0.95, 0.26, 0.38, 0.010, 0.8, 0.55, 42.0, 0.0, 0.05),
    "contact": ((0.58, 0.54, 0.44), 0.95, 0.24, 0.36, 0.008, 0.8, 0.55, 45.0, 0.0, 0.05),
    # Doped polysilicon gates
    "poly": ((0.48, 0.20, 0.14), 0.72, 0.18, 0.28, 0.008, 0.7, 0.50, 45.0, 0.35, 0.08),
    # Salicide active regions and channels
    "n_sd": ((0.14, 0.34, 0.24), 0.65, 0.16, 0.24, 0.006, 0.6, 0.45, 50.0, 0.50, 0.06),
    "p_sd": ((0.38, 0.20, 0.14), 0.65, 0.16, 0.24, 0.006, 0.6, 0.45, 50.0, 0.50, 0.06),
    "n_tap": ((0.16, 0.38, 0.30), 0.65, 0.16, 0.24, 0.006, 0.6, 0.45, 50.0, 0.50, 0.06),
    "p_tap": ((0.42, 0.24, 0.16), 0.65, 0.16, 0.24, 0.006, 0.6, 0.45, 50.0, 0.50, 0.06),
    "n_channel": ((0.10, 0.26, 0.20), 0.60, 0.14, 0.20, 0.005, 0.6, 0.45, 50.0, 0.60, 0.05),
    "p_channel": ((0.30, 0.16, 0.12), 0.60, 0.14, 0.20, 0.005, 0.6, 0.45, 50.0, 0.60, 0.05),
    "gate_oxide": ((0.70, 0.85, 0.95), 0.0, 0.06, 0.10, 0.003, 0.4, 0.20, 50.0, 0.80, 0.04),
    # Wells and monocrystalline silicon substrate
    "dnwell": ((0.15, 0.12, 0.20), 0.45, 0.10, 0.16, 0.015, 1.0, 0.40, 20.0, 0.70, 0.05),
    "nwell": ((0.13, 0.15, 0.20), 0.45, 0.10, 0.16, 0.015, 1.0, 0.40, 20.0, 0.70, 0.05),
    "pwell": ((0.16, 0.10, 0.11), 0.45, 0.10, 0.16, 0.015, 1.0, 0.40, 20.0, 0.70, 0.05),
    "substrate": ((0.06, 0.075, 0.09), 0.40, 0.07, 0.12, 0.025, 1.5, 0.45, 12.0, 0.85, 0.04),
    "pad": ((0.84, 0.85, 0.88), 0.98, 0.18, 0.26, 0.030, 1.2, 0.40, 24.0, 0.0, 0.05),
}


def _sem_params_for(lname):
    if lname in _SEM_PALETTE:
        return _SEM_PALETTE[lname]
    kind, level = classify_layer(lname)
    if kind == "metal":
        return (min(0.38, 0.24 + 0.02 * level), min(0.97, 0.85 + 0.02 * level), 0.030)
    if kind == "via":
        return (0.21, 0.76, 0.015)
    if kind == "mim":
        return (0.28, 0.90, 0.018)
    return (0.14, 0.50, 0.010)


def _pbr_params_for(lname):
    if lname in _PBR_PALETTE:
        return _PBR_PALETTE[lname]
    kind, level = classify_layer(lname)
    if kind == "metal":
        return _PBR_PALETTE["met7" if level >= 7 else "met5"]
    if kind == "via":
        return _PBR_PALETTE["via5" if level >= 5 else "via2"]
    if kind == "mim":
        return ((0.85, 0.55, 0.25), 0.96, 0.18, 0.28, 0.016, 1.0, 0.45, 30.0, 0.0, 0.05)
    return ((0.35, 0.38, 0.42), 0.85, 0.22, 0.34, 0.015, 1.0, 0.45, 30.0, 0.0, 0.05)


def render_glb_realistic(glb_path, out_path, mode="keynote", width=3840, height=2160,
                         samples=192, azim_deg=35.0, elev_deg=26.0, dist_mult=1.55,
                         lens_mm=85.0, fstop=3.2, z_exag=1.0, add_floor=True, device="auto"):
    t0 = time.time()
    ensure_parent_dir(out_path)
    clear_scene()
    scene = bpy.context.scene
    setup_cycles(scene, width, height, samples=samples, device=device)

    bpy.ops.import_scene.gltf(filepath=glb_path)

    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in mesh_objs:
        if o.data and hasattr(o.data, "polygons"):
            o.data.polygons.foreach_set("use_smooth", [False] * len(o.data.polygons))
            o.data.update()
    if abs(z_exag - 1.0) > 1e-4:
        for o in bpy.data.objects:
            if o.parent is None:
                o.scale.z *= z_exag
        bpy.context.view_layer.update()

    if mode == "sem":
        set_dark_world(scene, strength=0.0, color=(0.012, 0.012, 0.012, 1.0))
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Punchy"
        except Exception:
            pass
        mats = {}
        for o in mesh_objs:
            lname = layer_base_name(o.name)
            if lname not in mats:
                mats[lname] = make_sem_material(f"sem_{lname}", *_sem_params_for(lname))
            o.data.materials.clear()
            o.data.materials.append(mats[lname])
    else:
        set_dark_world(scene, strength=0.14, color=(0.012, 0.016, 0.026, 1.0))
        setup_compositor(scene, glare_mix=-0.80, glare_threshold=1.15)
        mats = {}
        for o in mesh_objs:
            lname = layer_base_name(o.name)
            if lname not in mats:
                mats[lname] = make_pbr_metal_material(f"pbr_{lname}", *_pbr_params_for(lname))
            o.data.materials.clear()
            o.data.materials.append(mats[lname])

    mins, maxs = compute_scene_bounds(mesh_objs)
    center = (mins + maxs) * 0.5
    size = maxs - mins
    span = max(size.x, size.y, size.z)

    if add_floor and mode != "sem":
        bpy.ops.mesh.primitive_plane_add(size=span * 14.0, location=(center.x, center.y, mins.z - 0.02))
        floor = bpy.context.active_object
        floor.name = "StudioFloor"
        fmat = make_pbr_metal_material(
            "StudioFloorMat",
            base_color=(0.018, 0.022, 0.028),
            metallic=0.25,
            rough_min=0.35,
            rough_max=0.52,
            bevel_radius=0.0,
            ao_dist=span * 0.15,
            ao_strength=0.6,
            noise_scale=2.0 / max(span, 1.0),
            coat=0.15,
            coat_rough=0.25,
        )
        floor.data.materials.append(fmat)

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    target = Vector((center.x, center.y, mins.z + size.z * 0.52))
    dist = span * dist_mult * (lens_mm / 50.0)
    cam_pos = target + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    add_camera(scene, cam_pos, target, lens_mm=lens_mm, fstop=fstop,
               focus_point=target, use_dof=(mode != "sem"))

    if mode != "sem":
        s = span
        add_area_light(
            "KeySoftbox",
            target + Vector((-s * 1.1, -s * 1.2, s * 1.6)),
            target,
            energy=36.0 * (s ** 2),
            size_x=s * 1.8,
            size_y=s * 1.0,
            color=(1.0, 0.96, 0.90),
            spread_deg=85.0,
        )
        add_area_light(
            "RimStrip",
            target + Vector((s * 1.6, s * 1.4, s * 0.9)),
            target,
            energy=42.0 * (s ** 2),
            size_x=s * 2.2,
            size_y=s * 0.45,
            color=(0.74, 0.88, 1.0),
            spread_deg=70.0,
        )
        add_area_light(
            "FillSoftbox",
            target + Vector((s * 1.5, -s * 1.1, s * 0.85)),
            target,
            energy=10.0 * (s ** 2),
            size_x=s * 2.0,
            size_y=s * 1.5,
            color=(0.88, 0.93, 1.0),
            spread_deg=120.0,
        )
        add_area_light(
            "TopSpecularBar",
            target + Vector((0.0, s * 0.35, s * 2.2)),
            target,
            energy=14.0 * (s ** 2),
            size_x=s * 2.4,
            size_y=s * 0.22,
            color=(1.0, 0.99, 0.97),
            spread_deg=55.0,
        )

    scene.render.filepath = os.path.abspath(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"[Done] {out_path} in {time.time() - t0:.1f}s", flush=True)


def render_die_studio_macro(flat_png, out_path, width=3840, height=2160, samples=224,
                            azim_deg=30.0, elev_deg=28.0, dist_mult=1.75,
                            lens_mm=105.0, fstop=5.6, device="auto"):
    """Render a 3D diced silicon slab (auto-sized to exact die aspect ratio) on a dark anodized chuck."""
    t0 = time.time()
    ensure_parent_dir(out_path)

    with tempfile.TemporaryDirectory(prefix="lithoview_die_") as tmp_dir:
        albedo_png = os.path.join(tmp_dir, "albedo.png")
        bump_png = os.path.join(tmp_dir, "bump.png")
        cw, ch = crop_die_texture(flat_png, albedo_png, bump_png, gamma=0.75)
        aspect = cw / max(ch, 1)

        clear_scene()
        scene = bpy.context.scene
        setup_cycles(scene, width, height, samples=samples, device=device)
        set_dark_world(scene, strength=0.06, color=(0.01, 0.012, 0.018, 1.0))
        setup_compositor(scene, glare_mix=-0.76, glare_threshold=1.10)

        die_x = 2.4 if abs(aspect - 1.0) < 0.1 else 2.65
        die_y = die_x / aspect
        die_h = 0.30 if abs(aspect - 1.0) < 0.1 else 0.24

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, die_h * 0.5))
        die = bpy.context.active_object
        die.name = "SiliconDie"
        die.scale = (die_x, die_y, die_h)
        bpy.ops.object.transform_apply(scale=True)

        # Micro-bevel on the sawn silicon edges (dicing-saw chamfer)
        bev = die.modifiers.new("Chamfer", type="BEVEL")
        bev.width = 0.014
        bev.segments = 3
        bpy.ops.object.modifier_apply(modifier="Chamfer")

        # Sawn crystalline silicon sidewall with vertical dicing-saw micro-striations
        side_mat = bpy.data.materials.new("SawnSilicon")
        side_mat.use_nodes = True
        nt = side_mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_s = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_s.inputs["Base Color"].default_value = (0.09, 0.105, 0.125, 1.0)
        bsdf_s.inputs["Metallic"].default_value = 0.72
        bsdf_s.inputs["Roughness"].default_value = 0.28
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (90.0, 90.0, 8.0)
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 2.5
        ns.inputs["Detail"].default_value = 8.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.18
        bp.inputs["Distance"].default_value = 0.008
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf_s.inputs["Normal"])
        nt.links.new(bsdf_s.outputs["BSDF"], out_n.inputs["Surface"])

        # Top active silicon surface (optical map + passivation clearcoat + micro-relief bump)
        top_mat = bpy.data.materials.new("ActiveDieSurface")
        top_mat.use_nodes = True
        nt = top_mat.node_tree
        nt.nodes.clear()
        out_t = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_t = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_t.inputs["IOR"].default_value = 1.75
        if "Coat Weight" in bsdf_t.inputs:
            bsdf_t.inputs["Coat Weight"].default_value = 0.45
            bsdf_t.inputs["Coat Roughness"].default_value = 0.075
            bsdf_t.inputs["Coat IOR"].default_value = 1.55

        img_albedo = bpy.data.images.load(albedo_png)
        tex_albedo = nt.nodes.new("ShaderNodeTexImage")
        tex_albedo.image = img_albedo
        tex_albedo.interpolation = "Cubic"

        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = 1.12
        hsv.inputs["Value"].default_value = 1.05
        nt.links.new(tex_albedo.outputs["Color"], hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], bsdf_t.inputs["Base Color"])

        img_bump = bpy.data.images.load(bump_png)
        img_bump.colorspace_settings.name = "Non-Color"
        tex_bump = nt.nodes.new("ShaderNodeTexImage")
        tex_bump.image = img_bump
        tex_bump.interpolation = "Cubic"

        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 0.30
        mr.inputs["To Max"].default_value = 0.16
        nt.links.new(tex_bump.outputs["Color"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf_t.inputs["Roughness"])

        bump_t = nt.nodes.new("ShaderNodeBump")
        bump_t.inputs["Strength"].default_value = 0.16
        bump_t.inputs["Distance"].default_value = 0.005
        nt.links.new(tex_bump.outputs["Color"], bump_t.inputs["Height"])
        nt.links.new(bump_t.outputs["Normal"], bsdf_t.inputs["Normal"])

        mr_m = nt.nodes.new("ShaderNodeMapRange")
        mr_m.inputs["From Min"].default_value = 0.08
        mr_m.inputs["From Max"].default_value = 0.55
        mr_m.inputs["To Min"].default_value = 0.22
        mr_m.inputs["To Max"].default_value = 0.72
        nt.links.new(tex_bump.outputs["Color"], mr_m.inputs["Value"])
        nt.links.new(mr_m.outputs["Result"], bsdf_t.inputs["Metallic"])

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

        # Dark anodized inspection chuck underneath the die
        bpy.ops.mesh.primitive_plane_add(size=35.0, location=(0.0, 0.0, 0.0))
        stage = bpy.context.active_object
        stage.name = "WaferChuck"
        smat = bpy.data.materials.new("AnodizedChuck")
        smat.use_nodes = True
        nt = smat.node_tree
        nt.nodes.clear()
        os_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf_c = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_c.inputs["Base Color"].default_value = (0.014, 0.016, 0.020, 1.0)
        bsdf_c.inputs["Metallic"].default_value = 0.65
        bsdf_c.inputs["Roughness"].default_value = 0.34
        tc_c = nt.nodes.new("ShaderNodeTexCoord")
        ns_c = nt.nodes.new("ShaderNodeTexNoise")
        ns_c.inputs["Scale"].default_value = 180.0
        ns_c.inputs["Detail"].default_value = 8.0
        bp_c = nt.nodes.new("ShaderNodeBump")
        bp_c.inputs["Strength"].default_value = 0.05
        bp_c.inputs["Distance"].default_value = 0.004
        nt.links.new(tc_c.outputs["Object"], ns_c.inputs["Vector"])
        nt.links.new(ns_c.outputs["Fac"], bp_c.inputs["Height"])
        nt.links.new(bp_c.outputs["Normal"], bsdf_c.inputs["Normal"])
        nt.links.new(bsdf_c.outputs["BSDF"], os_n.inputs["Surface"])
        stage.data.materials.append(smat)

        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        target = Vector((0.0, 0.0, die_h * 0.85))
        dist = max(die_x, die_y) * dist_mult * (lens_mm / 50.0)
        cam_pos = target + Vector((
            dist * math.cos(el) * math.sin(az),
            -dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        ))
        add_camera(scene, cam_pos, target, lens_mm=lens_mm, fstop=fstop,
                   focus_point=Vector((0.0, 0.0, die_h)), use_dof=True)

        # Studio macro lighting kept off the camera specular vector so thin-film colors stay rich
        add_area_light(
            "KeySoftbox",
            target + Vector((-6.2, -3.2, 5.8)),
            target,
            energy=68.0,
            size_x=6.0,
            size_y=4.5,
            color=(1.0, 0.97, 0.93),
            spread_deg=90.0,
        )
        add_area_light(
            "SheenStrip",
            target + Vector((-3.6, 6.2, 4.6)),
            target,
            energy=7.5,
            size_x=7.0,
            size_y=2.8,
            color=(0.86, 0.93, 1.0),
            spread_deg=70.0,
        )
        add_area_light(
            "CoolRimStrip",
            target + Vector((6.0, 4.0, 2.0)),
            target,
            energy=48.0,
            size_x=4.5,
            size_y=1.1,
            color=(0.74, 0.87, 1.0),
            spread_deg=65.0,
        )
        add_area_light(
            "SideRakingLight",
            target + Vector((-5.5, -4.5, 1.0)),
            target,
            energy=32.0,
            size_x=3.2,
            size_y=0.8,
            color=(1.0, 0.90, 0.80),
            spread_deg=70.0,
        )

        scene.render.filepath = os.path.abspath(out_path)
        bpy.ops.render.render(write_still=True)

    print(f"[Done] {out_path} in {time.time() - t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(
        description="Render photorealistic studio macro die shots and 3D metal-stack/SEM views from LithoView outputs."
    )
    p.add_argument("--task", required=True, choices=["glb", "die"])
    p.add_argument("--input", required=True, help="Input .png (for --task die) or .glb (for --task glb)")
    p.add_argument("--output", required=True, help="Output .png path")
    p.add_argument("--mode", default="keynote", choices=["keynote", "sem"], help="Material style for --task glb")
    p.add_argument("-W", "--width", type=int, default=3840)
    p.add_argument("-H", "--height", type=int, default=2160)
    p.add_argument("--samples", type=int, default=192)
    p.add_argument("--azim", type=float, default=35.0)
    p.add_argument("--elev", type=float, default=26.0)
    p.add_argument("--dist", type=float, default=None, help="Camera distance multiplier (default: 1.75 die, 1.45 glb)")
    p.add_argument("--lens", type=float, default=None, help="Camera focal length in mm (default: 105 die, 85 glb)")
    p.add_argument("--fstop", type=float, default=None, help="Aperture f-stop (default: 5.6 die, 3.2 glb)")
    p.add_argument("--z-exag", type=float, default=1.0, help="Vertical exaggeration for --task glb")
    p.add_argument("--no-floor", action="store_true", help="Omit studio stage floor in --task glb")
    p.add_argument("--device", default="auto", choices=["auto", "optix", "cuda", "hip", "metal", "oneapi", "cpu"])
    args = p.parse_args(cli_argv())

    if args.task == "glb":
        render_glb_realistic(
            args.input,
            args.output,
            mode=args.mode,
            width=args.width,
            height=args.height,
            samples=args.samples,
            azim_deg=args.azim,
            elev_deg=args.elev,
            dist_mult=1.45 if args.dist is None else args.dist,
            lens_mm=85.0 if args.lens is None else args.lens,
            fstop=3.2 if args.fstop is None else args.fstop,
            z_exag=args.z_exag,
            add_floor=not args.no_floor,
            device=args.device,
        )
    else:
        render_die_studio_macro(
            args.input,
            args.output,
            width=args.width,
            height=args.height,
            samples=args.samples,
            azim_deg=args.azim,
            elev_deg=args.elev,
            dist_mult=1.75 if args.dist is None else args.dist,
            lens_mm=105.0 if args.lens is None else args.lens,
            fstop=5.6 if args.fstop is None else args.fstop,
            device=args.device,
        )


if __name__ == "__main__":
    main()
