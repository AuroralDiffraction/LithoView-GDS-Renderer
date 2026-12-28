"""Shared Blender Cycles helpers for LithoView photorealistic rendering tools."""

import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image


def cli_argv():
    """Return CLI arguments whether invoked via `python script.py ...` or `blender -b -P script.py -- ...`."""
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles(scene, width, height, samples=192, device="auto",
                 adaptive_threshold=0.015, max_bounces=8,
                 transmission_bounces=6, sample_clamp_indirect=10.0):
    """Configure Cycles render settings with automatic GPU backend selection and CPU fallback."""
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    device_upper = device.upper()
    active_backend = None

    if device_upper != "CPU":
        candidates = (
            ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")
            if device_upper == "AUTO"
            else (device_upper,)
        )
        for backend in candidates:
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == backend]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == backend
                    scene.cycles.device = "GPU"
                    active_backend = backend
                    print(
                        f"[Cycles] Using GPU backend: {backend} ({[d.name for d in gpus]})",
                        flush=True,
                    )
                    break
            except Exception as exc:
                if device_upper != "AUTO":
                    print(f"[Cycles] Requested backend {backend} unavailable: {exc}", flush=True)

    if active_backend is None:
        scene.cycles.device = "CPU"
        print("[Cycles] Using CPU backend", flush=True)

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = adaptive_threshold
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX" if active_backend == "OPTIX" else "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = max_bounces
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = transmission_bounces
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = sample_clamp_indirect

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0


def configure_glare(glare, threshold=1.25, mix=-0.78, size_factor=0.65, legacy_size=7):
    """Configure CompositorNodeGlare cleanly across Blender 3.6–4.5+."""
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    if "Threshold" in glare.inputs:
        # Blender 4.4+ socket-based Glare API
        glare.inputs["Threshold"].default_value = threshold
        if "Strength" in glare.inputs:
            glare.inputs["Strength"].default_value = max(0.0, min(1.0, 1.0 + mix))
        if "Size" in glare.inputs:
            glare.inputs["Size"].default_value = max(0.0, min(1.0, size_factor))
    else:
        glare.threshold = threshold
        glare.mix = mix
        glare.size = legacy_size


def setup_compositor(scene, glare_mix=-0.78, glare_threshold=1.25,
                     dispersion=0.0, distortion=0.0):
    """Add subtle Fog Glow bloom and optional macro lens distortion/dispersion."""
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    configure_glare(glare, threshold=glare_threshold, mix=glare_mix)

    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], glare.inputs["Image"])

    if abs(dispersion) > 1e-6 or abs(distortion) > 1e-6:
        lens = tree.nodes.new("CompositorNodeLensdist")
        if "Fit" in lens.inputs:
            lens.inputs["Fit"].default_value = True
        elif hasattr(lens, "use_fit"):
            lens.use_fit = True
        for key in ("Distortion", "Distort"):
            if key in lens.inputs:
                lens.inputs[key].default_value = distortion
                break
        if "Dispersion" in lens.inputs:
            lens.inputs["Dispersion"].default_value = dispersion
        tree.links.new(glare.outputs["Image"], lens.inputs["Image"])
        tree.links.new(lens.outputs["Image"], comp.inputs["Image"])
    else:
        tree.links.new(glare.outputs["Image"], comp.inputs["Image"])


def set_dark_world(scene, strength=0.12, color=(0.018, 0.022, 0.032, 1.0)):
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = color
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def add_area_light(name, location, target, energy, size_x, size_y,
                   color=(1.0, 1.0, 1.0), spread_deg=110.0):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "RECTANGLE"
    data.size = size_x
    data.size_y = size_y
    data.color = color
    if hasattr(data, "spread"):
        data.spread = math.radians(spread_deg)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def add_camera(scene, location, target, lens_mm=85.0, fstop=3.5,
               focus_point=None, use_dof=True, sensor_width=36.0):
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = lens_mm
    cam_data.sensor_width = sensor_width
    cam_data.clip_start = 0.05
    cam_data.clip_end = 5000.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    if use_dof:
        cam_data.dof.use_dof = True
        fp = Vector(focus_point if focus_point is not None else target)
        cam_data.dof.focus_distance = (fp - cam_obj.location).length
        cam_data.dof.aperture_fstop = fstop
    return cam_obj


def compute_scene_bounds(objs):
    """Compute world-space axis-aligned bounding box of mesh objects."""
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    found = False
    for obj in objs:
        if obj.type != "MESH":
            continue
        found = True
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            mins.x = min(mins.x, w.x)
            mins.y = min(mins.y, w.y)
            mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x)
            maxs.y = max(maxs.y, w.y)
            maxs.z = max(maxs.z, w.z)
    if not found:
        raise ValueError("No mesh objects found in imported GLB")
    return mins, maxs


def crop_die_texture(src_png, dst_png, bump_png, gamma=0.75):
    """Tightly crop a black-background LithoView optical shot and derive a micro-relief height map."""
    img = Image.open(src_png).convert("RGB")
    arr = np.asarray(img)
    mask = arr.max(axis=2) > 4
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        raise ValueError(f"Input image {src_png!r} appears completely black (no die pixels found)")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    inset_x = 2 if (x1 - x0) > 8 else 0
    inset_y = 2 if (y1 - y0) > 8 else 0
    crop = img.crop((x0 + inset_x, y0 + inset_y, x1 - inset_x, y1 - inset_y))
    crop.save(dst_png)

    gray = np.asarray(crop.convert("L"), dtype=np.float32) / 255.0
    height = np.clip((gray ** gamma) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(height, mode="L").save(bump_png)
    print(f"[Crop] {src_png} -> {crop.size}", flush=True)
    return crop.size


def layer_base_name(obj_name):
    """Normalize a glTF/Blender mesh object name back to its LithoView layer id."""
    return obj_name.split(".")[0].lower()


def classify_layer(lname):
    """Return (kind, level) for a LithoView layer id across SKY130, GF180MCU, IHP SG13G2, and generic stacks."""
    m = re.fullmatch(r"met(\d+)", lname)
    if m:
        return ("metal", int(m.group(1)))
    if lname == "li":
        return ("metal", 0)
    m = re.fullmatch(r"via(\d+)", lname)
    if m:
        return ("via", int(m.group(1)))
    if lname == "mcon":
        return ("via", 0)
    if lname == "contact":
        return ("contact", 0)
    if lname.startswith("mim"):
        return ("mim", 0)
    if lname == "poly":
        return ("poly", 0)
    if lname == "pad":
        return ("pad", 0)
    if lname in ("n_sd", "p_sd", "n_tap", "p_tap", "n_channel", "p_channel", "gate_oxide"):
        return ("device", 0)
    if lname in ("nwell", "pwell", "dnwell", "substrate"):
        return ("silicon", 0)
    return ("other", 0)


def ensure_parent_dir(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
