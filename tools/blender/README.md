# Photorealistic Cycles rendering with Blender

Companion scripts that turn `lithoview shot` optical maps and `lithoview export` `.glb` meshes into ray-traced studio macro photographs, packaged wirebonded die shots, foundry AlCu + SiO₂ stack close-ups, and calibrated FIB-SEM micrographs using Blender Cycles.

## Setup

Use a Python 3.11 environment with headless Blender (`bpy`), Pillow, and NumPy:

```bash
python3.11 -m venv .render-venv
.render-venv/bin/pip install bpy pillow numpy
```

Cycles automatically picks the best available GPU backend (`OPTIX`, `CUDA`, `HIP`, `METAL`, `ONEAPI`) and falls back to `CPU` (override with `--device`). Both scripts also accept Blender's `--` argument separator if run through a system Blender installation (`blender -b -P tools/blender/render_cycles.py -- ...`, provided `pillow` is installed in Blender's Python).

## 1. Studio macro die shot (`render_cycles.py --task die`)

Render a straight-on optical map on a black background, then project it onto a chamfered diced silicon slab with diamond-saw edge striations, clearcoat, and an anodized wafer chuck:

```bash
# Square die (e.g. built-in SKY130 UART or full-chip pad-ring layout)
lithoview shot chip.gds -o out/flat_phys.png \
  -W 4096 -H 4096 --texture 8192 --tilt 0 --turn 0 --vivid 1.25 --zoom 1.0 --background "#000000"

# Wide rectangular tile (~2.4:1): zoom in so the cropped die fills the texture
# lithoview shot chip.gds -o out/flat_phys.png \
#   -W 6000 -H 2800 --texture 8192 --tilt 0 --turn 0 --vivid 1.40 --zoom 2.35 --background "#000000"

python tools/blender/render_cycles.py --task die \
  --input out/flat_phys.png --output out/photo_die_4k.png \
  -W 3840 -H 2160 --samples 256 --azim 28 --elev 34 --dist 1.75 --lens 105 --fstop 5.6
```

`render_cycles.py` automatically crops the black border and scales the silicon slab to match the die's exact aspect ratio. For wide rectangular tiles, `--azim 24 --elev 32 --dist 1.66` frames all four chamfered corners cleanly.

## 2. 3D metal-stack, transistor & SEM close-ups (`render_cycles.py --task glb`)

Export a region as a merged `.glb` (one object per layer) with a bounded silicon slab:

```bash
lithoview export assets/examples/uart_top.gds \
  --instancing merged --substrate --die-to-scale --thickness die=2.0 \
  --region 80,80,108,108 -o out/core_28um.glb

# Brushed metallic keynote style
python tools/blender/render_cycles.py --task glb --mode keynote \
  --input out/core_28um.glb --output out/stack_keynote_4k.png \
  -W 3840 -H 2160 --samples 256 --azim 36 --elev 26 --dist 1.45 --lens 85 --fstop 3.2 --z-exag 1.1

# Delayered SEM style
python tools/blender/render_cycles.py --task glb --mode sem \
  --input out/core_28um.glb --output out/stack_sem_4k.png \
  -W 3840 -H 2160 --samples 192 --azim 38 --elev 28 --dist 1.05 --lens 85 --z-exag 1.35
```

## 3. Advanced scenes (`render_ultra.py`)

Adds real 3D top-metal/pad overlays, a black alumina ceramic CLCC cavity with 19 µm 24K gold wirebonds landing on exact GDS bondpads, a CNC-turned vacuum chuck, polycrystalline AlCu + TiN + translucent SiO₂ (`IOR 1.46`) dielectric, CMOS/SEM sensor noise, and a physically calibrated FIB-SEM scale bar.

```bash
# Save layout metadata once so die dimensions and pad centering are automatic
lithoview info --json chip.gds > out/info.json

# Optional: export top metals & query bondpads (for full pad-ring chips)
lithoview export chip.gds --instancing merged --layers met7,met6,pad -o out/topmetals.glb
lithoview query chip.gds --region 0,0,2400,2400 --layers pad --limit 500 > out/pads.json

# Wirebonded ceramic CLCC cavity
python tools/blender/render_ultra.py --scene wirebonded \
  --flat-png out/flat_phys.png --pads-json out/pads.json \
  --topmetals-glb out/topmetals.glb --info-json out/info.json \
  --output out/ultra_wirebonded_4k.png -W 3840 -H 2160 --samples 256

# Bare diced die on CNC-turned vacuum chuck (--topmetals-glb is optional)
python tools/blender/render_ultra.py --scene bare_die \
  --flat-png out/flat_phys.png --topmetals-glb out/topmetals.glb --info-json out/info.json \
  --output out/ultra_bare_die_4k.png -W 3840 -H 2160 --samples 256

# Foundry polycrystalline AlCu + tungsten vias + partially-etched SiO2 glass
python tools/blender/render_ultra.py --scene real_alcu \
  --glb out/core_28um.glb --output out/ultra_alcu_sio2_4k.png \
  -W 3840 -H 2160 --samples 256

# Calibrated FIB-SEM micrograph (scale bar and magnification follow physical FOV)
python tools/blender/render_ultra.py --scene real_sem \
  --glb out/core_28um.glb --output out/ultra_sem_4k.png \
  --sem-label "SKY130 UART (Delayered)" -W 3840 -H 2160 --samples 192
```

## Optional IHP SG13G2 tech presets (`tech/`)

- `tech/ihp-sg13g2-with-fill.json` — adds IHP SG13G2 `/22` CMP dummy fill datatypes for fabricated-silicon diffraction in `lithoview shot --tech ...` (kept separate from `assets/tech/ihp-sg13g2.json` so dummy fill does not interfere with device extraction or net tracing).
- `tech/ihp-sg13g2-etched.json` — applies LithoView's typical etched sidewall angles (`5°` metals, `2°` poly, `3°` MiM, `-3°` contacts/vias) for CLI `lithoview export --tech ...` 3D close-ups.

## Tips

- **Always pass `--die-to-scale --thickness die=<small>`** (e.g. `die=2.0`) when exporting small close-up regions; otherwise the default substrate thickness scales to the full layout width.
- **Preview at 1080p first**: tune `--azim`, `--elev`, and `--dist` at `-W 1920 -H 1080 --samples 64` before rendering 4K at 256 samples.
- **Avoid glare washout**: keep `--vivid` around `1.25–1.40` on the input optical map; the Cycles studio shader adds clearcoat reflections on top.
