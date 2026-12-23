//! Realistic die shot on the GPU for the desktop app.
//!
//! The material maps of a [`Shot`] (visible share of each layer, edges, pads, gratings and
//! the film-colour table) are uploaded once, with mipmaps; each frame only shades the die
//! box with `shot.wgsl`, the same model as the interactive HTML viewer.

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use glam::{DMat3, Mat4, Vec3};
use litho_core::shot::{self, Lut, Shot};

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct U {
    vp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    inv: [[f32; 4]; 4],
    eye: [f32; 4],
    size: [f32; 4],
    lutn: [f32; 4],
    look: [f32; 4],
    gloss: [f32; 4],
    misc: [f32; 4],
    si_tint: [f32; 4],
    ldir: [[f32; 4]; 5],
    lcol: [[f32; 4]; 5],
    tint: [[f32; 4]; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vert {
    p: [f32; 3],
    n: [f32; 3],
}

struct Target {
    size: (u32, u32),
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    resolve: wgpu::TextureView,
    id: egui::TextureId,
}

/// The textures of a die, with their mipmaps, ready to upload: made off the UI thread.
pub struct Prepared {
    /// Per texture, its levels: width, height, RGBA8 pixels.
    vis: Vec<Vec<(usize, usize, Vec<u8>)>>,
    aux: Vec<(usize, usize, Vec<u8>)>,
    pitch: (usize, usize, Vec<u8>),
    lut: (usize, usize, Vec<u8>),
    lut_n: [usize; 2],
}

pub fn prepare(shot: &Shot, lut: &Lut) -> Prepared {
    let m = shot::maps(shot, lut);
    Prepared {
        vis: m.vis.iter().map(|px| mip_chain(m.w, m.h, px)).collect(),
        aux: mip_chain(m.w, m.h, &m.aux),
        pitch: (m.w, m.h, m.pitch),
        lut: m.lut,
        lut_n: m.lut_n,
    }
}

/// One die on the GPU.
pub struct ShotGpu {
    pipe: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    vbuf: wgpu::Buffer,
    base: U,
    target: Option<Target>,
    rs: egui_wgpu::RenderState,
    /// Size of the die box: width, height, thickness, um.
    pub dims: [f64; 3],
}

/// The pose and look of one frame.
pub struct View {
    pub rot: DMat3,
    pub zoom: f64,
    pub vivid: f64,
    pub bg: [u8; 3],
}

impl ShotGpu {
    pub fn new(rs: &egui_wgpu::RenderState, shot: &Shot, m: &Prepared) -> ShotGpu {
        let d = &rs.device;
        let q = &rs.queue;
        let tex = |levels: &[(usize, usize, Vec<u8>)]| {
            let (w, h) = (levels[0].0, levels[0].1);
            let t = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("die shot map"),
                size: wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (lv, (lw, lh, data)) in levels.iter().enumerate() {
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &t, mip_level: lv as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*lw as u32 * 4), rows_per_image: None },
                    wgpu::Extent3d { width: *lw as u32, height: *lh as u32, depth_or_array_layers: 1 },
                );
            }
            t.create_view(&Default::default())
        };
        let vis: Vec<_> = m.vis.iter().map(|l| tex(l)).collect();
        let vis_at = |i: usize| vis.get(i).unwrap_or(&vis[0]);
        let aux = tex(&m.aux);
        let pitch = tex(std::slice::from_ref(&m.pitch));
        let lutt = tex(std::slice::from_ref(&m.lut));
        let lin = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let near = d.create_sampler(&Default::default());
        let lut_s = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let ubuf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("die shot uniforms"),
            size: size_of::<U>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frag = wgpu::ShaderStages::FRAGMENT;
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: frag,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: frag, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                texture(1),
                texture(2),
                texture(3),
                texture(4),
                texture(5),
                texture(6),
                sampler(7),
                sampler(8),
                sampler(9),
            ],
        });
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                view(1, vis_at(0)),
                view(2, vis_at(1)),
                view(3, vis_at(2)),
                view(4, &aux),
                view(5, &pitch),
                view(6, &lutt),
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&lin) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&near) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&lut_s) },
            ],
        });
        let sh = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("die shot"), source: wgpu::ShaderSource::Wgsl(include_str!("shot.wgsl").into()) });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
        ];
        let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("die shot"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &sh,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: size_of::<Vert>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: SAMPLES, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &sh,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // The die box, its top at z = 0.
        let (w, h, t) = (shot.size[0] as f32, shot.size[1] as f32, shot.thickness as f32);
        let (x0, x1, y0, y1, z0, z1) = (-w / 2.0, w / 2.0, -h / 2.0, h / 2.0, -t, 0.0);
        let mut verts = vec![];
        let mut face = |n: [f32; 3], c: [[f32; 3]; 4]| {
            for i in [0, 1, 2, 0, 2, 3] {
                verts.push(Vert { p: c[i], n });
            }
        };
        face([0.0, 0.0, 1.0], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]);
        face([0.0, 0.0, -1.0], [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]]);
        face([1.0, 0.0, 0.0], [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]);
        face([-1.0, 0.0, 0.0], [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]);
        face([0.0, 1.0, 0.0], [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]]);
        face([0.0, -1.0, 0.0], [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]);
        use wgpu::util::DeviceExt;
        let vbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("die box"), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX });

        let f = |v: f64| v as f32;
        let mut base = U::zeroed();
        base.size = [w, h, t, shot.layers.len() as f32];
        base.lutn = [m.lut_n[0] as f32, m.lut_n[1] as f32, f(shot::OFFSET), f(shot::NOISE_UM)];
        base.look = [f(shot::BASE_LIGHT), f(shot::SHEEN), f(shot::RAINBOW), f(shot::SATIN)];
        base.gloss = [f(shot::GLOSS), f(shot::MATTE), f(shot::HIGHLIGHT), f(shot::IRIDESCENCE)];
        base.misc = [0.0, f(shot::POLY_SHARE), 0.0, 0.0];
        base.si_tint = [f(shot::SILICON_TINT[0]), f(shot::SILICON_TINT[1]), f(shot::SILICON_TINT[2]), 0.0];
        for (i, l) in shot::light_table().iter().enumerate().take(5) {
            let dir = Vec3::new(f(l[0]), f(l[1]), f(l[2])).normalize();
            base.ldir[i] = [dir.x, dir.y, dir.z, f(l[3])];
            base.lcol[i] = [f(l[4]), f(l[5]), f(l[6]), f(l[7])];
        }
        for (i, l) in shot.layers.iter().enumerate().take(12) {
            base.tint[i] = [f(l.tint[0]), f(l.tint[1]), f(l.tint[2]), if l.metal { 1.0 } else { 0.0 }];
        }
        ShotGpu { pipe, bind, ubuf, vbuf, base, target: None, rs: rs.clone(), dims: [shot.size[0], shot.size[1], shot.thickness] }
    }

    /// Draws the die and returns the picture as an egui texture.
    pub fn draw(&mut self, rs: &egui_wgpu::RenderState, size: (u32, u32), v: &View) -> egui::TextureId {
        let size = (size.0.max(16), size.1.max(16));
        self.resize(rs, size);
        let [w, h, t] = self.dims;
        let radius = (w * w / 4.0 + h * h / 4.0 + t * t / 4.0).sqrt();
        // As the HTML viewer: a 28 degree field across the shorter side.
        let aspect = size.0 as f64 / size.1 as f64;
        let half = 14f64.to_radians();
        let fovy = if aspect >= 1.0 { 2.0 * half } else { 2.0 * (half.tan() / aspect).atan() };
        let dist = radius / half.sin() * 1.02 / v.zoom;
        let eye = Vec3::new(0.0, 0.0, dist as f32);
        let proj = Mat4::perspective_rh(fovy as f32, aspect as f32, (dist * 0.05).max(radius * 1e-3) as f32, (dist + radius * 4.0) as f32);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let r = v.rot.as_mat3();
        let model = Mat4::from_mat3(r);
        let mut u = self.base;
        u.vp = (proj * view).to_cols_array_2d();
        u.model = model.to_cols_array_2d();
        u.inv = Mat4::from_mat3(r.transpose()).to_cols_array_2d();
        u.eye = [eye.x, eye.y, eye.z, 1.0];
        u.misc[0] = v.vivid as f32;
        rs.queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&u));
        let tg = self.target.as_ref().unwrap();
        let mut enc = rs.device.create_command_encoder(&Default::default());
        {
            let c = v.bg.map(|x| x as f64 / 255.0);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("die shot"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &tg.msaa,
                    depth_slice: None,
                    resolve_target: Some(&tg.resolve),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: c[0], g: c[1], b: c[2], a: 1.0 }), store: wgpu::StoreOp::Discard },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &tg.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.draw(0..36, 0..1);
        }
        rs.queue.submit([enc.finish()]);
        tg.id
    }

    fn resize(&mut self, rs: &egui_wgpu::RenderState, size: (u32, u32)) {
        if self.target.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let mk = |format, samples, usage| {
            rs.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let none = wgpu::TextureUsages::empty();
        let resolve = mk(COLOR, 1, wgpu::TextureUsages::TEXTURE_BINDING);
        let mut r = rs.renderer.write();
        let id = match &self.target {
            Some(t) => {
                r.update_egui_texture_from_wgpu_texture(&rs.device, &resolve, wgpu::FilterMode::Linear, t.id);
                t.id
            }
            None => r.register_native_texture(&rs.device, &resolve, wgpu::FilterMode::Linear),
        };
        self.target = Some(Target { size, msaa: mk(COLOR, SAMPLES, none), depth: mk(DEPTH, SAMPLES, none), resolve, id });
    }
}

impl Drop for ShotGpu {
    fn drop(&mut self) {
        if let Some(t) = &self.target {
            self.rs.renderer.write().free_texture(&t.id);
        }
    }
}

/// An RGBA8 image and its box-filtered mipmaps down to 1 x 1.
fn mip_chain(w: usize, h: usize, px: &[u8]) -> Vec<(usize, usize, Vec<u8>)> {
    let mut out = vec![(w, h, px.to_vec())];
    while let Some((pw, ph, p)) = out.last().filter(|l| l.0 > 1 || l.1 > 1) {
        let (nw, nh) = ((pw / 2).max(1), (ph / 2).max(1));
        let mut n = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for k in 0..4 {
                    let mut s = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((x * 2 + dx).min(pw - 1), (y * 2 + dy).min(ph - 1));
                        s += p[(sy * pw + sx) * 4 + k] as u32;
                    }
                    n[(y * nw + x) * 4 + k] = ((s + 2) / 4) as u8;
                }
            }
        }
        out.push((nw, nh, n));
    }
    out
}
