//! GPU renderer for the 2D and 3D panes.
//!
//! Every cell chunk is meshed once, the first time it becomes visible, and drawn with
//! one instance per placement. Until its mesh exists a chunk is drawn as coverage boxes,
//! so the interface never waits for geometry.

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use glam::{DVec3, Mat4, Vec3, Vec4};
use litho_core::cpu2d::fill_alpha;
use litho_core::geom::{Rect, Xf};
use litho_core::mesh::{chunk_mesh, Mesh};
use litho_core::pick::{Look, FADED};
use litho_core::scene::Scene;
use litho_core::section::{Section, SILICON, STI};
use litho_core::tech::{Kind, Part};
use litho_core::walk::{walk, Camera, Sink, View, View2, View3};
use std::ops::Range;
use std::time::Instant;

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// With a stencil, each translucent layer colours a pixel once even where abutting cells draw
/// the same shape twice. Few devices lack it; they only lose that refinement.
fn depth_format(d: &wgpu::Device) -> wgpu::TextureFormat {
    if d.features().contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
        wgpu::TextureFormat::Depth32FloatStencil8
    } else {
        wgpu::TextureFormat::Depth32Float
    }
}
const SAMPLES: u32 = 4;
const PAGE_VERTS: u64 = 3 << 20;
const PAGE_IDX: u64 = 8 << 20;
/// Pages kept at most, 128 MB each. When they are full, all are dropped and what is in view
/// is meshed again.
const MAX_PAGES: usize = 48;
/// Seconds between two such clean-ups. A view that needs more than all pages keeps boxes.
const CLEANUP: f64 = 2.0;
/// Polygons meshed per frame and pane before the rest is left for the next frame.
const MESH_BUDGET: usize = 150_000;
const TRI_BUDGET: usize = 40_000_000;
/// Frames slower than this (seconds) lower the detail while the view moves.
const SLOW: f64 = 0.022;
/// A view that rests this long (seconds) is drawn again in full detail.
const REST: f64 = 0.12;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    xy: [f32; 2],
    tag: [u8; 4],
    n: [i8; 4],
    inset: [f32; 2],
    limit: f32,
    _pad: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Inst {
    m: [f32; 4],
    t: [f32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxInst {
    rect: [f32; 4],
    solid: f32,
    cov: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Plain {
    pos: [f32; 3],
    color: [u8; 4],
    n: [f32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    clip: [f32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
    solids: [[[f32; 4]; 3]; 64],
}

struct Page {
    v: wgpu::Buffer,
    i: wgpu::Buffer,
    nv: u64,
    ni: u64,
}

struct ChunkMesh {
    page: usize,
    base_vertex: i32,
    first_index: u32,
    parts: Vec<(u16, Range<u32>, u32, Range<u32>)>,
}

/// Growable buffer that is rewritten every frame.
struct Stream {
    buf: wgpu::Buffer,
    cap: u64,
}

impl Stream {
    fn new(d: &wgpu::Device) -> Stream {
        Stream { buf: Self::alloc(d, 1 << 16), cap: 1 << 16 }
    }
    fn alloc(d: &wgpu::Device, size: u64) -> wgpu::Buffer {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stream"),
            size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn write<T: Pod>(&mut self, d: &wgpu::Device, q: &wgpu::Queue, data: &[T]) {
        let b: &[u8] = bytemuck::cast_slice(data);
        if b.len() as u64 > self.cap {
            self.cap = (b.len() as u64).next_power_of_two().min(d.limits().max_buffer_size).max(b.len() as u64);
            self.buf = Self::alloc(d, self.cap);
        }
        if !b.is_empty() {
            q.write_buffer(&self.buf, 0, b);
        }
    }
}

struct Target {
    size: (u32, u32),
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    resolve: wgpu::TextureView,
    id: egui::TextureId,
}

/// One on-screen view with its own render target and level-of-detail state.
pub struct Pane {
    target: Option<Target>,
    inst: Stream,
    boxes: Stream,
    plain: Stream,
    globals: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// Multiplier on the detail threshold, raised when a view is too heavy.
    coarse: f64,
    /// The same for a moving view, adjusted to the measured frame time.
    motion: f64,
    /// Detail multiplier of the current picture, and when it was drawn.
    drawn: f64,
    at: Instant,
    good: u32,
    streaming: bool,
    pub tris: usize,
    /// What the current picture shows; an identical request reuses it.
    key: Option<String>,
    /// More frames are needed to finish this view.
    pub pending: bool,
}

struct Pipes {
    mesh3: wgpu::RenderPipeline,
    mesh2: wgpu::RenderPipeline,
    box3: wgpu::RenderPipeline,
    box2: wgpu::RenderPipeline,
    /// Bodies behind others: depth first, then the colour of the nearest surface.
    depth3: wgpu::RenderPipeline,
    glass3: wgpu::RenderPipeline,
    depth_box: wgpu::RenderPipeline,
    glass_box: wgpu::RenderPipeline,
    /// Silicon and isolation on a cut: drawn below the section, then added to the depth.
    back: wgpu::RenderPipeline,
    back_depth: wgpu::RenderPipeline,
    face: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
}

pub struct Gpu {
    pipes: Pipes,
    layout: wgpu::BindGroupLayout,
    pages: Vec<Page>,
    /// Index of each cell's first chunk in `meshes`.
    first: Vec<usize>,
    meshes: Vec<Option<ChunkMesh>>,
    max_pages: usize,
    /// No page is left for a mesh that is in view.
    full: bool,
    cleaned: Instant,
}

/// Exploded view: colour of the layer planes, and how far they reach past the layout as a
/// share of its size.
pub const PLANE: [u8; 3] = [205, 212, 224];
pub const PLANE_MARGIN: f64 = 0.04;

/// Cut faces and the wafer. The first `back` vertices are silicon and isolation on the cut,
/// then up to `opaque` the section itself, then everything translucent.
struct Plains {
    v: Vec<Plain>,
    back: u32,
    opaque: u32,
}

/// Contents of a 3D frame besides the layout itself.
pub struct Frame3<'a> {
    pub camera: Camera,
    pub substrate: bool,
    pub look: Look,
    /// Opacity of the trench isolation.
    pub trench: f32,
    /// Cut line in dbu; geometry right of it is removed.
    pub cut: Option<([(f64, f64); 2], &'a Section)>,
}

impl Gpu {
    pub fn new(rs: &egui_wgpu::RenderState) -> Gpu {
        let d = &rs.device;
        let sh = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("layout"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        use wgpu::VertexStepMode::{Instance, Vertex};
        let va = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint8x4,
                offset: 8,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Snorm8x2,
                offset: 12,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 16,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 24,
                shader_location: 6,
            },
        ];
        let ia = wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x2];
        let ba = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2];
        let pa = wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4, 2 => Float32x3];
        let vb = |stride: usize, step_mode, attributes| {
            Some(wgpu::VertexBufferLayout {
                array_stride: stride as u64,
                step_mode,
                attributes,
            })
        };
        let mesh = [vb(size_of::<GpuVertex>(), Vertex, &va[..]), vb(size_of::<Inst>(), Instance, &ia[..])];
        let boxes = [vb(size_of::<BoxInst>(), Instance, &ba[..])];
        let plain = [vb(size_of::<Plain>(), Vertex, &pa[..])];
        let make = |vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout>], write, cmp, blend, a2c, color: wgpu::ColorWrites| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &sh,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: Default::default(), // no culling: mirrored placements flip the winding
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format(d),
                    depth_write_enabled: Some(write),
                    depth_compare: Some(cmp),
                    stencil: if cmp == wgpu::CompareFunction::Equal && depth_format(d).has_stencil_aspect() {
                        let face = wgpu::StencilFaceState {
                            compare: wgpu::CompareFunction::NotEqual,
                            pass_op: wgpu::StencilOperation::Replace,
                            ..Default::default()
                        };
                        wgpu::StencilState {
                            front: face,
                            back: face,
                            read_mask: 255,
                            write_mask: 255,
                        }
                    } else {
                        Default::default()
                    },
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: a2c,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &sh,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend, write_mask: color })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Equal, Greater, GreaterEqual};
        let (all, none) = (wgpu::ColorWrites::COLOR, wgpu::ColorWrites::empty());
        let alpha = Some(wgpu::BlendState::ALPHA_BLENDING);
        let pipes = Pipes {
            depth3: make("mesh3", "lit", &mesh, true, Greater, None, false, none),
            glass3: make("mesh3", "lit", &mesh, false, Equal, alpha, false, all),
            depth_box: make("box3", "lit", &boxes, true, Greater, None, false, none),
            glass_box: make("box3", "lit", &boxes, false, Equal, alpha, false, all),
            back: make("plain", "lit", &plain, false, GreaterEqual, None, false, all),
            back_depth: make("plain", "lit", &plain, true, GreaterEqual, None, false, none),
            mesh3: make("mesh3", "lit", &mesh, true, Greater, None, true, all),
            mesh2: make("mesh2", "unlit", &mesh, true, Greater, alpha, false, all),
            box3: make("box3", "lit", &boxes, true, Greater, None, true, all),
            box2: make("box2", "unlit", &boxes, true, Greater, alpha, false, all),
            face: make("plain", "lit", &plain, true, GreaterEqual, None, false, all),
            glass: make("plain", "lit", &plain, false, Greater, alpha, false, all),
        };
        Gpu {
            pipes,
            layout,
            pages: vec![],
            first: vec![],
            meshes: vec![],
            max_pages: MAX_PAGES,
            full: false,
            cleaned: Instant::now(),
        }
    }

    /// Drops all meshes; those in view are made again.
    fn forget(&mut self) {
        self.pages.clear();
        self.meshes.iter_mut().for_each(|m| *m = None);
        (self.full, self.cleaned) = (false, Instant::now());
    }

    /// After the graphics card reported an error, most likely that its memory is full: starts
    /// again with at most half of the meshes.
    pub fn recover(&mut self, panes: [&mut Pane; 2]) {
        self.max_pages = (self.pages.len().min(self.max_pages) / 2).max(2);
        self.forget();
        for p in panes {
            p.invalidate();
            if let Some(t) = &mut p.target {
                t.size = (0, 0);
            }
        }
    }

    pub fn pane(&self, rs: &egui_wgpu::RenderState) -> Pane {
        let d = &rs.device;
        let globals = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        Pane {
            target: None,
            inst: Stream::new(d),
            boxes: Stream::new(d),
            plain: Stream::new(d),
            globals,
            bind,
            coarse: 1.0,
            motion: 1.0,
            drawn: 1.0,
            at: Instant::now(),
            good: 0,
            streaming: false,
            tris: 0,
            key: None,
            pending: false,
        }
    }

    /// Forgets all meshes. Needed when the scene geometry or layer mapping changes,
    /// but not for thickness, colour or visibility.
    pub fn reset(&mut self, sc: &Scene) {
        self.pages.clear();
        self.full = false;
        self.first.clear();
        let mut n = 0;
        for c in sc.cells.iter() {
            self.first.push(n);
            n += c.chunks.len();
        }
        self.meshes = (0..n).map(|_| None).collect();
    }

    fn upload(&mut self, rs: &egui_wgpu::RenderState, m: &Mesh) -> Option<ChunkMesh> {
        let (nv, ni) = (m.verts.len() as u64, m.idx.len() as u64);
        let full = self.pages.last().is_none_or(|p| p.nv + nv > PAGE_VERTS || p.ni + ni > PAGE_IDX);
        if full {
            // A single chunk with enormous polygons may need a page of its own.
            let max = rs.device.limits().max_buffer_size;
            let (cv, ci) = (PAGE_VERTS.max(nv) * size_of::<GpuVertex>() as u64, PAGE_IDX.max(ni) * 4);
            if cv > max || ci > max {
                return None;
            }
            if self.pages.len() >= self.max_pages {
                self.full = true;
                return None;
            }
            let mk = |size, usage| {
                rs.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("page"),
                    size,
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.pages.push(Page {
                v: mk(cv, wgpu::BufferUsages::VERTEX),
                i: mk(ci, wgpu::BufferUsages::INDEX),
                nv: 0,
                ni: 0,
            });
        }
        let page = self.pages.len() - 1;
        let p = &mut self.pages[page];
        let mut verts: Vec<GpuVertex> = m
            .verts
            .iter()
            .map(|v| GpuVertex {
                xy: [v.x, v.y],
                tag: [0, v.role, v.slope_wall, 0],
                n: [(v.nx * 127.0) as i8, (v.ny * 127.0) as i8, 0, 0],
                inset: [v.ix, v.iy],
                limit: if v.role == litho_core::mesh::ROLE_TOP { v.limit } else { 0.0 },
                _pad: 0.0,
            })
            .collect();
        for part in &m.parts {
            for i in &m.idx[part.all.start as usize..part.all.end as usize] {
                verts[*i as usize].tag[0] = part.solid as u8;
            }
        }
        rs.queue.write_buffer(&p.v, p.nv * size_of::<GpuVertex>() as u64, bytemuck::cast_slice(&verts));
        rs.queue.write_buffer(&p.i, p.ni * 4, bytemuck::cast_slice(&m.idx));
        let out = ChunkMesh {
            page,
            base_vertex: p.nv as i32,
            first_index: p.ni as u32,
            parts: m.parts.iter().map(|p| (p.solid, p.caps.clone(), p.foot, p.all.clone())).collect(),
        };
        p.nv += nv;
        p.ni += ni;
        Some(out)
    }

    /// Meshes missing chunks up to the per-frame budget.
    /// Returns true when some had to wait.
    fn stream_in(&mut self, rs: &egui_wgpu::RenderState, sc: &Scene, want: &[(usize, usize)]) -> bool {
        use rayon::prelude::*;
        let mut n = 0;
        let mut take = 0;
        for &(c, i) in want {
            n += sc.cells[c].chunks[i].polys() as usize;
            take += 1;
            if n > MESH_BUDGET {
                break;
            }
        }
        let made: Vec<Mesh> = want[..take].par_iter().map(|&(c, i)| chunk_mesh(sc, c, i)).collect();
        for (&(c, i), m) in want.iter().zip(&made) {
            let slot = self.first[c] + i;
            // A chunk too large for the GPU stays empty instead of being retried forever.
            let empty = ChunkMesh {
                page: 0,
                base_vertex: 0,
                first_index: 0,
                parts: vec![],
            };
            let up = self.upload(rs, m);
            if self.full {
                break;
            }
            self.meshes[slot] = Some(up.unwrap_or(empty));
        }
        take < want.len()
    }

    pub fn draw2(&mut self, rs: &egui_wgpu::RenderState, p: &mut Pane, sc: &Scene, view: &View2, mask: u64, size: (u32, u32), bg: [u8; 3]) -> egui::TextureId {
        let origin = view.rect.center();
        let k = sc.dbu();
        let (hw, hh) = ((view.rect.w() * 0.5 * k) as f32, (view.rect.h() * 0.5 * k) as f32);
        let vp = Mat4::from_scale(Vec3::new(1.0 / hw, 1.0 / hh, 1.0));
        let g = globals(sc, vp, Vec4::ZERO, Vec3::NEG_Z, 1.0, false);
        let key = format!("{view:?} {size:?} {mask:x} {} {:p}", sc.top, sc.lib);
        if let Some(id) = p.reuse(&g, key) {
            return id;
        }
        self.frame(rs, p, sc, view, mask, size, bg, origin, g, 2.0, None)
    }

    pub fn draw3(&mut self, rs: &egui_wgpu::RenderState, p: &mut Pane, sc: &Scene, f: &Frame3, mask: u64, size: (u32, u32), bg: [u8; 3]) -> egui::TextureId {
        let cam = &f.camera;
        let k = sc.dbu();
        let origin = (cam.target.x / k, cam.target.y / k);
        let base = DVec3::new(cam.target.x, cam.target.y, 0.0);
        let (r, u, fw) = cam.basis();
        let eye = (cam.eye() - base).as_vec3();
        let (r, u, fwd) = (r.as_vec3(), u.as_vec3(), fw.as_vec3());
        let fl = 1.0 / (cam.fov_y.to_radians() * 0.5).tan() as f32;
        let fa = fl * size.1 as f32 / size.0 as f32;
        // Reversed depth: near / distance, which keeps precision at every zoom level.
        let near = (cam.distance * 1e-3) as f32;
        let row = |v: Vec3, s: f32| (v * s).extend(-v.dot(eye) * s);
        let vp = Mat4::from_cols(row(r, fa), row(u, fl), Vec4::new(0.0, 0.0, 0.0, near), row(fwd, 1.0)).transpose();
        let mut clip = Vec4::ZERO;
        let mut plane = None;
        if let Some(([a, b], _)) = f.cut {
            let d = DVec3::new(b.0 - a.0, b.1 - a.1, 0.0).normalize_or_zero();
            let n = DVec3::new(-d.y, d.x, 0.0);
            let w = -n.dot(DVec3::new(a.0 * k, a.1 * k, 0.0) - base);
            clip = n.extend(w).as_vec4();
            plane = Some((n.x, n.y, -(n.x * a.0 + n.y * a.1)));
        }
        let mut g = globals(sc, vp, clip, fwd, cam.z_scale as f32, true);
        g.forward[3] = 1.0;
        g.eye = eye.extend(FADED).to_array();
        // Bodies that may show what lies behind them are drawn after the others.
        let mut glass = 0u64;
        for (i, b) in sc.solids.iter().enumerate() {
            let r = sc.tech.fade_radius(b);
            if f.look.fade && r > 0.0 {
                g.solids[i][1][3] = r as f32;
                if cam.eye().z - b.z1 * cam.z_scale < r {
                    glass |= 1 << i;
                }
            }
            if sc.alpha3(b.layer, sc.tech.translucent) < 1.0 {
                glass |= 1 << i;
            }
        }
        let key = format!(
            "{cam:?} {size:?} {mask:x} {} {:p} {} {} {:?} {} {:?}",
            sc.top,
            sc.lib,
            f.substrate,
            sc.die_depth(),
            f.cut.map(|c| (c.0, c.1.slabs.len(), c.1.slabs.as_ptr())),
            f.trench,
            f.look
        );
        if let Some(id) = p.reuse(&g, key) {
            return id;
        }
        let view = Cut3 {
            v: View3::new(cam, size.0 as f64, size.1 as f64, sc.z_range(mask), k),
            plane,
        };
        let plain = self.plain_geometry(sc, f, mask, base);
        self.frame(rs, p, sc, &view, mask, size, bg, origin, g, 3.0, Some((plain, glass)))
    }

    /// Section faces first, then the translucent silicon block.
    fn plain_geometry(&self, sc: &Scene, f: &Frame3, mask: u64, base: DVec3) -> Plains {
        let zs = f.camera.z_scale;
        let mut v = Vec::new();
        let mut quad = |p: [DVec3; 4], c: [u8; 3], a: u8, n: DVec3| {
            for i in [0, 1, 2, 0, 2, 3] {
                v.push(Plain {
                    pos: (p[i] - base).as_vec3().to_array(),
                    color: [c[0], c[1], c[2], a],
                    n: n.as_vec3().to_array(),
                });
            }
        };
        let e = sc.extent().scale(sc.dbu());
        let sti = -sc.tech.sti() * zs;
        // Back side of the die.
        let deep = sc.die_bottom(mask, zs);
        let mut back = 0;
        if let Some((_, s)) = f.cut {
            let d = DVec3::new(s.to[0] - s.from[0], s.to[1] - s.from[1], 0.0) / s.length.max(1e-12);
            let n = DVec3::new(d.y, -d.x, 0.0); // towards the removed side
            let at = |t: f64, z: f64| DVec3::new(s.from[0], s.from[1], z) + d * t;
            // Where the cut runs through the wafer.
            let (mut t0, mut t1) = (0.0f64, s.length);
            for (o, v, a, b) in [(s.from[0], d.x, e.x0, e.x1), (s.from[1], d.y, e.y0, e.y1)] {
                if v.abs() > 1e-12 {
                    let (p, q) = ((a - o) / v, (b - o) / v);
                    t0 = t0.max(p.min(q));
                    t1 = t1.min(p.max(q));
                } else if o < a || o > b {
                    t1 = -1.0;
                }
            }
            if t1 > t0 {
                if f.substrate {
                    let c = SILICON.map(|v| (v as f32 * 0.6) as u8);
                    quad([at(t0, deep), at(t1, deep), at(t1, sti), at(t0, sti)], c, 255, n);
                    back += 6;
                }
                if f.look.trench {
                    quad([at(t0, sti), at(t1, sti), at(t1, 0.0), at(t0, 0.0)], STI, 255, n);
                    back += 6;
                }
            }
            for b in &s.slabs {
                let c = sc.rgb3(sc.solids[b.solid].layer);
                // Well pieces overlap a little, or hairlines of background show between them.
                let z0 = if matches!(sc.solids[b.solid].part, Part::Body) { b.z0 } else { b.z0 - 0.01 };
                quad([at(b.t0, z0 * zs), at(b.t1, z0 * zs), at(b.t1_top, b.z1 * zs), at(b.t0_top, b.z1 * zs)], c, 255, n);
            }
        }
        let opaque = v.len() as u32;
        // Corners 0 and 1 form the lower edge.
        let mut quad = |p: [DVec3; 4], c: [u8; 3], low: u8, high: u8, n: DVec3| {
            for i in [0, 1, 2, 0, 2, 3] {
                let a = if i < 2 { low } else { high };
                v.push(Plain {
                    pos: (p[i] - base).as_vec3().to_array(),
                    color: [c[0], c[1], c[2], a],
                    n: n.as_vec3().to_array(),
                });
            }
        };
        let (a, b, c, d) = (e.x0, e.x1, e.y0, e.y1);
        let eye = f.camera.eye();
        let sides = [((a, c), (b, c), -DVec3::Y), ((b, d), (a, d), DVec3::Y), ((a, d), (a, c), -DVec3::X), ((b, c), (b, d), DVec3::X)];
        let mut wall = |z0: f64, z1: f64, c: [u8; 3], low: u8, high: u8| {
            for (p, q, n) in sides {
                let at = |p: (f64, f64), z| DVec3::new(p.0, p.1, z);
                if n.dot(at(p, 0.0) - eye) < 0.0 {
                    quad([at(p, z0), at(q, z0), at(q, z1), at(p, z1)], c, low, high, n);
                }
            }
        };
        let trench = (f.trench * 254.0) as u8;
        let mut tops = vec![];
        if f.substrate {
            // The p-well covers the silicon and has the same sides, so leave those out:
            // coinciding surfaces flicker.
            // Exploded, the wells have risen and the silicon shows its own top.
            let well = sc.solids.iter().enumerate().find(|(i, s)| mask >> i & 1 == 1 && s.part == Part::Body && sc.tech.layers[s.layer].id == "pwell" && sc.explode <= 0.0);
            let top = well.map_or(sti, |(_, w)| w.z0 * zs);
            wall(deep, top, SILICON, 105, 105);
            tops.push((deep, SILICON, 105));
            if well.is_none() {
                tops.push((sti - 0.01 - f.camera.distance * 1e-4, SILICON, 105));
            }
        }
        if f.look.trench {
            wall(sti, 0.0, STI, trench, trench);
            // Just below the surface, or it would cover source and drain.
            tops.push((-0.004 - f.camera.distance * 1e-4, STI, trench));
        }
        for (z, col, alpha) in tops {
            quad([DVec3::new(a, c, z), DVec3::new(b, c, z), DVec3::new(b, d, z), DVec3::new(a, d, z)], col, alpha, alpha, DVec3::Z);
        }
        // Exploded view: a faint sheet under each layer, a little larger than the layout,
        // and a hair below the layer so that the two do not flicker.
        let m = PLANE_MARGIN * (b - a).max(d - c);
        for z in sc.layer_planes(mask).iter().map(|p| p.z) {
            let z = z * zs - f.camera.distance * 2e-4;
            let at = |x, y| DVec3::new(x, y, z);
            quad([at(a - m, c - m), at(b + m, c - m), at(b + m, d + m), at(a - m, d + m)], PLANE, 16, 16, DVec3::Z);
        }
        Plains { v, back, opaque }
    }

    #[allow(clippy::too_many_arguments)]
    fn frame(&mut self, rs: &egui_wgpu::RenderState, p: &mut Pane, sc: &Scene, view: &impl View, mask: u64, size: (u32, u32), bg: [u8; 3], origin: (f64, f64), g: Globals, min_px: f64, plain: Option<(Plains, u64)>) -> egui::TextureId {
        let flat = plain.is_none();
        if self.full && self.cleaned.elapsed().as_secs_f64() > CLEANUP {
            self.forget();
        }
        let mut col = Collect {
            sc,
            gpu_first: &self.first,
            meshes: &self.meshes,
            origin,
            k: sc.dbu(),
            mask,
            buckets: vec![],
            slot: Default::default(),
            boxes: vec![vec![]; sc.solids.len()],
            missing: vec![],
            asked: Default::default(),
            flat,
        };
        walk(sc, view, mask, min_px * p.coarse * p.drawn, &mut col);
        let Collect { mut buckets, boxes, missing, .. } = col;
        let boxes = boxes.concat(); // ordered by solid
        p.streaming = !missing.is_empty() && !self.full;
        p.pending = p.streaming || p.drawn > 1.0;
        if p.streaming {
            self.stream_in(rs, sc, &missing);
        }
        // Pages are bound as few times as possible.
        buckets.sort_by_key(|b| (self.meshes[b.slot].as_ref().map_or(0, |m| m.page), b.slot));

        let mut insts: Vec<Inst> = Vec::with_capacity(buckets.iter().map(|b| b.inst.len()).sum());
        let mut ranges = Vec::with_capacity(buckets.len());
        for b in &buckets {
            let a = insts.len() as u32;
            insts.extend_from_slice(&b.inst);
            ranges.push(a..insts.len() as u32);
        }
        let (d, q) = (&rs.device, &rs.queue);
        p.inst.write(d, q, &insts);
        p.boxes.write(d, q, &boxes);
        if let Some((x, _)) = &plain {
            p.plain.write(d, q, &x.v);
        }
        q.write_buffer(&p.globals, 0, bytemuck::bytes_of(&g));
        p.resize(rs, size);
        let t = p.target.as_ref().unwrap();

        let mut tris = boxes.len() * if flat { 2 } else { 12 };
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let c = bg.map(|v| v as f64 / 255.0);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.msaa,
                    depth_slice: None,
                    resolve_target: Some(&t.resolve),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: c[0], g: c[1], b: c[2], a: 1.0 }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: depth_format(d).has_stencil_aspect().then_some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Discard,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &p.bind, &[]);
            let bind_page = |pass: &mut wgpu::RenderPass, page: &Page| {
                pass.set_vertex_buffer(0, page.v.slice(..));
                pass.set_index_buffer(page.i.slice(..), wgpu::IndexFormat::Uint32);
            };
            if flat {
                // Painter's order: one pass over the visible chunks per body.
                for s in 0..sc.solids.len() as u16 {
                    if mask >> s & 1 == 0 {
                        continue;
                    }
                    let a = boxes.partition_point(|b| (b.solid as u16) < s) as u32;
                    let b = boxes.partition_point(|b| b.solid as u16 <= s) as u32;
                    if b > a {
                        pass.set_pipeline(&self.pipes.box2);
                        pass.set_vertex_buffer(0, p.boxes.buf.slice(..));
                        pass.draw(0..6, a..b);
                    }
                    let mut page = usize::MAX;
                    for (b, r) in buckets.iter().zip(&ranges) {
                        let Some(m) = &self.meshes[b.slot] else {
                            continue;
                        };
                        let Some((_, caps, _, _)) = m.parts.iter().find(|x| x.0 == s) else {
                            continue;
                        };
                        if b.coarse && sc.cuts >> s & 1 == 1 {
                            continue;
                        }
                        if page == usize::MAX {
                            pass.set_pipeline(&self.pipes.mesh2);
                            pass.set_vertex_buffer(1, p.inst.buf.slice(..));
                        }
                        if m.page != page {
                            page = m.page;
                            bind_page(&mut pass, &self.pages[page]);
                        }
                        pass.draw_indexed(m.first_index + caps.start..m.first_index + caps.end, m.base_vertex, r.clone());
                        tris += caps.len() / 3 * r.len();
                    }
                }
            } else {
                let (plain, glass) = plain.as_ref().unwrap();
                let mut bodies = |pass: &mut wgpu::RenderPass, mask: u64| {
                    pass.set_vertex_buffer(1, p.inst.buf.slice(..));
                    let mut page = usize::MAX;
                    for (b, r) in buckets.iter().zip(&ranges) {
                        let Some(m) = &self.meshes[b.slot] else {
                            continue;
                        };
                        // Neighbouring visible parts share one draw call.
                        let mut run: Option<Range<u32>> = None;
                        let mut flush = |run: &mut Option<Range<u32>>| {
                            if let Some(x) = run.take() {
                                if m.page != page {
                                    page = m.page;
                                    bind_page(pass, &self.pages[page]);
                                }
                                tris += x.len() / 3 * r.len();
                                pass.draw_indexed(m.first_index + x.start..m.first_index + x.end, m.base_vertex, r.clone());
                            }
                        };
                        for (s, _, foot, all) in &m.parts {
                            if mask >> s & 1 == 0 || (b.coarse && sc.cuts >> s & 1 == 1) {
                                flush(&mut run);
                                continue;
                            }
                            let end = if sc.solids[*s as usize].foot_degenerate() { *foot } else { all.end };
                            let span = all.start..end;
                            match &mut run {
                                Some(x) if x.end == span.start => x.end = span.end,
                                Some(_) => {
                                    flush(&mut run);
                                    run = Some(span);
                                }
                                None => run = Some(span),
                            }
                        }
                        flush(&mut run);
                    }
                };
                let cubes = |pass: &mut wgpu::RenderPass, s: u16| {
                    let a = boxes.partition_point(|b| (b.solid as u16) < s) as u32;
                    let b = boxes.partition_point(|b| b.solid as u16 <= s) as u32;
                    if b > a {
                        pass.set_vertex_buffer(0, p.boxes.buf.slice(..));
                        pass.draw(0..36, a..b);
                    }
                };
                let n = sc.solids.len() as u16;
                pass.set_pipeline(&self.pipes.mesh3);
                bodies(&mut pass, mask & !glass);
                pass.set_pipeline(&self.pipes.box3);
                (0..n).filter(|s| glass >> s & 1 == 0).for_each(|s| cubes(&mut pass, s));
                let total = plain.v.len() as u32;
                if total > 0 {
                    // Silicon and section share one plane. Painting them in order without
                    // comparing their depths is what keeps them from flickering.
                    pass.set_vertex_buffer(0, p.plain.buf.slice(..));
                    for (pipe, r) in [
                        (&self.pipes.back, 0..plain.back),
                        (&self.pipes.face, plain.back..plain.opaque),
                        (&self.pipes.back_depth, 0..plain.back),
                        (&self.pipes.glass, plain.opaque..total),
                    ] {
                        if !r.is_empty() {
                            pass.set_pipeline(pipe);
                            pass.draw(r, 0..1);
                        }
                    }
                }
                // The camera is above the wafer, so bottom to top is back to front.
                for s in (0..n).filter(|s| (mask & glass) >> s & 1 == 1) {
                    pass.set_stencil_reference(s as u32 + 1);
                    for (mesh, cube) in [(&self.pipes.depth3, &self.pipes.depth_box), (&self.pipes.glass3, &self.pipes.glass_box)] {
                        pass.set_pipeline(mesh);
                        bodies(&mut pass, 1 << s);
                        pass.set_pipeline(cube);
                        cubes(&mut pass, s);
                    }
                }
            }
        }
        let id = t.id;
        q.submit([enc.finish()]);
        p.tris = tris;
        if tris > TRI_BUDGET && p.coarse < 16.0 {
            p.coarse *= (tris as f64 / TRI_BUDGET as f64).sqrt().clamp(1.1, 3.0);
            p.pending = true;
        } else if tris < TRI_BUDGET / 6 && p.coarse > 1.0 && p.drawn == 1.0 {
            p.coarse = (p.coarse / 1.5).max(1.0);
            p.pending = true;
        }
        id
    }
}

impl Pane {
    /// Returns the existing picture when nothing it depends on has changed.
    fn reuse(&mut self, g: &Globals, key: String) -> Option<egui::TextureId> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        bytemuck::bytes_of(g).hash(&mut h);
        let key = format!("{key} {:x}", h.finish());
        let dt = self.at.elapsed().as_secs_f64();
        if self.key.as_ref() == Some(&key) {
            if !self.pending || (self.drawn > 1.0 && dt < REST) {
                return self.target.as_ref().map(|t| t.id);
            }
            self.drawn = 1.0;
        } else {
            // Consecutive frames of a moving view show how long one takes.
            if !self.streaming && dt < 0.5 {
                if dt > SLOW {
                    self.motion = (self.motion * (dt / SLOW).sqrt().clamp(1.1, 2.0)).min(6.0);
                    self.good = 0;
                } else {
                    self.good += 1;
                    if self.good >= 20 {
                        self.motion = (self.motion / 1.15).max(1.0);
                        self.good = 0;
                    }
                }
            }
            self.drawn = self.motion;
        }
        self.at = Instant::now();
        self.key = Some(key);
        None
    }
    /// Forces the next frame to be drawn.
    pub fn invalidate(&mut self) {
        self.key = None;
    }
    fn resize(&mut self, rs: &egui_wgpu::RenderState, size: (u32, u32)) {
        if self.target.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let mk = |format, samples, usage| {
            rs.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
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
                r.update_egui_texture_from_wgpu_texture(&rs.device, &resolve, wgpu::FilterMode::Nearest, t.id);
                t.id
            }
            None => r.register_native_texture(&rs.device, &resolve, wgpu::FilterMode::Nearest),
        };
        self.target = Some(Target {
            size,
            msaa: mk(COLOR, SAMPLES, none),
            depth: mk(depth_format(&rs.device), SAMPLES, none),
            resolve,
            id,
        });
    }
}

/// `three`: for the 3D view, where exploded contacts and vias are faint grey connectors.
fn globals(sc: &Scene, vp: Mat4, clip: Vec4, fwd: Vec3, zs: f32, three: bool) -> Globals {
    let mut g = Globals {
        view_proj: vp.to_cols_array_2d(),
        clip: clip.to_array(),
        forward: fwd.extend(0.0).to_array(),
        eye: [0.0; 4],
        solids: [[[0.0; 4]; 3]; 64],
    };
    let dbu = sc.dbu() as f32;
    for (i, s) in sc.solids.iter().enumerate() {
        let l = &sc.tech.layers[s.layer];
        let c = if three { sc.rgb3(s.layer) } else { sc.tech.rgb(s.layer) }.map(|v| v as f32 / 255.0);
        let run = if dbu > 0.0 { s.run_um() as f32 / dbu } else { 0.0 };
        let tan = s.sidewall_deg.to_radians().tan() as f32;
        g.solids[i] = [
            [c[0], c[1], c[2], if three { sc.alpha3(s.layer, sc.tech.translucent) } else { sc.tech.alpha(s.layer) }],
            [s.z0 as f32 * zs, s.z1 as f32 * zs, fill_alpha(l.kind) * l.opacity, 0.0],
            [s.slope_from as f32 * zs, run, tan, 0.0],
        ];
    }
    g
}

/// 3D view that also skips whatever the cut removes.
struct Cut3 {
    v: View3,
    plane: Option<(f64, f64, f64)>,
}
impl View for Cut3 {
    fn visible(&self, r: &Rect) -> bool {
        if let Some((a, b, w)) = self.plane {
            let x = if a > 0.0 { r.x1 } else { r.x0 };
            let y = if b > 0.0 { r.y1 } else { r.y0 };
            if a * x + b * y + w < 0.0 {
                return false;
            }
        }
        self.v.visible(r)
    }
    fn px(&self, r: &Rect) -> f64 {
        self.v.px(r)
    }
}

struct Bucket {
    slot: usize,
    coarse: bool,
    inst: Vec<Inst>,
}

struct Collect<'a> {
    sc: &'a Scene,
    gpu_first: &'a [usize],
    meshes: &'a [Option<ChunkMesh>],
    origin: (f64, f64),
    k: f64,
    mask: u64,
    buckets: Vec<Bucket>,
    slot: std::collections::HashMap<(usize, bool), usize>,
    boxes: Vec<Vec<BoxInst>>,
    missing: Vec<(usize, usize)>,
    asked: std::collections::HashSet<usize>,
    flat: bool,
}

impl Sink for Collect<'_> {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, px: f64) {
        let slot = self.gpu_first[c] + i;
        let ch = &self.sc.cells[c].chunks[i];
        // Leave out contacts and vias once they are smaller than about a pixel.
        let cuts = ch.parts.iter().filter(|p| self.sc.cuts >> p.cov.solid & 1 == 1);
        let coarse = cuts
            .map(|p| (p.cov.area / (p.end - p.start) as f64).sqrt())
            .reduce(f64::max)
            .is_some_and(|s| s * px / ch.bbox.w().max(ch.bbox.h()).max(1.0) < if self.flat { 0.6 } else { 0.9 });
        let next = self.buckets.len();
        let b = *self.slot.entry((slot, coarse)).or_insert(next);
        if b == next {
            self.buckets.push(Bucket { slot, coarse, inst: vec![] });
            if self.meshes[slot].is_none() && self.asked.insert(slot) {
                self.missing.push((c, i));
            }
        }
        if self.meshes[slot].is_none() {
            for p in &ch.parts {
                if self.mask >> p.cov.solid & 1 == 1 && p.cov.bbox.area() > 0.0 {
                    self.proxy(p.cov.solid, &xf.rect(&p.cov.bbox), (p.cov.area / p.cov.bbox.area()).min(1.0) as f32 * 0.5);
                }
            }
        }
        let k = self.k;
        self.buckets[b].inst.push(Inst {
            m: [(xf.a * k) as f32, (xf.b * k) as f32, (xf.c * k) as f32, (xf.d * k) as f32],
            t: [((xf.tx - self.origin.0) * k) as f32, ((xf.ty - self.origin.1) * k) as f32],
        });
    }
    fn proxy(&mut self, solid: u16, r: &Rect, cov: f32) {
        if !self.flat {
            // At this size, what lies under the junctions and gates cannot be seen.
            let s = &self.sc.solids[solid as usize];
            if !matches!(s.part, Part::Body) || matches!(self.sc.tech.layers[s.layer].kind, Kind::Channel | Kind::GateOxide) {
                return;
            }
        }
        let k = self.k;
        self.boxes[solid as usize].push(BoxInst {
            rect: [
                ((r.x0 - self.origin.0) * k) as f32,
                ((r.y0 - self.origin.1) * k) as f32,
                ((r.x1 - self.origin.0) * k) as f32,
                ((r.y1 - self.origin.1) * k) as f32,
            ],
            solid: solid as f32,
            cov,
        });
    }
}
