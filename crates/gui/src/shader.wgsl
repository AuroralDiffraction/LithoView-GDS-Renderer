struct Solid {
  color: vec4f, // rgb, 3D opacity
  z: vec4f,     // z0, z1 (scaled um), 2D opacity, fade radius (0: none)
  slope: vec4f, // knee z (scaled um), run in dbu, tan(sidewall), unused
}
struct Globals {
  view_proj: mat4x4f,
  clip: vec4f,    // plane in camera-relative coordinates; zero when unused
  forward: vec4f, // view direction
  eye: vec4f,     // camera-relative position of the eye, opacity right in front of it
  solids: array<Solid, 64>,
}
@group(0) @binding(0) var<uniform> g: Globals;

struct Out {
  @builtin(position) @invariant pos: vec4f,
  @location(0) color: vec4f,
  @location(1) @interpolate(flat) normal: vec3f,
  @location(2) clip: f32,
  @location(3) ray: vec3f,
  @location(4) @interpolate(flat) fade: f32,
}

// Upper bodies win where surfaces coincide; the shift is far below a pixel.
fn order(p: vec4f, s: u32) -> vec4f { return vec4f(p.xy, p.z * (1.0 + 2e-6 * f32(s)), p.w); }

// Fixed key light plus a light at the viewer; matches the software renderer.
fn shade(c: vec3f, n: vec3f) -> vec3f {
  let l = normalize(vec3f(-0.42, -0.58, 0.70));
  return c * (0.42 + 0.10 * n.z + 0.34 * max(dot(n, l), 0.0) + 0.26 * max(-dot(n, g.forward.xyz), 0.0));
}

fn corner(p: vec2f, i0: vec4f, i1: vec2f) -> vec2f {
  return vec2f(i0.x * p.x + i0.y * p.y, i0.z * p.x + i0.w * p.y) + i1;
}

struct VIn {
  @location(0) xy: vec2f,
  @location(1) tag: vec4<u32>,  // solid, role (0 bottom, 1 knee, 2 top), slope wall
  @location(2) n: vec2f,
  @location(3) i0: vec4f,       // a, b, c, d
  @location(4) i1: vec2f,       // translation
  @location(5) inset: vec2f,
  @location(6) limit: f32,
}

@vertex fn mesh3(v: VIn) -> Out {
  let s = g.solids[v.tag.x];
  let role = v.tag.y;
  let run = select(s.slope.y, min(s.slope.y, v.limit), s.slope.y > 0.0);
  let xy = v.xy + v.inset * run;
  let z = select(s.z.x, select(s.slope.x, s.z.y, role > 1u), role > 0u);
  let p = vec4f(corner(xy, v.i0, v.i1), z, 1.0);
  var n = vec3f(0.0, 0.0, select(-1.0, 1.0, role == 2u));
  if (dot(v.n, v.n) > 0.1) {
    let outward = normalize(corner(v.n, v.i0, vec2f(0.0)));
    n = select(vec3f(outward, 0.0), normalize(vec3f(outward, s.slope.z)), v.tag.z == 1u);
  }
  var o: Out;
  o.pos = order(g.view_proj * p, v.tag.x);
  o.ray = p.xyz - g.eye.xyz;
  o.fade = s.z.w;
  o.color = s.color;
  o.normal = n;
  o.clip = dot(g.clip, p);
  return o;
}

// In 2D every body has its own depth, so overlapping shapes of one layer blend once.
fn flat_depth(s: u32) -> f32 { return (f32(s) + 1.0) / 80.0; }

@vertex fn mesh2(v: VIn) -> Out {
  let s = g.solids[v.tag.x];
  var o: Out;
  o.pos = g.view_proj * vec4f(corner(v.xy, v.i0, v.i1), 0.0, 1.0);
  o.pos.z = flat_depth(v.tag.x);
  o.color = vec4f(s.color.rgb, s.z.z);
  o.clip = 0.0;
  return o;
}

struct BIn {
  @builtin(vertex_index) i: u32,
  @location(0) rect: vec4f,
  @location(1) tag: vec2f,  // solid, coverage
}

@vertex fn box3(v: BIn) -> Out {
  let s = g.solids[u32(v.tag.x)];
  let face = v.i / 6u;
  var quad = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let q = quad[v.i % 6u];
  let hi = f32(face & 1u);
  var u: vec3f;
  var n = vec3f(0.0);
  switch face / 2u {
    case 0u: { u = vec3f(q, hi); n.z = hi * 2.0 - 1.0; }
    case 1u: { u = vec3f(q.x, hi, q.y); n.y = hi * 2.0 - 1.0; }
    default: { u = vec3f(hi, q); n.x = hi * 2.0 - 1.0; }
  }
  let p = vec4f(mix(v.rect.xy, v.rect.zw, u.xy), mix(s.z.x, s.z.y, u.z), 1.0);
  var o: Out;
  o.pos = order(g.view_proj * p, u32(v.tag.x));
  o.ray = p.xyz - g.eye.xyz;
  o.fade = s.z.w;
  o.color = vec4f(s.color.rgb, s.color.a * v.tag.y);
  o.normal = n;
  o.clip = dot(g.clip, p);
  return o;
}

@vertex fn box2(v: BIn) -> Out {
  let s = g.solids[u32(v.tag.x)];
  var quad = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  var o: Out;
  o.pos = g.view_proj * vec4f(mix(v.rect.xy, v.rect.zw, quad[v.i]), 0.0, 1.0);
  o.pos.z = flat_depth(u32(v.tag.x));
  o.color = vec4f(s.color.rgb, s.z.z * v.tag.y);
  o.clip = 0.0;
  return o;
}

struct PIn {
  @location(0) pos: vec3f,
  @location(1) color: vec4f,
  @location(2) n: vec3f,
}
// Plain world-space triangles: section faces and the silicon block.
@vertex fn plain(v: PIn) -> Out {
  var o: Out;
  let p = vec4f(v.pos, 1.0);
  o.pos = g.view_proj * p;
  if (v.color.a == 1.0) { o.pos.z *= 1.0002; } // section faces lie in front of what they cut
  o.color = v.color;
  o.normal = v.n;
  o.clip = dot(g.clip, p) + 1e-3; // faces lie on the plane itself
  return o;
}

@fragment fn lit(v: Out) -> @location(0) vec4f {
  // Stop one pixel behind the cut, or edges of cut bodies shimmer through its face.
  let edge = 0.6 * fwidth(v.clip);
  if (v.clip < edge) { discard; }
  var a = v.color.a;
  if (v.fade > 0.0) { a *= mix(g.eye.w, 1.0, smoothstep(0.35 * v.fade, v.fade, length(v.ray))); }
  return vec4f(shade(v.color.rgb, v.normal), a);
}
@fragment fn unlit(v: Out) -> @location(0) vec4f { return v.color; }
