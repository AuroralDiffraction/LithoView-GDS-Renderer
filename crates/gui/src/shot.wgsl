// Realistic die shot on the GPU: a port of the fragment shader in assets/web/shot.js,
// which follows crates/core/src/shot.rs. The material maps (visible share of each layer,
// edges, pads, gratings, film colours) are computed once; only the lighting runs here.

struct U {
    vp: mat4x4<f32>,
    model: mat4x4<f32>,
    // World to object rotation.
    inv: mat4x4<f32>,
    eye: vec4<f32>,
    // W, H, T (um), number of layers.
    size: vec4<f32>,
    // LUT cosines, LUT offsets, offset range (um), noise (um).
    lutn: vec4<f32>,
    // Base light, sheen, rainbow, satin.
    look: vec4<f32>,
    // Gloss, matte, highlight size, iridescence.
    gloss: vec4<f32>,
    // Colour saturation, poly hue share.
    misc: vec4<f32>,
    si_tint: vec4<f32>,
    // Direction and radius; colour and half length.
    ldir: array<vec4<f32>, 5>,
    lcol: array<vec4<f32>, 5>,
    // Hue and metal flag per layer.
    tint: array<vec4<f32>, 12>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t_vis0: texture_2d<f32>;
@group(0) @binding(2) var t_vis1: texture_2d<f32>;
@group(0) @binding(3) var t_vis2: texture_2d<f32>;
@group(0) @binding(4) var t_aux: texture_2d<f32>;
@group(0) @binding(5) var t_pitch: texture_2d<f32>;
@group(0) @binding(6) var t_lut: texture_2d<f32>;
@group(0) @binding(7) var s_lin: sampler;
@group(0) @binding(8) var s_near: sampler;
@group(0) @binding(9) var s_lut: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) obj: vec3<f32>,
    @location(1) world: vec3<f32>,
    @location(2) nw: vec3<f32>,
    @location(3) no: vec3<f32>,
};

@vertex
fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> VOut {
    var o: VOut;
    let w = u.model * vec4<f32>(p, 1.0);
    o.pos = u.vp * w;
    o.obj = p;
    o.world = w.xyz;
    o.nw = normalize((u.model * vec4<f32>(n, 0.0)).xyz);
    o.no = n;
    return o;
}

const LUM = vec3<f32>(0.2126, 0.7152, 0.0722);

fn sm(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn env_sized(d: vec3<f32>, rough: f32, size: f32) -> vec3<f32> {
    let up = d.y * 0.5 + 0.5;
    var c = vec3<f32>(0.03 + 0.05 * up, 0.035 + 0.055 * up, 0.05 + 0.08 * up);
    for (var i = 0; i < 5; i++) {
        // Vertical strip softbox: angle to its nearest point.
        let l = u.ldir[i].xyz;
        var ax = vec3<f32>(0.0, 1.0, 0.0) - l * l.y;
        if (length(ax) > 1e-6) { ax = normalize(ax); } else { ax = vec3<f32>(1.0, 0.0, 0.0); }
        let len = u.lcol[i].w;
        let t = clamp(atan2(dot(d, ax), dot(d, l)), -len, len);
        let ang = acos(clamp(dot(d, l * cos(t) + ax * sin(t)), -1.0, 1.0));
        let rad = u.ldir[i].w;
        let r = rad * size + rough;
        c += u.lcol[i].xyz * sm(r * 1.25, r * 0.6, ang) * pow(rad / r, 2.0);
    }
    return c;
}
fn env(d: vec3<f32>, rough: f32) -> vec3<f32> { return env_sized(d, rough, 1.0); }

fn hash2(x: i32, y: i32) -> f32 {
    var h = (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h ^= h >> 16u;
    return f32(h) / 4294967296.0 * 2.0 - 1.0;
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let s = f * f * (3.0 - 2.0 * f);
    let xi = i32(i.x);
    let yi = i32(i.y);
    let a = hash2(xi, yi);
    let b = hash2(xi + 1, yi);
    let c = hash2(xi, yi + 1);
    let d = hash2(xi + 1, yi + 1);
    return a + (b - a) * s.x + (c - a) * s.y + (a - b - c + d) * s.x * s.y;
}
fn tnoise(q: vec2<f32>) -> f32 {
    var s = 0.0;
    var a = 1.0;
    var f = 5.0;
    for (var o = 0; o < 4; o++) {
        s += a * vnoise(vec2<f32>(q.x * f + f32(o) * 17.3, q.y * f - f32(o) * 9.1));
        a *= 0.5;
        f *= 2.1;
    }
    return u.lutn.w * s / 1.875;
}
fn lut(layer: i32, c: f32, off: f32) -> vec3<f32> {
    let n = u.lutn.xy;
    let uu = (clamp(c, 0.0, 1.0) * (n.x - 1.0) + 0.5) / n.x;
    let oi = (clamp(off / u.lutn.z, -1.0, 1.0) * 0.5 + 0.5) * (n.y - 1.0);
    let v = (f32(layer) * n.y + oi + 0.5) / (n.y * (u.size.w + 1.0));
    let s = textureSampleLevel(t_lut, s_lut, vec2<f32>(uu, v), 0.0).rgb;
    return s * s;
}
fn g(x: f32, mu: f32, s1: f32, s2: f32) -> f32 {
    let s = select(s2, s1, x < mu);
    return exp(-0.5 * pow((x - mu) / s, 2.0));
}
fn spectral(nm: f32) -> vec3<f32> {
    let c = vec3<f32>(
        1.056 * g(nm, 599.8, 37.9, 31.0) + 0.362 * g(nm, 442.0, 16.0, 26.7) - 0.065 * g(nm, 501.1, 20.4, 26.2),
        0.821 * g(nm, 568.8, 46.9, 40.5) + 0.286 * g(nm, 530.9, 16.3, 31.1),
        1.217 * g(nm, 437.0, 11.8, 36.0) + 0.681 * g(nm, 459.0, 26.0, 13.8),
    );
    let rgb = vec3<f32>(
        3.2406 * c.x - 1.5372 * c.y - 0.4986 * c.z,
        -0.9689 * c.x + 1.8758 * c.y + 0.0415 * c.z,
        0.0557 * c.x - 0.2040 * c.y + 1.0570 * c.z,
    );
    return max(rgb, vec3<f32>(0.0)) * 0.55;
}
fn saturate3(c: vec3<f32>) -> vec3<f32> {
    let l = dot(c, LUM);
    return max(l + (c - l) * u.misc.x, vec3<f32>(0.0));
}
fn shade(f0: vec3<f32>, tint: vec3<f32>, share: f32) -> vec3<f32> {
    let f = saturate3(f0);
    let l = dot(f, LUM);
    return f * (1.0 - share) + tint * (0.2 + 1.3 * l) * share;
}
fn pitch_um(code0: f32) -> f32 {
    let code = floor(code0 * 255.0 + 0.5);
    if (code < 0.5) { return 0.0; }
    return 0.2 * pow(250.0, (code - 1.0) / 254.0);
}
fn diffuse_of(n: vec3<f32>) -> f32 {
    var d = 0.0;
    for (var i = 0; i < 5; i++) {
        let c = u.lcol[i].xyz;
        d += max(dot(n, u.ldir[i].xyz), 0.0) * (c.r + c.g + c.b) / 3.0;
    }
    return d;
}

struct Texel {
    f: vec2<f32>,
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    a: vec4<f32>,
    pc: vec4<f32>,
};

fn top(t: Texel, n: vec3<f32>, v: vec3<f32>, r: vec3<f32>, cosv: f32) -> vec3<f32> {
    let f = t.f;
    let edge = t.a.r * 255.0 / 127.0;
    let pad = t.a.g;
    let gx = t.a.b;
    let gy = t.a.a;
    let off = (floor(t.pc.b * 255.0 + 0.5) - 128.0) / 127.0 * u.lutn.z + tnoise(f);
    // Bare, shiny metal in its hue with a rainbow that runs with angle, film clouds and
    // position; everything else dark and glossy with a faint matte sheen.
    let phase = 0.3 + 2.0 * (1.0 - cosv) + 2.0 * off + 0.6 * (f.x + 0.5 * f.y);
    let iri_s = 0.5 + 0.5 * cos(6.2831853 * (phase + vec3<f32>(0.0, 1.0 / 3.0, 2.0 / 3.0)));
    let iri = iri_s / (dot(iri_s, LUM) + 0.05);
    let iri_k = u.gloss.w;
    var dark = vec3<f32>(0.0);
    var metal_rgb = vec3<f32>(0.0);
    var used = 0.0;
    var metal = 0.0;
    let nl = i32(u.size.w);
    for (var i = 0; i < 12; i++) {
        if (i >= nl) { break; }
        var s: f32;
        if (i < 4) { s = t.v0[i]; } else if (i < 8) { s = t.v1[i - 4]; } else { s = t.v2[i - 8]; }
        if (s > 0.0) {
            let tint = u.tint[i];
            if (tint.w > 0.5) {
                metal_rgb += s * ((0.45 + 0.5 * tint.xyz) * (1.0 - iri_k) + iri * iri_k);
                metal += s;
            } else {
                dark += s * shade(lut(i, 1.0, off), tint.xyz, u.misc.y);
            }
            used += s;
        }
    }
    let fs = saturate3(lut(nl, 1.0, off));
    dark += max(1.0 - used, 0.0) * u.si_tint.xyz * (0.5 + 2.0 * dot(fs, LUM));
    let rest = max(1.0 - metal, 0.0);
    var fi = lut(nl, cosv, off);
    let li = dot(fi, LUM);
    fi = max(li + (fi - li) * u.misc.x * 1.4, vec3<f32>(0.0));
    let iris = fi / max(dot(fi, LUM), 1e-6);
    let scatter = 1.0 - exp(-0.7 * edge);
    let sharp = env_sized(r, 0.02 + 0.08 * scatter, u.gloss.z);
    let broad = env(r, 0.6);
    let diffuse = (u.look.x + 0.06 * diffuse_of(n)) * (1.0 - 0.25 * scatter);
    let fresnel = 0.04 + 0.45 * pow(1.0 - cosv, 5.0);
    let gl = (sharp * fresnel * u.gloss.x + broad * u.gloss.y) * iris;
    let satin = env(r, 0.35);
    var c = dark * diffuse + rest * gl + metal_rgb * (sharp * u.look.y + satin * u.look.w + 0.1 * diffuse) * (1.0 - 0.5 * scatter);
    if (pad > 0.0) {
        c = c * (1.0 - pad) + pad * (0.82 * env(r, 0.18) + 0.24 * diffuse);
    }
    // Diffraction from gratings: wavelength l reaches the eye from light L when
    // (V_t + L_t) . g = m l / p.
    if (gx > 0.01 || gy > 0.01) {
        let inv = mat3x3<f32>(u.inv[0].xyz, u.inv[1].xyz, u.inv[2].xyz);
        let vo = inv * v;
        let px = pitch_um(t.pc.r);
        let py = pitch_um(t.pc.g);
        for (var i = 0; i < 5; i++) {
            let lo = inv * u.ldir[i].xyz;
            let ux = vo.x + lo.x;
            let uy = vo.y + lo.y;
            let w = u.ldir[i].w * 0.9 + 0.05;
            for (var k = 0; k < 2; k++) {
                let gk = select(gy, gx, k == 0);
                let p = select(py, px, k == 0);
                let along = select(uy, ux, k == 0);
                let across = select(ux, uy, k == 0);
                if (gk < 0.01 || p <= 0.0) { continue; }
                let fall = exp(-pow(across / w, 2.0));
                if (fall < 1e-3) { continue; }
                for (var m = 1; m <= 3; m++) {
                    let nm = p * abs(along) / f32(m) * 1000.0;
                    if (nm < 380.0 || nm > 720.0) { continue; }
                    c += spectral(nm) * u.look.z * gk * fall / f32(m) * (1.0 - pad) * u.lcol[i].xyz;
                }
            }
        }
    }
    return c;
}

fn tone(x0: vec3<f32>) -> vec3<f32> {
    let x = max(x0, vec3<f32>(0.0));
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c < vec3<f32>(0.0031308));
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    // Sample the maps here, outside any branch, as WGSL requires for filtered sampling.
    var t: Texel;
    t.f = vec2<f32>((i.obj.x + u.size.x * 0.5) / u.size.x, (u.size.y * 0.5 - i.obj.y) / u.size.y);
    t.v0 = textureSample(t_vis0, s_lin, t.f);
    t.v1 = textureSample(t_vis1, s_lin, t.f);
    t.v2 = textureSample(t_vis2, s_lin, t.f);
    t.a = textureSample(t_aux, s_lin, t.f);
    t.pc = textureSampleLevel(t_pitch, s_near, t.f, 0.0);
    let n = normalize(i.nw);
    let v = normalize(u.eye.xyz - i.world);
    let r = reflect(-v, n);
    let cosv = clamp(dot(n, v), 0.0, 1.0);
    var c: vec3<f32>;
    if (i.no.z > 0.5) {
        c = top(t, n, v, r, cosv);
    } else if (i.no.z < -0.5) {
        // Ground back side with the arcs of the grinding wheel.
        let span = max(u.size.x, u.size.y);
        let arc = sin(length(i.obj.xy + vec2<f32>(1.6, 1.1) * span) / (0.006 * span) * 6.2831853);
        let e = env(r, 0.12 + 0.05 * arc);
        let fr = (0.30 + 0.7 * pow(1.0 - cosv, 5.0)) * (1.0 + 0.06 * arc);
        c = e * fr * 0.85 + (0.02 + 0.05 * diffuse_of(n)) * (1.0 + 0.35 * arc);
    } else {
        // Sawn edges: matte grey silicon.
        let grain = 1.0 + 0.08 * vnoise(vec2<f32>(i.obj.x * 3.0 + i.obj.y * 3.0, i.obj.z * 40.0));
        c = (0.05 * diffuse_of(n) + 0.12 * env(r, 0.5)) * grain;
    }
    return vec4<f32>(srgb(tone(c)), 1.0);
}
