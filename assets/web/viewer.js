// Interactive viewer embedded in exported HTML files. Mirrors the native renderer:
// hierarchical data, frustum culling, coverage boxes for distant detail. Everything that
// walks the layout runs in short slices between frames, nearest parts first.
import * as THREE from 'three';

const $ = id => document.getElementById(id);
const meta = JSON.parse($('meta').textContent);

async function unpack(id, Type) {
  const bin = atob($(id).textContent);
  const u8 = Uint8Array.from(bin, c => c.charCodeAt(0));
  const s = new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Type(await new Response(s).arrayBuffer());
}

// ---------------------------------------------------------------- process stack
// Same rules as Tech::solids in the Rust core: z always follows fabrication order.
const tech = meta.tech, dbu = meta.dbu;
let explode = meta.explode || 0; // spread of the layers above the silicon, as a share of the layout size
let layoutSize = 0; // set once the layout is read; until then nothing is exploded
let solids = [];
function thick(kind) { return Math.max(...tech.layers.filter(l => l.kind === kind).map(l => l.thickness), -Infinity); }
const flat = k => k === 'marker' || k === 'active' || k === 'implant'; // masks have no body
function sti() { const t = thick('active'); return t > 0 ? t : 0.3; }
// The group a layer rises with in the exploded view, or null where it stays.
function liftOf(i) {
  const k = tech.layers[i].kind;
  if (k === 'well' || k === 'deep_well') return 'wells';
  if (k === 'diffusion' || k === 'channel' || k === 'gate_oxide' || k === 'poly') return 'devices';
  if (k === 'custom') {
    const a = anchorOf(i);
    if (a < 0) return null;
    const g = liftOf(a);
    return g === null || (g.startsWith('layer') && tech.layers[i].place.side !== 'level') ? 'layer' + i : g;
  }
  return ['metal', 'mim', 'pad'].includes(k) ? 'layer' + i : null;
}
// Added layers sit above, level with or below another layer, or the silicon (-1).
function anchorOf(i) {
  const p = tech.layers[i].place;
  return p && p.of !== 'silicon' ? tech.layers.findIndex(l => l.id === p.of && !flat(l.kind)) : -1;
}
// Room that added layers need above and below a layer, as Tech::room does.
function room(id, t, depth = 0) {
  let up = 0, down = 0;
  if (depth <= 32) for (const l of tech.layers) {
    if (l.kind !== 'custom' || !l.place || l.place.of !== id) continue;
    const [a, b] = room(l.id, l.thickness, depth + 1);
    if (l.place.side === 'above') up = Math.max(up, l.thickness + a);
    else if (l.place.side === 'level') { up = Math.max(up, l.thickness + a - t); down = Math.max(down, b); } else down = Math.max(down, l.thickness + b);
  }
  return [up, down];
}
// Exploded, contacts and vias are faint grey connectors between the layers they join.
const isConnector = i => ['contact', 'via'].includes(tech.layers[i].kind);
const connects = s => explode > 0 && isConnector(solids[s].layer);
const CONNECTOR = '#9aa3ad', CONNECTOR_ALPHA = 0.35;
const colorOf = s => connects(s) ? CONNECTOR : tech.layers[solids[s].layer].color;
function lifts(list) {
  const has = g => list.some(q => q.z1 > q.z0 && liftOf(q.layer) === g);
  return [...['wells', 'devices'].filter(has), ...tech.layers.map((_, i) => 'layer' + i).filter(has)];
}
function stack() {
  const out = [], S = sti(), well = t => Math.max(t, S + 0.05);
  const wd = thick('well') > 0 ? well(thick('well')) : S;
  const poly = tech.layers.findIndex(l => l.kind === 'poly');
  const or = (v, d) => v > 0 ? v : d;
  const junction = Math.min(or(thick('diffusion'), 0.1), S * 0.9), channel = Math.min(or(thick('channel'), 0.02), junction * 0.9);
  const oxide = or(thick('gate_oxide'), tech.gate_oxide);
  const ptop = oxide + (poly >= 0 ? tech.layers[poly].thickness : 0);
  let z = ptop, floor = 0, mim = null, below = null;
  // Added layers make the dielectric they lie in thick enough to hold them.
  const above = l => l ? room(l.id, l.thickness)[0] : 0;
  const under = i => { const m = tech.layers.slice(i).find(l => l.kind === 'metal'); return m ? room(m.id, m.thickness)[1] : 0; };
  const hold = (top, base, need) => need > 1e-9 ? Math.max(top, base + need + 0.05) : top;
  const body = (l, i, z0, z1, part = false) => {
    const h = Math.max(z1 - z0, 0);
    let sh = l.etch_depth_um > 0 ? l.etch_depth_um : h;
    if (!(sh > 0)) sh = h;
    sh = Math.min(Math.max(sh, 0), h);
    return { layer: i, z0, z1, part, sidewall: l.sidewall_deg || 0, slopeFrom: h > 0 ? z1 - sh : z0 };
  };
  tech.layers.forEach((l, i) => {
    const t = l.thickness, push = (z0, z1, part) => out.push(body(l, i, z0, z1, part));
    switch (l.kind) {
      case 'well': {
        // Below the isolation, then up to the junctions and up to the channels.
        const base = l.id === 'pwell' ? -S - 0.002 : -S;
        push(-well(t), base); push(base, -junction, true); push(base, -channel, true); break;
      }
      case 'deep_well': push(-Math.max(t, wd + 0.05), -wd); break;
      case 'diffusion': push(-junction, 0); break;
      case 'channel': push(-channel, 0); break;
      case 'gate_oxide': push(0, oxide); break;
      case 'poly': push(oxide, oxide + t); break;
      case 'contact': {
        const d = under(i), top = hold(hold(ptop + t, ptop, above(tech.layers[poly]) + d), 0, room('silicon', 0)[0] + d);
        push(0, top); if (poly >= 0) push(ptop, top); z = top; break;
      }
      case 'metal': push(z, z + t); z += t; floor = z; mim = null; below = l; break;
      case 'mim': push(z + tech.mim_dielectric, z + tech.mim_dielectric + t); mim = [z + tech.mim_dielectric + t, l]; break;
      case 'via': {
        const d = under(i);
        let top = hold(Math.max(z + t, mim ? mim[0] + 0.05 : 0), floor, above(below) + d);
        if (mim) top = hold(top, mim[0], above(mim[1]) + d);
        push(floor, top); if (mim) push(mim[0], top); z = top; break;
      }
      case 'pad': push(z, z + t); break;
      default: push(0, 0);
    }
  });
  // Added layers follow once every anchor has its height, anchors first.
  const todo = tech.layers.map((_, i) => i).filter(i => tech.layers[i].kind === 'custom');
  while (todo.length) {
    const [i] = todo.splice(Math.max(todo.findIndex(i => !todo.includes(anchorOf(i))), 0), 1), l = tech.layers[i], t = l.thickness;
    const q = out.find(q => q.layer === anchorOf(i)), z0 = q ? q.z0 : 0, z1 = q ? q.z1 : 0, side = l.place?.side;
    const a = side === 'level' ? z0 : side === 'below' ? z0 - t : z1;
    out[out.findIndex(q => q.layer === i)] = body(l, i, a, a + t);
  }
  // Exploded view: groups rise one gap above the last, as Tech::explode does: wells, then
  // the transistors (poly, oxide, channels, diffusion, taps) in one piece, then the back end.
  const spread = explode * layoutSize;
  if (spread > 0) {
    const order = lifts(out), gap = spread / Math.max(order.length, 1);
    const rise = q => { const r = order.indexOf(liftOf(q.layer)); return r >= 0 ? gap * (r + 1) : 0; };
    // What a connector joins follows from heights alone, as in Tech::explode.
    const ends = out.filter(q => q.z1 > q.z0 && !isConnector(q.layer)).map(q => [q.z0, q.z1, rise(q)]);
    for (const q of out) {
      if (isConnector(q.layer)) {
        let below = null, above = null;
        for (const e of ends) {
          if (e[1] <= q.z0 + 1e-6 && (!below || e[1] > below[1])) below = e;
          if (e[0] >= q.z1 - 1e-6 && (!above || e[0] < above[0])) above = e;
        }
        const b = below ? below[2] : 0, a = above ? above[2] : b;
        q.z0 += b; q.z1 += a; q.slopeFrom = q.z0;
      } else { const d = rise(q); q.z0 += d; q.z1 += d; q.slopeFrom += d; }
    }
  }
  solids = out;
}
stack();
const shown = s => { const l = tech.layers[solids[s].layer]; return l.visible && !flat(l.kind); };
const solidOf = id => solids.findIndex(s => tech.layers[s.layer].id === id);
function zRange() {
  let lo = -sti(), hi = 0.1;
  for (const i of usedSolids) if (shown(i)) { lo = Math.min(lo, solids[i].z0); hi = Math.max(hi, solids[i].z1); }
  return [lo - tech.substrate, hi];
}

// ---------------------------------------------------------------- data
const I = await unpack('ints', Int32Array), F = await unpack('floats', Float64Array);
const cells = [];
{
  let i = 0, f = 0;
  const rect = () => [F[f++], F[f++], F[f++], F[f++]];
  const covs = () => { const n = I[i++], v = []; for (let k = 0; k < n; k++) { const s = I[i++], b = rect(); v.push({ s, b, a: F[f++] }); } return v; };
  for (let c = 0; c < meta.cells; c++) {
    const cell = { b: rect(), cov: covs(), chunks: [], insts: [], nodes: [] };
    for (let n = I[i++]; n > 0; n--) {
      const ch = { b: rect(), parts: [] };
      for (let p = I[i++]; p > 0; p--) {
        const part = { cov: covs()[0], n: I[i++], at: i, geo: null };
        for (let k = 0; k < part.n; k++) i += 3 + 2 * I[i] + I[i + 1] + 2 * I[i + 2];
        ch.parts.push(part);
      }
      ch.polys = ch.parts.reduce((a, p) => a + p.n, 0);
      cell.chunks.push(ch);
    }
    for (let n = I[i++]; n > 0; n--) {
      const t = { c: I[i++], nc: I[i++], nr: I[i++] };
      t.x = [F[f++], F[f++], F[f++], F[f++], F[f++], F[f++]];
      t.col = [F[f++], F[f++]]; t.row = [F[f++], F[f++]];
      cell.insts.push(t);
    }
    for (let n = I[i++]; n > 0; n--) { const s = I[i++], e = I[i++], child = I[i++]; cell.nodes.push({ s, e, child, b: rect(), cov: covs() }); }
    cell.flat = cell.chunks.reduce((a, c) => a + c.polys, 0) + cell.insts.reduce((a, t) => a + cells[t.c].flat * t.nc * t.nr, 0);
    cells.push(cell);
  }
}
const topCell = cells[meta.top], B = topCell.b;
const usedSolids = topCell.cov.map(c => c.s);
const cx = (B[0] + B[2]) / 2, cy = (B[1] + B[3]) / 2; // world origin, dbu
const size = Math.max(B[2] - B[0], B[3] - B[1], 1) * dbu;
layoutSize = size; stack();

function inwardNormal(a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1e-9;
  return [-dy / l, dx / l];
}
function cornerInsets(ring) {
  const n = ring.length;
  return ring.map((_, i) => {
    const prev = inwardNormal(ring[(i + n - 1) % n], ring[i]);
    const next = inwardNormal(ring[i], ring[(i + 1) % n]);
    const sx = prev[0] + next[0], sy = prev[1] + next[1], dot = prev[0] * next[0] + prev[1] * next[1];
    let ox = sx / Math.max(1 + dot, 1e-3), oy = sy / Math.max(1 + dot, 1e-3);
    const m = Math.hypot(ox, oy);
    if (m > 2) { ox *= 2 / m; oy *= 2 / m; }
    return [ox, oy];
  });
}
function pointInset(ring, insets, p) {
  for (let i = 0; i < ring.length; i++) if (ring[i][0] === p[0] && ring[i][1] === p[1]) return insets[i];
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
    const cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    if (cross === 0 && p[0] >= Math.min(a[0], b[0]) && p[0] <= Math.max(a[0], b[0]) && p[1] >= Math.min(a[1], b[1]) && p[1] <= Math.max(a[1], b[1])) return inwardNormal(a, b);
  }
  return [0, 0];
}
function collapseLimit(ring, insets) {
  const area = pts => { let a = 0; for (let i = 0; i < pts.length; i++) { const p = pts[i], q = pts[(i + 1) % pts.length]; a += p[0] * q[1] - q[0] * p[1]; } return a; };
  const area0 = area(ring);
  if (area0 <= 1e-6) return 0;
  const at = s => area(ring.map((p, i) => [p[0] + insets[i][0] * s, p[1] + insets[i][1] * s]));
  let hi = 1;
  while (hi < 1e7 && at(hi) > area0 * 1e-4) hi *= 2;
  if (at(hi) > area0 * 1e-4) return hi;
  let lo = 0;
  for (let k = 0; k < 28; k++) { const mid = (lo + hi) / 2; if (at(mid) > area0 * 1e-4) lo = mid; else hi = mid; }
  return lo;
}
function patchSlope(mat, u) {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = sh => {
    if (prev) prev(sh);
    sh.uniforms.uRun = u.run; sh.uniforms.uKnee = u.knee;
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec2 aInset;\nattribute float aRole;\nattribute float aLimit;\nuniform float uRun;\nuniform float uKnee;\n')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        transformed.xy += aInset * (uRun > 0.0 ? min(uRun, aLimit) : uRun);
        transformed.z = aRole > 1.5 ? 1.0 : (aRole > 0.5 ? uKnee : 0.0);`);
  };
  const oldKey = mat.customProgramCacheKey ? mat.customProgramCacheKey.bind(mat) : () => '';
  mat.customProgramCacheKey = () => oldKey() + ':slope';
}

// Extrudes a part to unit height. The top cap carries an inset; z is applied by the solid's shader.
function geometry(part) {
  if (part.geo) return part.geo;
  const pos = [], idx = [], insetA = [], roleA = [], limitA = [];
  const pushV = (x, y, z, ix, iy, role, lim) => { pos.push(x, y, z); insetA.push(ix, iy); roleA.push(role); limitA.push(lim); };
  let i = part.at;
  for (let k = 0; k < part.n; k++) {
    const n = I[i], nt = I[i + 1], ne = I[i + 2], ringAt = i + 3, tri = ringAt + 2 * n, cap = ne ? tri + nt : ringAt, nv = ne || n;
    const tris = nt ? I.subarray(tri, tri + nt) : [0, 1, 2, 0, 2, 3];
    const ring = [];
    for (let v = 0; v < n; v++) ring.push([I[ringAt + 2 * v], I[ringAt + 2 * v + 1]]);
    let area = 0;
    for (let v = 0; v < n; v++) { const a = ring[v], b = ring[(v + 1) % n]; area += a[0] * b[1] - b[0] * a[1]; }
    if (area < 0) ring.reverse();
    const insets = cornerInsets(ring), lim = collapseLimit(ring, insets);
    const at = p => pointInset(ring, insets, p);
    for (const top of [1, 0]) {
      const b = pos.length / 3;
      for (let v = 0; v < nv; v++) {
        const p = [I[cap + 2 * v], I[cap + 2 * v + 1]];
        const ins = top ? at(p) : [0, 0];
        pushV(p[0], p[1], top, ins[0], ins[1], top ? 2 : 0, top ? lim : 0);
      }
      for (let t = 0; t < tris.length; t += 3) top ? idx.push(b + tris[t], b + tris[t + 1], b + tris[t + 2]) : idx.push(b + tris[t], b + tris[t + 2], b + tris[t + 1]);
    }
    for (let v = 0; v < n; v++) {
      const w = (v + 1) % n, a = ring[v], b = ring[w], ia = insets[v], ib = insets[w];
      let b0 = pos.length / 3;
      pushV(a[0], a[1], 0, 0, 0, 1, 0); pushV(b[0], b[1], 0, 0, 0, 1, 0);
      pushV(b[0], b[1], 1, ib[0], ib[1], 2, lim); pushV(a[0], a[1], 1, ia[0], ia[1], 2, lim);
      idx.push(b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3);
      b0 = pos.length / 3;
      pushV(a[0], a[1], 0, 0, 0, 0, 0); pushV(b[0], b[1], 0, 0, 0, 0, 0);
      pushV(b[0], b[1], 0, 0, 0, 1, 0); pushV(a[0], a[1], 0, 0, 0, 1, 0);
      idx.push(b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3);
    }
    i += 3 + 2 * n + nt + 2 * ne;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aInset', new THREE.Float32BufferAttribute(insetA, 2));
  g.setAttribute('aRole', new THREE.Float32BufferAttribute(roleA, 1));
  g.setAttribute('aLimit', new THREE.Float32BufferAttribute(limitA, 1));
  g.setIndex(idx);
  return part.geo = g;
}

// ---------------------------------------------------------------- three.js scene
const renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.localClippingEnabled = true;
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#14171c');
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
camera.up.set(0, 0, 1);
scene.add(new THREE.HemisphereLight('#ffffff', '#59606e', 1.9));
const sun = new THREE.DirectionalLight('#ffffff', 2.0);
sun.position.set(-0.42, -0.58, 0.9);
scene.add(sun);
const world = new THREE.Group(); // scaled in z for exaggeration
scene.add(world);

// Back side of the die. Silicon down to the bottom of zRange follows the Z exaggeration;
// the bulk below it is drawn true to size, so a thick die does not dwarf the stack.
// As Scene::die_depth: the whole die when to scale, else a thin slab of 4 % of the layout.
const dieDepth = () => { const d = tech.die_thickness ?? 300; return tech.die_to_scale ? d : Math.min(d, Math.max(1, 0.04 * layoutSize)); };
const dieBottom = () => { const lo = zRange()[0]; return lo * state.z - Math.max(0, dieDepth() + lo); };
const state = { z: meta.zScale, substrate: true, trench: true, trenchGlass: 0.35, fade: true, panel: true,
  // Section line in dbu. Its middle starts in the middle of the layout.
  cut: { on: false, a: [B[0], (B[1] + B[3]) / 2 + 0.5], b: [B[2], (B[1] + B[3]) / 2 + 0.5] } };
const plane = new THREE.Plane();  // the cut
const bodyPlane = new THREE.Plane(); // a hair behind it, or edges of cut bodies shimmer through the face
let clip = [], bodyClip = [];
const STI = '#2c2d30';

// ---------------------------------------------------------------- materials
// Every solid has an opaque and a translucent material. Translucent solids are drawn from
// bottom to top: depth first, then the colour of the nearest surface, once per pixel.
const alphaOf = l => tech.translucent ? l.glass : l.opacity;
const FADED = 0.12; // opacity right in front of the camera
// Distance at which a body starts to fade. Silicon never does.
const fadeRadius = s => solids[s].z1 <= 0 ? 0 : Math.min(6, Math.max(0.8, 4 * tech.layers[solids[s].layer].thickness));
const styles = solids.map((q, s) => {
  // flatShading derives normals from the surface, so mirrored placements light correctly.
  const base = { color: tech.layers[q.layer].color, flatShading: true, side: THREE.DoubleSide, roughness: 0.65, metalness: 0.05,
    polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: -s }; // upper bodies win where surfaces coincide
  const solid = new THREE.MeshStandardMaterial(base);
  const glass = new THREE.MeshStandardMaterial({ ...base, transparent: true, depthWrite: false, forceSinglePass: true,
    stencilWrite: true, stencilRef: s + 1, stencilFunc: THREE.NotEqualStencilFunc, stencilZPass: THREE.ReplaceStencilOp });
  const fade = { value: 0 };
  glass.onBeforeCompile = sh => {
    sh.uniforms.uFade = fade;
    sh.fragmentShader = 'uniform float uFade;\n' + sh.fragmentShader.replace('#include <color_fragment>', `#include <color_fragment>
      if (uFade > 0.0) diffuseColor.a *= mix(${FADED}, 1.0, smoothstep(0.35 * uFade, uFade, length(vViewPosition)));`);
  };
  glass.customProgramCacheKey = () => 'fade';
  const depth = new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true, forceSinglePass: true, depthWrite: true, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 - s });
  const slope = { run: { value: 0 }, knee: { value: 0 } };
  patchSlope(solid, slope); patchSlope(glass, slope); patchSlope(depth, slope);
  const group = new THREE.Group(); // holds the height range, so changing the stack moves no geometry
  world.add(group);
  return { solid, glass, depth, fade, slope, group, see: false, pools: new Set(), valid: -1 };
});
function heights() {
  solids.forEach((q, s) => {
    const g = styles[s].group, h = Math.max(q.z1 - q.z0, 1e-9);
    g.position.z = q.z0; g.scale.z = h; g.visible = shown(s);
    const knee = q.slopeFrom ?? q.z0, sh = Math.max(q.z1 - knee, 0);
    const tan = Math.tan((q.sidewall || 0) * Math.PI / 180);
    styles[s].slope.run.value = (Number.isFinite(tan) ? tan : 0) * sh / dbu;
    styles[s].slope.knee.value = Math.min(1, Math.max(0, (knee - q.z0) / h));
  });
}
// Chooses the material of each solid for the current camera.
function seeThrough() {
  const z = camera.position.z;
  styles.forEach((y, s) => {
    const a = connects(s) ? CONNECTOR_ALPHA : alphaOf(tech.layers[solids[s].layer]), r = state.fade ? fadeRadius(s) : 0;
    const c = colorOf(s);
    if (y.color !== c) { y.color = c; y.solid.color.set(c); y.glass.color.set(c); }
    const see = a < 1 || (r > 0 && z - solids[s].z1 * state.z < r);
    y.glass.opacity = a; y.fade.value = r;
    if (see !== y.see) { y.see = see; for (const p of y.pools) p.style(); }
  });
}
const cube = new THREE.BoxGeometry(1, 1, 1).translate(0.5, 0.5, 0.5);
const plainMat = o => new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, forceSinglePass: true, ...o });
const subMat = plainMat({ transparent: true, depthWrite: false }), stiMat = new THREE.MeshBasicMaterial({ color: STI, transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true });
const substrate = new THREE.Mesh(new THREE.BufferGeometry(), subMat), trench = new THREE.Mesh(new THREE.BufferGeometry(), stiMat), trenchTop = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), stiMat);
const capFade = new THREE.Mesh(new THREE.BufferGeometry(), plainMat({ transparent: true, depthWrite: false }));
[substrate, trench, trenchTop, capFade].forEach((m, i) => { m.renderOrder = 10 + i; m.frustumCulled = false; scene.add(m); });
// Exploded view: a faint sheet under each lifted layer, outlined and named at its right corner.
const PLANE = '#cdd4e0', planeMat = new THREE.MeshBasicMaterial({ color: PLANE, transparent: true, opacity: 0.06, depthWrite: false, side: THREE.DoubleSide });
const edgeMat = new THREE.LineBasicMaterial({ color: PLANE, transparent: true, opacity: 0.28, depthWrite: false });
const planeGroup = new THREE.Group(), planeLabels = document.createElement('div');
planeGroup.renderOrder = 20; world.add(planeGroup);
planeLabels.id = 'planes'; document.body.append(planeLabels);
let planeList = [];
function layerPlanes() {
  for (const c of [...planeGroup.children]) { c.geometry.dispose(); planeGroup.remove(c); }
  planeLabels.replaceChildren();
  planeList = [];
  if (!(explode > 0)) return;
  const lo = new Map(); // group -> [bottom, a layer of it]
  for (const s of usedSolids) {
    const q = solids[s], g = liftOf(q.layer);
    if (!shown(s) || q.z1 <= q.z0 || !g) continue;
    lo.set(g, [Math.min(lo.get(g)?.[0] ?? Infinity, q.z0), q.layer]);
  }
  const names = { wells: ['Wells', 'wells'], devices: ['Transistors (poly, diffusion, taps)', 'devices'] };
  const m = 0.04 * size, x0 = (B[0] - cx) * dbu - m, y0 = (B[1] - cy) * dbu - m, x1 = (B[2] - cx) * dbu + m, y1 = (B[3] - cy) * dbu + m;
  for (const [g, [z, layer]] of [...lo].sort((a, b) => b[1][0] - a[1][0])) {
    const [full, short] = names[g] || [tech.layers[layer].name, tech.layers[layer].id];
    const zz = z - 0.002 / state.z, corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => new THREE.Vector3(x, y, zz));
    const sheet = new THREE.Mesh(new THREE.BufferGeometry().setFromPoints([0, 1, 2, 0, 2, 3].map(i => corners[i])), planeMat);
    const edge = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(corners), edgeMat);
    for (const o of [sheet, edge]) { o.frustumCulled = false; o.renderOrder = 20; planeGroup.add(o); }
    const label = document.createElement('span');
    label.textContent = full;
    planeLabels.append(label);
    planeList.push({ corners, label, full, short });
  }
}
// Names in one column right of the planes, each joined to its plane's right corner by a
// leader line, so that they never sit on the layout. Short names when the full ones do not
// fit; where two would collide the upper layer wins.
const leaders = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
leaders.id = 'leaders'; document.body.append(leaders);
function placeLabels() {
  leaders.replaceChildren();
  if (!planeList.length) return;
  const v = new THREE.Vector3(), h = innerHeight, panel = $('panel');
  // Stay clear of the side panel when it is open.
  const box = panel && !panel.hidden && panel.offsetWidth ? panel.getBoundingClientRect() : null;
  const w = box && box.left > innerWidth / 2 ? box.left : innerWidth, bottom = box && box.left <= innerWidth / 2 ? box.top : h;
  const at = planeList.map(({ corners }) => {
    let best = null;
    for (const c of corners) {
      v.copy(c); world.localToWorld(v); v.project(camera);
      if (v.z > 1) return null;
      const p = [(v.x + 1) / 2 * innerWidth, (1 - v.y) / 2 * h];
      if (!best || p[0] > best[0]) best = p;
    }
    return best;
  });
  const seen = at.filter(Boolean);
  if (!seen.length) { planeList.forEach(q => { q.label.hidden = true; }); return; }
  let col = Math.max(...seen.map(p => p[0])) + 16;
  const widest = () => Math.max(...planeList.map(q => q.label.offsetWidth));
  planeList.forEach(q => { q.label.hidden = false; q.label.textContent = q.full; });
  if (col + widest() > w - 8) {
    planeList.forEach(q => { q.label.textContent = q.short; });
    col = Math.min(col, w - 8 - widest());
  }
  const taken = [];
  planeList.forEach(({ label }, i) => {
    const p = at[i];
    const ok = p && p[1] > 0 && p[1] < Math.min(h, bottom) && !taken.some(y => Math.abs(y - p[1]) < 15);
    label.hidden = !ok;
    if (!ok) return;
    taken.push(p[1]);
    label.style.transform = `translate(${col}px, ${p[1] - 8}px)`;
    if (col - 4 > p[0] + 2) {
      const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      Object.entries({ x1: p[0] + 2, y1: p[1], x2: col - 4, y2: p[1] }).forEach(([k, x]) => l.setAttribute(k, x));
      leaders.append(l);
    }
  });
}
// Silicon and section share one plane. Painting them in order without comparing their
// depths is what keeps them from flickering: backdrop, section, then the backdrop's depth.
const capBack = new THREE.Mesh(new THREE.BufferGeometry(), plainMat({ depthWrite: false }));
const caps = new THREE.Mesh(new THREE.BufferGeometry(), plainMat({}));
const capDepth = new THREE.Mesh(capBack.geometry, plainMat({ colorWrite: false }));
[capBack, caps, capDepth].forEach((m, i) => { m.renderOrder = 1 + i; m.frustumCulled = false; world.add(m); });

// ---------------------------------------------------------------- traversal
const mul = (p, q) => [p[0] * q[0] + p[1] * q[2], p[0] * q[1] + p[1] * q[3], p[2] * q[0] + p[3] * q[2], p[2] * q[1] + p[3] * q[3],
  p[0] * q[4] + p[1] * q[5] + p[4], p[2] * q[4] + p[3] * q[5] + p[5]];
function box(x, b) {
  const mx = (b[0] + b[2]) / 2, my = (b[1] + b[3]) / 2, hx = (b[2] - b[0]) / 2, hy = (b[3] - b[1]) / 2;
  const px = x[0] * mx + x[1] * my + x[4], py = x[2] * mx + x[3] * my + x[5];
  const ex = Math.abs(x[0]) * hx + Math.abs(x[1]) * hy, ey = Math.abs(x[2]) * hx + Math.abs(x[3]) * hy;
  return [px - ex, py - ey, px + ex, py + ey];
}
function arrayBox(b, t, c0, c1, r0, r1) {
  const o = [Infinity, Infinity, -Infinity, -Infinity];
  for (const i of [c0, c1 - 1]) for (const j of [r0, r1 - 1]) {
    const dx = t.col[0] * i + t.row[0] * j, dy = t.col[1] * i + t.row[1] * j;
    o[0] = Math.min(o[0], b[0] + dx); o[1] = Math.min(o[1], b[1] + dy); o[2] = Math.max(o[2], b[2] + dx); o[3] = Math.max(o[3], b[3] + dy);
  }
  return o;
}
// view: {see(rect), px(rect)}; sink: {chunk(chunk, xf), proxy(solid, rect, coverage)}.
// Parts closest to `focus` (dbu) come first. `run` works for some milliseconds and tells
// whether everything is done.
class Walk {
  constructor(view, minPx, sink, shown, focus) {
    Object.assign(this, { view, minPx, sink, shown, focus, todo: [[0, meta.top, [1, 0, 0, 1, 0, 0]]] });
  }
  run(ms = Infinity) {
    const end = performance.now() + ms;
    for (let n = 1; this.todo.length; n++) {
      const t = this.todo.pop();
      if (t[0] === 0) this.cell(t[1], t[2]);
      else if (t[0] === 1) this.node(t[1], t[2], t[3]);
      else if (t[0] === 2) this.array(t[1], t[2], t[3], t[4], t[5], t[6]);
      else this.sink.chunk(t[1], t[2]);
      if ((t[0] === 3 || n % 32 === 0) && performance.now() > end) return !this.todo.length;
    }
    return true;
  }
  far(r) { // squared distance from the focus
    const dx = Math.max(r[0] - this.focus[0], this.focus[0] - r[2], 0), dy = Math.max(r[1] - this.focus[1], this.focus[1] - r[3], 0);
    return dx * dx + dy * dy;
  }
  pair(a, ra, b, rb) { // the nearer one is taken first
    if (this.focus && this.far(ra) > this.far(rb)) this.todo.push(a, b); else this.todo.push(b, a);
  }
  boxes(cov, x) { for (const c of cov) if (this.shown(c.s)) { const a = (c.b[2] - c.b[0]) * (c.b[3] - c.b[1]); if (a > 0) this.sink.proxy(c.s, box(x, c.b), Math.min(1, c.a / a)); } }
  // Too fine to show: tiny, or small with several polygons per pixel.
  coarse(r, polys, slack) {
    const px = this.view.px(r), w = r[2] - r[0], h = r[3] - r[1], m = this.minPx;
    return px < m || (px < slack * m && polys > 2 * px * px * Math.min(w, h) / Math.max(w, h, 1e-9));
  }
  cell(c, x) {
    const q = cells[c];
    if (!q.cov.some(k => this.shown(k.s))) return;
    const r = box(x, q.b);
    if (!this.view.see(r)) return;
    if (this.coarse(r, q.flat, 2)) return this.boxes(q.cov, x);
    if (q.nodes.length) this.todo.push([1, q, 0, x]);
    const near = [];
    for (const ch of q.chunks) {
      if (!ch.parts.some(p => this.shown(p.cov.s))) continue;
      const r = box(x, ch.b);
      if (!this.view.see(r)) continue;
      if (this.coarse(r, ch.polys, 4)) this.boxes(ch.parts.map(p => p.cov), x); else near.push([3, ch, x, this.focus ? this.far(r) : 0]);
    }
    if (this.focus) near.sort((a, b) => b[3] - a[3]);
    for (const t of near) this.todo.push(t);
  }
  node(q, n, x) {
    const d = q.nodes[n], r = box(x, d.b);
    if (!d.cov.some(k => this.shown(k.s)) || !this.view.see(r)) return;
    if (this.view.px(r) < this.minPx) return this.boxes(d.cov, x);
    if (d.child) return this.pair([1, q, d.child, x], box(x, q.nodes[d.child].b), [1, q, d.child + 1, x], box(x, q.nodes[d.child + 1].b));
    for (let k = d.s; k < d.e; k++) {
      const t = q.insts[k];
      this.todo.push(t.nc === 1 && t.nr === 1 ? [0, t.c, mul(x, t.x)] : [2, t, x, 0, t.nc, 0, t.nr]);
    }
  }
  // Halves the array until each part is off screen, tiny, or a single placement.
  array(t, x, c0, c1, r0, r1) {
    const nc = c1 - c0, nr = r1 - r0, child = cells[t.c];
    if (nc === 1 && nr === 1) {
      const m = t.x.slice(); m[4] += t.col[0] * c0 + t.row[0] * r0; m[5] += t.col[1] * c0 + t.row[1] * r0;
      return this.cell(t.c, mul(x, m));
    }
    const own = box(t.x, child.b), at = (a, b, c, d) => box(x, arrayBox(own, t, a, b, c, d)), r = at(c0, c1, r0, r1);
    if (!child.cov.some(k => this.shown(k.s)) || !this.view.see(r)) return;
    if (this.coarse(r, child.flat * nc * nr, 2)) {
      const k = Math.abs(t.x[0] * t.x[3] - t.x[1] * t.x[2]) * nc * nr;
      return this.boxes(child.cov.map(c => ({ s: c.s, b: arrayBox(box(t.x, c.b), t, c0, c1, r0, r1), a: c.a * k })), x);
    }
    if (nr === 1 || (nc > 1 && nc * Math.hypot(...t.col) >= nr * Math.hypot(...t.row))) {
      const m = c0 + (nc >> 1); this.pair([2, t, x, c0, m, r0, r1], at(c0, m, r0, r1), [2, t, x, m, c1, r0, r1], at(m, c1, r0, r1));
    } else { const m = r0 + (nr >> 1); this.pair([2, t, x, c0, c1, r0, m], at(c0, c1, r0, m), [2, t, x, c0, c1, m, r1], at(c0, c1, m, r1)); }
  }
}
const walk = (view, minPx, sink, which = shown) => new Walk(view, minPx, sink, which).run();

// Instances of one shape. New ones are either added to the visible set (a layer that is
// being switched on) or collected next to it and exchanged at once (a new camera position).
class Pool {
  constructor(geo, s) { this.geo = geo; this.s = s; this.n = this.sent = this.m = 0; this.next = null; this.mesh = this.under = null; this.make(new Float32Array(64)); styles[s].pools.add(this); }
  make(a) {
    const y = styles[this.s], old = this.mesh, m = new THREE.InstancedMesh(this.geo, y.solid, 0);
    m.instanceMatrix = new THREE.InstancedBufferAttribute(a, 16); m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.frustumCulled = false;
    if (old) { y.group.remove(old); old.dispose(); if (this.under) { y.group.remove(this.under); this.under = null; } }
    y.group.add(this.mesh = m); this.sent = 0;
    this.style();
  }
  style() {
    const y = styles[this.s], m = this.mesh;
    m.material = y.see ? y.glass : y.solid;
    m.renderOrder = y.see ? 21 + 2 * this.s : 0;
    if (y.see && !this.under) {
      const u = this.under = new THREE.InstancedMesh(this.geo, y.depth, 0);
      u.instanceMatrix = m.instanceMatrix; u.frustumCulled = false; u.renderOrder = 20 + 2 * this.s;
      y.group.add(u);
    }
    this.count();
  }
  count() {
    this.mesh.count = this.n; this.mesh.visible = this.n > 0;
    if (this.under) { this.under.count = this.n; this.under.visible = this.n > 0 && styles[this.s].see; }
  }
  static put(a, i, v) { a[i] = v[0]; a[i + 1] = v[2]; a[i + 4] = v[1]; a[i + 5] = v[3]; a[i + 10] = 1; a[i + 12] = v[4]; a[i + 13] = v[5]; a[i + 15] = 1; }
  static grow(a, n) { if (n * 16 < a.length) return a; const b = new Float32Array(a.length * 4); b.set(a); return b; }
  add(v) {
    const a = this.mesh.instanceMatrix.array, b = Pool.grow(a, this.n);
    if (a !== b) this.make(b);
    Pool.put(b, this.n++ * 16, v);
  }
  collect(v) { this.next = Pool.grow(this.next || new Float32Array(64), this.m); Pool.put(this.next, this.m++ * 16, v); }
  flush() { // sends what was added
    this.drawn ||= this.n > 0;
    if (this.sent < this.n) { const q = this.mesh.instanceMatrix; q.addUpdateRange(this.sent * 16, (this.n - this.sent) * 16); q.needsUpdate = true; this.sent = this.n; }
    this.count();
  }
  swap() {
    const a = this.mesh.instanceMatrix.array;
    this.n = this.m; this.m = 0;
    if (this.n) {
      if (this.next.length > a.length) this.make(this.next); else a.set(this.next.subarray(0, this.n * 16));
      this.mesh.instanceMatrix.clearUpdateRanges(); this.sent = 0;
      this.next = null;
    }
    this.flush();
  }
  clear() { this.n = this.sent = 0; this.mesh.instanceMatrix.clearUpdateRanges(); this.count(); }
}
const boxPool = [];
const BUDGET = 6e6;
let minPx = 6, stats = { tris: 0 };
// What the camera sees, with some margin for movement while the work goes on.
function snapshot() {
  place(); camera.updateMatrixWorld();
  const wide = camera.clone(); wide.fov = Math.min(camera.fov * 1.25, 80); wide.updateProjectionMatrix();
  const frustum = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(wide.projectionMatrix, camera.matrixWorldInverse));
  const [z0, z1] = zRange().map(z => z * state.z), e = camera.position.clone(), tb = new THREE.Box3(), corner = new THREE.Vector3(), cuts = clip.map(p => p.clone());
  const focal = innerHeight / 2 / Math.tan(camera.fov * Math.PI / 360);
  return {
    see(r) {
      tb.min.set((r[0] - cx) * dbu, (r[1] - cy) * dbu, z0); tb.max.set((r[2] - cx) * dbu, (r[3] - cy) * dbu, z1);
      return frustum.intersectsBox(tb) && cuts.every(p => p.distanceToPoint(corner.set(p.normal.x > 0 ? tb.max.x : tb.min.x, p.normal.y > 0 ? tb.max.y : tb.min.y, 0)) >= 0);
    },
    px(r) {
      const dx = Math.max((r[0] - cx) * dbu - e.x, e.x - (r[2] - cx) * dbu, 0), dy = Math.max((r[1] - cy) * dbu - e.y, e.y - (r[3] - cy) * dbu, 0);
      const dz = Math.max(z0 - e.z, e.z - z1, 0);
      return Math.max(r[2] - r[0], r[3] - r[1]) * dbu * focal / Math.max(Math.hypot(dx, dy, dz), 1e-6);
    },
  };
}
// Places shapes for the given solids. `live` shows them as they come.
function job(list, live) {
  const wanted = new Set(list), touched = new Set(), j = { list: wanted, live, tris: 0, touched, early: new Set() };
  const put = (pool, v) => { if (live) pool.add(v); else pool.collect(v); touched.add(pool); j.tris += pool.geo.index.count / 3; };
  j.walk = new Walk(snapshot(), minPx, {
    chunk(ch, x) {
      let v = null;
      for (const part of ch.parts) {
        if (!wanted.has(part.cov.s)) continue;
        v ||= [x[0] * dbu, x[1] * dbu, x[2] * dbu, x[3] * dbu, (x[4] - cx) * dbu, (x[5] - cy) * dbu];
        put(part.pool ||= new Pool(geometry(part), part.cov.s), v);
      }
    },
    proxy(s, r, cov) {
      const q = solids[s];
      // At this size, what lies under the junctions and gates cannot be seen.
      if (cov < 0.12 || q.part || /^(channel|gate_oxide)$/.test(tech.layers[q.layer].kind)) return;
      const k = Math.pow(cov, 0.25), w = (r[2] - r[0]) * dbu, h = (r[3] - r[1]) * dbu;
      put(boxPool[s] ||= new Pool(cube, s), [w * k, 0, 0, h * k, (r[0] - cx) * dbu + w * (1 - k) / 2, (r[1] - cy) * dbu + h * (1 - k) / 2]);
    },
  }, s => wanted.has(s), [cam.t[0] / dbu + cx, cam.t[1] / dbu + cy]);
  return j;
}
let moved = true, draw = true, view0 = 0; // view0 counts the camera positions shapes were placed for
let placing = null; // all visible layers for a new camera position
let adding = [];    // layers that are being switched on
let raised = false; // detail was reduced for this camera position; do not try more again
function coarser(f) { minPx = Math.min(80, minPx * f); moved = raised = true; }
function showLayers(list) {
  const fresh = list.filter(s => usedSolids.includes(s) && shown(s) && styles[s].valid !== view0);
  if (!fresh.length) return;
  for (const s of fresh) for (const p of styles[s].pools) p.clear();
  adding.push(job(fresh, true));
}
function work(ms) {
  const end = performance.now() + ms;
  while (adding.length && performance.now() < end) {
    const j = adding[0], done = j.walk.run(end - performance.now());
    for (const p of j.touched) p.flush();
    j.touched.clear(); draw = true;
    if (done) { adding.shift(); for (const s of j.list) styles[s].valid = view0; stats.tris += j.tris; if (stats.tris > BUDGET) moved = true; }
    else if (stats.tris + j.tris > BUDGET * 1.5 && minPx < 80) { adding.shift(); coarser(1.6); }
  }
  if (moved && !placing && !adding.length) { moved = false; placing = job(usedSolids.filter(shown), false); }
  if (!placing || adding.length) return;
  const done = placing.walk.run(Math.max(end - performance.now(), 1));
  if (placing.tris > BUDGET * 1.5 && minPx < 80) { placing = null; coarser(1.6); return; } // far too much: do not even finish
  if (!done) return;
  // The first drawing of a shape is expensive. Hand new shapes over in groups, on top of
  // the old picture, and exchange the rest at the end.
  if (!placing.fresh) placing.fresh = [...placing.touched].filter(p => !p.drawn);
  if (placing.fresh.length) { for (const p of placing.fresh.splice(0, 100)) { p.swap(); placing.early.add(p); } draw = true; return; }
  const j = placing; placing = null; view0++;
  for (const s of j.list) { for (const p of styles[s].pools) if ((p.m || p.n) && !j.early.has(p)) p.swap(); styles[s].valid = view0; }
  stats.tris = j.tris; draw = true;
  // Layers switched on after this work began are not part of it.
  showLayers(usedSolids.filter(s => !j.list.has(s)));
  // Keep interaction smooth: raise the detail threshold when there are too many triangles.
  if (j.tris > BUDGET && minPx < 80) coarser(Math.max(1.2, Math.sqrt(j.tris / BUDGET)));
  else if (j.tris < BUDGET / 4 && minPx > 6 && !raised) { minPx = Math.max(6, minPx / 1.3); moved = true; }
}
function hud() {
  $('hud').textContent = `${Math.round(stats.tris + adding.reduce((a, j) => a + j.tris, 0)).toLocaleString()} triangles drawn${adding.length ? ' · loading layers' : ''} · ${Math.round(meta.flat).toLocaleString()} polygons in layout · drag to orbit, right-drag to pan, wheel to zoom, double-click to centre`;
}

// ---------------------------------------------------------------- section
// Spans of every body, visible or not, along a line from `o` (dbu) in direction `d`, up to `len`.
function spans(o, d, len, pxPerDbu) {
  const hits = solids.map(() => []), tops = solids.map(() => []), nw = solidOf('nwell'), pw = solidOf('pwell');
  const runOf = s => {
    const q = solids[s], sh = Math.max(q.z1 - (q.slopeFrom ?? q.z0), 0);
    const tan = Math.tan((q.sidewall || 0) * Math.PI / 180);
    return (Number.isFinite(tan) ? tan : 0) * sh / dbu;
  };
  const clipLine = r => {
    let a = 0, b = len;
    for (const k of [0, 1]) {
      if (Math.abs(d[k]) < 1e-12) { if (o[k] < r[k] || o[k] > r[k + 2]) return null; continue; }
      const u = (r[k] - o[k]) / d[k], v = (r[k + 2] - o[k]) / d[k];
      a = Math.max(a, Math.min(u, v)); b = Math.min(b, Math.max(u, v));
    }
    return a < b ? [a, b] : null;
  };
  walk({ see: r => clipLine(r) !== null, px: r => Math.max(r[2] - r[0], r[3] - r[1]) * pxPerDbu }, 1, {
    chunk(ch, x) {
      for (const part of ch.parts) {
        if (!clipLine(box(x, part.cov.b))) continue;
        let i = part.at;
        for (let k = 0; k < part.n; k++) {
          const n = I[i], at = i + 3;
          const ring = [];
          for (let v = 0; v < n; v++) ring.push([I[at + 2 * v], I[at + 2 * v + 1]]);
          let area = 0;
          for (let v = 0; v < n; v++) { const a = ring[v], b = ring[(v + 1) % n]; area += a[0] * b[1] - b[0] * a[1]; }
          if (area < 0) ring.reverse();
          const crossOf = pts => {
            const q = p => {
              const X = x[0] * p[0] + x[1] * p[1] + x[4] - o[0], Y = x[2] * p[0] + x[3] * p[1] + x[5] - o[1];
              return [X * d[0] + Y * d[1], Y * d[0] - X * d[1]];
            };
            const cross = [];
            let p = q(pts[pts.length - 1]);
            for (const c0 of pts) {
              const c = q(c0);
              if ((p[1] > 0) !== (c[1] > 0)) cross.push(p[0] + (c[0] - p[0]) * p[1] / (p[1] - c[1]));
              p = c;
            }
            cross.sort((a, b) => a - b);
            const spans = [];
            for (let v = 0; v + 1 < cross.length; v += 2) {
              const a = Math.max(cross[v], 0), b = Math.min(cross[v + 1], len);
              if (b > a) spans.push([a, b]);
            }
            return spans;
          };
          for (const s of crossOf(ring)) hits[part.cov.s].push(s);
          const run = runOf(part.cov.s);
          if (Math.abs(run) > 1e-9 && solids[part.cov.s].z1 > (solids[part.cov.s].slopeFrom ?? 0) + 1e-12) {
            const insets = cornerInsets(ring), lim = collapseLimit(ring, insets);
            const applied = run > 0 ? Math.min(run, lim) : run;
            const off = ring.map((p, vi) => [p[0] + insets[vi][0] * applied, p[1] + insets[vi][1] * applied]);
            for (const s of crossOf(off)) tops[part.cov.s].push(s);
          }
          i += 3 + 2 * n + I[i + 1] + 2 * I[i + 2];
        }
      }
    },
    proxy(s, r, cov) { const c = cov > 0.3 && clipLine(r); if (c) hits[s].push(c); },
  }, () => true);
  const out = hits.map(h => {
    h.sort((a, b) => a[0] - b[0]);
    const u = [];
    for (const [a, b] of h) { const l = u[u.length - 1]; if (l && a <= l[1] + 1e-6) l[1] = Math.max(l[1], b); else u.push([a, b]); }
    return u;
  });
  if (nw >= 0 && pw >= 0) { // the p-well is what the n-well mask leaves open
    const v = [];
    for (let [a, b] of out[pw]) {
      for (const [c, e] of out[nw]) if (e > a && c < b) { if (c > a) v.push([a, c]); a = e; }
      if (a < b) v.push([a, b]);
    }
    out[pw] = v;
  }
  const unite = h => {
    h.sort((a, b) => a[0] - b[0]);
    const u = [];
    for (const [a, b] of h) { const l = u[u.length - 1]; if (l && a <= l[1] + 1e-6) l[1] = Math.max(l[1], b); else u.push([a, b]); }
    return u;
  };
  out.tops = tops.map(unite);
  return out;
}
// Keeps the last result, since switching a layer or changing a height does not affect it.
function cached() {
  let key = '', hits = null;
  return (o, d, len, px) => { const k = [...o, ...d, len, px].join(); if (k !== key) { key = k; hits = spans(o, d, len, px); } return hits; };
}
const faceSpans = cached(), stripSpans = cached();
// The section line, extended across the whole layout.
function cutLine() {
  const { a, b } = state.cut, l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, d = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
  const reach = (B[2] - B[0]) + (B[3] - B[1]) + Math.hypot(a[0] - cx, a[1] - cy);
  // A tiny offset keeps the line off polygon edges.
  return { d, o: [a[0] - d[0] * reach - d[1] * 0.0137, a[1] - d[1] * reach + d[0] * 0.0137], len: 2 * reach, at: reach, l };
}
const looksInto = (nx, ny) => Math.cos(cam.az * Math.PI / 180) * ny - Math.sin(cam.az * Math.PI / 180) * nx;
// Normal of the cut towards the kept side: the side the camera looks into. The orbit
// centre stays there so that there is always something in view. After a jump to another
// place, that place is kept. Returns true when the sides were swapped.
let kept = null;
function keepSide(jumped = false) {
  if (!state.cut.on) { kept = null; return false; }
  const { d } = cutLine(), { a } = state.cut, n = [-d[1], d[0]], into = looksInto(...n), near = cam.d * 0.25;
  const t = (cam.t[0] - (a[0] - cx) * dbu) * n[0] + (cam.t[1] - (a[1] - cy) * dbu) * n[1];
  const before = kept ? Math.sign(kept[0] * n[0] + kept[1] * n[1]) || 1 : 0;
  let s = jumped && Math.abs(t) > near ? Math.sign(t) : before || (into >= 0 ? 1 : -1);
  if (!jumped && into * s < -0.05 && t * s < near) s = -s;
  if (t * s < 0) { cam.t[0] -= n[0] * t; cam.t[1] -= n[1] * t; }
  kept = [n[0] * s, n[1] * s];
  return before !== s;
}
let face = null; // what the cut plane shows, for picking
const setGeometry = (m, p, c, k) => {
  m.geometry.dispose(); m.geometry = new THREE.BufferGeometry();
  m.geometry.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  if (c) m.geometry.setAttribute('color', new THREE.Float32BufferAttribute(c, k));
  m.visible = p.length > 0;
};
function section() {
  clip = []; bodyClip = []; face = null;
  for (const m of [caps, capBack, capDepth, capFade]) m.visible = false;
  if (state.cut.on) {
    const { d, o, len } = cutLine();
    const X = t => (o[0] + d[0] * t - cx) * dbu, Y = t => (o[1] + d[1] * t - cy) * dbu;
    keepSide();
    const n = [-d[1], d[0]], side = kept[0] * n[0] + kept[1] * n[1] > 0 ? 1 : -1;
    plane.normal.set(n[0] * side, n[1] * side, 0); plane.constant = -(X(0) * plane.normal.x + Y(0) * plane.normal.y);
    clip = [plane]; bodyClip = [bodyPlane]; bodyPlane.copy(plane);
    const raw = faceSpans(o, d, len, 4000 / Math.max(size / dbu, 1));
    const hits = raw.map((h, s) => shown(s) ? h : []);
    const tops = (raw.tops || []).map((h, s) => shown(s) ? h : []);
    face = { d, o, hits, tops };
    const col = new THREE.Color(), quad = (P, C, t0, t1, z0, z1, t0t = t0, t1t = t1) => {
      const v = (t, z) => P.push(X(t), Y(t), z);
      v(t0, z0); v(t1, z0); v(t1t, z1); v(t0, z0); v(t1t, z1); v(t0t, z1);
      for (let i = 0; i < 6; i++) C.push(col.r, col.g, col.b);
    };
    let ta = 0, tb = len; // silicon is limited to the layout
    for (const k of [0, 1]) if (Math.abs(d[k]) > 1e-12) { const u = (B[k] - o[k]) / d[k], v = (B[k + 2] - o[k]) / d[k]; ta = Math.max(ta, Math.min(u, v)); tb = Math.min(tb, Math.max(u, v)); }
    const P = [], C = [], BP = [], BC = [], FP = [], FC = [];
    if (state.substrate && tb > ta) {
      col.set('#4a4f59');
      quad(BP, BC, ta, tb, dieBottom() / state.z, -sti());
    }
    if (state.trench && tb > ta) { col.set(STI); quad(BP, BC, ta, tb, -sti(), 0); }
    hits.forEach((h, s) => {
      const q = solids[s];
      if (q.z1 <= q.z0) return;
      col.set(colorOf(s)).multiplyScalar(0.92);
      // Well pieces overlap a little, or hairlines show between them.
      const knee = q.slopeFrom ?? q.z0, sloped = Math.abs(q.sidewall || 0) > 1e-6 && q.z1 > knee + 1e-12;
      const z0 = q.part ? q.z0 - 0.01 : q.z0;
      for (const [a, b] of h) {
        if (!sloped) { quad(P, C, a, b, z0, q.z1); continue; }
        if (knee > q.z0 + 1e-9) quad(P, C, a, b, z0, knee);
        let any = false;
        for (const [c, e] of (tops[s] || [])) if (e > a && c < b) { any = true; quad(P, C, a, b, knee, q.z1, c, e); }
        if (!any) { const m = (a + b) / 2; quad(P, C, a, b, knee, q.z1, m, m); }
      }
    });
    setGeometry(caps, P, C, 3); setGeometry(capFade, FP, FC, 4); setGeometry(capBack, BP, BC, 3);
    capDepth.geometry = capBack.geometry; capDepth.visible = capBack.visible;
  }
  for (const m of [...styles.flatMap(y => [y.solid, y.glass, y.depth]), subMat, stiMat, planeMat, edgeMat]) { if ((m.clippingPlanes?.length || 0) !== bodyClip.length) m.needsUpdate = true; m.clippingPlanes = bodyClip; }
}

// ---------------------------------------------------------------- camera
// The orbit centre is always the surface in the middle of the view. Panning and zooming
// follow the point under the cursor, and the camera never gets below the wafer.
const cam = { t: [0, 0, 0], az: 30, el: 35, d: 10 };
const tanHalf = Math.tan(camera.fov * Math.PI / 360), clamp = (v, a, b) => Math.min(Math.max(v, a), b);
function basis() {
  const a = cam.az * Math.PI / 180, e = cam.el * Math.PI / 180, sa = Math.sin(a), ca = Math.cos(a), se = Math.sin(e), ce = Math.cos(e);
  return { r: [ca, sa, 0], u: [-sa * se, ca * se, ce], f: [-sa * ce, ca * ce, -se] };
}
const add = (a, b, k) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const eyeOf = () => add(cam.t, basis().f, -cam.d);
function rayAt(x, y) { // point of the view measured from its centre, y down
  const { r, u, f } = basis(), k = 2 * tanHalf / innerHeight;
  return add(add(f, r, x * k), u, -y * k);
}
function pick(dir) {
  const l = Math.hypot(...dir), eye = eyeOf();
  dir = dir.map(v => v / l);
  if (dir[2] > -1e-4) return null;
  const o = [eye[0], eye[1], eye[2] / state.z], d = [dir[0], dir[1], dir[2] / state.z];
  const range = zRange(), W = [(B[0] - cx) * dbu, (B[1] - cy) * dbu, (B[2] - cx) * dbu, (B[3] - cy) * dbu];
  let from = 0;
  if (face && clip.length) {
    const n = plane.normal, side = n.x * o[0] + n.y * o[1] + plane.constant, speed = n.x * d[0] + n.y * d[1];
    if (side < 0) {
      if (speed <= 1e-12) return null;
      from = -side / speed;
      const p = add(o, d, from), t = ((p[0] / dbu + cx - face.o[0]) * face.d[0] + (p[1] / dbu + cy - face.o[1]) * face.d[1]);
      const top = state.trench ? 0 : -sti(), inside = p[0] >= W[0] - 1e-6 && p[0] <= W[2] + 1e-6 && p[1] >= W[1] - 1e-6 && p[1] <= W[3] + 1e-6;
      if ((inside && p[2] < top && p[2] > range[0])
        || face.hits.some((h, s) => p[2] >= solids[s].z0 && p[2] <= solids[s].z1 && h.some(([a, b]) => t >= a && t <= b))) return add(eye, dir, from);
    }
  }
  const floor = range[0] + tech.substrate, to = (floor - o[2]) / d[2];
  if (to <= from) return null;
  const clipBox = (r, a, b) => {
    for (const k of [0, 1]) {
      const lo = (r[k] - (k ? cy : cx)) * dbu, hi = (r[k + 2] - (k ? cy : cx)) * dbu;
      if (Math.abs(d[k]) < 1e-12) { if (o[k] < lo || o[k] > hi) return null; continue; }
      const u = (lo - o[k]) / d[k], v = (hi - o[k]) / d[k];
      a = Math.max(a, Math.min(u, v)); b = Math.min(b, Math.max(u, v));
    }
    return a <= b ? a : null;
  };
  const focal = innerHeight / 2 / tanHalf, flatLen = Math.max(d[0] * d[0] + d[1] * d[1], 1e-18);
  // Faint and faded bodies are no surfaces: moves go through them.
  const reach = solids.map((q, s) => alphaOf(tech.layers[q.layer]) < 0.5 ? Infinity : state.fade ? fadeRadius(s) * 0.6 : 0);
  let best = to;
  walk({
    see: r => clipBox(r, from, to) !== null,
    px: r => Math.max(r[2] - r[0], r[3] - r[1]) * dbu * focal / Math.max(clipBox(r, from, to) ?? to, 1e-6),
  }, 1, {
    chunk(ch, x) {
      for (const part of ch.parts) {
        const s = solids[part.cov.s];
        if (!shown(part.cov.s)) continue;
        const a = Math.max((s.z1 - o[2]) / d[2], from), b = Math.min((s.z0 - o[2]) / d[2], best);
        if (a >= b || clipBox(box(x, part.cov.b), a, b) === null) continue;
        let i = part.at;
        for (let k = 0; k < part.n; k++) {
          const n = I[i], at = i + 3;
          let inside = false, wall = Infinity;
          const q = v => {
            const px = I[at + 2 * v], py = I[at + 2 * v + 1];
            const X = (x[0] * px + x[1] * py + x[4] - cx) * dbu - o[0], Y = (x[2] * px + x[3] * py + x[5] - cy) * dbu - o[1];
            return [(X * d[0] + Y * d[1]) / flatLen, Y * d[0] - X * d[1]];
          };
          let p = q(n - 1);
          for (let v = 0; v < n; v++) {
            const c = q(v);
            if ((p[1] > 0) !== (c[1] > 0)) { const t = p[0] + (c[0] - p[0]) * p[1] / (p[1] - c[1]); if (t < a) inside = !inside; else wall = Math.min(wall, t); }
            p = c;
          }
          const t = inside ? (a > from + 1e-9 ? a : Infinity) : wall;
          if (t < b && t >= reach[part.cov.s]) best = Math.min(best, t);
          i += 3 + 2 * n + I[i + 1] + 2 * I[i + 2];
        }
      }
    },
    proxy(k, r, cov) {
      const s = solids[k], t = cov > 0.4 ? clipBox(r, Math.max((s.z1 - o[2]) / d[2], from), Math.min((s.z0 - o[2]) / d[2], best)) : null;
      if (t !== null && t > from + 1e-9 && t >= reach[k]) best = Math.min(best, t);
    },
  });
  // Horizontal surfaces across the whole layout: isolation, or silicon without wells.
  const level = z => { const t = (z - o[2]) / d[2], p = add(o, d, t); return t > from && p[0] >= W[0] && p[0] <= W[2] && p[1] >= W[1] && p[1] <= W[3] ? t : null; };
  const ground = state.trench ? level(0) : null;
  if (ground !== null) best = Math.min(best, ground);
  const t = best < to - 1e-12 ? best : level(-sti());
  return t === null ? null : add(eye, dir, t);
}
function anchor(x, y) {
  const r = rayAt(x, y), hit = pick(r);
  if (hit) return hit;
  const eye = eyeOf(), t = -eye[2] / r[2];
  return add(eye, r, r[2] < -1e-6 && t > 0 ? Math.min(t, cam.d * 3) : cam.d);
}
// Corners of the box that holds the layout.
function bounds() {
  const [z0, z1] = zRange();
  return [[(B[0] - cx) * dbu, (B[1] - cy) * dbu, (z0 + tech.substrate) * state.z], [(B[2] - cx) * dbu, (B[3] - cy) * dbu, Math.max(z1, 0) * state.z]];
}
function limit(jumped = false) {
  cam.el = clamp(cam.el, state.cut.on ? 2 : 10, 89.9);
  const [lo, hi] = bounds();
  if (cam.t.some((v, i) => v < lo[i] || v > hi[i])) {
    // Sliding the centre along the line of sight leaves the picture as it is. Only when
    // that line misses the layout does the camera have to move.
    const eye = eyeOf(), { f } = basis();
    let from = 1e-3, to = Infinity;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(f[i]) > 1e-12) {
        const a = (lo[i] - eye[i]) / f[i], b = (hi[i] - eye[i]) / f[i];
        from = Math.max(from, Math.min(a, b)); to = Math.min(to, Math.max(a, b));
      } else if (eye[i] < lo[i] || eye[i] > hi[i]) to = -Infinity;
    }
    if (from <= to) { cam.d = clamp(cam.d, from, to); cam.t = add(eye, f, cam.d); }
    cam.t = cam.t.map((v, i) => clamp(v, lo[i], hi[i]));
  }
  if (clip.length && keepSide(jumped)) section();
  moved = draw = true; raised = false;
}
function settle() {
  const eye = eyeOf(), { f } = basis(), p = anchor(0, 0);
  cam.d = Math.max(dot(add(p, eye, -1), f), 1e-3);
  cam.t = add(eye, f, cam.d);
}
function orbit(dx, dy) { cam.az -= dx * 0.35; cam.el += dy * 0.35; limit(); }
function pan(held, dx, dy) {
  const { r, f } = basis(), depth = Math.max(dot(add(held, eyeOf(), -1), f), 1e-3), k = 2 * depth * tanHalf / innerHeight;
  const slope = Math.max(Math.sin(cam.el * Math.PI / 180), 0.35); // a true grab would race towards the horizon
  cam.t = add(add(cam.t, [-r[1], r[0], 0], dy * k / slope), r, -dx * k);
  limit();
}
function zoom(x, y, k) { zoomTo(grip(x, y), k); }
// The point a zoom at the cursor heads for. One turn of the wheel keeps it: what is under
// the cursor can change from a wire to a layer far below it with every frame.
function grip(x, y) {
  settle(); limit();
  // Beside the layout, its nearest part: heading for empty space would lose sight of it.
  const r = rayAt(x, y), [lo, hi] = bounds();
  return pick(r) || add(eyeOf(), r, cam.d).map((v, i) => clamp(v, lo[i], hi[i]));
}
function zoomTo(p, k) {
  // Far enough to see the whole die, back side included.
  const eye = eyeOf(), z1 = zRange()[1], most = Math.max(size, z1 * state.z - dieBottom()) * 4 + 5;
  const d = Math.max(Math.hypot(...add(p, eye, -1)), 1e-9);
  k = clamp(k * d, Math.min(0.3, d), Math.max(most, d * 0.9)) / d;
  cam.d = Math.max(cam.d * k, 1e-3);
  cam.t = add(add(p, add(eye, p, -1), k), basis().f, cam.d);
  limit();
}
// Exploding keeps what stands on the visible part of the wafer in view, as Mover::follow_stack
// does: the chip moves down as far as that takes, and away only when it no longer fits.
let before = null; // view and heights before the layers were pulled apart, and the view that gave
function followStack(was) {
  const same = v => v.az === cam.az && v.el === cam.el && v.z === state.z && v.w === innerWidth && v.h === innerHeight && Math.hypot(...add(v.eye, eyeOf(), -1)) < 1e-6 * cam.d;
  if (!before || !same(before.last)) before = { t: [...cam.t], d: cam.d, was };
  cam.t = [...before.t]; cam.d = before.d;
  const eye = eyeOf(), { r, u, f } = basis(), W = innerWidth / 2, H = innerHeight / 2, far = cam.d * 1e3;
  const hits = [[-W, -H], [W, -H], [W, H], [-W, H]].map(q => {
    const v = rayAt(...q), t = (cam.t[2] - eye[2]) / v[2];
    return add(eye, v, v[2] < -1e-6 && t > 0 ? Math.min(t, far) : far);
  });
  const span = (i, a, b) => { const v = hits.map(p => p[i]), lo = Math.max(Math.min(...v), a), hi = Math.min(Math.max(...v), b); return lo <= hi ? [lo, hi] : [cam.t[i], cam.t[i]]; };
  const xs = span(0, (B[0] - cx) * dbu, (B[2] - cx) * dbu), ys = span(1, (B[1] - cy) * dbu, (B[3] - cy) * dbu);
  const beyond = (zs, side, t) => Math.max(...xs.flatMap(x => ys.flatMap(y => zs.map(z => { const v = add([x, y, z * state.z], eye, -1); return dot(v, side) - t * dot(v, f); }))));
  const now = zRange(), need = (side, t) => beyond(now, side, t) - Math.max(beyond(before.was, side, t), 0);
  const inset = px => tanHalf * Math.max(1 - px / H, 0.6), neg = v => v.map(q => -q);
  const top = inset(44), bottom = inset(30), wide = tanHalf * W / H * 0.94;
  const a = need(u, top), b = need(neg(u), bottom), c = need(r, wide), d = need(neg(r), wide);
  const back = Math.max((a + b) / (top + bottom), (c + d) / (2 * wide), 0), slide = (a, b) => a > 0 ? a : b > 0 ? -b : 0;
  cam.t = add(add(add(cam.t, u, slide(a - top * back, b - bottom * back)), r, slide(c - wide * back, d - wide * back)), f, -back);
  limit();
  before.last = { eye: eyeOf(), az: cam.az, el: cam.el, z: state.z, w: innerWidth, h: innerHeight };
}
{
  const c = renderer.domElement, down = new Map();
  let held = null, gap = 0, moved = 0;
  let wheel = null; // what the turning wheel zooms to, and how much of the turn is left
  const at = e => [e.clientX - innerWidth / 2, e.clientY - innerHeight / 2 + lift];
  const middle = () => { const v = [...down.values()]; return [(v[0][0] + v[1][0]) / 2, (v[0][1] + v[1][1]) / 2]; };
  c.addEventListener('contextmenu', e => e.preventDefault());
  c.addEventListener('pointerdown', e => {
    wheel = null;
    c.setPointerCapture(e.pointerId);
    down.set(e.pointerId, at(e)); moved = 0;
    settle();
    held = down.size === 2 ? anchor(...middle()) : anchor(...at(e));
    if (down.size === 2) { const v = [...down.values()]; gap = Math.hypot(v[0][0] - v[1][0], v[0][1] - v[1][1]); }
  });
  c.addEventListener('pointermove', e => {
    const p = down.get(e.pointerId);
    if (!p) return;
    const q = at(e), before = down.size === 2 ? middle() : null;
    down.set(e.pointerId, q);
    moved += Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (down.size === 2) { // pinch and drag
      const m = middle(), v = [...down.values()], g = Math.hypot(v[0][0] - v[1][0], v[0][1] - v[1][1]);
      pan(held, m[0] - before[0], m[1] - before[1]);
      if (gap > 0 && g > 0) zoom(...m, gap / g);
      gap = g;
    } else if (e.buttons & 1 && !e.shiftKey) orbit(q[0] - p[0], q[1] - p[1]);
    else pan(held, q[0] - p[0], q[1] - p[1]);
  });
  const up = e => { down.delete(e.pointerId); };
  c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
  c.addEventListener('wheel', e => { 
    e.preventDefault();
    const [x, y] = at(e);
    if (!wheel || Math.hypot(x - wheel.x, y - wheel.y) > 2 || e.timeStamp - wheel.at > 400) wheel = { x, y, to: grip(x, y), left: wheel ? wheel.left : 0 };
    // Faded layers are passed on the way, so there the aim moves on in time.
    else if (state.fade) wheel.to = grip(x, y);
    wheel.at = e.timeStamp;
    wheel.left += clamp(e.deltaY * (e.deltaMode ? 33 : 1), -240, 240) * 0.0016;
  }, { passive: false });
  c.addEventListener('dblclick', e => { cam.t = anchor(...at(e)); limit(); });
  const keys = new Set();
  addEventListener('keydown', e => {
    if (e.target.matches?.('input,select') || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'f') view(30, 35);
    else if (k === 'x') setCut(state.cut.on ? null : 'keep');
    keys.add(k);
  });
  addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));
  addEventListener('blur', () => keys.clear());
  let last = 0;
  const step = t => {
    const s = Math.min(50, t - last) / 1000; last = t;
    const h = (...k) => k.some(v => keys.has(v)) ? 1 : 0, v = innerHeight * 0.9 * s;
    const x = h('a', 'arrowleft') - h('d', 'arrowright'), y = h('w', 'arrowup') - h('s', 'arrowdown'), z = h('q') - h('e');
    if (x || y) pan(cam.t, x * v, y * v);
    if (z) zoom(0, 0, Math.exp(1.5 * s * z));
    if (wheel?.left) { // spread over a few frames
      const part = Math.abs(wheel.left) < 1e-3 ? wheel.left : wheel.left * (1 - Math.exp(-18 * s));
      wheel.left -= part;
      zoomTo(wheel.to, Math.exp(part));
    }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- minimap
const map = { el: $('map'), base: document.createElement('canvas'), layers: [], walk: null, at: 0, k: 1, r: 0 };
// Draws every layer into a picture of its own, in slices. Switching layers then only
// stacks these pictures again.
function startMap() {
  const w = B[2] - B[0] || 1, h = B[3] - B[1] || 1, r = map.r = Math.min(devicePixelRatio, 2), k = map.k = Math.min(230 / w, 190 / h), W = Math.max(8, w * k), H = Math.max(8, h * k);
  for (const q of [map.el, map.base]) { q.width = W * r; q.height = H * r; }
  map.el.style.width = W + 'px'; map.el.style.height = H + 'px';
  map.layers = [];
  const f = k * r, X = x => (x - B[0]) * f, Y = y => (B[3] - y) * f;
  const of = s => {
    if (solids[s].part) return null;
    if (!map.layers[s]) { const c = document.createElement('canvas'); c.width = map.el.width; c.height = map.el.height; (map.layers[s] = c.getContext('2d')).fillStyle = tech.layers[solids[s].layer].color; }
    return map.layers[s];
  };
  map.walk = new Walk({ see: () => true, px: q => Math.max(q[2] - q[0], q[3] - q[1]) * f }, 2, {
    chunk(ch, x) {
      for (const part of ch.parts) {
        const g = of(part.cov.s);
        if (!g) continue;
        g.beginPath();
        let i = part.at;
        for (let n = 0; n < part.n; n++) {
          for (let v = 0; v < I[i]; v++) { const a = I[i + 3 + 2 * v], b = I[i + 4 + 2 * v]; g[v ? 'lineTo' : 'moveTo'](X(x[0] * a + x[1] * b + x[4]), Y(x[2] * a + x[3] * b + x[5])); }
          g.closePath(); i += 3 + 2 * I[i] + I[i + 1] + 2 * I[i + 2];
        }
        g.fill();
      }
    },
    proxy(s, q, cov) { const g = cov > 0.1 && of(s); if (g) { const e = Math.sqrt(cov), a = (q[2] - q[0]) * (1 - e) / 2, b = (q[3] - q[1]) * (1 - e) / 2; g.fillRect(X(q[0] + a), Y(q[3] - b), (q[2] - q[0] - 2 * a) * f, (q[3] - q[1] - 2 * b) * f); } },
  }, () => true, [cx, cy]);
}
function stackMap() {
  const g = map.base.getContext('2d');
  g.globalAlpha = 1; g.fillStyle = '#0c0e12'; g.fillRect(0, 0, map.base.width, map.base.height);
  map.layers.forEach((q, s) => { if (!shown(s)) return; g.globalAlpha = tech.layers[solids[s].layer].kind.endsWith('well') ? 0.35 : 0.6; g.drawImage(q.canvas, 0, 0); });
  draw = true;
}
function drawMap() {
  const c = map.el, r = map.r, k = map.k;
  const g = c.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(map.base, 0, 0); g.setTransform(r, 0, 0, r, 0, 0);
  const P = (x, y) => [(x - B[0]) * k, (B[3] - y) * k];
  // Area of the silicon surface that the camera sees.
  const eye = eyeOf(), a = innerWidth / 2, b = innerHeight / 2;
  g.beginPath();
  for (const [x, y] of [[-a, b], [a, b], [a, -b], [-a, -b]]) {
    const v = rayAt(x, y), far = cam.d * 4, p = add(eye, v, v[2] < -1e-6 ? Math.min(-eye[2] / v[2], far) : far);
    g.lineTo(...P(p[0] / dbu + cx, p[1] / dbu + cy));
  }
  g.closePath(); g.lineWidth = 1.5; g.strokeStyle = '#60aaff'; g.stroke();
  g.fillStyle = '#60aaff'; g.beginPath(); g.arc(...P(cam.t[0] / dbu + cx, cam.t[1] / dbu + cy), 3, 0, 7); g.fill();
  if (state.cut.on) {
    g.strokeStyle = '#ffd640'; g.beginPath(); g.moveTo(...P(...state.cut.a)); g.lineTo(...P(...state.cut.b)); g.stroke();
    for (const q of [state.cut.a, state.cut.b]) { g.beginPath(); g.arc(...P(...q), 4, 0, 7); g.fillStyle = '#14171c'; g.fill(); g.stroke(); }
  }
}
{
  let grab = null;
  const at = e => { const r = map.el.getBoundingClientRect(); return [B[0] + clamp(e.clientX - r.left, 0, r.width) / map.k, B[3] - clamp(e.clientY - r.top, 0, r.height) / map.k]; };
  const go = p => { cam.t[0] = (p[0] - cx) * dbu; cam.t[1] = (p[1] - cy) * dbu; limit(true); };
  map.el.addEventListener('pointerdown', e => {
    map.el.setPointerCapture(e.pointerId);
    const reach = e.pointerType === 'touch' ? 2.2 : 1; // fingers are less exact
    const p = at(e), near = q => Math.hypot(q[0] - p[0], q[1] - p[1]) * map.k < 9 * reach, { a, b } = state.cut;
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, off = Math.abs((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) / l * map.k;
    if (e.shiftKey) { state.cut.a = p; state.cut.b = p; state.cut.on = true; grab = { end: 'b' }; }
    else if (state.cut.on && near(a)) grab = { end: 'a' };
    else if (state.cut.on && near(b)) grab = { end: 'b' };
    else if (state.cut.on && off < 5 * reach) grab = { line: p };
    else { grab = { go: true }; go(p); }
  });
  map.el.addEventListener('pointermove', e => {
    if (!grab) return;
    const p = at(e), c = state.cut;
    if (grab.go) return go(p);
    if (grab.line) {
      const d = [p[0] - grab.line[0], p[1] - grab.line[1]];
      c.a = [c.a[0] + d[0], c.a[1] + d[1]]; c.b = [c.b[0] + d[0], c.b[1] + d[1]]; grab.line = p;
    } else {
      const o = c[grab.end === 'a' ? 'b' : 'a'], dx = Math.abs(p[0] - o[0]), dy = Math.abs(p[1] - o[1]);
      if (dy < dx * 0.05) p[1] = o[1]; else if (dx < dy * 0.05) p[0] = o[0]; // snap to the axes
      c[grab.end] = p;
    }
    if (Math.hypot(c.a[0] - c.b[0], c.a[1] - c.b[1]) > 1) { strip.window = null; apply(); sync(); }
  });
  map.el.addEventListener('pointerup', () => { grab = null; });
}

// On phones the picture moves up, into the middle of what the bottom panels leave free.
let lift = 0;
function raise() {
  const tops = innerWidth > 640 ? [] : [$('panel'), $('strip')].filter(p => !p.hidden).map(p => p.getBoundingClientRect().top);
  lift = tops.length ? Math.max(0, Math.round((innerHeight - Math.min(...tops) - $('bar').getBoundingClientRect().bottom) / 2)) : 0;
  renderer.domElement.style.transform = lift ? `translateY(${-lift}px)` : '';
}

// ---------------------------------------------------------------- section panel
const strip = { el: $('strip'), window: null, hits: null, dirty: true };
function drawStrip() {
  const c = strip.el, on = state.cut.on && state.panel;
  c.hidden = !on;
  $('hud').classList.toggle('up', on);
  raise();
  if (!on) return;
  const r = Math.min(devicePixelRatio, 2), W = c.clientWidth, H = c.clientHeight, L = cutLine();
  if (c.width !== W * r || c.height !== H * r) { c.width = W * r; c.height = H * r; }
  const w = strip.window ||= [0, L.l], len = w[1] - w[0], o = [L.o[0] + L.d[0] * (L.at + w[0]), L.o[1] + L.d[1] * (L.at + w[0])];
  const rawStrip = stripSpans(o, L.d, len, W / len);
  const hits = strip.hits = rawStrip.map((h, s) => shown(s) ? h : []);
  const stripTops = (rawStrip.tops || []).map((h, s) => shown(s) ? h : []);
  const [lo, hi0] = zRange(), hi = hi0 + (hi0 - lo) * 0.06;
  const g = c.getContext('2d'), X = t => t / len * W, Y = z => H - (z - lo) / (hi - lo) * H;
  g.setTransform(r, 0, 0, r, 0, 0);
  g.fillStyle = '#383d45'; g.fillRect(0, 0, W, H);
  g.fillStyle = STI; g.fillRect(0, Y(0), W, H);       // trench isolation
  g.fillStyle = '#4f545e'; g.fillRect(0, Y(-sti()), W, H);  // silicon
  hits.forEach((h, s) => {
    const q = solids[s];
    g.fillStyle = colorOf(s);
    const knee = q.slopeFrom ?? q.z0, sloped = Math.abs(q.sidewall || 0) > 1e-6 && q.z1 > knee + 1e-12;
    for (const [a, b] of h) {
      if (!sloped) { g.fillRect(X(a), Y(q.z1), Math.max(X(b) - X(a), 0.5), Math.max(Y(q.z0) - Y(q.z1), 0.5)); continue; }
      if (knee > q.z0 + 1e-9) g.fillRect(X(a), Y(knee), Math.max(X(b) - X(a), 0.5), Math.max(Y(q.z0) - Y(knee), 0.5));
      const bands = (stripTops[s] || []).filter(([c, e]) => e > a && c < b);
      const draw = (c, e) => { g.beginPath(); g.moveTo(X(a), Y(knee)); g.lineTo(X(b), Y(knee)); g.lineTo(X(e), Y(q.z1)); g.lineTo(X(c), Y(q.z1)); g.fill(); };
      if (bands.length) bands.forEach(([c, e]) => draw(c, e)); else draw((a + b) / 2, (a + b) / 2);
    }
  });
  g.fillStyle = '#fff'; g.font = '11px system-ui';
  const step = 10 ** Math.floor(Math.log10((hi - lo) / 2));
  for (let z = Math.ceil(lo / step) * step; z < hi; z += step) { g.fillRect(0, Y(z), 5, 1); g.fillText(Math.abs(z) < 1e-9 ? '0' : +z.toFixed(3) + '', 8, Y(z) + 4); }
  const text = `Section A–B · ${(len * dbu).toPrecision(4)} µm · height ×${((H / (hi - lo)) / (W / (len * dbu))).toFixed(2)}`;
  g.fillText(strip.hover ? `${strip.hover}   ·   ${text}` : text, 40, 15);
}
{
  const c = strip.el, place = e => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
  const limitWindow = (a, n) => { const { l } = cutLine(); n = clamp(n, 10, l); a = clamp(a, 0, l - n); strip.window = [a, a + n]; strip.dirty = true; };
  c.addEventListener('wheel', e => {
    e.preventDefault();
    const [x] = place(e), w = strip.window, n = w[1] - w[0], { l } = cutLine(), m = clamp(n * Math.exp(clamp(e.deltaY, -240, 240) * 0.0016), 10, l);
    limitWindow(w[0] + x * (n - m), m);
  }, { passive: false });
  c.addEventListener('pointerdown', e => c.setPointerCapture(e.pointerId));
  c.addEventListener('pointermove', e => {
    const w = strip.window, n = w[1] - w[0];
    if (e.buttons) return limitWindow(w[0] - e.movementX / c.clientWidth * n, n);
    const [x, y] = place(e), [lo, hi0] = zRange(), hi = hi0 + (hi0 - lo) * 0.06, z = hi - y * (hi - lo), t = x * n;
    let name = z < -sti() ? 'Silicon' : z < 0 ? 'Trench isolation' : 'Dielectric';
    strip.hits?.forEach((h, s) => { if (z >= solids[s].z0 && z <= solids[s].z1 && h.some(([a, b]) => t >= a && t <= b)) name = tech.layers[solids[s].layer].name; });
    strip.hover = `${name} at z ${z.toFixed(3)} µm`; strip.dirty = true;
  });
  c.addEventListener('pointerleave', () => { strip.hover = ''; strip.dirty = true; });
}

// ---------------------------------------------------------------- interface
// Everything that follows from heights, opacities and visible layers. Fast.
function restyle() {
  stack();
  heights();
  world.scale.z = state.z;
  const x0 = (B[0] - cx) * dbu, y0 = (B[1] - cy) * dbu, x1 = -x0, y1 = -y0, S = -sti() * state.z, lo = dieBottom();
  // The p-well covers the silicon and has the same sides, so leave those out:
  // coinciding surfaces flicker.
  // Exploded, the wells have risen and the silicon shows its own top.
  const well = explode > 0 ? -1 : solids.findIndex((q, s) => !q.part && shown(s) && usedSolids.includes(s) && tech.layers[q.layer].id === 'pwell'), hi = well < 0 ? S : solids[well].z0 * state.z;
  const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const wall = (P, C, z0, z1, a0, a1) => corners.forEach((p, i) => {
    const q = corners[(i + 1) % 4], k = i % 2 ? 0.75 : 1, v = [[...p, z0, a0], [...q, z0, a0], [...q, z1, a1], [...p, z1, a1]];
    for (const j of [0, 1, 2, 0, 2, 3]) { P.push(v[j][0], v[j][1], v[j][2]); C.push(0.2 * k, 0.22 * k, 0.26 * k, v[j][3]); }
  });
  const P = [], C = [], T = [];
  wall(P, C, lo, hi, 0.4, 0.4);
  for (const j of [0, 1, 2, 0, 2, 3]) { P.push(...corners[j], lo); C.push(0.2, 0.22, 0.26, 0.4); } // back of the die
  if (well < 0) for (const j of [0, 1, 2, 0, 2, 3]) { P.push(...corners[j], hi - 0.01 - size * 1e-4); C.push(0.25, 0.27, 0.32, 0.4); }
  wall(T, [], S, 0, 1, 1);
  setGeometry(substrate, P, C, 4); setGeometry(trench, T);
  substrate.visible = state.substrate; trench.visible = trenchTop.visible = state.trench;
  layerPlanes();
  trenchTop.scale.set(x1 - x0, y1 - y0, 1);
  stiMat.opacity = tech.translucent ? state.trenchGlass : 0.9;
  strip.dirty = draw = true;
}
function apply() { restyle(); section(); moved = true; }
// Hiding is immediate. Shown layers appear from the centre of the view outwards.
function layers(changed) {
  restyle(); section(); stackMap();
  showLayers(solids.map((_, s) => s).filter(s => changed.includes(tech.layers[solids[s].layer])));
}
function view(az, el) {
  const [z0, z1] = zRange().map(z => z * state.z), w = (B[2] - B[0]) * dbu, h = (B[3] - B[1]) * dbu;
  cam.t = [0, 0, Math.max((z0 + z1) / 2, 0)]; cam.az = az; cam.el = el;
  cam.d = 0.46 * Math.hypot(w, h, z1 - z0) / tanHalf / Math.min(1, camera.aspect);
  limit();
}
// 'x' and 'y' run along that axis through the centre of the view, 'keep' reuses the last line.
function setCut(how) {
  const c = state.cut, x = cam.t[0] / dbu + cx, y = cam.t[1] / dbu + cy;
  c.on = how !== null;
  if (how === 'x') { c.a = [B[0], y]; c.b = [B[2], y]; }
  if (how === 'y') { c.a = [x, B[1]]; c.b = [x, B[3]]; }
  strip.window = null;
  apply(); limit(); sync();
}
// Position of the line across the layout, 0 to 1.
function cutOffset(to) {
  const { a, b } = state.cut, { d } = cutLine(), n = [-d[1], d[0]], q = [[0, 1], [2, 1], [2, 3], [0, 3]].map(([i, j]) => B[i] * n[0] + B[j] * n[1]);
  const lo = Math.min(...q), hi = Math.max(...q), now = a[0] * n[0] + a[1] * n[1];
  if (to === undefined) return clamp((now - lo) / (hi - lo || 1), 0, 1);
  const m = lo + (hi - lo) * to - now;
  state.cut.a = [a[0] + n[0] * m, a[1] + n[1] * m]; state.cut.b = [b[0] + n[0] * m, b[1] + n[1] * m];
}
let sync = () => {};
function el(tag, props = {}, ...kids) { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; }
// Colour palettes, resolved per layer when the file was written. The first is as exported.
const swatches = new Map();
function recolor(colors) {
  colors.forEach((c, i) => { if (c) tech.layers[i].color = c; });
  styles.forEach((y, s) => { const c = tech.layers[solids[s].layer].color; y.solid.color.set(c); y.glass.color.set(c); });
  for (const [l, sw] of swatches) sw.style.background = l.color;
  startMap(); section(); strip.dirty = draw = true;
}
function palettePicker() {
  const list = meta.palettes || [];
  const pick = el('select', { ariaLabel: 'Colour palette', title: 'Okabe-Ito and Tol muted stay distinct for colour-blind readers' },
    ...list.map((p, i) => el('option', { value: i, textContent: p.name })));
  pick.onchange = () => recolor(list[+pick.value].colors);
  return el('label', { className: 'check' }, 'Colours ', pick);
}
function slider(label, min, max, step, get, set, fmt) {
  const out = el('output', { textContent: fmt(get()) });
  const r = el('input', { type: 'range', min, max, step, value: get(), ariaLabel: label });
  r.oninput = () => { set(+r.value); out.textContent = fmt(get()); apply(); };
  return el('div', { className: 'ctl' }, el('span', { textContent: label }), r, out);
}
{
  const p = $('panel');
  p.append(el('h1', { textContent: meta.title }), el('p', { textContent: `Cell ${meta.cell}, process stack ${tech.name}` }));
  p.append(slider('Z scale', 0, 1.7, 0.01, () => Math.log10(state.z), v => state.z = 10 ** v, v => '×' + (10 ** v).toFixed(1)));
  p.append(slider('Explode', 0, 1.5, 0.02, () => explode, v => { const was = zRange(); explode = v; stack(); followStack(was); }, v => v ? v.toFixed(2) : 'off'));
  p.lastChild.title = 'Pull the layers above the silicon apart. 1 spreads them over a height equal to the width of the layout.';
  // Cross section controls, right below the title because they are the main tool.
  const pos = el('input', { type: 'range', min: 0, max: 1, step: 0.001, ariaLabel: 'Cut position' });
  pos.oninput = () => { cutOffset(+pos.value); apply(); };
  const kinds = [['Off', null], ['Along X', 'x'], ['Along Y', 'y']].map(([t, v]) => el('button', { textContent: t, onclick: () => setCut(v) }));
  const show = el('input', { type: 'checkbox', checked: true });
  show.onchange = () => { state.panel = show.checked; strip.dirty = true; sync(); };
  const more = el('div', {}, el('div', { className: 'ctl two' }, el('span', { textContent: 'Position' }), pos),
    el('label', { className: 'check' }, show, 'Show the 2D section'),
    el('p', { className: 'hint', textContent: 'Drag the yellow line or its ends in the overview map. Shift-drag there draws a new line at any angle.' }));
  p.append(el('fieldset', {}, el('legend', { textContent: 'Cross section' }), el('div', { className: 'row' }, ...kinds), more));
  // Every panel can be folded away. Small screens start with the layout alone.
  const small = innerWidth <= 640 || innerHeight <= 500;
  const open = { map: !small, controls: !small };
  const fold = () => {
    $('map').hidden = !open.map; p.hidden = !open.controls;
    document.body.classList.toggle('controls', open.controls);
    strip.dirty = true; sync();
  };
  const toggle = (text, id, flip) => { const b = el('button', { textContent: text, onclick: () => { flip(); fold(); } }); b.setAttribute('aria-controls', id); return b; };
  const bar = [toggle('Map', 'map', () => { open.map = !open.map; }), toggle('Section', 'strip', () => { state.panel = !state.panel; }), toggle('Controls', 'panel', () => { open.controls = !open.controls; })];
  $('bar').append(...bar);
  sync = () => {
    [open.map, state.panel, open.controls].forEach((on, i) => bar[i].setAttribute('aria-expanded', on));
    bar[1].hidden = !state.cut.on; show.checked = state.panel;
    const { a, b, on } = state.cut, k = !on ? 0 : Math.abs(a[1] - b[1]) < 1 ? 1 : Math.abs(a[0] - b[0]) < 1 ? 2 : -1;
    kinds.forEach((q, i) => q.setAttribute('aria-pressed', i === k));
    more.hidden = !on; pos.value = cutOffset();
  };
  p.append(el('div', { className: 'row' }, ...[['Iso', 30, 35], ['Top', 0, 89.9], ['Front', 0, 10], ['Side', 90, 10]].map(([t, a, e]) => el('button', { textContent: t, onclick: () => { settle(); cam.az = a; cam.el = e; limit(); } })),
    el('button', { textContent: 'Fit', onclick: () => view(30, 35) })));
  const check = (text, on, set) => { const c = el('input', { type: 'checkbox', checked: on }); c.onchange = () => set(c.checked); return [el('label', { className: 'check' }, c, text), c]; };
  const die = el('input', { type: 'number', min: 0.1, max: 2000, step: 10, value: tech.die_thickness ?? 300, ariaLabel: 'Die thickness in µm', className: 'die', disabled: !tech.die_to_scale || !state.substrate });
  die.onchange = () => { const v = +die.value; if (v > 0 && v <= 2000) { tech.die_thickness = v; restyle(); section(); place(); } else die.value = tech.die_thickness ?? 300; };
  const [scaleRow, scale] = check('Die to scale', !!tech.die_to_scale, v => { tech.die_to_scale = v; die.disabled = !v; restyle(); section(); place(); });
  scaleRow.title = 'Draw the silicon as thick as the die. Off, it is a thin slab under the wells.';
  scale.disabled = !state.substrate;
  const [glassRow, glassBox] = check('Translucent layers (T)', tech.translucent, v => { tech.translucent = v; mode(); restyle(); });
  p.append(el('fieldset', {}, el('legend', { textContent: 'View' }), glassRow,
    check('Fade layers near the camera', state.fade, v => { state.fade = v; draw = true; })[0],
    check('Silicon substrate', state.substrate, v => { state.substrate = v; die.disabled = !v || !tech.die_to_scale; scale.disabled = !v; restyle(); section(); })[0],
    scaleRow,
    palettePicker(),
    el('label', { className: 'check', title: 'Silicon from the surface to the back of the die. Below the wells it is drawn true to size, whatever the Z scale.' }, die, ' Die thickness µm')));
  const used = new Set(topCell.cov.map(c => solids[c.s].layer));
  const tb = el('tbody'), depth = [], boxes = [], head = el('th');
  const opacity = (name, get, set) => { const r = el('input', { type: 'range', min: 0.05, max: 1, step: 0.05, value: get(), ariaLabel: `${name} opacity`, className: 'glass' }); r.oninput = () => { r.title = Math.round(r.value * 100) + ' %'; set(+r.value); restyle(); }; return r; };
  const mode = () => { glassBox.checked = tech.translucent; tb.parentNode?.classList.toggle('see', tech.translucent); head.textContent = tech.translucent ? 'Opacity' : 'Thickness µm'; };
  addEventListener('keydown', e => { if (e.key.toLowerCase() === 't' && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.matches?.('input[type=number]')) { tech.translucent = !tech.translucent; mode(); restyle(); } });
  const row = (c, color, name, ...items) => { const sw = el('span', { className: 'sw' }); sw.style.background = color; tb.append(el('tr', {}, el('td', {}, el('label', {}, c, sw, name)), el('td', {}, ...items))); return sw; };
  for (let i = tech.layers.length - 1; i >= 0; i--) {
    const l = tech.layers[i];
    if (!used.has(i) || flat(l.kind)) continue;
    const c = el('input', { type: 'checkbox', checked: l.visible });
    c.onchange = () => { l.visible = c.checked; layers([l]); };
    boxes.push([l, c]);
    const n = el('input', { type: 'number', min: 0.001, step: 0.05, value: l.thickness, ariaLabel: `${l.name} thickness in micrometres` });
    n.onchange = () => {
      if (!(n.value > 0)) { n.value = l.thickness; return; }
      // All junctions share one depth, and so do all channels.
      for (const [o, q] of depth) if (o === l || (o.kind === l.kind && (l.kind === 'diffusion' || l.kind === 'channel'))) { o.thickness = +n.value; q.value = n.value; }
      apply();
    };
    depth.push([l, n]);
    swatches.set(l, row(c, l.color, l.name, n, opacity(l.name, () => l.glass, v => { l.glass = v; })));
  }
  const tc = el('input', { type: 'checkbox', checked: true });
  tc.onchange = () => { state.trench = tc.checked; restyle(); section(); };
  row(tc, STI, 'Trench isolation', opacity('Trench isolation', () => state.trenchGlass, v => { state.trenchGlass = v; }));
  const every = on => { const c = boxes.filter(([l]) => l.visible !== on); c.forEach(([l, b]) => { l.visible = b.checked = on; }); layers(c.map(v => v[0])); };
  p.append(el('div', { className: 'row' }, el('button', { textContent: 'All layers', onclick: () => every(true) }), el('button', { textContent: 'None', onclick: () => every(false) })));
  p.append(el('table', {}, el('thead', {}, el('tr', {}, el('th', { textContent: 'Layer' }), head)), tb));
  mode();
  $('bar').hidden = false;
  fold();
}
function resize() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); if (map.r !== Math.min(devicePixelRatio, 2)) startMap(); strip.dirty = moved = draw = true; }
addEventListener('resize', resize);
resize(); view(30, 35); apply();
showLayers(usedSolids); moved = false;
$('msg').remove();
window.lithoview = { state, tech, apply, view, setCut, cam, pick: (x, y) => pick(rayAt(x, y)), zoom, camera, layers, styles, busy: () => !!(moved || placing || adding.length || map.walk), stats: () => ({ ...stats, minPx }) }; // for scripting

function place() {
  camera.position.set(...eyeOf());
  camera.lookAt(...cam.t);
  // Clip planes hug the content so depth precision holds at every zoom level.
  const [z0, z1] = zRange().map(z => z * state.z);
  camera.near = Math.max(cam.d * 0.02, 1e-3);
  camera.far = cam.d * 2 + Math.hypot(size * 1.5, z1 - z0) * 1.5 + camera.position.length() - dieBottom();
  camera.updateProjectionMatrix();
  trenchTop.position.z = -0.004 - cam.d * 2e-4; // just below the surface, or it would cover source and drain
  if (bodyClip.length) bodyPlane.constant = plane.constant - cam.d * tanHalf * 2 / innerHeight;
}
let last = 0;
renderer.setAnimationLoop(t => {
  const gap = t - last; last = t;
  // Leave most of each frame to drawing and input, also on slow displays.
  work(gap > 24 ? 5 : 8);
  if (map.walk) { const done = map.walk.run(3); if (done) map.walk = null; if (done || t - map.at > 250) { map.at = t; stackMap(); } }
  if (strip.dirty) { strip.dirty = false; drawStrip(); }
  if (!draw) return;
  draw = false;
  place(); seeThrough(); drawMap(); hud();
  renderer.render(scene, camera);
  placeLabels();
});
