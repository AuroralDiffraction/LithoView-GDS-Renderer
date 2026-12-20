// Realistic die shot viewer. The optics follow crates/core/src/shot.rs: thin-film colours
// come precomputed in a lookup table, the rest (lighting, diffraction, edges, the back and
// sides of the die) is evaluated here per pixel. The lights are fixed to the camera, so
// colours and rainbows move as the die turns.
import * as THREE from 'three';

const meta = JSON.parse(document.getElementById('meta').textContent);
const $ = id => document.getElementById(id);
document.body.style.setProperty('--bg', meta.background);
$('title').textContent = meta.title;

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0);
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(28, 1, 0.1, 1e7);

const [W, H] = meta.size, T = meta.thickness;
const radius = Math.sqrt(W * W / 4 + H * H / 4 + T * T / 4);
let zoom = meta.view.zoom || 1;

const loader = new THREE.TextureLoader();
const tex = (src, nearest) => new Promise((ok, fail) => loader.load(src, t => {
  t.flipY = false;
  t.colorSpace = THREE.NoColorSpace;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  if (nearest) { t.magFilter = t.minFilter = THREE.NearestFilter; t.generateMipmaps = false; }
  else { t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.anisotropy = renderer.capabilities.getMaxAnisotropy(); }
  ok(t);
}, undefined, fail));

const vertex = `
varying vec3 vObj; varying vec3 vWorld; varying vec3 vNW; varying vec3 vNO;
void main() {
  vObj = position; vNO = normal;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  vNW = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const fragment = `
precision highp float; precision highp int;
uniform sampler2D uVis0, uVis1, uVis2, uAux, uPitch, uLut;
uniform int uLayers; uniform vec2 uLutN; uniform float uOffset, uNoise, uVivid;
uniform vec2 uSize; uniform float uThick; uniform mat3 uInv;
uniform vec3 uLDir[5]; uniform float uLRad[5]; uniform vec3 uLCol[5]; uniform float uLLen[5]; uniform float uIri;
uniform vec3 uTint[12]; uniform float uMetal[12]; uniform vec3 uSiTint; uniform vec4 uLook; // base, sheen, rainbow, tint
uniform vec3 uGloss; // gloss, matte, highlight size
uniform float uSatin; uniform float uPolyShare;
varying vec3 vObj; varying vec3 vWorld; varying vec3 vNW; varying vec3 vNO;

float sm(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
vec3 envSized(vec3 d, float rough, float size) {
  float up = d.y * 0.5 + 0.5;
  vec3 c = vec3(0.03 + 0.05 * up, 0.035 + 0.055 * up, 0.05 + 0.08 * up);
  for (int i = 0; i < 5; i++) {
    // Vertical strip softbox: angle to its nearest point.
    vec3 L = uLDir[i];
    vec3 ax = vec3(0.0, 1.0, 0.0) - L * L.y;
    ax = length(ax) > 1e-6 ? normalize(ax) : vec3(1.0, 0.0, 0.0);
    float t = clamp(atan(dot(d, ax), dot(d, L)), -uLLen[i], uLLen[i]);
    float ang = acos(clamp(dot(d, L * cos(t) + ax * sin(t)), -1.0, 1.0));
    float r = uLRad[i] * size + rough;
    c += uLCol[i] * sm(r * 1.25, r * 0.6, ang) * pow(uLRad[i] / r, 2.0);
  }
  return c;
}
vec3 env(vec3 d, float rough) { return envSized(d, rough, 1.0); }
float hash2(int x, int y) {
  uint h = uint(x) * 0x8da6b343u ^ uint(y) * 0xd8163841u;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  h ^= h >> 16;
  return float(h) / 4294967296.0 * 2.0 - 1.0;
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = p - i, u = f * f * (3.0 - 2.0 * f);
  int xi = int(i.x), yi = int(i.y);
  float a = hash2(xi, yi), b = hash2(xi + 1, yi), c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
  return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
}
float tnoise(vec2 q) {
  float s = 0.0, a = 1.0, f = 5.0;
  for (int o = 0; o < 4; o++) { s += a * vnoise(vec2(q.x * f + float(o) * 17.3, q.y * f - float(o) * 9.1)); a *= 0.5; f *= 2.1; }
  return uNoise * s / 1.875;
}
vec3 lut(int layer, float c, float off) {
  float u = (clamp(c, 0.0, 1.0) * (uLutN.x - 1.0) + 0.5) / uLutN.x;
  float oi = (clamp(off / uOffset, -1.0, 1.0) * 0.5 + 0.5) * (uLutN.y - 1.0);
  float v = (float(layer) * uLutN.y + oi + 0.5) / (uLutN.y * float(uLayers + 1));
  vec3 s = texture2D(uLut, vec2(u, v)).rgb;
  return s * s;
}
vec3 cie(float nm) {
  #define G(x, mu, s1, s2) exp(-0.5 * pow(((x) - (mu)) / ((x) < (mu) ? (s1) : (s2)), 2.0))
  return vec3(1.056 * G(nm, 599.8, 37.9, 31.0) + 0.362 * G(nm, 442.0, 16.0, 26.7) - 0.065 * G(nm, 501.1, 20.4, 26.2),
              0.821 * G(nm, 568.8, 46.9, 40.5) + 0.286 * G(nm, 530.9, 16.3, 31.1),
              1.217 * G(nm, 437.0, 11.8, 36.0) + 0.681 * G(nm, 459.0, 26.0, 13.8));
}
vec3 spectral(float nm) {
  vec3 c = cie(nm);
  vec3 rgb = vec3(3.2406 * c.x - 1.5372 * c.y - 0.4986 * c.z, -0.9689 * c.x + 1.8758 * c.y + 0.0415 * c.z, 0.0557 * c.x - 0.2040 * c.y + 1.0570 * c.z);
  return max(rgb, 0.0) * 0.55;
}
vec3 saturate3(vec3 c) { float l = dot(c, vec3(0.2126, 0.7152, 0.0722)); return max(l + (c - l) * uVivid, 0.0); }
vec3 shade(vec3 f, vec3 tint, float share) {
  f = saturate3(f);
  float l = dot(f, vec3(0.2126, 0.7152, 0.0722));
  return f * (1.0 - share) + tint * (0.2 + 1.3 * l) * share;
}
float pitchUm(float code) { code = floor(code * 255.0 + 0.5); return code < 0.5 ? 0.0 : 0.2 * pow(250.0, (code - 1.0) / 254.0); }
float diffuseOf(vec3 n) {
  float d = 0.0;
  for (int i = 0; i < 5; i++) d += max(dot(n, uLDir[i]), 0.0) * (uLCol[i].r + uLCol[i].g + uLCol[i].b) / 3.0;
  return d;
}

vec3 top(vec3 N, vec3 V, vec3 R, float cosv) {
  vec2 f = vec2((vObj.x + uSize.x * 0.5) / uSize.x, (uSize.y * 0.5 - vObj.y) / uSize.y);
  vec4 a = texture2D(uAux, f);
  vec4 pc = texture2D(uPitch, f);
  float edge = a.r * 255.0 / 127.0, pad = a.g, gx = a.b, gy = a.a;
  float off = (floor(pc.b * 255.0 + 0.5) - 128.0) / 127.0 * uOffset + tnoise(f);
  // As shot.rs: bare, shiny metal in its hue; everything else dark and glossy with a
  // slight rainbow and a faint matte sheen.
  vec4 v0 = texture2D(uVis0, f), v1 = texture2D(uVis1, f), v2 = texture2D(uVis2, f);
  // As iridescence() in shot.rs: a rainbow colour running through the spectrum with angle,
  // film clouds and position.
  float phase = 0.3 + 2.0 * (1.0 - cosv) + 2.0 * off + 0.6 * (f.x + 0.5 * f.y);
  vec3 iriS = 0.5 + 0.5 * cos(6.2831853 * (phase + vec3(0.0, 1.0 / 3.0, 2.0 / 3.0)));
  vec3 iri = iriS / (dot(iriS, vec3(0.2126, 0.7152, 0.0722)) + 0.05);
  vec3 dark = vec3(0.0), metalRgb = vec3(0.0); float used = 0.0, metal = 0.0;
  for (int i = 0; i < 12; i++) {
    if (i >= uLayers) break;
    float s = i < 4 ? v0[i] : i < 8 ? v1[i - 4] : v2[i - 8];
    if (s > 0.0) {
      if (uMetal[i] > 0.5) {
        metalRgb += s * ((0.45 + 0.5 * uTint[i]) * (1.0 - uIri) + iri * uIri);
        metal += s;
      } else dark += s * shade(lut(i, 1.0, off), uTint[i], uPolyShare);
      used += s;
    }
  }
  vec3 fs = saturate3(lut(uLayers, 1.0, off));
  dark += max(1.0 - used, 0.0) * uSiTint * (0.5 + 2.0 * dot(fs, vec3(0.2126, 0.7152, 0.0722)));
  float rest = max(1.0 - metal, 0.0);
  vec3 fi = lut(uLayers, cosv, off);
  float li = dot(fi, vec3(0.2126, 0.7152, 0.0722));
  fi = max(li + (fi - li) * uVivid * 1.4, 0.0);
  vec3 iris = fi / max(dot(fi, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
  float scatter = 1.0 - exp(-0.7 * edge);
  vec3 sharp = envSized(R, 0.02 + 0.08 * scatter, uGloss.z);
  vec3 broad = env(R, 0.6);
  float diffuse = (uLook.x + 0.06 * diffuseOf(N)) * (1.0 - 0.25 * scatter);
  float fresnel = 0.04 + 0.45 * pow(1.0 - cosv, 5.0);
  vec3 gloss = (sharp * fresnel * uGloss.x + broad * uGloss.y) * iris;
  vec3 satin = env(R, 0.35);
  vec3 c = dark * diffuse + rest * gloss + metalRgb * (sharp * uLook.y + satin * uSatin + 0.1 * diffuse) * (1.0 - 0.5 * scatter);
  if (pad > 0.0) c = c * (1.0 - pad) + pad * (0.82 * env(R, 0.18) + 0.24 * diffuse);
  float rainbow = uLook.z;
  if (gx > 0.01 || gy > 0.01) {
    vec3 vo = uInv * V;
    float px = pitchUm(pc.r), py = pitchUm(pc.g);
    for (int i = 0; i < 5; i++) {
      vec3 lo = uInv * uLDir[i];
      float ux = vo.x + lo.x, uy = vo.y + lo.y, w = uLRad[i] * 0.9 + 0.05;
      for (int k = 0; k < 2; k++) {
        float g = k == 0 ? gx : gy, p = k == 0 ? px : py, along = k == 0 ? ux : uy, across = k == 0 ? uy : ux;
        if (g < 0.01 || p <= 0.0) continue;
        float fall = exp(-pow(across / w, 2.0));
        if (fall < 1e-3) continue;
        for (int m = 1; m <= 3; m++) {
          float nm = p * abs(along) / float(m) * 1000.0;
          if (nm < 380.0 || nm > 720.0) continue;
          c += spectral(nm) * rainbow * g * fall / float(m) * (1.0 - pad) * uLCol[i];
        }
      }
    }
  }
  return c;
}

vec3 tone(vec3 x) { x = max(x, 0.0); return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
vec3 srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

void main() {
  vec3 N = normalize(vNW);
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 R = reflect(-V, N);
  float cosv = clamp(dot(N, V), 0.0, 1.0);
  vec3 c;
  if (vNO.z > 0.5) c = top(N, V, R, cosv);
  else if (vNO.z < -0.5) {
    // Ground back side with the arcs of the grinding wheel.
    float span = max(uSize.x, uSize.y);
    float arc = sin(length(vObj.xy + vec2(1.6, 1.1) * span) / (0.006 * span) * 6.2831853);
    vec3 e = env(R, 0.12 + 0.05 * arc);
    float fr = (0.30 + 0.7 * pow(1.0 - cosv, 5.0)) * (1.0 + 0.06 * arc);
    c = e * fr * 0.85 + (0.02 + 0.05 * diffuseOf(N)) * (1.0 + 0.35 * arc);
  } else {
    // Sawn edges: matte grey silicon.
    float grain = 1.0 + 0.08 * vnoise(vec2(vObj.x * 3.0 + vObj.y * 3.0, vObj.z * 40.0));
    c = (0.05 * diffuseOf(N) + 0.12 * env(R, 0.5)) * grain;
  }
  gl_FragColor = vec4(srgb(tone(c)), 1.0);
}`;

async function start() {
  const t = meta.textures;
  const vis = await Promise.all(t.vis.map(s => tex(s)));
  while (vis.length < 3) vis.push(vis[0]);
  const [aux, pitch, lut] = await Promise.all([tex(t.aux), tex(t.pitch, true), tex(t.lut)]);
  lut.minFilter = THREE.LinearFilter; lut.generateMipmaps = false;
  const L = meta.lights;
  const material = new THREE.ShaderMaterial({
    vertexShader: vertex, fragmentShader: fragment,
    uniforms: {
      uVis0: { value: vis[0] }, uVis1: { value: vis[1] }, uVis2: { value: vis[2] },
      uAux: { value: aux }, uPitch: { value: pitch }, uLut: { value: lut },
      uLayers: { value: meta.layers }, uLutN: { value: new THREE.Vector2(meta.lut[0], meta.lut[1]) },
      uOffset: { value: meta.offset }, uNoise: { value: meta.noise }, uVivid: { value: meta.view.vivid },
      uSize: { value: new THREE.Vector2(W, H) }, uThick: { value: T }, uInv: { value: new THREE.Matrix3() },
      uLDir: { value: L.map(l => new THREE.Vector3(l[0], l[1], l[2]).normalize()) },
      uLRad: { value: L.map(l => l[3]) },
      uLLen: { value: L.map(l => l[7]) },
      uIri: { value: meta.iridescence },
      uLCol: { value: L.map(l => new THREE.Vector3(l[4], l[5], l[6])) },
      uTint: { value: Array.from({ length: 12 }, (_, i) => new THREE.Vector3(...(meta.tints[i] || [0, 0, 0]))) },
      uMetal: { value: Array.from({ length: 12 }, (_, i) => meta.metal[i] ? 1 : 0) },
      uSiTint: { value: new THREE.Vector3(...meta.siliconTint) },
      uLook: { value: new THREE.Vector4(meta.look.base, meta.look.sheen, meta.look.rainbow, meta.look.tint) },
      uGloss: { value: new THREE.Vector3(meta.look.gloss, meta.look.matte, meta.look.highlight) },
      uSatin: { value: meta.look.satin },
      uPolyShare: { value: meta.look.polyShare },
    },
  });
  const geo = new THREE.BoxGeometry(W, H, T);
  geo.translate(0, 0, -T / 2);
  const die = new THREE.Mesh(geo, material);
  scene.add(die);

  const q = (axis, deg) => new THREE.Quaternion().setFromAxisAngle(axis, deg * Math.PI / 180);
  const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
  const pose = (spin, tilt, turn) => q(Y, turn).multiply(q(X, tilt)).multiply(q(Z, spin));
  // The die turns freely about the vertical. It tilts from lying back (-85 degrees) to
  // facing down (+60), never right over, slowing smoothly as it nears either end.
  const TILT = [-85, 60], SOFT = 25; // degrees; the soft zone before each end
  const tiltBy = (t, d) => {
    const room = d < 0 ? t - TILT[0] : TILT[1] - t;
    return t + d * Math.min(1, Math.max(room, 0) / SOFT);
  };
  const views = { hero: [meta.view.spin, meta.view.tilt, meta.view.turn], front: [0, 0, 0], back: [0, 0, 180] };
  let [pSpin, pTilt, pTurn] = views.hero;
  let target = null; // [spin, tilt, turn] being eased to
  const go = v => {
    const [s, t, u] = views[v];
    // The nearest way round.
    target = [s, t, pTurn + ((((u - pTurn) % 360) + 540) % 360 - 180)];
    vel = 0; extra = 0; spinning(false);
  };

  // Idle spin: slow with the front towards the viewer, fast round the back (as
  // idle_speed in shot.rs). A drag or flick takes over; after it the speed eases back.
  const S = meta.spinning, front = views.hero[2];
  const idle = turn => { const a = 0.5 - 0.5 * Math.cos((turn - front) * Math.PI / 180); return S.slow + (S.fast - S.slow) * a * a; };
  // vel is the drag speed; after a flick, extra is the speed above the idle curve, which
  // fades away.
  let spin = true, vel = 0, extra = 0; // degrees per second
  const spinning = on => { spin = on; $('spin').setAttribute('aria-pressed', on); };
  $('hero').onclick = () => go('hero');
  $('front').onclick = () => go('front');
  $('back').onclick = () => go('back');
  $('spin').onclick = () => spinning(!spin);
  const vivid = $('vivid');
  vivid.value = meta.view.vivid;
  vivid.oninput = () => { material.uniforms.uVivid.value = +vivid.value; };
  $('save').onclick = () => {
    const a = document.createElement('a');
    a.download = `${meta.title}.png`;
    a.href = renderer.domElement.toDataURL('image/png');
    a.click();
  };
  addEventListener('keydown', e => { if (e.code === 'Space') { e.preventDefault(); spinning(!spin); } });

  // Dragging sideways turns the die about the vertical; let go while moving and it keeps
  // spinning, slowing down over a few turns. Dragging up and down tilts it a little.
  const el = renderer.domElement;
  let last = null, lastT = 0;
  el.addEventListener('pointerdown', e => { last = [e.clientX, e.clientY]; lastT = performance.now(); el.setPointerCapture(e.pointerId); el.classList.add('drag'); target = null; vel = 0; });
  el.addEventListener('pointermove', e => {
    if (!last) return;
    const now = performance.now(), dt = Math.max(now - lastT, 1) / 1000;
    const d = [e.clientX - last[0], e.clientY - last[1]];
    last = [e.clientX, e.clientY]; lastT = now;
    pTurn += d[0] * 0.4;
    // Small steps, so the slowing near the ends is smooth even for fast drags.
    for (let i = 0; i < 4; i++) pTilt = tiltBy(pTilt, d[1] * 0.25 / 4);
    vel = vel * 0.6 + (d[0] * 0.4 / dt) * 0.4;
  });
  const up = () => {
    // Held still before letting go: no spin.
    if (performance.now() - lastT > 80) vel = 0;
    vel = Math.max(-1500, Math.min(1500, vel));
    extra = vel - (spin ? idle(pTurn) : 0);
    last = null; el.classList.remove('drag');
  };
  el.addEventListener('pointerup', up);
  el.addEventListener('pointercancel', up);
  el.addEventListener('dblclick', () => { go('hero'); zoom = meta.view.zoom || 1; });
  el.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.min(20, Math.max(0.3, zoom * Math.exp(-e.deltaY * 0.0015))); }, { passive: false });

  const resize = () => {
    const w = innerWidth, h = innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Fit the shorter side, as the PNG renderer does.
    camera.fov = w >= h ? 28 : 2 * Math.atan(Math.tan(14 * Math.PI / 180) / camera.aspect) * 180 / Math.PI;
    camera.updateProjectionMatrix();
  };
  addEventListener('resize', resize);
  resize();

  $('msg').remove();
  $('ui').hidden = false;
  $('hint').hidden = false;
  const inv = new THREE.Matrix3();
  let then = performance.now();
  const frame = () => {
    const now = performance.now(), dt = Math.min((now - then) / 1000, 0.05);
    then = now;
    if (target) {
      const k = 1 - Math.exp(-dt * 8);
      pSpin += (target[0] - pSpin) * k; pTilt += (target[1] - pTilt) * k; pTurn += (target[2] - pTurn) * k;
      if (Math.abs(target[0] - pSpin) + Math.abs(target[1] - pTilt) + Math.abs(target[2] - pTurn) < 0.01) { [pSpin, pTilt, pTurn] = target; target = null; }
    } else if (!last) {
      // The idle curve (or a stop with Turn off), plus what is left of a flick: light
      // damping, so a flick spins a few turns first.
      extra *= Math.exp(-dt * S.back);
      if (Math.abs(extra) < 0.5) extra = 0;
      pTurn += ((spin ? idle(pTurn) : 0) + extra) * dt;
    }
    die.quaternion.copy(pose(pSpin, pTilt, pTurn));
    camera.position.set(0, 0, radius / Math.sin(14 * Math.PI / 180) * 1.02 / zoom);
    camera.lookAt(0, 0, 0);
    die.updateMatrixWorld();
    inv.setFromMatrix4(die.matrixWorld).transpose();
    material.uniforms.uInv.value.copy(inv);
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  frame();
}

start().catch(e => { $('msg').textContent = 'Could not show the die: ' + e.message; console.error(e); });
