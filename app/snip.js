// Snippet picture: one draw function for the live preview and for the export.
// Everything is a pure function of the time `t`, so the saved video is exactly what the preview shows.
// The background runs as a GLSL shader (WebGL), the rest is Canvas 2D: both work the same on a website.
"use strict";

const SV_DEF = {
  aspect: "9:16", start: 0, length: 30, title: "", artist: "", cover: "",
  bg: "nebula", bg_image: "", c1: "#2b1a6b", c2: "#e0457b", bg_dark: 0.25, bg_blur: 40, bg_motion: 1,
  cover_shape: "rounded", cover_size: 1, cover_pulse: 0.6, cover_spin: false,
  spectrum: "bars", particles: true, accent: "#ffd166",
  lyr_style: "karaoke", lyr_font: "", lyr_size: 1, lyr_upper: false, lyr_color: "#ffffff", lyr_sung: "#ffffff",
  lyr_next: true, lyr_y: 0, title_show: true, sync_shift: 0.05, fps: 30, res: 1080, fade: true,
};
const SV = { an: null, anKey: null, imgs: {}, R: null, loop: false, exporting: false, cancel: false, fontKey: "", drag: null };
const svS = k => (SNIP.settings[k] !== undefined ? SNIP.settings[k] : SV_DEF[k]);

// ------------------------------------------------------------------ audio analysis
function svFFT(N) {
  const rev = new Uint32Array(N), cos = new Float32Array(N / 2), sin = new Float32Array(N / 2);
  const bits = Math.log2(N);
  for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
  for (let i = 0; i < N / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / N); sin[i] = Math.sin(2 * Math.PI * i / N); }
  return (re, im) => {
    for (let i = 0; i < N; i++) { const r = rev[i]; if (r > i) { const t = re[i]; re[i] = re[r]; re[r] = t; } }
    im.fill(0);
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1, step = N / size;
      for (let i = 0; i < N; i += size) {
        for (let j = 0, k = 0; j < half; j++, k += step) {
          const a = i + j, b = a + half;
          const tr = re[b] * cos[k] + im[b] * sin[k], ti = im[b] * cos[k] - re[b] * sin[k];
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    }
  };
}

const SV_RATE = 50, SV_BANDS = 32;   // analysis frames per second, spectrum bands
async function svAnalyze(path, onProgress) {
  const buf = await (await fetch(fileUrl(path))).arrayBuffer();
  const AC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const ab = await new AC(1, 2, 44100).decodeAudioData(buf);
  const sr = ab.sampleRate, n = ab.length;
  const mono = new Float32Array(n);
  for (let c = 0; c < ab.numberOfChannels; c++) { const d = ab.getChannelData(c); for (let i = 0; i < n; i++) mono[i] += d[i]; }
  if (ab.numberOfChannels > 1) for (let i = 0; i < n; i++) mono[i] /= ab.numberOfChannels;
  const N = 2048, hop = sr / SV_RATE, frames = Math.floor(n / hop);
  const fft = svFFT(N), re = new Float32Array(N), im = new Float32Array(N), win = new Float32Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1));
  const edges = [];
  for (let b = 0; b <= SV_BANDS; b++) edges.push(Math.max(1, Math.round(55 * Math.pow(9000 / 55, b / SV_BANDS) * N / sr)));
  for (let b = 1; b <= SV_BANDS; b++) if (edges[b] <= edges[b - 1]) edges[b] = edges[b - 1] + 1;
  const bass0 = Math.max(1, Math.round(40 * N / sr)), bass1 = Math.round(140 * N / sr);
  const bands = new Float32Array(frames * SV_BANDS), bass = new Float32Array(frames), level = new Float32Array(frames), peaks = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    const c = Math.round(f * hop), s0 = c - N / 2;
    let pk = 0, sq = 0;
    for (let i = 0; i < N; i++) { const j = s0 + i, v = j >= 0 && j < n ? mono[j] : 0; re[i] = v * win[i]; }
    const h0 = Math.max(0, c), h1 = Math.min(n, Math.round(c + hop));
    for (let j = h0; j < h1; j++) { const v = Math.abs(mono[j]); if (v > pk) pk = v; sq += v * v; }
    peaks[f] = pk; level[f] = Math.sqrt(sq / Math.max(1, h1 - h0));
    fft(re, im);
    let bs = 0;
    for (let k = bass0; k <= bass1; k++) bs += re[k] * re[k] + im[k] * im[k];
    bass[f] = Math.sqrt(bs / (bass1 - bass0 + 1));
    for (let b = 0; b < SV_BANDS; b++) {
      let s = 0;
      for (let k = edges[b]; k < edges[b + 1]; k++) s += re[k] * re[k] + im[k] * im[k];
      // tilt: highs carry less energy, lift them so the whole row moves
      bands[f * SV_BANDS + b] = Math.sqrt(s / (edges[b + 1] - edges[b])) * Math.pow(1.5, b / 6);
    }
    if (f % 600 === 0) { if (onProgress) onProgress(f / frames); await new Promise(r => setTimeout(r)); }
  }
  const pct = (arr, q) => { const s = Float32Array.from(arr).sort(); return s[Math.min(s.length - 1, Math.floor(s.length * q))] || 1e-9; };
  // bass: normalise, keep only what stands out, fast attack / slow release
  const bRef = pct(bass, 0.97), bMed = pct(bass, 0.5);
  let e = 0;
  for (let f = 0; f < frames; f++) {
    const v = Math.min(1.3, Math.max(0, (bass[f] - bMed * 0.9) / Math.max(1e-9, bRef - bMed * 0.9)));
    e = Math.max(v, e * 0.86); bass[f] = e;
  }
  const lRef = pct(level, 0.97);
  let le = 0;
  for (let f = 0; f < frames; f++) { const v = Math.min(1.2, level[f] / lRef); le += (v - le) * (v > le ? 0.5 : 0.12); level[f] = le; }
  const ref = pct(bands, 0.985);
  const prev = new Float32Array(SV_BANDS);
  for (let f = 0; f < frames; f++) for (let b = 0; b < SV_BANDS; b++) {
    const i = f * SV_BANDS + b;
    let v = Math.pow(Math.min(1.15, bands[i] / ref), 0.8);
    v = v > prev[b] ? prev[b] + (v - prev[b]) * 0.7 : prev[b] * 0.84;
    prev[b] = v; bands[i] = v;
  }
  const pk = pct(peaks, 0.995);
  for (let f = 0; f < frames; f++) peaks[f] = Math.min(1, peaks[f] / pk);
  return { frames, duration: n / sr, bands, bass, level, peaks };
}
function svAt(arr, t) {
  const an = SV.an; if (!an) return 0;
  const x = Math.max(0, Math.min(an.frames - 1.001, t * SV_RATE)), i = Math.floor(x), f = x - i;
  return arr[i] * (1 - f) + arr[i + 1] * f;
}
function svBand(b, t) {
  const an = SV.an; if (!an) return 0;
  const x = Math.max(0, Math.min(an.frames - 1.001, t * SV_RATE)), i = Math.floor(x), f = x - i;
  return an.bands[i * SV_BANDS + b] * (1 - f) + an.bands[(i + 1) * SV_BANDS + b] * f;
}

// ------------------------------------------------------------------ shader backgrounds
const SV_GLSL_HEAD = `
precision highp float;
uniform vec2 u_res; uniform float u_t, u_bass, u_level, u_motion; uniform vec3 u_c1, u_c2;
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
float fbm(vec2 p){ float v = 0., a = .5; for(int i=0;i<5;i++){ v += a*noise(p); p = p*2.03 + vec2(17.3, 9.1); a *= .5; } return v; }
vec3 finish(vec3 c){ c += (hash(gl_FragCoord.xy + fract(u_t)*91.7) - .5) / 110.; return clamp(c, 0., 1.); }
`;
const SV_SHADERS = {
  nebula: `void main(){
    vec2 uv = (gl_FragCoord.xy - .5*u_res) / min(u_res.x, u_res.y);
    float t = u_t * .05 * u_motion;
    vec2 q = vec2(fbm(uv*1.3 + vec2(0., t)), fbm(uv*1.3 + vec2(5.2, -t*1.3)));
    vec2 r = vec2(fbm(uv*1.3 + 3.*q + vec2(1.7, 9.2) + t*.7), fbm(uv*1.3 + 3.*q + vec2(8.3, 2.8) - t*.5));
    float f = fbm(uv*1.3 + 3.5*r);
    vec3 col = mix(u_c1*.12, u_c1, smoothstep(.15, .85, f));
    col = mix(col, u_c2, smoothstep(.45, 1.05, length(q)) * .85);
    col += u_c2 * pow(r.x, 3.) * (.5 + 1.1*u_bass);
    col += vec3(1.) * pow(f, 6.) * .5 * (.4 + u_level);
    float st = pow(hash(floor(gl_FragCoord.xy / max(1., u_res.y/540.))), 220.) * (1. - smoothstep(.3, .7, f));
    col += st * (.6 + .4*sin(u_t*2. + hash(gl_FragCoord.xy)*40.));
    gl_FragColor = vec4(finish(col), 1.); }`,
  aurora: `void main(){
    vec2 uv = gl_FragCoord.xy / u_res; float asp = u_res.x / u_res.y; float t = u_t * .12 * u_motion;
    vec3 col = mix(vec3(.01, .015, .04), u_c1*.22, pow(1. - uv.y, 1.5));
    for(int i=0;i<4;i++){ float fi = float(i);
      float x = uv.x * asp * (1. + fi*.35) + fi*3.7;
      float y0 = .30 + fi*.13 + (fbm(vec2(x*1.1 + t*(.6 + fi*.25), t*.4 + fi*2.)) - .5) * .42;
      float d = uv.y - y0;
      float a = d > 0. ? exp(-d * (4.5 + fi)) : exp(d * 34.);
      float rays = .55 + .45*noise(vec2(x*22. + t*3., fi*5. + t));
      col += mix(u_c1, u_c2, fi/3.) * a * rays * (.34 + .5*u_bass + .2*u_level);
    }
    float st = pow(hash(floor(gl_FragCoord.xy / max(1., u_res.y/540.))), 260.);
    col += st * .7;
    gl_FragColor = vec4(finish(col), 1.); }`,
  liquid: `void main(){
    vec2 uv = (gl_FragCoord.xy - .5*u_res) / min(u_res.x, u_res.y);
    float t = u_t * .22 * u_motion;
    vec2 p = uv * 2.6;
    for(int i=1;i<6;i++){ float fi = float(i);
      p.x += .62/fi * sin(fi*p.y*1.25 + t + .33*fi) + .4;
      p.y += .62/fi * cos(fi*p.x*1.05 + t*1.15 + .27*fi) - .4; }
    float v = .5 + .5*sin(p.x + p.y);
    float w = .5 + .5*sin(p.x*.6 - p.y*.8 + 1.7);
    vec3 col = mix(u_c1, u_c2, smoothstep(.1, .9, v));
    col *= .45 + .55*w;
    col += vec3(1.) * pow(v*w, 5.) * (.25 + .6*u_bass);
    gl_FragColor = vec4(finish(col), 1.); }`,
  grid: `void main(){
    vec2 uv = (gl_FragCoord.xy - .5*u_res) / u_res.y; float hz = -.06; vec3 col;
    vec2 sc = vec2(0., hz + .17); float d = length(uv - sc);
    if (uv.y < hz) {
      float z = .22 / (hz - uv.y); float x = uv.x * z * 2.2; float gz = z + u_t * .9 * u_motion;
      float w = .018 + .02*z;
      float lx = 1. - smoothstep(0., w, abs(fract(x - .5) - .5));
      float lz = 1. - smoothstep(0., w*1.3, abs(fract(gz - .5) - .5));
      float fade = exp(-z * .11);
      col = u_c1 * .10 + u_c2 * max(lx, lz) * fade * (.75 + .9*u_bass);
      col += u_c2 * .35 * exp(-(hz - uv.y) * 9.);
    } else {
      col = mix(u_c1 * .55, vec3(.015, .01, .04), smoothstep(hz, .55, uv.y));
      float sun = smoothstep(.205, .2, d);
      float stripe = smoothstep(.45, .55, fract((uv.y - hz) * 30. - u_t*.15*u_motion));
      float cut = uv.y < sc.y ? stripe : 1.;
      vec3 sunCol = mix(u_c2, vec3(1., .85, .45), smoothstep(hz, hz + .36, uv.y));
      col = mix(col, sunCol, sun * cut);
      col += u_c2 * exp(-d * 5.5) * (.35 + .35*u_bass);
      float st = pow(hash(floor(gl_FragCoord.xy / max(1., u_res.y/540.))), 240.) * smoothstep(.1, .4, uv.y);
      col += st * .8;
    }
    gl_FragColor = vec4(finish(col), 1.); }`,
  gradient: `void main(){
    vec2 uv = gl_FragCoord.xy / u_res; float t = u_t * .1 * u_motion;
    float n = fbm(uv * 1.6 + vec2(t, -t*.7));
    float m = fbm(uv * 2.4 + vec2(-t*.6, t) + 4.);
    float k = smoothstep(.0, 1., uv.y * .75 + (n - .5) * .9 + .12);
    vec3 col = mix(u_c2, u_c1, k);
    col = mix(col, col * 1.5 + .05, smoothstep(.55, .9, m) * (.25 + .5*u_bass));
    gl_FragColor = vec4(finish(col), 1.); }`,
};
function svGL() {
  if (SV.gl !== undefined) return SV.gl;
  const cv = document.createElement("canvas");
  const gl = cv.getContext("webgl", { preserveDrawingBuffer: true, antialias: false, alpha: false });
  if (!gl) { SV.gl = null; return null; }
  const vb = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  SV.gl = { cv, gl, progs: {} };
  return SV.gl;
}
function svProgram(name) {
  const G = svGL(); if (!G) return null;
  if (G.progs[name] !== undefined) return G.progs[name];
  const gl = G.gl, mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { console.error("shader", name, gl.getShaderInfoLog(s)); return null; } return s; };
  const vs = mk(gl.VERTEX_SHADER, "attribute vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }");
  const fs = mk(gl.FRAGMENT_SHADER, SV_GLSL_HEAD + SV_SHADERS[name]);
  if (!vs || !fs) return (G.progs[name] = null);
  const pr = gl.createProgram();
  gl.attachShader(pr, vs); gl.attachShader(pr, fs); gl.bindAttribLocation(pr, 0, "p"); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) { console.error("link", name, gl.getProgramInfoLog(pr)); return (G.progs[name] = null); }
  const u = {};
  for (const k of ["u_res", "u_t", "u_bass", "u_level", "u_motion", "u_c1", "u_c2"]) u[k] = gl.getUniformLocation(pr, k);
  return (G.progs[name] = { pr, u });
}
const svRGB = h => { const m = /^#?([0-9a-f]{6})$/i.exec(h || ""); const v = m ? parseInt(m[1], 16) : 0x808080; return [(v >> 16) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255]; };
const svRGBA = (h, a) => { const c = svRGB(h); return `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${a})`; };
function svShaderBg(ctx, W, H, t, name, bass, level) {
  const G = svGL(), P = svProgram(name);
  if (!G || !P) return false;
  const gl = G.gl, gw = Math.max(2, Math.round(W / 2)), gh = Math.max(2, Math.round(H / 2));
  if (G.cv.width !== gw || G.cv.height !== gh) { G.cv.width = gw; G.cv.height = gh; }
  gl.viewport(0, 0, gw, gh);
  gl.useProgram(P.pr);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.uniform2f(P.u.u_res, gw, gh); gl.uniform1f(P.u.u_t, t); gl.uniform1f(P.u.u_bass, bass); gl.uniform1f(P.u.u_level, level);
  gl.uniform1f(P.u.u_motion, svS("bg_motion"));
  gl.uniform3fv(P.u.u_c1, svRGB(svS("c1"))); gl.uniform3fv(P.u.u_c2, svRGB(svS("c2")));
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(G.cv, 0, 0, W, H);
  return true;
}

// ------------------------------------------------------------------ resources
function svImage(path) {
  if (!path) return null;
  let e = SV.imgs[path];
  if (!e) {
    e = SV.imgs[path] = { img: new Image(), ok: false };
    e.img.onload = () => { e.ok = true; SV.cache = {}; svRedraw(); svOnImage(path); };
    e.img.src = fileUrl(path);
  }
  return e.ok ? e.img : null;
}
SV.cache = {};
function svCached(key, make) { let c = SV.cache[key]; if (!c) c = SV.cache[key] = make(); return c; }
function svCanvas(w, h) { const c = document.createElement("canvas"); c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h)); return c; }
function svBlurred(img, W, H, blur, key) {
  // a small blurred copy that fills the frame; drawn scaled up every frame
  const bw = Math.round(W / 3), bh = Math.round(H / 3);
  return svCached(`blur|${key}|${bw}x${bh}|${blur}`, () => {
    const c = svCanvas(bw, bh), x = c.getContext("2d");
    const pad = 1.12, s = Math.max(bw * pad / img.naturalWidth, bh * pad / img.naturalHeight);
    const dw = img.naturalWidth * s, dh = img.naturalHeight * s;
    x.filter = blur > 0 ? `blur(${(blur * Math.min(bw, bh) / 1080).toFixed(2)}px)` : "none";
    x.drawImage(img, (bw - dw) / 2, (bh - dh) / 2, dw, dh);
    return c;
  });
}
function svSprite() {
  return svCached("dot", () => { const c = svCanvas(64, 64), x = c.getContext("2d"), g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.35, "rgba(255,255,255,.45)"); g.addColorStop(1, "rgba(255,255,255,0)");
    x.fillStyle = g; x.fillRect(0, 0, 64, 64); return c; });
}
function svVignette(W, H) {
  return svCached(`vig|${W}x${H}`, () => { const c = svCanvas(W / 2, H / 2), x = c.getContext("2d"), w = c.width, h = c.height;
    const g = x.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.3, w / 2, h / 2, Math.hypot(w, h) * 0.6);
    g.addColorStop(0, "rgba(0,0,0,0)"); g.addColorStop(1, "rgba(0,0,0,.62)"); x.fillStyle = g; x.fillRect(0, 0, w, h); return c; });
}
function svRand(i, k) { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); }

// ------------------------------------------------------------------ fonts
function svFamily() { return svS("lyr_font") ? "SnipFont, 'Segoe UI', sans-serif" : "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"; }
async function svLoadFont() {
  const p = svS("lyr_font");
  if (SV.fontKey === p) return;
  SV.fontKey = p;
  if (SV.fontFace) { try { document.fonts.delete(SV.fontFace); } catch (e) {} SV.fontFace = null; }
  if (p) {
    try {
      const ff = new FontFace("SnipFont", `url("${fileUrl(p)}")`);
      await ff.load(); document.fonts.add(ff); SV.fontFace = ff;
    } catch (e) { console.warn("font", e); }
  }
  SV.cache = {}; svRedraw();
}

// ------------------------------------------------------------------ lyrics layout
function svLineWindow(L, i) {
  // [appear, disappear] of a line: shortly before its first word, until the next line needs the place
  const ws = L[i].words, s = ws[0].s, e = ws[ws.length - 1].e;
  const prevE = i > 0 ? L[i - 1].words[L[i - 1].words.length - 1].e : -10;
  const tin = Math.max(s - 0.35, Math.min(s, prevE + 0.05));
  let tout = e + 0.9;
  if (i + 1 < L.length) {
    const ns = L[i + 1].words[0].s;
    tout = Math.min(tout, Math.max(ns - 0.35, Math.min(ns, e + 0.05)));
  }
  return [tin, Math.max(tout, s + 0.1)];
}
function svActiveLine(L, t) {
  let lo = 0, hi = L.length - 1, i = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (svLineWindow(L, m)[0] <= t) { i = m; lo = m + 1; } else hi = m - 1; }
  if (i < 0) return null;
  const [tin, tout] = svLineWindow(L, i);
  if (t >= tout) return null;
  return { i, a: Math.min(1, (t - tin) / 0.14 + 0.05, (tout - t) / 0.1 + 0.05) };
}
function svWrap(ctx, words, maxW, upper) {
  const sp = ctx.measureText(" ").width, rows = [];
  let row = { words: [], w: 0 };
  words.forEach((w, k) => {
    const text = upper ? w.w.toUpperCase() : w.w, wd = ctx.measureText(text).width;
    const glue = /^[-–—]/.test(w.w) && row.words.length;         // "-то" sticks to the previous word
    const add = (row.words.length && !glue ? sp : 0) + wd;
    if (row.words.length && !glue && row.w + add > maxW) { rows.push(row); row = { words: [], w: 0 }; }
    const x = row.words.length ? row.w + (glue ? 0 : sp) : 0;
    row.words.push({ k, text, x, wd });
    row.w = x + wd;
  });
  if (row.words.length) rows.push(row);
  return rows;
}
function svFitFont(ctx, words, maxW, size, weight, upper, maxRows) {
  // shrink until the longest word fits and the line takes at most maxRows rows
  let rows;
  for (let n = 0; n < 8; n++) {
    ctx.font = `${weight} ${size.toFixed(1)}px ${svFamily()}`;
    rows = svWrap(ctx, words, maxW, upper);
    if (rows.length <= maxRows && rows.every(r => r.w <= maxW + 1)) break;
    size *= 0.9;
  }
  return { rows, size };
}
function svDrawLyricLine(ctx, line, tt, cx, cy, maxW, size, alpha, mode, u) {
  const upper = svS("lyr_upper"), ws = line.words;
  const fit = svFitFont(ctx, ws, maxW, size, 800, upper, mode === "next" ? 2 : 4);
  const rows = fit.rows, fs = fit.size, lh = fs * 1.22;
  const top = cy - (rows.length * lh) / 2 + lh / 2;
  const cNorm = svS("lyr_color"), cSung = svS("lyr_sung"), style = svS("lyr_style");
  ctx.textBaseline = "middle"; ctx.textAlign = "left";
  ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 14 * u; ctx.shadowOffsetY = 2 * u;
  rows.forEach((row, ri) => {
    const y = top + ri * lh, x0 = cx - row.w / 2;
    for (const rw of row.words) {
      const w = ws[rw.k], x = x0 + rw.x;
      if (mode === "next") { ctx.fillStyle = svRGBA(cNorm, 0.34 * alpha); ctx.fillText(rw.text, x, y); continue; }
      if (style === "pop") {
        const a = Math.max(0, Math.min(1, (tt - w.s) / 0.13));
        if (a <= 0) continue;
        const k = 1 + 0.22 * Math.sin(a * Math.PI) * (1 - a * 0.5);
        ctx.save();
        ctx.translate(x + rw.wd / 2, y); ctx.scale(k, k);
        ctx.fillStyle = svRGBA(tt < w.e ? svS("accent") : cSung, alpha * a);
        ctx.fillText(rw.text, -rw.wd / 2, 0);
        ctx.restore();
        continue;
      }
      const frac = tt >= w.e ? 1 : tt <= w.s ? 0 : (tt - w.s) / Math.max(0.05, w.e - w.s);
      if (frac < 1) { ctx.fillStyle = svRGBA(cNorm, 0.42 * alpha); ctx.fillText(rw.text, x, y); }
      if (frac > 0) {
        ctx.save();
        if (frac < 1) { ctx.beginPath(); ctx.rect(x - 2 * u, y - lh / 2, rw.wd * frac + 2 * u, lh); ctx.clip(); }
        ctx.fillStyle = svRGBA(frac < 1 ? svS("accent") : cSung, alpha);
        ctx.fillText(rw.text, x, y);
        ctx.restore();
      }
    }
  });
  ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
  return rows.length * lh;
}

// ------------------------------------------------------------------ the frame
function svSize(aspect, short) {
  const even = v => Math.round(v / 2) * 2;
  if (aspect === "1:1") return [short, short];
  if (aspect === "16:9") return [even(short * 16 / 9), short];
  return [short, even(short * 16 / 9)];
}
function svRoundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function svDraw(ctx, W, H, t, frag) {
  const aspect = svS("aspect"), u = Math.min(W, H) / 1080;
  const bass = svAt(SV.an ? SV.an.bass : null, t) || 0, level = svAt(SV.an ? SV.an.level : null, t) || 0;
  const accent = svS("accent");
  ctx.save();
  ctx.globalAlpha = 1; ctx.globalCompositeOperation = "source-over";
  // ---- background
  const bg = svS("bg");
  const coverImg = svImage(svS("cover"));
  let done = false;
  if (bg === "cover" || bg === "image") {
    const img = bg === "cover" ? coverImg : svImage(svS("bg_image"));
    if (img) {
      const b = svBlurred(img, W, H, svS("bg_blur"), bg === "cover" ? svS("cover") : svS("bg_image"));
      const m = svS("bg_motion"), z = 1.06 + 0.035 * Math.sin(t * 0.21 * m) + 0.03 * bass * m;
      const dx = Math.sin(t * 0.13 * m) * 0.012 * W, dy = Math.cos(t * 0.17 * m) * 0.012 * H;
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(b, W / 2 - W * z / 2 + dx, H / 2 - H * z / 2 + dy, W * z, H * z);
      done = true;
    }
  } else if (SV_SHADERS[bg]) done = svShaderBg(ctx, W, H, t, bg, bass, level);
  if (!done) {
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, svS("c1")); g.addColorStop(1, svS("c2"));
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  }
  const dark = svS("bg_dark");
  if (dark > 0) { ctx.fillStyle = `rgba(0,0,0,${dark})`; ctx.fillRect(0, 0, W, H); }
  // ---- particles
  if (svS("particles")) {
    const sp = svSprite();
    ctx.globalCompositeOperation = "lighter";
    for (let i = 0; i < 46; i++) {
      const sx = svRand(i, 1), sy = svRand(i, 2), spd = 0.012 + svRand(i, 3) * 0.03, sz = (5 + svRand(i, 4) * 22) * u * (1 + 0.5 * bass);
      const y = ((sy - t * spd) % 1 + 1) % 1, x = sx + Math.sin(t * (0.2 + svRand(i, 5) * 0.4) + i) * 0.025;
      const tw = 0.5 + 0.5 * Math.sin(t * (0.8 + svRand(i, 6) * 1.5) + i * 3.1);
      ctx.globalAlpha = (0.10 + 0.32 * svRand(i, 7)) * (0.45 + 0.55 * tw) * Math.min(1, y * 6, (1 - y) * 6);
      ctx.drawImage(sp, x * W - sz, y * H - sz, sz * 2, sz * 2);
    }
    ctx.globalCompositeOperation = "source-over"; ctx.globalAlpha = 1;
  }
  ctx.drawImage(svVignette(W, H), 0, 0, W, H);

  // ---- layout
  let cx, cy, cs, lx, ly, lw, lsize, titleY, titleW;
  const csz = svS("cover_size");
  if (aspect === "16:9") { cs = 0.5 * H * csz; cx = W * 0.25; cy = H * 0.455; lx = W * 0.69; ly = H * 0.5; lw = W * 0.52; lsize = 74 * u; titleW = W * 0.42; }
  else if (aspect === "1:1") { cs = 0.37 * W * csz; cx = W / 2; cy = H * 0.255; lx = W / 2; ly = H * 0.8; lw = W * 0.88; lsize = 62 * u; titleW = W * 0.86; }
  else { cs = 0.6 * W * csz; cx = W / 2; cy = H * 0.305; lx = W / 2; ly = H * 0.72; lw = W * 0.88; lsize = 78 * u; titleW = W * 0.86; }
  lsize *= svS("lyr_size");
  const shape = svS("cover_shape"), spec = svS("spectrum");
  const pulse = 1 + 0.07 * svS("cover_pulse") * bass;
  const half = cs / 2;

  // ---- spectrum ring (behind the cover)
  if (spec === "ring" && SV.an) {
    const n = 96, r0 = (shape === "circle" ? half * pulse : half * 1.36) + 12 * u, maxL = cs * 0.2;
    ctx.lineCap = "round"; ctx.lineWidth = Math.max(2, 5 * u * csz);
    ctx.strokeStyle = svRGBA(accent, 0.92);
    ctx.shadowColor = svRGBA(accent, 0.7); ctx.shadowBlur = 16 * u;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const m = i < n / 2 ? i : n - 1 - i;                           // mirrored left/right
      const v = svBand(Math.min(SV_BANDS - 1, Math.round(m / (n / 2 - 1) * (SV_BANDS - 5))), t);
      const a = -Math.PI / 2 + (i + 0.5) / n * Math.PI * 2, l = 3 * u + v * maxL;
      ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
      ctx.lineTo(cx + Math.cos(a) * (r0 + l), cy + Math.sin(a) * (r0 + l));
    }
    ctx.stroke();
    ctx.shadowColor = "transparent"; ctx.shadowBlur = 0;
  }

  // ---- cover
  ctx.save();
  ctx.translate(cx, cy); ctx.scale(pulse, pulse);
  const rad = shape === "circle" ? half : shape === "rounded" ? cs * 0.075 : 0;
  ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 60 * u; ctx.shadowOffsetY = 22 * u;
  ctx.fillStyle = "#15171d";
  svRoundRect(ctx, -half, -half, cs, cs, rad); ctx.fill();
  ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
  ctx.save();
  svRoundRect(ctx, -half, -half, cs, cs, rad); ctx.clip();
  if (shape === "circle" && svS("cover_spin")) ctx.rotate(t * Math.PI * 2 * 8 / 60);
  if (coverImg) {
    const s = Math.max(cs / coverImg.naturalWidth, cs / coverImg.naturalHeight), dw = coverImg.naturalWidth * s, dh = coverImg.naturalHeight * s;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(coverImg, -dw / 2, -dh / 2, dw, dh);
  } else {
    const g = ctx.createLinearGradient(-half, -half, half, half);
    g.addColorStop(0, svS("c2")); g.addColorStop(1, svS("c1"));
    ctx.fillStyle = g; ctx.fillRect(-half, -half, cs, cs);
    ctx.fillStyle = "rgba(255,255,255,.85)"; ctx.font = `700 ${cs * 0.42}px 'Segoe UI Symbol', 'Segoe UI', sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("♪", 0, cs * 0.02);
  }
  ctx.restore();
  if (shape === "circle" && svS("cover_spin")) {                      // the hole of a record
    ctx.fillStyle = "rgba(10,10,12,.9)"; ctx.beginPath(); ctx.arc(0, 0, cs * 0.035, 0, 7); ctx.fill();
  }
  ctx.lineWidth = Math.max(1, 2 * u); ctx.strokeStyle = "rgba(255,255,255,.14)";
  svRoundRect(ctx, -half, -half, cs, cs, rad); ctx.stroke();
  ctx.restore();

  // ---- title, artist, bars
  let yb = cy + half * (spec === "ring" ? 1.36 + (shape === "circle" ? 0 : 0.06) : 1.0) + (spec === "ring" ? cs * 0.2 * 0.55 : 0) + 58 * u;
  if (svS("title_show")) {
    const title = svS("title"), artist = svS("artist");
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 12 * u; ctx.shadowOffsetY = 2 * u;
    if (title) {
      let fs = 50 * u;
      ctx.font = `800 ${fs}px ${svFamily()}`;
      const tw = ctx.measureText(title).width;
      if (tw > titleW) { fs *= titleW / tw; ctx.font = `800 ${fs}px ${svFamily()}`; }
      ctx.fillStyle = "#fff"; ctx.fillText(title, cx, yb);
      yb += 52 * u;
    }
    if (artist) {
      let fs = 34 * u;
      ctx.font = `500 ${fs}px ${svFamily()}`;
      const tw = ctx.measureText(artist).width;
      if (tw > titleW) { fs *= titleW / tw; ctx.font = `500 ${fs}px ${svFamily()}`; }
      ctx.fillStyle = "rgba(255,255,255,.72)"; ctx.fillText(artist, cx, yb);
      yb += 46 * u;
    }
    ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
  }
  if (spec === "bars" && SV.an) {
    const n = 44, bw = Math.min(cs, titleW) / n, maxH = 86 * u, y0 = yb + maxH * 0.5 + 4 * u;
    yb = y0 + maxH * 0.5;
    ctx.fillStyle = svRGBA(accent, 0.95);
    ctx.shadowColor = svRGBA(accent, 0.6); ctx.shadowBlur = 12 * u;
    for (let i = 0; i < n; i++) {
      const m = i < n / 2 ? n / 2 - 1 - i : i - n / 2;                // lows in the middle
      const v = svBand(Math.min(SV_BANDS - 1, Math.round(m / (n / 2 - 1) * (SV_BANDS - 6))), t);
      const h = Math.max(4 * u, v * maxH), x = cx - n * bw / 2 + i * bw + bw * 0.22, w = bw * 0.56;
      svRoundRect(ctx, x, y0 - h / 2, w, h, Math.min(w / 2, h / 2)); ctx.fill();
    }
    ctx.shadowColor = "transparent"; ctx.shadowBlur = 0;
  }

  // ---- lyrics: below everything under the cover (the vertical formats), then the user's shift
  if (aspect !== "16:9") ly = Math.min(H - lsize * 2.2, Math.max(ly, yb + lsize * 1.9));
  ly += svS("lyr_y") * H * 0.3;
  const L = SNIP.lyrics && SNIP.lyrics.lines;
  if (L && L.length) {
    const tt = t - svS("sync_shift");
    const act = svActiveLine(L, tt);
    if (act) {
      const slide = (1 - Math.min(1, act.a)) * 18 * u;
      const hgt = svDrawLyricLine(ctx, L[act.i], tt, lx, ly + slide, lw, lsize, act.a, "cur", u);
      if (svS("lyr_next") && act.i + 1 < L.length) {
        const nx = L[act.i + 1], gap = nx.words[0].s - L[act.i].words[L[act.i].words.length - 1].e;
        if (gap < 5) svDrawLyricLine(ctx, nx, tt, lx, ly + hgt / 2 + lsize * 0.62 + 18 * u, lw, lsize * 0.58, act.a, "next", u);
      }
    } else if (svS("lyr_next")) {
      // nothing is sung now: show the coming line dimly a little in advance
      const ni = L.findIndex(l => l.words[0].s > tt);
      if (ni >= 0 && L[ni].words[0].s - tt < 2.2) {
        const a = Math.min(1, (2.2 - (L[ni].words[0].s - tt)) / 0.5);
        svDrawLyricLine(ctx, L[ni], tt, lx, ly, lw, lsize, a, "next", u);
      }
    }
  }
  // ---- fade in / out of the piece
  if (frag && svS("fade")) {
    const f = 0.35, a = Math.min((t - frag.start) / f, (frag.start + frag.length - t) / f);
    if (a < 1) { ctx.fillStyle = `rgba(0,0,0,${Math.max(0, Math.min(1, 1 - a))})`; ctx.fillRect(0, 0, W, H); }
  }
  ctx.restore();
}

// ------------------------------------------------------------------ preview
function svPreviewCanvas() { return document.getElementById("svCanvas"); }
function svResizePreview() {
  const cv = svPreviewCanvas(); if (!cv) return;
  const [w, h] = svSize(svS("aspect"), 540);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  document.getElementById("tabSnip").style.setProperty("--ar", (w / h).toFixed(4));
}
function svRedraw() { SV.dirty = true; }
function svFrag() { return { start: +svS("start") || 0, length: +svS("length") || 30 }; }
function svLoop() {
  const tab = document.getElementById("tabSnip");
  if (tab && !tab.hidden && !SV.exporting) {
    const a = document.getElementById("snipAudio"), t = a.currentTime || 0, fr = svFrag();
    if (SV.loop && !a.paused && (t >= fr.start + fr.length || t < fr.start - 0.3)) { a.currentTime = fr.start; }
    if (!a.paused || SV.dirty || SV.lastT !== t) {
      SV.dirty = false; SV.lastT = t;
      const cv = svPreviewCanvas();
      if (cv) {
        const inFrag = t >= fr.start && t <= fr.start + fr.length;
        try { svDraw(cv.getContext("2d"), cv.width, cv.height, t, SV.loop && inFrag ? fr : null); } catch (e) { console.error(e); }
      }
      svDrawTimeline();
    }
  }
  requestAnimationFrame(svLoop);
}

// ------------------------------------------------------------------ timeline (piece selection)
function svDrawTimeline() {
  const cv = document.getElementById("svTL"); if (!cv) return;
  const dpr = window.devicePixelRatio || 1, cw = cv.clientWidth, ch = cv.clientHeight;
  if (!cw) return;
  if (cv.width !== Math.round(cw * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
  const x = cv.getContext("2d"), W = cv.width, H = cv.height, dur = SNIP.duration || (SV.an && SV.an.duration) || 0;
  x.clearRect(0, 0, W, H);
  x.fillStyle = "#12151b"; x.fillRect(0, 0, W, H);
  if (!dur) return;
  const fr = svFrag(), X = t => t / dur * W;
  if (SV.an) {
    const pk = SV.an.peaks, n = SV.an.frames;
    for (let px = 0; px < W; px++) {
      const i0 = Math.floor(px / W * n), i1 = Math.max(i0 + 1, Math.floor((px + 1) / W * n));
      let m = 0; for (let i = i0; i < i1 && i < n; i++) if (pk[i] > m) m = pk[i];
      const tt = px / W * dur, inside = tt >= fr.start && tt <= fr.start + fr.length;
      x.fillStyle = inside ? "#6fb6ff" : "#3a4254";
      const h = Math.max(1, m * (H - 18 * dpr));
      x.fillRect(px, (H - 8 * dpr) / 2 - h / 2, 1, h);
    }
  }
  const L = SNIP.lyrics && SNIP.lyrics.lines;
  if (L) { x.fillStyle = "#8a92a6"; for (const l of L) x.fillRect(X(l.words[0].s), H - 7 * dpr, Math.max(1, X(l.words[l.words.length - 1].e) - X(l.words[0].s)), 3 * dpr); }
  const x0 = X(fr.start), x1 = X(fr.start + fr.length);
  x.fillStyle = "rgba(61,155,255,.16)"; x.fillRect(x0, 0, x1 - x0, H);
  x.fillStyle = "#3d9bff"; x.fillRect(x0 - 1.5 * dpr, 0, 3 * dpr, H); x.fillRect(x1 - 1.5 * dpr, 0, 3 * dpr, H);
  const a = document.getElementById("snipAudio");
  x.fillStyle = "#fff"; x.fillRect(X(a.currentTime || 0) - dpr, 0, 2 * dpr, H);
}
function svSetFrag(start, length, save) {
  const dur = SNIP.duration || 0;
  length = Math.max(3, Math.min(180, length));
  if (dur) { length = Math.min(length, dur); start = Math.max(0, Math.min(dur - length, start)); }
  SNIP.settings.start = +start.toFixed(2); SNIP.settings.length = +length.toFixed(2);
  svRenderControls(); svRedraw();
  if (save !== false) svSave();
}
function svTimelineEvents() {
  const cv = document.getElementById("svTL");
  const T = e => { const r = cv.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (SNIP.duration || 0); };
  const hit = e => {
    const r = cv.getBoundingClientRect(), dur = SNIP.duration || 1, fr = svFrag(), px = e.clientX - r.left;
    const x0 = fr.start / dur * r.width, x1 = (fr.start + fr.length) / dur * r.width;
    if (Math.abs(px - x0) < 7) return "l"; if (Math.abs(px - x1) < 7) return "r";
    if (px > x0 && px < x1) return "m"; return "";
  };
  cv.addEventListener("mousemove", e => { if (!SV.drag) { const h = hit(e); cv.style.cursor = h === "m" ? "grab" : h ? "ew-resize" : "pointer"; } });
  cv.addEventListener("mousedown", e => {
    if (!SNIP.duration) return;
    const h = hit(e), fr = svFrag();
    SV.drag = { h, t0: T(e), start: fr.start, length: fr.length, moved: false };
    e.preventDefault();
  });
  window.addEventListener("mousemove", e => {
    const d = SV.drag; if (!d) return;
    const t = T(e), dt = t - d.t0;
    if (Math.abs(dt) > 0.05) d.moved = true;
    if (d.h === "m") svSetFrag(d.start + dt, d.length, false);
    else if (d.h === "l") { const s = Math.min(d.start + d.length - 3, Math.max(0, d.start + dt)); svSetFrag(s, d.start + d.length - s, false); }
    else if (d.h === "r") svSetFrag(d.start, d.length + dt, false);
  });
  window.addEventListener("mouseup", e => {
    const d = SV.drag; if (!d) return;
    SV.drag = null;
    if (!d.moved || !d.h) { const a = document.getElementById("snipAudio"); a.currentTime = T(e); SV.loop = false; svRedraw(); }
    else svSave();
  });
}

// ------------------------------------------------------------------ settings UI
let svSaveT = null;
function svSave() { clearTimeout(svSaveT); svSaveT = setTimeout(snipSaveSettings, 250); }
const svFmt = (k, v) => {
  if (["bg_dark", "cover_pulse"].includes(k)) return Math.round(v * 100) + "%";
  if (["cover_size", "lyr_size", "bg_motion"].includes(k)) return "×" + (+v).toFixed(2);
  if (k === "lyr_y") return (v > 0 ? "+" : "") + Math.round(v * 100);
  if (k === "sync_shift") return (v > 0 ? "+" : "") + Math.round(v * 1000) + " мс";
  if (k === "bg_blur") return Math.round(v);
  return v;
};
function svRenderControls() {
  $$("[data-sk]").forEach(el => {
    const k = el.dataset.sk, v = svS(k);
    if (el.type === "checkbox") el.checked = !!v;
    else if (document.activeElement !== el) el.value = v ?? "";
    const val = el.parentElement.querySelector(".val");
    if (val && el.type === "range") val.textContent = svFmt(k, v);
    const hx = el.parentElement.querySelector(".hex");
    if (hx && el.type === "color") hx.textContent = String(v || "").toUpperCase();
  });
  $$("[data-sseg]").forEach(seg => { const k = seg.dataset.sseg; $$("button", seg).forEach(b => b.classList.toggle("on", String(svS(k)) === b.dataset.v)); });
  const fr = svFrag();
  $("#svFragInfo").textContent = `${fmtT(fr.start)} – ${fmtT(fr.start + fr.length)} · ${fr.length.toFixed(1)} сек`;
  $$("#svLen button").forEach(b => b.classList.toggle("on", Math.abs(+b.dataset.v - fr.length) < 0.05));
  const bg = svS("bg");
  $("#svBgImage").hidden = bg !== "image";
  $("#svBgBlur").hidden = !(bg === "image" || bg === "cover");
  $("#svBgColors").hidden = bg === "image" || bg === "cover";
  $("#svSpinRow").hidden = svS("cover_shape") !== "circle";
  $("#svCoverName").textContent = svS("cover") ? baseName(svS("cover")) : "Обложка";
  $("#svCoverIco").innerHTML = svS("cover") ? `<img src="${fileUrl(svS("cover"))}">` : "";
  $("#svBgName").textContent = svS("bg_image") ? baseName(svS("bg_image")) : "Выбрать картинку…";
  $("#svBgIco").innerHTML = svS("bg_image") ? `<img src="${fileUrl(svS("bg_image"))}">` : "";
  const [w, h] = svSize(svS("aspect"), +svS("res"));
  const frames = Math.round(fr.length * svS("fps"));
  $("#svExpNote").textContent = `Кадр ${w}×${h}, ${svS("fps")} кадров/с, ${frames} кадров.`;
  $("#svOut").innerHTML = SNIP.settings.output ? "Сохранить в: <b>" + esc(SNIP.settings.output) + "</b>" : "Сохранить в: <b>VinylRenderer\\output</b> (имя как у трека)";
  svRenderFonts();
  svResizePreview();
}
function svChanged(k, v) {
  SNIP.settings[k] = v;
  if (k === "lyr_font") svLoadFont();
  if (k === "bg_blur" || k === "aspect") SV.cache = {};
  svRenderControls(); svRedraw(); svSave();
}
function svRenderFonts() {
  const sel = $("#svFont"); if (!sel) return;
  const filt = $("#svFontFilter").value.trim().toLowerCase(), cur = svS("lyr_font");
  const list = [{ name: "Стандартный (Segoe UI)", path: "" }].concat(FONTS.filter(f => !filt || f.name.toLowerCase().includes(filt)));
  if (cur && !list.some(f => f.path === cur)) list.splice(1, 0, { name: "Файл: " + baseName(cur), path: cur });
  const sig = filt + "|" + list.length + "|" + cur;
  if (sel.dataset.sig === sig) return;
  sel.dataset.sig = sig;
  sel.innerHTML = "";
  for (const f of list) { const o = document.createElement("option"); o.value = f.path; o.textContent = f.name; if (f.path === cur) o.selected = true; sel.appendChild(o); }
}
// colours for the background and the highlight, taken from the cover
function svPalette(img) {
  const c = svCanvas(24, 24), x = c.getContext("2d");
  x.drawImage(img, 0, 0, 24, 24);
  const d = x.getImageData(0, 0, 24, 24).data;
  let best = null, bs = -1, dr = 0, dg = 0, db = 0, dn = 0, lr = 0, lg = 0, lb = 0, ln = 0;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2], mx = Math.max(r, g, b), mn = Math.min(r, g, b), sat = mx ? (mx - mn) / mx : 0, lum = (r * 0.3 + g * 0.59 + b * 0.11) / 255;
    const score = sat * (0.35 + lum) * (lum > 0.15 ? 1 : 0.3);
    if (score > bs) { bs = score; best = [r, g, b]; }
    if (lum < 0.45) { dr += r; dg += g; db += b; dn++; } else { lr += r; lg += g; lb += b; ln++; }
  }
  const hex = c3 => "#" + c3.map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("");
  const light = ln ? [lr / ln, lg / ln, lb / ln] : best;
  // deep colour: the average of the dark part, made more saturated and brought to one brightness
  let dark = dn ? [dr / dn, dg / dn, db / dn] : [30, 30, 60];
  const mean = (dark[0] + dark[1] + dark[2]) / 3;
  dark = dark.map(v => Math.max(0, mean + (v - mean) * 2.2));
  const k = 120 / Math.max(1, Math.max(...dark));
  dark = dark.map(v => v * k);
  const hi = best.map(v => v + (255 - v) * 0.45);                      // a light tint of the brightest colour
  return { c1: hex(dark), c2: hex(bs > 0.25 ? best : light), accent: hex(hi) };
}
function svApplyPalette() {
  const img = svImage(svS("cover")); if (!img) return;
  Object.assign(SNIP.settings, svPalette(img));
  svRenderControls(); svRedraw(); svSave();
}
function svOnImage(path) { if (SV.wantPalette === path) { SV.wantPalette = null; svApplyPalette(); } }

// ------------------------------------------------------------------ track
async function svOnTrack() {
  const path = SNIP.settings.audio;
  if (!path) return;
  if (SNIP.settings.track_key !== path) {          // a new song: its own name and piece
    SNIP.settings.track_key = path;
    SNIP.settings.title = baseName(path).replace(/\.[^.]+$/, "").replace(/[-_ ]*\d+$/, "").trim();
    SNIP.settings.start = 0; SNIP.settings.length = SV_DEF.length; SNIP.settings.auto_frag = true;
    svSave();
  }
  svRenderControls(); svRedraw();
  if (SV.anKey === path) return;
  SV.anKey = path; SV.an = null;
  $("#svAnNote").textContent = "Анализирую звук…";
  try {
    const an = await svAnalyze(path, f => { $("#svAnNote").textContent = "Анализирую звук… " + Math.round(f * 100) + "%"; });
    if (SV.anKey !== path) return;
    SV.an = an; $("#svAnNote").textContent = "";
    svAutoFrag();
  } catch (e) { $("#svAnNote").textContent = "Не удалось прочитать звук: " + e.message; }
  svRedraw();
}
// first guess of the piece: the loudest stretch, started at the beginning of a sung line
function svAutoFrag() {
  if (!SNIP.settings.auto_frag || !SV.an) return;
  const L = SNIP.lyrics && SNIP.lyrics.lines;
  if (!L || !L.length) return;
  const len = +svS("length"), an = SV.an;
  let best = L[0].words[0].s, bs = -1;
  const norm = l => l.words.map(w => w.w.toLowerCase().replace(/[^a-zа-яё0-9]/gi, "")).join(" ");
  const count = {};
  for (const l of L) { const k = norm(l); count[k] = (count[k] || 0) + 1; }
  for (let li = 0; li < L.length; li++) {
    const l = L[li];
    if (l.words.length < 3) continue;
    const s = Math.max(0, l.words[0].s - 0.4);
    if (s + len > an.duration) break;
    let sum = 0; const i0 = Math.floor(s * SV_RATE), i1 = Math.floor((s + len) * SV_RATE);
    for (let i = i0; i < i1; i += 5) sum += an.level[i];
    const words = L.reduce((n, x) => n + (x.words[0].s >= s && x.words[0].s < s + len ? x.words.length : 0), 0);
    const prevE = li ? L[li - 1].words[L[li - 1].words.length - 1].e : 0;
    const score = sum / Math.max(1, (i1 - i0) / 5) * (0.6 + Math.min(1, words / (len * 1.6)) * 0.4)
      * (count[norm(l)] > 1 ? 1.12 : 1) * (l.words[0].s - prevE > 0.6 ? 1.05 : 1);
    if (score > bs) { bs = score; best = s; }
  }
  delete SNIP.settings.auto_frag;
  svSetFrag(best, len);
}

// ------------------------------------------------------------------ export
async function svExport() {
  if (SV.exporting) return;
  const path = SNIP.settings.audio;
  if (!path) { svExpMsg("Сначала выберите песню.", true); return; }
  if (!SV.an) { svExpMsg("Подождите, звук ещё анализируется.", true); return; }
  const fr = svFrag(), fps = +svS("fps"), [W, H] = svSize(svS("aspect"), +svS("res"));
  const total = Math.round(fr.length * fps);
  const a = document.getElementById("snipAudio"); a.pause();
  SV.exporting = true; SV.cancel = false;
  $("#svExpBtn").disabled = true; $("#svExpProg").classList.add("on"); $("#svExpCancel").hidden = false; $("#svExpDone").hidden = true;
  const t0 = performance.now();
  try {
    await svLoadFont();
    await document.fonts.ready;
    const st = await api("/api/snip/export/start", { audio: path, start: fr.start, length: total / fps, fps, w: W, h: H,
      aspect: svS("aspect"), fade: svS("fade") ? 0.35 : 0, output: SNIP.settings.output || "" });
    const cv = svCanvas(W, H), ctx = cv.getContext("2d", { alpha: false });
    SV.cache = {};
    let batch = [];
    const flush = async () => {
      if (!batch.length) return;
      const body = new Blob(batch, { type: "application/octet-stream" }), n = batch.length;
      batch = [];
      const r = await fetch("/api/snip/export/frames", { method: "POST", headers: { "X-Token": TOKEN, "X-Frames": String(n) }, body });
      if (!r.ok) { let m = r.statusText; try { m = (await r.json()).error || m; } catch (e) {} throw new Error(m); }
    };
    for (let i = 0; i < total; i++) {
      if (SV.cancel) throw new Error("Остановлено");
      svDraw(ctx, W, H, fr.start + i / fps, fr);
      const blob = await new Promise(res => cv.toBlob(res, "image/jpeg", 0.96));
      if (!blob) throw new Error("Не удалось получить кадр");
      batch.push(blob);
      if (batch.length >= 10) await flush();
      if (i % 5 === 0) {
        const el = (performance.now() - t0) / 1000, left = el / (i + 1) * (total - i - 1);
        $("#svExpBar").style.width = ((i + 1) / total * 100).toFixed(1) + "%";
        $("#svExpStage").innerHTML = `<b>Рисую кадры</b> ${Math.round((i + 1) / total * 100)}% · осталось ~${fmtDur(left)}`;
        if (i % 20 === 0) { const p = svPreviewCanvas(); p.getContext("2d").drawImage(cv, 0, 0, p.width, p.height); }
      }
    }
    await flush();
    $("#svExpStage").innerHTML = "<b>Собираю видео…</b>";
    const fin = await api("/api/snip/export/finish", {});
    SV.lastOutput = fin.output;
    $("#svExpBar").style.width = "100%";
    $("#svExpStage").innerHTML = `<b>Готово</b> за ${fmtDur((performance.now() - t0) / 1000)} · ${(fin.size / 1048576).toFixed(1)} МБ · ${esc(baseName(fin.output))}`;
    $("#svExpDone").hidden = false;
  } catch (e) {
    try { await api("/api/snip/export/cancel", {}); } catch (e2) {}
    $("#svExpStage").innerHTML = `<b>${SV.cancel ? "Остановлено" : "Ошибка"}</b> ${SV.cancel ? "" : esc(e.message)}`;
  } finally {
    SV.exporting = false; SV.cache = {};
    $("#svExpBtn").disabled = false; $("#svExpCancel").hidden = true;
    svRedraw();
  }
}
function svExpMsg(text, err) { $("#svExpProg").classList.add("on"); $("#svExpStage").innerHTML = `<b>${err ? "" : ""}</b>${esc(text)}`; }

// ------------------------------------------------------------------ init
function svInit() {
  $$("[data-sk]").forEach(el => {
    const ev = el.type === "range" || el.type === "color" || el.type === "text" ? "input" : "change";
    el.addEventListener(ev, () => {
      let v = el.type === "checkbox" ? el.checked : el.value;
      if (el.type === "range") v = parseFloat(v);
      svChanged(el.dataset.sk, v);
    });
  });
  $$("[data-sseg]").forEach(seg => $$("button", seg).forEach(b => b.addEventListener("click", () => {
    const k = seg.dataset.sseg; let v = b.dataset.v;
    if (["fps", "res"].includes(k)) v = parseInt(v);
    svChanged(k, v);
  })));
  $$("#svLen button").forEach(b => b.addEventListener("click", () => svSetFrag(svFrag().start, +b.dataset.v)));
  $("#svFromHere").addEventListener("click", () => svSetFrag(document.getElementById("snipAudio").currentTime, svFrag().length));
  $("#svToLine").addEventListener("click", () => {
    const L = SNIP.lyrics && SNIP.lyrics.lines; if (!L) return;
    const s = svFrag().start;
    let best = null; for (const l of L) if (best === null || Math.abs(l.words[0].s - s) < Math.abs(best - s)) best = l.words[0].s;
    if (best !== null) svSetFrag(Math.max(0, best - 0.4), svFrag().length);
  });
  $("#svPlayFrag").addEventListener("click", () => {
    const a = document.getElementById("snipAudio");
    if (SV.loop && !a.paused) { a.pause(); return; }
    SV.loop = true; a.currentTime = svFrag().start; a.play().catch(() => {});
  });
  $("#svCoverPick").addEventListener("click", async () => {
    const r = await api("/api/pick", { kind: "image", current: svS("cover") || "" });
    if (r.path) { SV.wantPalette = r.path; svChanged("cover", r.path); if (svImage(r.path)) svOnImage(r.path); }
  });
  $("#svBgPick").addEventListener("click", async () => {
    const r = await api("/api/pick", { kind: "image", current: svS("bg_image") || "" });
    if (r.path) svChanged("bg_image", r.path);
  });
  $("#svPaletteBtn").addEventListener("click", svApplyPalette);
  $("#svFontFilter").addEventListener("input", svRenderFonts);
  $("#svFont").addEventListener("change", e => svChanged("lyr_font", e.target.value));
  $("#svFontFile").addEventListener("click", async () => {
    const r = await api("/api/pick", { kind: "font", current: svS("lyr_font") || "" });
    if (r.path) svChanged("lyr_font", r.path);
  });
  $("#svOutBtn").addEventListener("click", async () => {
    const r = await api("/api/pick", { kind: "output", current: SNIP.settings.output || "" });
    if (r.path) { SNIP.settings.output = r.path; svRenderControls(); svSave(); }
  });
  $("#svExpBtn").addEventListener("click", svExport);
  $("#svExpCancel").addEventListener("click", () => { SV.cancel = true; });
  $("#svExpReveal").addEventListener("click", () => api("/api/reveal", { path: SV.lastOutput || "" }));
  $("#svExpPlay").addEventListener("click", () => api("/api/open", { path: SV.lastOutput || "" }));
  const a = document.getElementById("snipAudio");
  const label = () => { $("#svPlayFrag").textContent = SV.loop && !a.paused ? "⏸ Пауза" : "▶ Кусок"; };
  a.addEventListener("seeking", svRedraw);
  a.addEventListener("pause", () => { svRedraw(); label(); });
  a.addEventListener("play", label);
  window.addEventListener("resize", svRedraw);
  svTimelineEvents();
  svRenderControls();
  svLoadFont();
  requestAnimationFrame(svLoop);
}
