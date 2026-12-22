// static/js/cafe/core/pixelart.js
// Small pixel-art toolkit shared by the sprite / scene modules.
//
// Why it exists: the old sprites were composed from smooth-ish primitives (ovals, thick lines, polys) with one flat
// fill each. The reference look is hand-placed pixel art: hue-shifted 3-4 tone ramps, clustered leaf texture,
// separated clumps, selective (coloured) outlines, single-pixel glints. This file gives the sprites a hard-edged
// 1-logical-pixel raster to paint into (PxBuf), plus the helpers that make that look cheap to author.
// Everything here is pure (no engine state); sprites are baked once into offscreen canvases and drawn with drawImage.

import { bayer, hash2 } from './util.js';
import { rs } from './renderState.js';

// DENSITY: in the 'pixel' AA mode the frame is rendered on a D× finer grid (ctx.denseD = D, ctx scaled by D) and the furniture
// primitives re-rasterise at D× (see primitives.js). Everything cached here is therefore baked at the same density: PxBuf takes
// LOGICAL sizes/coordinates and a density D, rasterises shapes on the D× grid (1-dense-px outlines, finer leaf edges, finer
// texture) and the sprite cache is keyed per density. At D = 1 every call behaves exactly as the 1× version did.
export const densityOf = (c) => (c && !rs.primSmooth && c.denseD > 1) ? c.denseD : 1;
// Run fn(D) with the context un-scaled, so drawing happens in dense-device pixels (same trick primitives.js uses).
export function withDense(c, fn) {
  const D = densityOf(c);
  if (D === 1) { fn(1); return; }
  const old = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
  try { fn(D); } finally { c.restore(); c.denseD = old; }
}

// ───────────── colour helpers ─────────────
const _parsed = Object.create(null);
export function rgbOf(c) {
  if (Array.isArray(c)) return c;
  let v = _parsed[c];
  if (v) return v;
  if (c[0] === '#') {
    let h = c.slice(1);
    if (h.length === 3) h = h.split('').map(ch => ch + ch).join('');
    v = [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  } else {
    const m = c.match(/[\d.]+/g) || [0, 0, 0];
    v = [+m[0], +m[1], +m[2]];
  }
  return (_parsed[c] = v);
}
export const mix = (a, b, t) => { a = rgbOf(a); b = rgbOf(b); return [Math.round(a[0] + (b[0] - a[0]) * t), Math.round(a[1] + (b[1] - a[1]) * t), Math.round(a[2] + (b[2] - a[2]) * t)]; };
export const lum = (c) => { c = rgbOf(c); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
export const css = (c) => { c = rgbOf(c); return `rgb(${c[0]},${c[1]},${c[2]})`; };

// Scene ink: same family as the existing #2e1b24 outline. Shadows lean violet, lights lean warm (matches the post pass).
export const INK = [38, 20, 32];
const SHADOW_TINT = [58, 26, 84], LIGHT_TINT = [255, 232, 172], GLINT_TINT = [255, 250, 226];

// [deep, shade, base, light, glint] — `base` is the colour you already use, the rest are derived from it.
export function ramp(base) {
  const b = rgbOf(base);
  return [
    mix(mix(b, INK, 0.62), SHADOW_TINT, 0.10),
    mix(mix(b, SHADOW_TINT, 0.30), INK, 0.16),
    b,
    mix(b, LIGHT_TINT, 0.26),
    mix(b, GLINT_TINT, 0.62),
  ];
}
// Selective outline colour: the neighbour's own hue pushed almost to ink, always dark enough to count as "ink" in the post pass.
export function selOut(neighbour) {
  let o = mix(neighbour, INK, 0.80);
  const l = lum(o);
  if (l > 40) o = o.map(v => Math.round(v * 40 / l));
  return o;
}

// Pick a ramp tone from a lighting value: v = 0..1 (0 dark, 1 bright), with a little ordered dither at the band edges.
export function litTone(r, v, x, y, dith = 0.10) {
  v += (bayer(x, y) - 0.5) * dith;
  return v < 0.30 ? r[1] : v < 0.74 ? r[2] : r[3];
}
// Top-left key light from a normalised position inside a form (nx, ny in -1..1).
export const keyLight = (nx, ny, bias = 0) => 0.52 - nx * 0.30 - ny * 0.42 + bias;

// ───────────── raster buffer ─────────────
// PxBuf(lw, lh, D): lw × lh LOGICAL pixels rasterised on a D× grid. Shape ops (line / ellipse / poly / outline / foliage / leaf)
// take logical coordinates and fill dense pixels; set / rect / hline / vline fill whole logical pixels (D×D blocks);
// dot() places ONE dense pixel (glints, specks). *D methods address dense pixels directly.
export class PxBuf {
  constructor(lw, lh, D = 1) { this.D = D; this.lw = lw; this.lh = lh; this.w = lw * D; this.h = lh * D; this.p = new Uint8ClampedArray(this.w * this.h * 4); }
  inb(x, y) { return x >= 0 && y >= 0 && x < this.w && y < this.h; }
  hasD(x, y) { return this.inb(x, y) && this.p[(y * this.w + x) * 4 + 3] > 0; }
  getD(x, y) { if (!this.hasD(x, y)) return null; const k = (y * this.w + x) * 4; return [this.p[k], this.p[k + 1], this.p[k + 2]]; }
  setD(x, y, c) {
    if (!c || !this.inb(x, y)) return;
    c = rgbOf(c);
    const k = (y * this.w + x) * 4;
    this.p[k] = c[0]; this.p[k + 1] = c[1]; this.p[k + 2] = c[2]; this.p[k + 3] = 255;
  }
  has(x, y) { return this.hasD(Math.round(x) * this.D, Math.round(y) * this.D); }
  get(x, y) { return this.getD(Math.round(x) * this.D, Math.round(y) * this.D); }
  set(x, y, c) { this.rect(x, y, 1, 1, c); }
  dot(x, y, c) { this.setD(Math.round(x * this.D), Math.round(y * this.D), c); }
  rect(x, y, w, h, c) {
    const D = this.D, x0 = Math.round(x * D), y0 = Math.round(y * D), x1 = Math.round((x + w) * D), y1 = Math.round((y + h) * D);
    for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) this.setD(i, j, c);
  }
  hline(x0, x1, y, c) { this.rect(x0, y, x1 - x0 + 1, 1, c); }
  vline(x, y0, y1, c) { this.rect(x, y0, 1, y1 - y0 + 1, c); }
  // Bresenham on the dense grid. `thick` is a LOGICAL width (0.5 = one dense px at D=2); colour may be a fn of t (0..1).
  line(x0, y0, x1, y1, c, thick = 1) {
    const D = this.D, tk = Math.max(1, Math.round(thick * D)), lead = tk >> 1;
    x0 = Math.round(x0 * D); y0 = Math.round(y0 * D); x1 = Math.round(x1 * D); y1 = Math.round(y1 * D);
    const dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    const n = Math.max(dx, dy) || 1;
    let e = dx - dy, i = 0;
    for (;;) {
      const col = typeof c === 'function' ? c(i / n) : c;
      if (tk === 1) this.setD(x0, y0, col);
      else if (dx >= dy) for (let k = 0; k < tk; k++) this.setD(x0, y0 - lead + k, col);
      else for (let k = 0; k < tk; k++) this.setD(x0 - lead + k, y0, col);
      if (x0 === x1 && y0 === y1) break;
      const e2 = 2 * e;
      if (e2 > -dy) { e -= dy; x0 += sx; }
      if (e2 < dx) { e += dx; y0 += sy; }
      i++;
    }
  }
  // Filled ellipse sampled at dense-pixel centres. `c` is a colour or (nx, ny, xd, yd, d) => colour|null. `scallop` wobbles the rim.
  ellipse(cx, cy, rx, ry, c, scallop = null) {
    const D = this.D;
    for (let y = Math.floor((cy - ry - 1) * D); y <= Math.ceil((cy + ry + 1) * D); y++) {
      for (let x = Math.floor((cx - rx - 1) * D); x <= Math.ceil((cx + rx + 1) * D); x++) {
        const nx = ((x + 0.5) / D - cx) / rx, ny = ((y + 0.5) / D - cy) / ry;
        let d = Math.hypot(nx, ny);
        if (scallop) d += scallop(Math.atan2(ny, nx), x, y);
        if (d > 1) continue;
        const col = typeof c === 'function' ? c(nx, ny, x, y, d) : c;
        if (col) this.setD(x, y, col);
      }
    }
  }
  // pts in logical coords; colour fn gets (xd, yd, u, v) with u, v = 0..1 across the bounding box
  poly(pts0, c) {
    const D = this.D, pts = pts0.map(p => [p[0] * D, p[1] * D]);
    const ys = pts.map(p => p[1]), xsAll = pts.map(p => p[0]);
    const y0 = Math.floor(Math.min(...ys)), y1 = Math.ceil(Math.max(...ys)), xMin = Math.min(...xsAll), xMax = Math.max(...xsAll);
    for (let y = y0; y <= y1; y++) {
      const yy = y + 0.5, xs = [];
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i], b = pts[(i + 1) % pts.length];
        if ((a[1] <= yy && b[1] > yy) || (b[1] <= yy && a[1] > yy)) xs.push(a[0] + (yy - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
      }
      xs.sort((p, q) => p - q);
      for (let k = 0; k + 1 < xs.length; k += 2) {
        for (let x = Math.round(xs[k]); x < Math.round(xs[k + 1]); x++) {
          const col = typeof c === 'function' ? c(x, y, (x - xMin) / ((xMax - xMin) || 1), (y - y0) / ((y1 - y0) || 1)) : c;
          if (col) this.setD(x, y, col);
        }
      }
    }
  }
  // Per-dense-pixel fill over a logical rect: fn(xd, yd, lx, ly) → colour|null (trunks, planks, gradients, texture).
  each(x0, y0, x1, y1, fn) {
    const D = this.D;
    for (let y = Math.round(y0 * D); y < Math.round(y1 * D); y++) for (let x = Math.round(x0 * D); x < Math.round(x1 * D); x++) {
      const col = fn(x, y, (x + 0.5) / D, (y + 0.5) / D);
      if (col) this.setD(x, y, col);
    }
  }
  // Selective outline, 1 dense pixel: every empty pixel touching a filled one takes `colorFn(neighbour)`.
  outline(colorFn = selOut, opts = {}) {
    const { diag = false } = opts, add = [];
    const nb = diag ? [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]] : [[1,0],[-1,0],[0,1],[0,-1]];
    for (let y = -1; y <= this.h; y++) for (let x = -1; x <= this.w; x++) {
      if (this.hasD(x, y)) continue;
      let src = null;
      for (const [dx, dy] of nb) { const q = this.getD(x + dx, y + dy); if (q) { src = q; if (dx <= 0 && dy <= 0) break; } }
      if (src) add.push([x, y, colorFn(src)]);
    }
    for (const [x, y, c] of add) this.setD(x, y, c);
  }
  toCanvas() {
    const cv = document.createElement('canvas');
    cv.width = this.w; cv.height = this.h;
    const g = cv.getContext('2d');
    g.putImageData(new ImageData(this.p, this.w, this.h), 0, 0);
    return cv;
  }
}

// Paint dense pixels {x, y, c} as one object; where it overlaps something already painted, its rim becomes `sep`.
export function stamp(buf, pixels, sep = null) {
  const m = new Set(pixels.map(p => p.x * 8192 + p.y));
  pixels.forEach(p => {
    let c = p.c;
    if (sep) {
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const qx = p.x + dx, qy = p.y + dy;
        if (!m.has(qx * 8192 + qy) && buf.hasD(qx, qy)) { c = typeof sep === 'function' ? sep(p.c) : sep; break; }
      }
    }
    buf.setD(p.x, p.y, c);
  });
}

// A pointed leaf / petal / blade between two logical points → dense pixels. Lit half toward the top-left, shaded half away,
// midrib (1 dense px) in the light tone.
export function leafPixels(buf, bx, by, tx, ty, w, r, opts = {}) {
  const D = buf.D, { widest = 0.45, ribLight = true, tipGlint = true } = opts;
  bx *= D; by *= D; tx *= D; ty *= D;
  const dx = tx - bx, dy = ty - by, len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, nx = -uy, ny = ux;
  const lightSign = (nx * -0.6 + ny * -0.8) >= 0 ? 1 : -1;
  const m = new Map();
  const steps = Math.ceil(len * 3);
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const prof = t < widest ? Math.sin((t / widest) * Math.PI / 2) : Math.cos(((t - widest) / (1 - widest)) * Math.PI / 2);
    const hw = Math.max(0, (w * D / 2) * Math.pow(Math.max(0, prof), 0.85) - 0.3 * D);
    const cx = bx + dx * t, cy = by + dy * t;
    for (let k = -hw; k <= hw + 1e-6; k += 0.5) {
      const x = Math.round(cx + nx * k), y = Math.round(cy + ny * k);
      const side = k * lightSign;
      let c = Math.abs(k) < 0.45 ? (ribLight ? r[3] : r[2]) : side > 0 ? r[2] : r[1];
      if (tipGlint && t > 0.86 && side > 0) c = r[3];
      m.set(x * 8192 + y, { x, y, c });
    }
  }
  return [...m.values()];
}

// Round clumped foliage (trees / shrubs / azaleas), sampled on the dense grid. lobes: [{x, y, rx, ry, phase}] (logical),
// pal: 6 tones dark→light. Each clump is lit from the top-left on its own, overlaps get a dark separation line (1 dense px),
// texture is clustered, and the silhouette is closed by the caller with buf.outline(() => pal[0]).
export function foliage(buf, lobes, pal, o = {}) {
  const { variant = 0, gx = 0, gy = 0, gsize = 20, clump = 0.34, sepTone = 1, scal = 0.10 } = o;
  const D = buf.D;
  const order = lobes.map((l, i) => ({ l, i })).sort((a, b) => (a.l.y - a.l.ry * 0.4) - (b.l.y - b.l.ry * 0.4));
  order.forEach(({ l, i }) => {
    const px = [];
    const sc = (ang, x, y) => scal * Math.sin(ang * 7 + (l.phase || i * 2.3 + variant)) + 0.04 * (hash2(x >> 1, y >> 1) - 0.5);
    for (let y = Math.floor((l.y - l.ry - 2) * D); y <= Math.ceil((l.y + l.ry + 2) * D); y++) {
      for (let x = Math.floor((l.x - l.rx - 2) * D); x <= Math.ceil((l.x + l.rx + 2) * D); x++) {
        const lx = (x + 0.5) / D, ly = (y + 0.5) / D;
        const nx = (lx - l.x) / l.rx, ny = (ly - l.y) / l.ry;
        const d = Math.hypot(nx, ny) + sc(Math.atan2(ny, nx), x, y);
        if (d > 1) continue;
        const global = 0.47 - ((lx - gx) / gsize) * 0.22 - ((ly - gy) / gsize) * 0.40;
        const local = (-nx * 0.20 - ny * 0.28) + (0.14 - d * 0.18);
        const cl = (hash2((x >> 1) + 7 * i, (y >> 1) + variant) - 0.5) * clump;
        const v = global + local * 0.85 + cl + (bayer(x, y) - 0.5) * 0.20;
        const idx = Math.max(1, Math.min(pal.length - 1, 1 + Math.floor(v * (pal.length - 1) * 0.98)));
        px.push({ x, y, c: pal[idx] });
      }
    }
    const own = new Set(px.map(p => p.x * 8192 + p.y));
    px.forEach(p => {
      let rim = false;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) if (!own.has((p.x + dx) * 8192 + p.y + dy) && buf.hasD(p.x + dx, p.y + dy)) { rim = true; break; }
      buf.setD(p.x, p.y, rim ? pal[sepTone] : p.c);
    });
  });
}

// ───────────── sprite cache ─────────────
// build(D) → { buf: PxBuf(lw, lh, D), ax, ay, pre?(g, D) } ; ax/ay are LOGICAL anchors. `c` is the context the sprite will be
// drawn on, so the right density is baked (and cached per density).
export function cachedSprite(cache, key, build, c) {
  const D = densityOf(c), k = D > 1 ? key + '@' + D : key;
  let e = cache[k];
  if (!e) {
    const r = build(D);
    let cv = r.buf.toCanvas();
    if (r.pre) {                               // pre(g, D) paints translucent things (shadows) *behind* the sprite, in dense pixels
      const bg = document.createElement('canvas');
      bg.width = r.buf.w; bg.height = r.buf.h;
      const g = bg.getContext('2d');
      g.imageSmoothingEnabled = false;
      r.pre(g, D);
      g.drawImage(cv, 0, 0);
      cv = bg;
    }
    e = cache[k] = { cv, ax: r.ax, ay: r.ay, w: r.buf.lw, h: r.buf.lh, D };
  }
  return e;
}
export function drawSprite(c, e, x, y, flip = false) {
  c.imageSmoothingEnabled = false;
  const dx = Math.round(x) - e.ax, dy = Math.round(y) - e.ay;
  if (!flip) { c.drawImage(e.cv, dx, dy, e.w, e.h); return; }
  c.save(); c.translate(Math.round(x), 0); c.scale(-1, 1); c.drawImage(e.cv, -e.ax, dy, e.w, e.h); c.restore();
}
// Draws a sprite in two horizontal slices so the part above `cutY` (sprite row, logical) can sway by `dxTop` logical pixels.
export function drawSwaySprite(c, e, x, y, cutY, dxTop) {
  c.imageSmoothingEnabled = false;
  const D = e.D, dx = Math.round(x) - e.ax, dy = Math.round(y) - e.ay;
  c.drawImage(e.cv, 0, cutY * D, e.w * D, (e.h - cutY) * D, dx, dy + cutY, e.w, e.h - cutY);
  c.drawImage(e.cv, 0, 0, e.w * D, cutY * D, dx + dxTop, dy, e.w, cutY);
}

// ───────────── live (non-cached) helpers, dense-aware ─────────────
export function ringPx(c, cx, cy, rx, ry, col) {
  withDense(c, (D) => {
    c.fillStyle = col;
    const seen = new Set(), n = Math.max(24, Math.round((rx + ry) * 6 * D));
    for (let k = 0; k < n; k++) {
      const a = (k / n) * Math.PI * 2;
      const x = Math.round((cx + Math.cos(a) * rx) * D), y = Math.round((cy + Math.sin(a) * ry) * D), key = x * 8192 + y;
      if (!seen.has(key)) { seen.add(key); c.fillRect(x, y, 1, 1); }
    }
  });
}
// Dithered contact shadow in DENSE pixels (g must be un-scaled / device space): solid core + checkerboard fringe.
export function ditherShadowPx(g, cx, cy, rx, ry, col = '34,18,28', a = 0.34) {
  cx = Math.round(cx); cy = Math.round(cy);
  for (let y = Math.floor(cy - ry); y <= Math.ceil(cy + ry); y++) {
    for (let x = Math.floor(cx - rx); x <= Math.ceil(cx + rx); x++) {
      const d = Math.hypot((x + 0.5 - cx) / rx, (y + 0.5 - cy) / ry);
      if (d > 1) continue;
      if (d > 0.68 && ((x + y) & 1)) continue;
      g.fillStyle = `rgba(${col},${d > 0.68 ? a * 0.8 : a})`;
      g.fillRect(x, y, 1, 1);
    }
  }
}
export function ditherShadow(c, cx, cy, rx, ry, col, a) { withDense(c, (D) => ditherShadowPx(c, cx * D, cy * D, rx * D, ry * D, col, a)); }
// Animated pixel flame: stacked rows narrowing upward, three tones, deterministic flicker from `t` (dense rows).
export function drawFlame(c, x, y, t, scale = 1) {
  withDense(c, (D) => {
    x = Math.round(x * D); y = Math.round(y * D);
    const f1 = Math.sin(t * 0.45) * 1.5, f2 = Math.cos(t * 0.62) * 1.3, f3 = Math.sin(t * 0.9 + 1) * 1;
    const tongue = (cx, h, w, cols, lean) => {
      const hh = Math.round(h * D), cxd = Math.round(cx * D);
      for (let r = 0; r < hh; r++) {
        const u = r / hh, half = Math.max(0, Math.round((w * D * (1 - Math.pow(u, 1.35))) / 2 * scale));
        const off = Math.round(lean * D * u * u);
        c.fillStyle = u < 0.34 ? cols[0] : u < 0.72 ? cols[1] : cols[2];
        c.fillRect(cxd - half + off, y - r, half * 2 + (w % 2 ? 1 : 0), 1);
      }
    };
    const cx0 = x / D;
    tongue(cx0 - 3, 8 + f1, 4, ['#d63e22', '#e8581f', '#f58824'], -1);
    tongue(cx0 + 3, 9 + f2, 4, ['#d63e22', '#e8581f', '#f58824'], 1);
    tongue(cx0, 11 + f3, 6, ['#e8581f', '#f58824', '#ffb23c'], Math.round(f1 * 0.5));
    tongue(cx0, 6 + Math.abs(f1) * 0.4, 3, ['#f9a82a', '#ffe070', '#fff3b0'], 0);
  });
}

// Fill a vertical wall / fence / bridge face standing on the screen-space segment a→b (points at z = 0) from height z0 to z1.
// fn(t, z, x, y) → colour|null, t = 0..1 along the segment. Walks screen columns so iso edges come out as clean 2:1 stair-steps.
export function faceFill(c, a, b, z0, z1, fn) {
  const x0 = Math.round(a[0]), x1 = Math.round(b[0]);
  if (x0 === x1) return;
  const dir = x1 > x0 ? 1 : -1;
  for (let x = x0; dir > 0 ? x < x1 : x > x1; x += dir) {
    const t = (x - x0) / (x1 - x0);
    const yb = a[1] + (b[1] - a[1]) * t;
    for (let z = Math.floor(z0); z < Math.ceil(z1); z++) {
      const y = Math.round(yb - z - 1);
      const col = fn(t, z, x, y);
      if (col) { c.fillStyle = typeof col === 'string' ? col : css(col); c.fillRect(Math.min(x, x + dir), y, 1, 1); }
    }
  }
}

// ───────────── sprite-grid polish (cats, chick) ─────────────
// Takes a finished [y][x] colour grid (null = transparent) and adds what hand-pixeled sprites have and flat ones don't, without
// moving a single silhouette pixel or inventing colours: soft bevel bands on the lower-right (shade, violet-leaning) and upper-left
// (light, warm), inner outline lines softened toward the colours they separate, and a faint body-colour tint on the silhouette ink.
// Only colours listed in `shadeable` are touched, so eyes, apron, noses and collars stay exactly as authored.
export function polishGrid(grid, { outline, shadeable, reach = 2, strength = 1 }) {
  const h = grid.length, w = grid[0].length;
  const key = (c) => (c ? c[0] + ',' + c[1] + ',' + c[2] : '');
  const oK = key(outline), sh = new Set(shadeable.map(key));
  const inb = (x, y) => x >= 0 && y >= 0 && x < w && y < h;
  const isEdge = (x, y) => !inb(x, y) || !grid[y][x] || key(grid[y][x]) === oK;
  const out = grid.map(r => r.slice());
  const DR = [[1, 0], [0, 1], [1, 1]], UL = [[-1, 0], [0, -1], [-1, -1]];
  const reachTo = (x, y, dirs, max) => { let best = 99; for (const [dx, dy] of dirs) for (let s = 1; s <= max; s++) if (isEdge(x + dx * s, y + dy * s)) { best = Math.min(best, s); break; } return best; };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const c = grid[y][x];
    if (!c || !sh.has(key(c))) continue;
    const dDR = reachTo(x, y, DR, reach), dUL = reachTo(x, y, UL, 1);
    if (dDR <= reach && dDR < dUL) {
      const f = (dDR === 1 ? 1 : 0.5) * strength;
      out[y][x] = mix(mix(c, SHADOW_TINT, 0.24 * f), INK, 0.08 * f);
    } else if (dUL === 1 && dDR > 1) {
      out[y][x] = mix(c, LIGHT_TINT, 0.15 * strength);
    }
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!grid[y][x] || key(grid[y][x]) !== oK) continue;
    const nb = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dx, dy]) => (inb(x + dx, y + dy) && grid[y + dy][x + dx] && key(grid[y + dy][x + dx]) !== oK) ? grid[y + dy][x + dx] : null);
    const filled = nb.filter(Boolean);
    if (!filled.length) continue;
    const avg = [0, 1, 2].map(k => Math.round(filled.reduce((a, c) => a + c[k], 0) / filled.length));
    const inner = (nb[0] && nb[1]) || (nb[2] && nb[3]);                    // body on both sides → an interior line, not the silhouette
    out[y][x] = inner ? mix(avg, INK, 0.70) : mix(outline, avg, 0.10);
  }
  return out;
}

// ───────────── dense (2×) version of a finished sprite grid ─────────────
// The engine blits sprite grids one cell per logical pixel. In dense mode that makes the cat's 1-cell outlines twice as heavy as
// the furniture's 1-dense-px lines. hiResGrid() builds a 2×-resolution twin of the grid (attached as grid.hi; blitNative uses it
// when the context is dense) with the same silhouette and colours, but:
//   • outlines thinned to ONE dense pixel (outer edge kept on silhouettes; interior lines keep the shaded-side half),
//   • the freed half-cell is filled with the neighbouring body colour,
//   • soft tone seams (bevel bands) broken up with a 1-dense-px checker dither.
// `raw` is the grid BEFORE polishGrid (so outline cells can still be recognised), `grid` the polished one that supplies colours.
export function hiResGrid(grid, raw, outline) {
  const h = grid.length, w = grid[0].length, key = (c) => (c ? c[0] + ',' + c[1] + ',' + c[2] : '');
  const oK = key(outline);
  const inb = (x, y) => x >= 0 && y >= 0 && x < w && y < h;
  const empty = (x, y) => !inb(x, y) || !raw[y][x];
  const ink = (x, y) => inb(x, y) && raw[y][x] && key(raw[y][x]) === oK;
  const body = (x, y) => inb(x, y) && raw[y][x] && key(raw[y][x]) !== oK;
  const cells = Array.from({ length: h * 2 }, () => Array(w * 2).fill(null));
  const near = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]) < 70;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const c = grid[y][x];
    if (!c) continue;
    for (let sy = 0; sy < 2; sy++) for (let sx = 0; sx < 2; sx++) {
      let out = c;
      const ox = sx ? 1 : -1, oy = sy ? 1 : -1;
      if (ink(x, y)) {
        let keep = true;
        if (!(empty(x + ox, y) || empty(x, y + oy))) {
          const L = body(x - 1, y), R = body(x + 1, y), U = body(x, y - 1), Dn = body(x, y + 1);
          if (L && R && U && Dn) keep = sx === 1 && sy === 1;
          else if (L && R) keep = sx === 1;
          else if (U && Dn) keep = sy === 1;
        }
        if (!keep) {
          const pick = [[x - 1, y], [x, y - 1], [x + ox, y], [x, y + oy], [x + ox, y + oy], [x + 1, y], [x, y + 1]].find(([qx, qy]) => body(qx, qy));
          out = pick ? grid[pick[1]][pick[0]] : c;
        }
      } else if (body(x, y) && (x + y + sx + sy + x * 2 + y * 2) % 2 === 0) {                 // seam dither: only between near tones
        for (const [qx, qy] of [[x + ox, y], [x, y + oy]]) {
          if (body(qx, qy) && key(grid[qy][qx]) !== key(c) && near(grid[qy][qx], c)) { out = grid[qy][qx]; break; }
        }
      }
      cells[y * 2 + sy][x * 2 + sx] = out;
    }
  }
  return { D: 2, cells };
}
