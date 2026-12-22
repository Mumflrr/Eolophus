// static/js/cafe/scene/garden.js
// Roji garden + exterior props: iso tree, bamboo, azalea, mushroom, takegaki fence, yukimi / toro lanterns, koi, shishi-odoshi, bridge shadow, campfire, taiko bridge, low wall, moss bench, fireflies.
// Pixel-art pass (density-aware: sprites bake at the frame's dense grid): nature pieces are hand-built pixel sprites (clumped lit foliage, bark-textured trunks, shaded culms with nodes and
// lancet leaves, granite lanterns with speckle + moss) baked once to offscreen canvases; fences, walls and bridge faces are filled
// column-by-column so iso edges are clean 2:1 stair-steps. Positions, palettes, seasons, animation timing and every exported
// signature are unchanged (no closure dependencies; imports + `export` only).

import { rs } from '../core/renderState.js';
import { clamp, hash2, lerp } from '../core/util.js';
import { TZ, toIso } from '../core/iso.js';
import { cOvalShadow, isoBox, pLine, pOval, pPoly, pRect } from '../core/primitives.js';
import { BRIDGE_J, bridgeCenterI } from './layout.js';
import { PxBuf, ramp, mix, css, foliage, stamp, leafPixels, selOut, cachedSprite, drawSprite, ditherShadow, ditherShadowPx, withDense, ringPx, drawFlame, faceFill } from '../core/pixelart.js';

const INK = '#2e1b24';

// Scene-A-only nature helpers
export const ISO_TREE_CACHE = {};

export function drawIsoTree(c, cx, cy, size, variant) {
  const v = ((variant | 0) % 3 + 3) % 3;
  const key = `${rs.seasonMode}:${size}:${v}:${rs.primSmooth ? 1 : 0}`;
  const e = cachedSprite(ISO_TREE_CACHE, key, (D) => {
    const isMomiji = rs.seasonMode === 'momiji';
    const palettes = isMomiji
      ? [
          ['#481b28', '#8c2824', '#c94322', '#eb7b28', '#f8b93a', '#ffe678'],
          ['#421626', '#7a1f28', '#b82b24', '#e04f2a', '#f5893b', '#ffc964'],
          ['#4f2426', '#9e4c22', '#db7d24', '#f2b134', '#ffdc4e', '#fff49c']
        ]
      : [
          ['#5e2c44', '#9e4f70', '#d87fa2', '#f2acc6', '#ffd6e6', '#fff2f7'],
          ['#522a40', '#8c4466', '#cc7096', '#ec9fbb', '#fccce0', '#fff0f6'],
          ['#1e342c', '#2d5240', '#3f7354', '#5c9a68', '#86c484', '#bae8ad']
        ];
    const pal = palettes[v];
    const ax = Math.ceil(size * 1.18) + 3;
    const ay = Math.ceil(size * 1.02) + 3;
    const botPad = Math.ceil(size * 1.28) + 4;
    const buf = new PxBuf(ax * 2, ay + botPad, D);

    const trunkTop = Math.round(ay + size * 0.14);
    const trunkBot = Math.round(ay + size * 1.02);
    const halfBase = Math.max(2, Math.round(size * 0.15));

    // fallen leaves round the roots
    for (let k = 0; k < 16; k++) {
      const a = hash2(k, v + 11) * Math.PI * 2, d = 0.3 + hash2(k * 5, size) * 0.7;
      const lx = Math.round(ax + Math.cos(a) * size * 0.7 * d), ly = Math.round(trunkBot + 1 + Math.sin(a) * Math.max(2.5, size * 0.2) * d);
      buf.dot(lx, ly, pal[2 + (k % 2)]); buf.dot(lx + 0.5, ly, pal[2 + (k % 2)]); if (k % 3 === 0) buf.dot(lx + 1, ly, pal[2]);
    }

    // trunk: lit left, shaded right, furrows + lichen, 1-dense-px ink sides, flared base (textured per dense pixel)
    const dpx = 1 / D;
    buf.each(ax - size * 0.4, trunkTop, ax + size * 0.4, trunkBot + 1, (xd, yd, lx, ly) => {
      const u = clamp((ly - trunkTop) / Math.max(1, trunkBot - trunkTop), 0, 1);
      const sway = Math.round(Math.sin(u * Math.PI * 0.9 + v) * (size * 0.05));
      const flare = u > 0.72 ? (u - 0.72) / 0.28 : 0;
      const hw = Math.max(2, size * 0.095 + u * size * 0.045 + flare * halfBase * 0.75);
      const tx = ax + sway;
      if (lx < tx - hw - dpx || lx >= tx + hw + dpx) return null;
      if (lx < tx - hw || lx >= tx + hw) return INK;
      const rel = (lx - (tx - hw)) / (hw * 2);
      let col = rel < 0.32 ? '#805742' : rel < 0.62 ? '#5a3a2d' : '#3d251d';
      if (hash2(xd, yd >> 2) > 0.82 && rel > 0.15) col = rel < 0.6 ? '#4a3025' : '#2f1d17';
      if (hash2(xd + 5, yd) > 0.972 && rel < 0.6) col = '#b49e8a';
      return col;
    });
    buf.line(ax - 1, trunkTop + 4, ax - Math.round(size * 0.36), trunkTop - Math.round(size * 0.12), '#3d251d', 1.5);
    buf.line(ax + 1, trunkTop + 3, ax + Math.round(size * 0.34), trunkTop - Math.round(size * 0.14), '#3d251d', 1.5);
    buf.line(ax - 1, trunkTop + 3, ax - Math.round(size * 0.36), trunkTop - Math.round(size * 0.12) - 1, '#6c4a38', 0.5);

    const jOff = (v - 1) * 0.06;
    const lobes = [
      { ox:  0.00 + jOff, oy: -0.34, rx: 0.54, ry: 0.42 },
      { ox: -0.50,        oy: -0.06, rx: 0.46, ry: 0.36 },
      { ox:  0.50,        oy: -0.04, rx: 0.46, ry: 0.36 },
      { ox: -0.32,        oy: -0.42, rx: 0.40, ry: 0.32 },
      { ox:  0.32,        oy: -0.40, rx: 0.40, ry: 0.32 },
      { ox: -0.36,        oy:  0.18, rx: 0.42, ry: 0.30 },
      { ox:  0.36,        oy:  0.20, rx: 0.42, ry: 0.30 },
      { ox:  0.00,        oy:  0.08, rx: 0.56, ry: 0.38 }
    ].map((lb, li) => ({
      x: ax + lb.ox * size, y: ay + lb.oy * size,
      rx: Math.max(3, lb.rx * size - 0.5), ry: Math.max(3, lb.ry * size - 0.5),       // −½px: the outline now sits outside the mask
      phase: v * 1.9 + li * 2.3
    }));
    foliage(buf, lobes, pal, { variant: v, gx: ax, gy: ay - size * 0.3, gsize: size * 1.1, scal: 0.08 });
    buf.outline(() => pal[0]);
    return { buf, ax, ay, pre: (g, D2) => ditherShadowPx(g, (ax + 1) * D2, (trunkBot + 1) * D2, size * 0.72 * D2, Math.max(3, size * 0.22) * D2, '32,18,28', 0.30) };
  }, c);
  drawSprite(c, e, cx, cy);
}

const BAMBOO_CACHE = {};
export function drawIsoBamboo(c, bx, by, stalks = 4) {
  const key = `${Math.round(bx)}:${Math.round(by)}:${stalks}`;
  const gap = 6, half = (stalks - 1) * 0.5;
  const culms = Array.from({ length: stalks }, (_, i) => {
    const seed = Math.round(bx) * 13 + Math.round(by) * 7 + i * 31;
    return {
      i,
      sx: Math.round(bx + (i - half) * gap),
      sy: Math.round(by + Math.round((hash2(seed, 11) - 0.5) * 4)),
      h: 26 + Math.floor(hash2(seed, 17) * 14),
      lean: i === 0 ? -1 : i === stalks - 1 ? 1 : 0,
      nodeStep: 7 + (i % 3),
      nodeOff: 4 + (i % 3),
      bright: i % 2 === 0
    };
  }).sort((a, b) => a.sy - b.sy);

  const minX = Math.round(bx - half * gap) - 14, maxX = Math.round(bx + half * gap) + 14;
  const topY = Math.min(...culms.map(s => s.sy - s.h)) - 6, botY = Math.max(...culms.map(s => s.sy)) + 5;
  const e = cachedSprite(BAMBOO_CACHE, key, (D) => {
    const buf = new PxBuf(maxX - minX + 1, botY - topY + 1, D);
    const X = (x) => x - minX, Y = (y) => y - topY;
    culms.forEach(s => {
      const col = s.bright ? '#669650' : '#4f7a3f';
      const hi  = s.bright ? '#9fce7e' : '#80b368';
      const sh  = css(mix(col, '#24301f', 0.55));
      const top = Y(s.sy - s.h), sxb = X(s.sx), syb = Y(s.sy), inkC = '#24301f';      // buffer-space coordinates
      // culm: [ink | lit | body | shade | ink] across 4 logical px; outlines are 1 dense px (a whole px at D=1), leaning at the top
      buf.each(sxb - 3, top, sxb + 4, syb + 1, (xd, yd, lx, ly) => {
        const u = (syb - ly) / s.h, cx = sxb + (u > 0.55 ? s.lean : 0), f = (lx - (cx - 2)) / 4;
        if (f < 0 || f >= 1) return null;
        if (D === 1) return [inkC, hi, col, sh][Math.floor(f * 4)];
        return (f < 0.125 || f >= 0.875) ? inkC : f < 0.375 ? hi : f < 0.625 ? col : sh;
      });
      const tx = sxb + s.lean;
      buf.line(tx - 1, top - 0.5, tx + 1, top - 0.5, inkC, 0.5); buf.dot(tx - 0.75, top + 0.25, '#bfe0a0');
      const thin = D === 1 ? 1 : 0.5;
      for (let ny = syb - s.nodeOff; ny > top + 2; ny -= s.nodeStep) {   // node: dark groove, lit lip below, a one-dense-px bulge
        const u = (syb - ny) / s.h, cx = sxb + (u > 0.55 ? s.lean : 0);
        buf.each(cx - 2.5, ny, cx + 1.5, ny + thin * 2, (xd, yd, lx, ly) => {
          const g = ly < ny + thin;
          if (lx >= cx - 1 && lx < cx + 1) return g ? '#2e4727' : (lx < cx ? '#c4e69e' : '#a6cf84');
          if (lx >= cx + 1 && lx < cx + 1.5) return g ? inkC : null;
          if (lx >= cx - 2.5 && lx < cx - 1.5 && g) return '#3a5a30';
          return null;
        });
      }
    });
    // lancet leaf sprays, fanning and drooping off the culm tips
    const leafR = ramp('#5f9a4a');
    const spray = (ax2, ay2, side, len) => {
      [[len + 1, -1], [len, 1.5], [len - 1, 3.5]].forEach(([l, dy], k) => {
        const px = leafPixels(buf, X(ax2), Y(ay2), X(ax2 + side * l), Y(ay2 + dy), 2.6, k === 0 ? ramp('#74ae58') : leafR, { widest: 0.4 });
        stamp(buf, px, (cc) => mix(cc, '#1c2a18', 0.55));
      });
    };
    culms.forEach(s => {
      const top = s.sy - s.h, tx = s.sx + s.lean, dirX = s.i % 2 === 0 ? 1 : -1;
      spray(tx + (dirX > 0 ? 1 : -2), top + 2, dirX, 5);
      spray(tx + (dirX > 0 ? -2 : 1), top + 6, -dirX, 4);
      if (s.h >= 31) spray(s.sx + (dirX > 0 ? 1 : -2), top + 13, dirX, 4);
    });
    return { buf, ax: -minX, ay: -topY, pre: (g, D2) => ditherShadowPx(g, (X(bx) + 1) * D2, (Y(by) + 1) * D2, (stalks * gap * 0.5 + 2) * D2, 2 * D2, '32,20,26', 0.28) };
  }, c);
  drawSprite(c, e, 0, 0);
}

const AZALEA_CACHE = {};
export function drawIsoAzalea(c, sx, sy, variant = 0) {
  sx = Math.round(sx); sy = Math.round(sy);
  const isMomiji = rs.seasonMode === 'momiji';
  const e = cachedSprite(AZALEA_CACHE, `${rs.seasonMode}:${variant % 2}`, (D) => {
    const cols = isMomiji
      ? ['#5c1e28', '#992e2b', '#d9582c', '#f59c42']
      : (variant % 2 === 0
          ? ['#214a32', '#337044', '#509e5a', '#f7b2cc']
          : ['#1e4530', '#2d6640', '#488c52', '#ffe6f0']);
    const pal = [INK, cols[0], cols[1], cols[2], css(mix(cols[2], '#fff4d0', 0.22)), css(mix(cols[2], '#fff4d0', 0.40))];
    const ax = 15, ay = 13, buf = new PxBuf(30, 22, D);
    foliage(buf, [
      { x: ax, y: ay, rx: 9, ry: 6, phase: 0.4 },
      { x: ax - 3, y: ay - 2, rx: 6, ry: 4, phase: 2.1 },
      { x: ax + 3, y: ay - 1, rx: 5, ry: 3, phase: 3.3 },
      { x: ax - 2, y: ay - 3, rx: 4, ry: 2.5, phase: 4.2 }
    ], pal, { gx: ax, gy: ay - 2, gsize: 10, scal: 0.07, clump: 0.30 });
    const bl = css(mix(cols[3], '#7a2a48', 0.45)), bh = css(mix(cols[3], '#ffffff', 0.5));
    [[-5, -4, 2, 2], [1, -3, 2, 2], [4, -1, 2, 1], [-1, 0, 2, 1]].forEach(([dx, dy, w, h]) => {      // round blossoms, lit top-left
      buf.ellipse(ax + dx + w / 2, ay + dy + h / 2, w * 0.62, Math.max(0.8, h * 0.62), (nx, ny) => nx + ny > 0.55 ? bl : cols[3]);
      buf.dot(ax + dx + 0.2, ay + dy + 0.2, bh); buf.dot(ax + dx + 0.7, ay + dy + 0.2, bh);
    });
    buf.outline(() => INK);
    return { buf, ax, ay, pre: (g, D2) => ditherShadowPx(g, ax * D2, (ay + 3) * D2, 9 * D2, 2.4 * D2, '32,18,28', 0.30) };
  }, c);
  drawSprite(c, e, sx, sy);
}

const MUSH_CACHE = {};
export function drawIsoMushroom(c, mx, my) {
  mx = Math.round(mx); my = Math.round(my);
  const e = cachedSprite(MUSH_CACHE, 'm', (D) => {
    const buf = new PxBuf(12, 12, D), ax = 6, ay = 7;
    buf.rect(ax - 1, ay, 3, 3, '#e8dcc4'); buf.vline(ax + 1, ay, ay + 2, '#b8a88c'); buf.hline(ax - 1, ax + 1, ay, '#8a7a64');      // stem + cap shadow
    buf.ellipse(ax + 0.5, ay - 2, 3.6, 2.6, (nx, ny) => ny > 0.5 ? '#9e221c' : nx < -0.35 && ny < 0 ? '#f2624b' : nx > 0.4 ? '#b82a22' : '#d93a32');
    buf.ellipse(ax - 0.5, ay - 3.4, 0.8, 0.7, '#fff6e6'); buf.ellipse(ax + 1.6, ay - 2.2, 0.7, 0.6, '#fff6e6');
    buf.dot(ax - 2, ay - 2.4, '#ffdccc'); buf.dot(ax + 2.3, ay - 3.4, '#ffdccc'); buf.dot(ax - 1, ay - 4.2, '#ff9a80');
    buf.outline(() => INK);
    return { buf, ax, ay, pre: (g, D2) => ditherShadowPx(g, (ax + 1) * D2, (ay + 3) * D2, 4 * D2, 1.4 * D2, '32,18,28', 0.26) };
  }, c);
  drawSprite(c, e, mx, my);
}

// Woven bamboo fence (takegaki) framing the karesansui rock garden
export function drawIsoTakegaki(c, i0, j0, i1, j1, h = 1.35) {
  const hz = Math.round(h * TZ);
  const b0 = toIso(i0, j0, 0), b1 = toIso(i1, j1, 0);
  const x0 = Math.round(b0[0]), x1 = Math.round(b1[0]);
  const wLen = Math.abs(x1 - x0), sgn = x1 > x0 ? 1 : -1;
  const rails = [Math.round(hz * 0.28), Math.round(hz * 0.72)];
  faceFill(c, b0, b1, -3, 0, (t, z, x, y) => ((x + y) & 1) ? null : 'rgba(32,20,26,0.26)');          // dithered ground shadow
  faceFill(c, b0, b1, 0, hz + 3, (t, z, x) => {
    const k = Math.abs(x - x0) * 1;
    if (k < 2 || k >= wLen - 2) {                                                    // end posts, a little taller than the weave
      if (z >= hz + 2) return '#3c2a1c';
      return (k === 0 || k === wLen - 2) ? '#7a5a3a' : '#58402a';
    }
    if (z >= hz) return null;
    if (z === hz - 1) return '#c0d08a';                                                // lit top cap
    if (z === hz - 2) return '#8fa662';
    for (let r = 0; r < 2; r++) {                                                      // two woven rails with knots
      if (z === rails[r] + 1) return '#788c4c';
      if (z === rails[r]) return (k % 8 === 3) ? '#261a16' : '#4c5e32';
      if (z === rails[r] - 1) return 'rgba(30,38,22,0.55)';
    }
    const slat = (k >> 1) % 4;                                                         // 2px slats: lit / body / body / shade
    let col = slat === 0 ? '#94a664' : slat === 3 ? '#5c6e3b' : '#7a8a52';
    const nodeAt = 2 + Math.floor(hash2(k >> 3, 3) * (hz - 6));                         // bamboo joint on each slat group
    if (z === nodeAt) col = '#c4d28c'; else if (z === nodeAt - 1) col = '#4c5e32';
    if (z === 0) col = '#3a4a2a';
    return col;
  });
}

// Granite lantern builder shared by yukimi / toro
function graniteTone(base, x, y, nx) {
  const r = ramp(base);
  let col = nx < -0.2 ? r[3] : nx > 0.35 ? r[1] : r[2];
  const h = hash2(x * 3 + 1, y * 5 + 2);
  if (h > 0.9) col = r[1]; else if (h < 0.07 && nx < 0.3) col = r[3];                 // speckle
  return col;
}
const LANTERN_CACHE = {};

// Low snow-viewing stone lantern (yukimi-dōrō)
export function drawIsoYukimi(c, x, y, glowOn) {
  x = Math.round(x); y = Math.round(y);
  const e = cachedSprite(LANTERN_CACHE, 'yukimi' + (glowOn ? 1 : 0), (D) => {
    const buf = new PxBuf(24, 26, D), ax = 12, ay = 21;
    const g = ramp('#787470');
    // three curved legs (back one first)
    buf.line(ax, ay + 2, ax, ay - 4, g[1], 1); buf.set(ax + 1, ay + 2, g[0]);
    buf.line(ax + 4, ay + 1, ax + 2, ay - 5, g[1], 2); buf.line(ax - 4, ay + 1, ax - 2, ay - 5, g[2], 2);
    buf.line(ax - 4, ay, ax - 2, ay - 5, g[3], 1);
    buf.hline(ax - 5, ax - 3, ay + 1, g[0]); buf.hline(ax + 3, ax + 5, ay + 1, g[0]);
    buf.set(ax - 4, ay + 1, '#5a7a48'); buf.set(ax + 4, ay, '#5a7a48'); buf.set(ax - 3, ay + 1, '#76964f');   // moss
    // fire box (hiya)
    buf.each(ax - 3, ay - 10, ax + 3, ay - 5, (xd, yd, lx) => graniteTone('#8a8680', xd, yd, (lx - ax) / 3));
    buf.rect(ax - 1, ay - 9, 2, 3, glowOn ? '#ffe68c' : '#4a4644');
    if (glowOn) { buf.ellipse(ax - 0.5, ay - 8.3, 0.8, 0.9, '#fff6c8'); buf.dot(ax + 0.2, ay - 7.2, '#ffcf62'); }
    buf.line(ax - 2, ay - 9.75, ax + 2, ay - 9.75, '#6e6a66', 0.5);
    // wide roof
    buf.poly([[ax - 8, ay - 10], [ax + 8, ay - 10], [ax + 4, ay - 14], [ax - 4, ay - 14]], (x2, y2, u, v) => {
      let col = graniteTone('#9c9892', x2, y2, (u - 0.5) * 1.6);
      if (v > 0.72) col = css(mix(col, '#2e1b24', 0.22));
      return col;
    });
    buf.line(ax - 4, ay - 13.75, ax + 4, ay - 13.75, '#c4c0b8', 0.5); buf.line(ax - 7, ay - 10.75, ax - 4.5, ay - 10.75, '#b8b4ac', 0.5);
    buf.ellipse(ax, ay - 15, 1.1, 1.1, (nx, ny) => nx + ny > 0.4 ? '#9a968e' : '#b0aca4'); buf.dot(ax - 0.5, ay - 15.5, '#e4e0d8');
    buf.outline(() => INK);
    return { buf, ax, ay, pre: (g2, D2) => ditherShadowPx(g2, ax * D2, (ay + 2) * D2, 7 * D2, 3.2 * D2, '34,18,28', 0.30) };
  }, c);
  drawSprite(c, e, x, y);
}

// Standing granite garden lantern (tōrō)
export function drawIsoToro(c, x, y, glowOn) {
  x = Math.round(x); y = Math.round(y);
  const e = cachedSprite(LANTERN_CACHE, 'toro' + (glowOn ? 1 : 0), (D) => {
    const buf = new PxBuf(22, 32, D), ax = 11, ay = 27;
    buf.ellipse(ax, ay, 5, 2.4, (nx, ny, xx, yy) => graniteTone('#7a7672', xx, yy, nx));
    buf.each(ax - 2, ay - 11, ax + 2, ay, (xd, yd, lx) => graniteTone('#8c8882', xd, yd, (lx - ax + 0.5) / 2));
    buf.line(ax - 1.25, ay - 10, ax - 1.25, ay - 2, '#aba7a0', 0.5);
    buf.ellipse(ax - 1.5, ay - 0.6, 0.9, 0.6, '#5a7a48'); buf.ellipse(ax + 1.2, ay - 1.6, 0.8, 0.6, '#5a7a48');   // moss
    buf.each(ax - 4, ay - 13, ax + 4, ay - 11, (xd, yd, lx, ly) => ly < ay - 12.5 ? '#b4b0a8' : graniteTone('#9a9690', xd, yd, (lx - ax) / 4));
    buf.each(ax - 3, ay - 18, ax + 3, ay - 13, (xd, yd, lx) => graniteTone('#7c7874', xd, yd, (lx - ax) / 3));
    buf.rect(ax - 1, ay - 17, 2, 3, glowOn ? '#ffea92' : '#423e3c');
    if (glowOn) { buf.ellipse(ax - 0.5, ay - 16.3, 0.8, 0.9, '#fff8d0'); buf.dot(ax + 0.2, ay - 15.2, '#ffd868'); }
    buf.poly([[ax - 6, ay - 18], [ax + 6, ay - 18], [ax + 3, ay - 22], [ax - 3, ay - 22]], (x2, y2, u, v) => {
      let col = graniteTone('#9e9a94', x2, y2, (u - 0.5) * 1.6);
      if (v > 0.74) col = css(mix(col, '#2e1b24', 0.22));
      return col;
    });
    buf.line(ax - 3, ay - 21.75, ax + 3, ay - 21.75, '#c8c4bc', 0.5); buf.line(ax - 5, ay - 18.75, ax - 3, ay - 18.75, '#b8b4ac', 0.5);
    buf.ellipse(ax, ay - 23, 1.1, 1.1, (nx, ny) => nx + ny > 0.4 ? '#9a968e' : '#b2aea6'); buf.dot(ax - 0.5, ay - 23.5, '#e8e4dc');
    buf.outline(() => INK);
    return { buf, ax, ay, pre: (g2, D2) => ditherShadowPx(g2, ax * D2, (ay + 1) * D2, 6.5 * D2, 3 * D2, '34,18,28', 0.30) };
  }, c);
  drawSprite(c, e, x, y);
}

// Animated miniature koi fish swimming along the curved creek
export function drawIsoKoi(c, x, y, angle, variant, timeSec) {
  x = Math.round(x); y = Math.round(y);
  const bodies = ['#e86234', '#f8f2e4', '#f2b838'];
  const spots  = ['#fffaf0', '#d83828', '#2a2224'];
  const body = bodies[variant % bodies.length];
  const spot = spots[variant % spots.length];
  const bodyLo = css(mix(body, '#7a2a3a', 0.35)), bodyHi = css(mix(body, '#ffffff', 0.4));
  const sway = Math.sin(timeSec * 6.5 + variant * 2.1) * 0.35;
  const dx = Math.cos(angle), dy = Math.sin(angle);
  const tx = Math.cos(angle + Math.PI + sway), ty = Math.sin(angle + Math.PI + sway);
  const O = (col, ox, oy, rx, ry) => pOval(c, ox, oy, rx, ry, col, null);        // dense-aware ellipse
  const px1 = (col, ox, oy) => withDense(c, (D) => { c.fillStyle = col; c.fillRect(Math.round(ox * D), Math.round(oy * D), 1, 1); });
  O('rgba(18,40,52,0.34)', x + 0.5, y + 2.6, 2.2, 1.0);                                   // underwater shadow
  const fx = x + tx * 5, fy = y + ty * 5;                                                   // tail fan: two fin strokes either side of the tail line
  pLine(c, x + tx * 3.5, y + ty * 3.5, fx + ty * 1.2, fy - tx * 1.2, bodyLo, 1);
  pLine(c, x + tx * 3.5, y + ty * 3.5, fx - ty * 1.2, fy + tx * 1.2, bodyLo, 1);
  O(body, x + tx * 3.2 + 0.5, y + ty * 3.2 + 0.5, 1.0, 0.8);
  O(spot, x + tx * 2.2 + 0.5, y + ty * 2.2 + 0.5, 1.0, 0.7);
  O(body, x + tx * 1.4 + 0.5, y + ty * 1.4 + 0.5, 1.5, 1.2);
  O(body, x + 0.5, y + 0.5, 1.7, 1.4);
  O(spot, x + 0.2, y + 0.4, 0.7, 0.6);
  O(body, x + dx * 2 + 0.5, y + dy * 2 + 0.5, 1.3, 1.2);
  px1(bodyHi, x - 0.6 + dx * 2, y - 0.6 + dy * 2); px1(bodyHi, x - 0.8, y - 0.8);
  px1('#2a2224', x + dx * 2.8 + 0.2, y + dy * 2.8 - 0.4);                                   // eye
  pLine(c, x + 0.5 - dy * 1.2, y + 0.5 + dx * 1.2, x + 0.5 - dy * 2.2, y + 0.5 + dx * 2.2, bodyLo, 1);   // pectoral fin
}

// Outdoor tea-house bench draped with crimson mōsen felt cloth (customer seating #2B)
export function drawIsoMosenBench(c, i, j) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 13, 6.2);
  [[-0.24, -0.62], [0.24, -0.62], [-0.24, 0.62], [0.24, 0.62]].forEach(([oi, oj]) => {
    const b = toIso(i + oi, j + oj, 0);
    const top = toIso(i + oi, j + oj, 5.2);
    pLine(c, b[0], b[1], top[0], top[1], '#4c2c18', 2);
    pLine(c, b[0] - 1, b[1] - 1, top[0] - 1, top[1], '#8a5a34', 1);                  // lit left edge
  });
  isoBox(c, i - 0.34, j - 0.80, 0.68, 1.60, 1.0 / TZ, '#9e683e', '#56341c', '#744828', 4.6 / TZ, '#2e1b24');
  // felt cloth: top, right drop, front drop, each with weave lines and a fold
  pPoly(c, [
    toIso(i - 0.32, j - 0.78, 5.8), toIso(i + 0.32, j - 0.78, 5.8),
    toIso(i + 0.32, j + 0.78, 5.8), toIso(i - 0.32, j + 0.78, 5.8)
  ], '#c8342a', '#421412');
  pPoly(c, [
    toIso(i + 0.32, j - 0.78, 3.8), toIso(i + 0.32, j + 0.78, 3.8),
    toIso(i + 0.32, j + 0.78, 5.8), toIso(i + 0.32, j - 0.78, 5.8)
  ], '#9c221c', '#361010');
  pPoly(c, [
    toIso(i - 0.32, j + 0.78, 3.8), toIso(i + 0.32, j + 0.78, 3.8),
    toIso(i + 0.32, j + 0.78, 5.8), toIso(i - 0.32, j + 0.78, 5.8)
  ], '#b22c24', '#361010');
  pLine(c, ...toIso(i - 0.24, j - 0.72, 5.9), ...toIso(i - 0.24, j + 0.72, 5.9), '#e8584a', 1);
  pLine(c, ...toIso(i + 0.04, j - 0.72, 5.9), ...toIso(i + 0.04, j + 0.72, 5.9), '#b02a22', 1);            // fold shadow
  pLine(c, ...toIso(i + 0.22, j - 0.72, 5.9), ...toIso(i + 0.22, j + 0.72, 5.9), '#9c221c', 1);
  for (let k = -0.6; k <= 0.7; k += 0.35) {                                                                // hem fringe stitches on the drops
    pLine(c, ...toIso(i + 0.32, j + k, 3.8), ...toIso(i + 0.32, j + k, 4.8), '#c8342a', 1);
  }
  pLine(c, ...toIso(i + 0.32, j - 0.78, 4.8), ...toIso(i + 0.32, j + 0.78, 4.8), '#7c1a16', 1);
  pLine(c, ...toIso(i - 0.32, j + 0.78, 5.8), ...toIso(i + 0.32, j + 0.78, 5.8), '#d85a4a', 1);          // lit front hem
  const [tx, ty] = toIso(i, j - 0.02, 6.2);
  pRect(c, tx - 3, ty - 2, 6, 3, '#52341e', '#26140c');
  c.fillStyle = '#7a5434'; c.fillRect(tx - 3, ty - 2, 6, 1);
  c.fillStyle = '#f6eedc'; c.fillRect(tx - 2, ty - 3, 1, 2); c.fillRect(tx + 1, ty - 3, 1, 2);
  c.fillStyle = '#ffffff'; c.fillRect(tx - 2, ty - 3, 1, 1);
  c.fillStyle = 'rgba(255,250,240,0.55)'; c.fillRect(tx + 1, ty - 5 - (Math.floor(Date.now() / 400) % 2), 1, 1);
}

// Ambient glowing fireflies drifting over the koi stream and garden moss
export const isoFireflies = Array.from({ length: 12 }, (_, k) => ({
  i: 12.2 + hash2(k * 5, 31) * 5.6,
  j: -0.6 + hash2(k * 11, 47) * 10.2,
  ph: hash2(k * 3, 59) * Math.PI * 2
}));

const SHISHI_BASE = {};
export function drawIsoShishiOdoshi(c, i, j, sec) {
  const [x, y] = toIso(i, j, 0);
  const e = cachedSprite(SHISHI_BASE, 'b', (D) => {
    const buf = new PxBuf(34, 28, D), ax = 9, ay = 18;
    // bamboo posts behind the basin
    [[ax + 7, 12, '#6c8c50', '#8bb068', '#506e3b'], [ax + 9, 13, '#506e3b', '#6c8c50', '#3a5230']].forEach(([px, h, body, hi, lo], k) => {
      buf.vline(px - 1, ay - h, ay - 1, hi); buf.vline(px, ay - h, ay - 1, body); buf.vline(px + 1, ay - h, ay - 1, lo);
      buf.set(px - 1, ay - 7 + k * 2, '#c4e69e'); buf.hline(px - 1, px, ay - 7 + k * 2 - 1, '#2e4727');
    });
    // stone basin: lit rim left, shaded right, water surface with a highlight
    buf.ellipse(ax, ay, 7.5, 4.2, (nx, ny, xx, yy) => ny > 0.35 ? '#4e4a50' : nx < -0.3 ? '#9a979a' : nx > 0.45 ? '#5e5a5e' : '#737073');
    buf.ellipse(ax, ay - 1, 5.2, 2.5, (nx, ny) => ny < -0.35 ? '#6aa0b4' : ny > 0.4 ? '#3e6a7e' : '#4d7f94');
    buf.line(ax - 3.5, ay - 2, ax - 1.5, ay - 2, '#b8e4f2', 0.5); buf.dot(ax + 2, ay, '#8cc4d8');
    buf.outline(() => INK);
    return { buf, ax, ay, pre: (g, D2) => ditherShadowPx(g, (ax + 1) * D2, (ay + 3) * D2, 8.5 * D2, 2.2 * D2, '18,30,42', 0.26) };
  }, c);
  drawSprite(c, e, x, y);
  const rp = (sec * 0.85) % 1;                                          // ripple ring fades as it grows
  ringPx(c, x, y - 1, 1.4 + rp * 3.4, 0.7 + rp * 1.7, `rgba(215,245,255,${(1 - rp).toFixed(2)})`);
  const tilt = (sec % 3.6) > 3.1 ? 3 : 0;
  // the pivoting bamboo tube: lit top, body, dark underside, dark open mouth
  const tube = (x0, y0, x1, y1) => {
    pLine(c, x0, y0 - 1, x1, y1 - 1, '#a8c880', 1);
    pLine(c, x0, y0, x1, y1, '#8bb068', 1);
    pLine(c, x0, y0 + 1, x1, y1 + 1, '#5e7e42', 1);
    c.fillStyle = '#2e4727'; c.fillRect(x1, y1 - 1, 1, 3);
  };
  tube(x + 2, y - 7 - tilt, x + 12, y - 10 + tilt);
  if (tilt === 0) { pLine(c, x + 2, y - 7, x, y - 2, '#9ce0f5', 1); c.fillStyle = '#e4f8ff'; c.fillRect(x + 1, y - 5, 1, 1); }
}

export function drawIsoBridgeShadow(c) {
  const iC = bridgeCenterI, span = 1.44;
  pPoly(c, [
    toIso(iC - span, BRIDGE_J - 0.52, 0),
    toIso(iC + span, BRIDGE_J - 0.52, 0),
    toIso(iC + span + 0.16, BRIDGE_J + 0.78, 0),
    toIso(iC - span + 0.12, BRIDGE_J + 0.78, 0)
  ], 'rgba(18,30,42,0.28)', null);
  pPoly(c, [
    toIso(iC - span * 0.78, BRIDGE_J - 0.34, 0),
    toIso(iC + span * 0.78, BRIDGE_J - 0.34, 0),
    toIso(iC + span * 0.85, BRIDGE_J + 0.58, 0),
    toIso(iC - span * 0.72, BRIDGE_J + 0.58, 0)
  ], 'rgba(12,22,34,0.30)', null);
}

const IFIRE = {};
export function drawIsoCampfire(c, i, j, sec) {
  const [x, y] = toIso(i, j, 0);
  const e = cachedSprite(IFIRE, 'b', (D) => {
    const buf = new PxBuf(36, 24, D), ax = 18, ay = 13;
    const stones = [[-8,-1],[8,-1],[-5,-4],[5,-4],[0,-5],[-5,3],[5,3],[0,4]];
    buf.ellipse(ax, ay, 8.5, 4.5, (nx, ny, xx, yy) => ((xx + yy) & 1) ? '#3a2218' : '#4f322a');       // charred, ashy bed
    stones.slice().sort((a, b) => a[1] - b[1]).forEach(([dx, dy], k) => {
      const lo = ramp('#9c9392');
      buf.ellipse(ax + dx, ay + dy + 0.5, 2.3, 1.6, (nx, ny) => ny > 0.15 ? lo[1] : nx > 0.5 ? lo[1] : nx < -0.35 && ny < 0.1 ? lo[3] : lo[2]);
      buf.dot(ax + dx - 1.3, ay + dy - 0.5, k % 2 ? '#e4dcd6' : '#cfc7c2'); buf.dot(ax + dx - 0.8, ay + dy - 0.8, '#cfc7c2');
    });
    buf.rect(ax - 4, ay - 1, 8, 2, '#663c24'); buf.line(ax - 4, ay - 0.75, ax + 4, ay - 0.75, '#8a5a36', 0.5); buf.line(ax - 4, ay + 0.75, ax + 4, ay + 0.75, '#4a2a18', 0.5);
    buf.ellipse(ax + 4.2, ay, 0.8, 1.0, '#d8b890'); buf.ellipse(ax - 4.2, ay - 0.5, 0.7, 0.8, '#d8b890');
    buf.outline(() => INK);
    return { buf, ax, ay, pre: (g, D2) => ditherShadowPx(g, ax * D2, (ay + 2) * D2, 10.5 * D2, 4.5 * D2, '30,16,18', 0.30) };
  }, c);
  drawSprite(c, e, x, y);
  withDense(c, (D) => {
    for (let k = 0; k < 4; k++) if (hash2(k + Math.floor(sec * 9), 8) > 0.4) { c.fillStyle = k % 2 ? '#ff9a3c' : '#ffd05a'; c.fillRect((x - 3 + k * 2) * D, (y - 1) * D, D, Math.max(1, D >> 1)); }
  });
  drawFlame(c, x, y - 1, sec * 29, 1.1);
  const s1 = (sec * 16) % 14;
  const s2 = (sec * 21 + 7) % 14;
  withDense(c, (D) => {
    [[Math.round(x + Math.sin(sec * 4) * 3), Math.round(y - 10 - s1), s1], [Math.round(x + Math.cos(sec * 5) * 4), Math.round(y - 9 - s2), s2]].forEach(([sx2, sy2, sv]) => {
      c.fillStyle = sv < 9 ? '#ffd966' : '#d8903a'; c.fillRect(sx2 * D, sy2 * D, 1 + (D > 1 ? 1 : 0), 1 + (D > 1 ? 1 : 0));
      c.fillStyle = 'rgba(255,200,90,0.45)'; c.fillRect(sx2 * D, sy2 * D + 2, 1, 2);
    });
  });
}

// Namako-kabe garden wall: granite plinth with joints, tile band with white plaster diamonds, plaster band, kawara cap.
export function drawLowWallSegment(c, j0, j1) {
  const iIn = 10.26, iOut = 10.52;
  const WHL = 13;
  const b0 = toIso(iOut, j0, 0), b1 = toIso(iOut, j1, 0);
  const t1 = toIso(iOut, j1, WHL), t0 = toIso(iOut, j0, WHL);
  const xa = Math.round(b0[0]);
  const wlen = Math.abs(Math.round(b1[0]) - xa) || 1;
  faceFill(c, b0, b1, 0, 3, (t, z, x) => {                                              // granite plinth: two courses, staggered joints
    const k = Math.abs(x - xa);
    if (z === 0) return '#6e6862';
    if (z === 2) return '#a8a29a';
    return ((k + (z === 1 ? 4 : 0)) % 8 === 0) ? '#5e5852' : '#8e8880';
  });
  faceFill(c, b0, b1, 3, 8, (t, z, x) => {                                              // tile band + plaster diamond lattice
    const k = Math.abs(x - xa), zz = z - 3;
    const d1 = (k + zz) % 6, d2 = ((k - zz) % 6 + 6) % 6;
    if (d1 === 0 || d2 === 0) return (zz === 0 || zz === 4) ? '#c8c2b4' : '#ede8dc';
    return zz === 0 ? '#2a2c38' : (k + zz) % 11 === 5 ? '#4a5062' : '#3f4452';
  });
  faceFill(c, b0, b1, 8, WHL, (t, z) => z === 8 ? '#cfc4ae' : z >= WHL - 1 ? '#f6ecd8' : (z === 9 ? '#e2d8c2' : '#efe4cf'));
  pPoly(c, [t0, t1, toIso(iIn, j1, WHL), toIso(iIn, j0, WHL)], '#4e5364', '#222430');
  for (let k = 0; k <= wlen; k += 3) {                                                 // tile ridge lines on the cap
    const u = k / wlen;
    const a = toIso(iOut, lerp(j0, j1, u), WHL), b = toIso(iIn, lerp(j0, j1, u), WHL);
    pLine(c, a[0], a[1], b[0], b[1], '#6a7088', 1);
  }
  pLine(c, t0[0], t0[1], t1[0], t1[1], '#8a90a8', 1);                                   // lit cap edge
  pLine(c, b0[0], b0[1], t0[0], t0[1], '#422a1b', 1.5);
  pLine(c, b1[0], b1[1], t1[0], t1[1], '#2e2018', 1);
}

export function drawTaikoBridge(c) {
  const iC = bridgeCenterI;
  const span = 1.48, halfD = 0.58, archH = 0.58;
  const segs = 12;
  const arch = u => Math.sin(u * Math.PI) * archH;

  for (let s = 0; s < segs; s++) {
    const u0 = s / segs, u1 = (s + 1) / segs;
    const i0 = iC - span + u0 * span * 2, i1 = iC - span + u1 * span * 2;
    const a = toIso(i0, BRIDGE_J - halfD, (arch(u0) + 0.55) * TZ);
    const b = toIso(i1, BRIDGE_J - halfD, (arch(u1) + 0.55) * TZ);
    pLine(c, a[0], a[1], b[0], b[1], '#b83c2d', 2.5);
    pLine(c, a[0], a[1] - 1, b[0], b[1] - 1, '#e06450', 1);                              // lit top of the far rail
    if (s % 3 === 0) {
      const p0 = toIso(i0, BRIDGE_J - halfD, arch(u0) * TZ);
      pLine(c, p0[0], p0[1], a[0], a[1], '#8c281f', 2);
      pRect(c, a[0] - 1, a[1] - 2, 3, 2, '#f0c459', '#381e1c');
      c.fillStyle = '#fff0a8'; c.fillRect(a[0] - 1, a[1] - 2, 1, 1);
    }
  }
  for (let s = 0; s < segs; s++) {
    const u0 = s / segs, u1 = (s + 1) / segs;
    const i0 = iC - span + u0 * span * 2, i1 = iC - span + u1 * span * 2;
    const z0 = (arch(u0) + 0.08) * TZ, z1 = (arch(u1) + 0.08) * TZ;
    pPoly(c, [
      toIso(i0, BRIDGE_J - halfD, z0), toIso(i1, BRIDGE_J - halfD, z1),
      toIso(i1, BRIDGE_J + halfD, z1), toIso(i0, BRIDGE_J + halfD, z0)
    ], s % 2 === 0 ? '#c9935f' : '#ba8452', '#5e3c28');
    // plank: lit leading edge + wood grain flecks
    pLine(c, ...toIso(i0, BRIDGE_J - halfD + 0.04, z0), ...toIso(i0, BRIDGE_J + halfD - 0.04, z0), '#e2b47c', 1);
    const [gx, gy] = toIso((i0 + i1) / 2, BRIDGE_J + 0.05, (z0 + z1) / 2);
    c.fillStyle = s % 2 === 0 ? '#a87846' : '#9c6c3c'; c.fillRect(gx - 2, gy, 3, 1); c.fillRect(gx + 1, gy - 2, 2, 1);
    pPoly(c, [
      toIso(i0, BRIDGE_J + halfD, z0 - 0.14 * TZ), toIso(i1, BRIDGE_J + halfD, z1 - 0.14 * TZ),
      toIso(i1, BRIDGE_J + halfD, z1), toIso(i0, BRIDGE_J + halfD, z0)
    ], '#9e3326', '#301414');
    const [nx, ny] = toIso((i0 + i1) / 2, BRIDGE_J + halfD, (z0 + z1) / 2 - 0.07 * TZ);
    c.fillStyle = '#f2cc68'; c.fillRect(nx, ny, 1, 1);                                    // gold nail head on the fascia
  }
  for (let s = 0; s <= segs; s++) {
    const u = s / segs;
    const i = iC - span + u * span * 2;
    const z = (arch(u) + 0.08) * TZ;
    if (s % 3 === 0 || s === segs) {
      const b = toIso(i, BRIDGE_J + halfD, z);
      const top = toIso(i, BRIDGE_J + halfD, z + 0.48 * TZ);
      pLine(c, b[0], b[1], top[0], top[1], '#b83c2d', 2);
      pLine(c, b[0] - 1, b[1], top[0] - 1, top[1], '#e06450', 1);
      pRect(c, top[0] - 1, top[1] - 2, 3, 2, '#f2cc68', '#381e1c');                       // giboshi cap
      c.fillStyle = '#fff2b4'; c.fillRect(top[0] - 1, top[1] - 2, 1, 1);
    }
  }
  for (let s = 0; s < segs; s++) {
    const u0 = s / segs, u1 = (s + 1) / segs;
    const i0 = iC - span + u0 * span * 2, i1 = iC - span + u1 * span * 2;
    const a = toIso(i0, BRIDGE_J + halfD, (arch(u0) + 0.56) * TZ);
    const b = toIso(i1, BRIDGE_J + halfD, (arch(u1) + 0.56) * TZ);
    pLine(c, a[0], a[1], b[0], b[1], '#d14a38', 2.5);
    pLine(c, a[0], a[1] - 1, b[0], b[1] - 1, '#f07a62', 1);                              // lit top of the near rail
  }
}
