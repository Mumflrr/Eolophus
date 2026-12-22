// static/js/cafe/sprites/props.js
// Garden/outdoor props: Japanese maple / sakura tree (cached offscreen), shrub, chochin lantern, campfire.
// Pixel-art pass: clumped foliage with per-clump lighting and dark clump separation, bark-textured trunks with root flare,
// leaf litter, a ribbed paper lantern, and a stone-ringed fire with a stacked-row flame. Palettes, sizes, positions, signatures
// and the seasonMode / primSmooth cache keys are unchanged.

import { rs } from '../core/renderState.js';
import { hash2 } from '../core/util.js';
import { addRadialGlow } from '../core/primitives.js';
import { PxBuf, ramp, mix, foliage, cachedSprite, drawSprite, ditherShadow, ditherShadowPx, drawFlame, withDense } from '../core/pixelart.js';

const INK = '#2e1b24';

// Original 6-tone scalloped Japanese Maple (Momiji) / Cherry Blossom (Sakura) Tree
const TREE_CACHE = {};
export function drawJapaneseTree(c, cx, cy, size, variant) {
  const key = `${rs.seasonMode}:${size}:${variant}:${rs.primSmooth ? 1 : 0}`;
  const e = cachedSprite(TREE_CACHE, key, (D) => {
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
          ['#1b3d2c', '#295c3e', '#3c804e', '#58a85e', '#86cc74', '#c2ec92']
        ];
    const pal = palettes[variant % palettes.length];
    const r = size;
    const th = Math.round(r * 0.90);
    const pad = Math.ceil(r * 1.45) + 8;
    const cw = pad * 2, ch = Math.ceil(th + r * 1.7) + 18;
    const ax = pad, ay = ch - 10;
    const buf = new PxBuf(cw, ch, D);

    // leaf litter around the roots (2-pixel scraps in the two mid tones)
    for (let k = 0; k < 14; k++) {
      const a = hash2(k, variant + 3) * Math.PI * 2, d = 0.35 + hash2(k * 3, size) * 0.65;
      const lx = Math.round(ax + Math.cos(a) * r * 0.78 * d), ly = Math.round(ay + 3 + Math.sin(a) * 2.6 * d);
      buf.dot(lx, ly, pal[2 + (k % 2)]); buf.dot(lx + 0.5, ly, pal[2 + (k % 2)]); if (k % 3 === 0) buf.dot(lx + 1, ly, pal[2]);
    }

    // trunk: lit left face, shaded right face, vertical bark furrows, flared root base (textured per dense pixel)
    const tw = Math.max(6, Math.round(r * 0.34));
    const tx = ax - (tw >> 1);
    buf.each(tx - 3, ay - th, tx + tw + 3, ay + 2, (xd, yd, lx, ly) => {
      const u = (ly - (ay - th)) / th;
      const flare = u > 0.78 ? (u - 0.78) / 0.22 * 3 : 0;
      if (lx < tx - flare || lx >= tx + tw + flare) return null;
      const rel = (lx - (tx - flare)) / (tw + flare * 2);
      let col = rel < 0.28 ? '#926756' : rel < 0.66 ? '#6c493e' : '#4a2f28';
      if (hash2(xd, yd >> 2) > 0.80 && rel > 0.2 && rel < 0.9) col = rel < 0.6 ? '#5e3d34' : '#3a251f';
      if (hash2(xd + 9, yd) > 0.965 && rel < 0.66) col = '#b49e8a';
      return col;
    });
    buf.rect(tx - 3, ay - 3, tw + 6, 4, '#5e3d34'); buf.line(tx - 3, ay - 3, tx + tw + 3, ay - 3, '#7a5446', 0.5); buf.line(tx - 3, ay + 0.75, tx + tw + 3, ay + 0.75, '#3a251f', 0.5);

    const lobes = [
      [0, -th - r * 0.56, r * 0.94],
      [-r * 0.56, -th - r * 0.14, r * 0.72],
      [r * 0.56, -th - r * 0.10, r * 0.68],
      [-r * 0.25, -th - r * 0.95, r * 0.62],
      [r * 0.28, -th - r * 0.88, r * 0.58],
      [0, -th - r * 0.10, r * 0.58]
    ].map(([dx, dy, rad], i) => ({ x: ax + dx, y: ay + dy, rx: rad, ry: rad * 0.92, phase: variant + i * 1.7 }));
    foliage(buf, lobes, pal, { variant, gx: ax, gy: ay - th - r * 0.5, gsize: r * 1.15, scal: 0.085 });
    buf.outline(() => INK);
    return {
      buf, ax, ay,
      pre: (g, D) => ditherShadowPx(g, (ax + 1) * D, (ay + 3) * D, r * 0.95 * D, 3.2 * D, '38,18,32', 0.34)
    };
  }, c);
  drawSprite(c, e, cx, cy);
}

const SHRUB_CACHE = {};
export function drawShrub(c, sx, sy, w, h, hasBlossom) {
  sx = Math.round(sx); sy = Math.round(sy);
  const key = `${w}:${h}:${hasBlossom ? rs.seasonMode : 0}`;
  const e = cachedSprite(SHRUB_CACHE, key, (D) => {
    const pal = ['#1c2c20', '#244e2b', '#336b37', '#4e9148', '#78be5c', '#9cd876'];
    const pw = w + 12, ph = h + 12, ax = pw >> 1, ay = ph - 6;
    const buf = new PxBuf(pw, ph, D);
    const lobes = [
      { x: ax,     y: ay - h * 0.44, rx: w * 0.54, ry: h * 0.54 },
      { x: ax - 1, y: ay - h * 0.58, rx: w * 0.36, ry: h * 0.34 },
      { x: ax + w * 0.18, y: ay - h * 0.40, rx: w * 0.30, ry: h * 0.30 },
      { x: ax - w * 0.20, y: ay - h * 0.36, rx: w * 0.30, ry: h * 0.28 },
      { x: ax - 2, y: ay - h * 0.70, rx: w * 0.22, ry: h * 0.20 },
    ].map((l, i) => ({ ...l, phase: i * 1.9 }));
    foliage(buf, lobes, pal, { gx: ax, gy: ay - h * 0.5, gsize: Math.max(w, h) * 0.7, scal: 0.07, clump: 0.30 });
    buf.line(ax - 3, ay - h * 0.78, ax - 1.5, ay - h * 0.78, pal[5], 0.5);
    if (hasBlossom) {
      const sakura = rs.seasonMode === 'sakura';
      const col = sakura ? '#ffc4dc' : '#e85a40', hi = sakura ? '#fff0f6' : '#ffad76', lo = sakura ? '#d87fa2' : '#9e2a22';
      [[-3, -6], [2, -5], [0, -9], [-1, -4]].forEach(([bx, by]) => {                 // round blossoms, lit top-left
        buf.ellipse(ax + bx + 1, ay + by + 1, 1.25, 1.25, (nx, ny) => nx + ny > 0.5 ? lo : col);
        buf.dot(ax + bx + 0.4, ay + by + 0.4, hi); buf.dot(ax + bx + 0.9, ay + by + 0.4, hi);
      });
    }
    buf.outline(() => pal[0]);
    return { buf, ax, ay, pre: (g, D) => ditherShadowPx(g, (ax + 1) * D, (ay + 1) * D, w * 0.52 * D, 2.2 * D, '34,18,28', 0.30) };
  }, c);
  drawSprite(c, e, sx, sy);
}

// Paper lantern: lacquered top/bottom caps, red body with bamboo ribs, lit slit; glow is a live overlay.
const CHOCHIN_CACHE = {};
export function drawChochin(c, x, y, glowOn) {
  x = Math.round(x); y = Math.round(y);
  if (glowOn) addRadialGlow(c, x, y, 24, '255,156,74', 0.28);
  const e = cachedSprite(CHOCHIN_CACHE, glowOn ? 'on' : 'off', (D) => {
    const buf = new PxBuf(14, 20, D), ax = 7, ay = 10;
    const body = ramp('#d43828');
    buf.line(ax + 0.25, ay - 7, ax + 0.25, ay - 5, '#2e1b24', 0.5);                                         // hanging cord
    buf.ellipse(ax, ay, 3.9, 4.8, (nx, ny, px, py) => {
      let col = nx < -0.45 ? body[3] : nx < 0.25 ? body[2] : nx < 0.7 ? body[1] : body[0];
      if (ny > 0.25 && ny < 0.45) col = nx < 0.25 ? body[1] : body[0];
      return col;
    });
    // lit paper band (the slit that glows) + hot core
    const lit = glowOn ? ['#ffe08a', '#fff8cf'] : ['#f2d0aa', '#f2d0aa'];
    buf.rect(ax - 3, ay - 1, 6, 2, lit[0]);
    if (glowOn) buf.ellipse(ax - 0.5, ay, 1.6, 1.1, lit[1]);
    buf.line(ax - 2, ay - 1.75, ax + 1.5, ay - 1.75, '#9e221c', 0.5); buf.line(ax - 2, ay + 1.75, ax + 1.5, ay + 1.75, '#9e221c', 0.5);
    // lacquer caps
    buf.rect(ax - 2, ay - 5, 4, 1, '#26161c'); buf.dot(ax - 1.75, ay - 4.75, '#4a3038');
    buf.rect(ax - 2, ay + 4, 4, 1, '#26161c'); buf.dot(ax - 1.75, ay + 4.25, '#4a3038');
    // tassel: cord, knot, three fine strands
    buf.line(ax, ay + 5, ax, ay + 7, '#e8c260', 0.5); buf.ellipse(ax, ay + 7.6, 0.8, 0.6, '#d8a838');
    [-0.7, 0, 0.7].forEach((o) => buf.line(ax + o, ay + 8, ax + o * 1.4, ay + 9.4, o ? '#d8a838' : '#e8c260', 0.5));
    buf.outline(() => '#2a161c');
    return { buf, ax, ay };
  }, c);
  drawSprite(c, e, x, y);
}

// Campfire: cached ring of stones + crossed logs, live stacked-row flame, embers and rising sparks.
const FIRE_CACHE = {};
export function drawCampfire(c, x, y, tick, glowOn) {
  x = Math.round(x); y = Math.round(y);
  if (glowOn) addRadialGlow(c, x, y - 2, 42, '255,168,66', 0.30);
  const e = cachedSprite(FIRE_CACHE, 'base', (D) => {
    const buf = new PxBuf(32, 22, D), ax = 16, ay = 12;
    const ring = [[-7,0],[-5,2],[-1,3],[3,3],[6,1],[7,-1],[4,-3],[0,-3],[-4,-3],[-6,-1]];
    // far stones first, near stones last so the ring wraps the fire
    ring.slice().sort((a, b) => a[1] - b[1]).forEach(([ox, oy], idx) => {
      const lo = idx % 2 ? '#848078' : '#706c66', st = ramp(lo);
      buf.ellipse(ax + ox + 0.5, ay + oy, 2.2, 1.5, (nx, ny) => ny > 0.1 ? st[1] : nx < 0 ? '#bab6ae' : st[2]);
      buf.dot(ax + ox - 0.8, ay + oy - 0.8, '#d6d2c8'); buf.dot(ax + ox - 0.3, ay + oy - 0.8, '#d6d2c8');
    });
    buf.ellipse(ax, ay, 4.5, 2.2, (nx, ny, px, py) => ((px + py) & 1) ? '#2a1610' : '#3a221c');         // ash + char bed
    buf.ellipse(ax, ay, 2.2, 1.0, (nx, ny, xd, yd) => ((xd + yd) & 1) ? '#e86824' : '#c8501c');
    // crossed logs: lit top edge, dark underside, pale cut ends with growth rings (fine lines on the dense grid)
    const logA = [[-4, 1], [4, -1]], logB = [[-3, -2], [4, 1]];
    [[logA, '#583220', '#7a4a2c', '#2e1810'], [logB, '#442416', '#64381f', '#26120a']].forEach(([[p0, p1], base, top, bot]) => {
      [[0.9, bot], [0.4, bot], [-0.1, base], [-0.6, base], [-1.1, top]].forEach(([o, col]) => buf.line(ax + p0[0], ay + p0[1] + o, ax + p1[0], ay + p1[1] + o, col, 0.5));
      buf.ellipse(ax + p1[0] + 0.8, ay + p1[1] - 0.2, 0.9, 1.1, (nx, ny, xd, yd, d) => d > 0.55 ? '#b89468' : '#d8b890');
    });
    buf.outline(() => '#2a1c20');
    return { buf, ax, ay, pre: (g, D) => ditherShadowPx(g, ax * D, (ay + 2) * D, 9.5 * D, 3 * D, '30,16,18', 0.38) };
  }, c);
  drawSprite(c, e, x, y);

  // embers glowing between the logs (1 dense px), flame, then sparks that drift up and fade
  withDense(c, (D) => {
    for (let k = 0; k < 4; k++) {
      if (hash2(k + Math.floor(tick / 3), 5) > 0.45) { c.fillStyle = k % 2 ? '#ff9a3c' : '#ffd05a'; c.fillRect((x - 3 + k * 2) * D, (y - 1 + (k % 2)) * D, D, Math.max(1, D >> 1)); }
    }
  });
  drawFlame(c, x, y - 1, tick, 1);
  const s1 = (tick * 1.2) % 18, s2 = (tick * 1.5 + 9) % 18;
  withDense(c, (D) => {
    const spark = (sx, sy, k) => {
      c.fillStyle = k < 12 ? '#ffd662' : '#d8903a'; c.fillRect(sx * D, Math.round(sy * D), 1 + (D > 1 ? 1 : 0), 1 + (D > 1 ? 1 : 0));
      c.fillStyle = 'rgba(255,200,90,0.45)'; c.fillRect(sx * D, Math.round(sy * D) + 2, 1, 2);
    };
    spark(x + Math.round(Math.sin(tick * 0.2) * 3), y - 11 - s1, s1);
    spark(x + Math.round(Math.cos(tick * 0.25) * 4), y - 10 - s2, s2);
  });
}
