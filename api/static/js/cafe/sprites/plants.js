// static/js/cafe/sprites/plants.js
// Roji Garden: the four model species, per-species plant art and the ceramic planter.
// Pixel-art pass (density-aware: baked at the frame's dense grid, so edges, midribs and outlines are 1 dense px like the furniture): every plant and the planter are hand-built pixel sprites (hue-shifted ramps, lit/shaded leaf halves,
// separated overlapping leaves, selective outlines) baked once into offscreen canvases. Species data, colours, stage logic,
// geometry, sway and the draw signature are unchanged. The upper part of each plant still takes the idle sway.

import { PxBuf, ramp, stamp, leafPixels, selOut, mix, cachedSprite, drawSprite, drawSwaySprite, ringPx, ditherShadow, ditherShadowPx, withDense, INK } from '../core/pixelart.js';
import { addRadialGlow } from '../core/primitives.js';

// Four interactive tea/garden species mapped to LLM harness parameters
export const SPECIES = {
  coffee:   { id: 'coffee',   name: 'Coffee Arabica',    model: 'Frontier-Reasoner', baseTemp: 0.25, workMult: 1.15, role: 'High Reasoning',        leaf: [38,118,60],   leafHi: [66,154,84],   accent: [216,48,54] },
  lavender: { id: 'lavender', name: 'French Lavender',   model: 'Creative-Muse',     baseTemp: 0.85, workMult: 1.00, role: 'Expressive / Ideation', leaf: [112,146,124], leafHi: [148,176,158], accent: [146,92,216] },
  matcha:   { id: 'matcha',   name: 'Ceremonial Matcha', model: 'Local-Fast-8B',     baseTemp: 0.50, workMult: 0.85, role: 'Balanced / Coding',     leaf: [36,148,74],   leafHi: [132,214,82],  accent: [162,232,96] },
  mint:     { id: 'mint',     name: 'Peppermint',        model: 'Rapid-Lite-3B',     baseTemp: 0.10, workMult: 0.65, role: 'Fast / Low Latency',    leaf: [42,158,136],  leafHi: [86,196,174],  accent: [248,252,250] }
};
export const SPECIES_KEYS = Object.keys(SPECIES);
export const STAGE_NAMES = ['Sprout', 'Bushy', 'Blooming'];

// ───────────── plant sprites ─────────────
// Plant space: (0,0) = soil centre, y grows upward (negative). Sprite buffer origin sits at (OX, OY).
const PW = 30, PH = 32, OX = 15, OY = 28;
const CUT = OY - 8;                       // rows above this (dy < -8) take the idle sway, as before
const PLANT_CACHE = {};

function buildPlant(sp, stage, D) {
  const buf = new PxBuf(PW, PH, D);
  const bP = (dx, dy) => [OX + dx, OY + dy];
  const leafR = ramp(sp.leaf), hiR = ramp(sp.leafHi), accR = ramp(sp.accent);
  const darkR = ramp(sp.leaf.map(v => Math.round(v * 0.72)));
  const sepLeaf = (c) => mix(c, INK, 0.62);

  // one leaf between two plant-space points
  const L = (b, t, w, r = leafR, opts) => {
    const [bx, by] = bP(b[0], b[1]), [tx, ty] = bP(t[0], t[1]);
    stamp(buf, leafPixels(buf, bx, by, tx, ty, w, r, opts), sepLeaf);
  };
  const S = (a, b, r, thick = 1) => {                         // stem: shaded 1px line (lit pixel on the left/top)
    const [ax, ay] = bP(a[0], a[1]), [bx, by] = bP(b[0], b[1]);
    buf.line(ax, ay, bx, by, r[2], thick);
    buf.line(ax - 0.5, ay, bx - 0.5, by, r[3], 0.5);
  };
  const dot = (dx, dy, c) => buf.set(OX + dx, OY + dy, c);          // a whole logical pixel (flower parts)
  const glint = (dx, dy, c) => buf.dot(OX + dx + 0.25, OY + dy + 0.25, c);   // ONE dense pixel

  if (sp.id === 'coffee') {
    // Coffea arabica: upright woody stem, glossy dark paired leaves in tiers, red cherries in the leaf axils
    const wood = ramp('#5a3d26');
    buf.line(OX + 0.25, OY, OX + 0.25, OY - 13, wood[2], 1); buf.line(OX - 0.25, OY - 1, OX - 0.25, OY - 11, wood[3], 0.5); buf.line(OX + 0.75, OY - 1, OX + 0.75, OY - 9, wood[1], 0.5);
    L([0, -1], [-7, -3], 4, darkR); L([0, -1], [7, -3], 4, darkR);
    L([0, -4], [-6, -8], 4); L([0, -4], [6, -8], 4);
    L([0, -7], [-5, -12], 4); L([0, -7], [5, -12], 4);
    L([0, -10], [-3, -16], 3); L([0, -10], [3, -16], 3);
    L([0, -11], [0, -17], 3, hiR);
    if (stage >= 2) {
      [[-4, -6], [3, -7], [-2, -11], [2, -3]].forEach(([dx, dy]) => {                  // cherries: round, lit top-left, inked where they cross leaves
        const x = OX + dx + 1, y = OY + dy + 1, ink = mix(sp.accent, INK, 0.78);
        buf.ellipse(x, y, 1.9, 1.9, (nx, ny, xd, yd) => buf.hasD(xd, yd) && Math.hypot(nx, ny) > 0.62 ? ink : null);
        buf.ellipse(x, y, 1.15, 1.15, (nx, ny) => nx + ny > 0.45 ? accR[1] : accR[2]);
        buf.dot(x - 0.6, y - 0.6, '#ff8a8a'); buf.dot(x - 0.1, y - 0.6, '#ffb0b0');
      });
      buf.ellipse(OX, OY - 14, 1.6, 1.3, (nx, ny) => ny > 0.3 ? '#f4e2a0' : '#fff6ee');   // blossom cluster at the crown
      glint(-1, -15, '#ffffff');
    }
  } else if (sp.id === 'lavender') {
    // Lavandula: clump of narrow grey-green blades, tall wiry stems topped with purple flower spikes
    buf.ellipse(OX, OY - 1.5, 4, 1.8, (nx, ny) => ny > 0.3 ? darkR[1] : nx < -0.3 ? darkR[3] : darkR[2]);
    [[-6, -9], [-4, -12], [-2, -13], [0, -14], [2, -13], [4, -12], [6, -9]].forEach(([tx, ty], k) => {
      const bx = (k - 3) * 0.7;
      const col = k % 2 ? hiR : leafR;
      buf.line(OX + bx, OY - 2, OX + tx, OY + ty, (t) => t > 0.75 ? col[3] : col[2], 0.75);
      if (k % 2 === 0) buf.line(OX + bx + 0.6, OY - 2, OX + tx + 0.6, OY + ty + 0.8, col[1], 0.5);
    });
    if (stage >= 2) {
      [[-7, -15], [-3, -18], [1, -20], [5, -17], [8, -13]].forEach(([tx, ty], k) => {
        buf.line(OX + (k - 2) * 0.9, OY - 3, OX + tx + 0.5, OY + ty + 6, hiR[2], 0.5);
        for (let r = 0; r < 6; r++) {                                   // flower spike: staggered buds, three tones, paler at the tip
          const py = OY + ty + r + 0.5, px = OX + tx + 0.5 + (r % 2 ? 0.45 : -0.35);
          const tone = r === 0 ? '#d7bdf7' : r % 2 ? accR[2] : '#7a46b8';
          buf.ellipse(px, py, 0.95, 0.8, (nx, ny) => (nx < -0.2 && ny < 0) ? accR[3] : nx > 0.35 ? accR[1] : tone);
        }
        buf.dot(OX + tx + 0.4, OY + ty - 0.6, accR[0]);
      });
    }
  } else if (sp.id === 'matcha') {
    // Camellia sinensis: dense dome of serrated bright leaves; in flower: pale new-growth tips and a white blossom
    buf.ellipse(OX, OY - 5, 7, 5, (nx, ny, xd, yd) => nx > 0.2 || ny > 0.4 ? darkR[1] : ((xd + yd) % 3 === 0 ? darkR[3] : darkR[2]));
    [[-7, -5], [-6, -9], [-3, -12], [0, -13], [3, -12], [6, -9], [7, -5], [-4, -6], [4, -6], [0, -8]].forEach(([tx, ty], k) => {
      const bx = tx * 0.25, byy = -3 + (k > 6 ? -1 : 0);
      L([bx, byy], [tx, ty], 4, k % 2 ? leafR : ramp('#2a8a52'), { widest: 0.5 });
    });
    if (stage >= 2) {
      L([0, -12], [-4, -17], 3, accR); L([0, -12], [4, -17], 3, accR); L([0, -12], [0, -19], 3, accR);
      const fx = OX + 4.5, fy = OY - 9.5;                                  // white five-petal blossom with a yellow centre
      for (let k = 0; k < 5; k++) { const a = k / 5 * Math.PI * 2 - 1.2; buf.ellipse(fx + Math.cos(a) * 1.15, fy + Math.sin(a) * 1.15, 0.8, 0.8, (nx, ny) => (nx + ny > 0.5) ? '#e6dccd' : '#fffaf0'); }
      buf.ellipse(fx, fy, 0.75, 0.75, '#f2c230'); buf.dot(fx - 0.3, fy - 0.3, '#ffe27a');
    }
  } else {
    // Mentha: three upright stems, staggered pairs of pointed serrated leaves; in flower: pale whorled heads at the tips
    const stemR = ramp('#2f7a60');
    [[-5, -11, [-3, -6, -9]], [0, -15, [-4, -7, -10, -13]], [5, -11, [-3, -6, -9]]].forEach(([sx0, ty, hs]) => {
      S([sx0 + 0.5, 0], [sx0 + 0.5, ty], stemR, 1);
      hs.forEach((h, k) => {
        L([sx0, h], [sx0 - 4, h - 2], 3, k % 2 ? leafR : hiR);
        L([sx0, h], [sx0 + 4, h - 2], 3, k % 2 ? hiR : leafR);
      });
      L([sx0, ty + 1], [sx0, ty - 3], 3, hiR);
      if (stage >= 2) {
        buf.ellipse(OX + sx0 + 0.5, OY + ty - 4.5, 2.4, 2.0, (nx, ny, xd, yd) => nx > 0.3 ? '#c9b8ec' : ((xd + 2 * yd) % 5 === 0 ? '#e0d4f6' : '#f4eefc'));
        buf.ellipse(OX + sx0 + 0.5, OY + ty - 4.5, 2.4, 2.0, (nx, ny, xd, yd) => (Math.hypot(nx, ny) > 0.86 ? '#8f7cb4' : null));
        glint(sx0 - 0.6, ty - 5.6, '#ffffff');
      }
    });
  }
  buf.outline(selOut);
  return { buf, ax: OX, ay: OY };
}

// ───────────── planter sprite ─────────────
const POT_W = 22, POT_H = 18, PX0 = 11, PY0 = 13;            // sprite origin = pot base centre (x, y)
const POT_CACHE = {};

function buildPot(kind, D) {
  const buf = new PxBuf(POT_W, POT_H, D);
  const base = kind === 'empty' ? '#5e4a3c' : kind === 'loaded' ? '#386e56' : '#324d6e';
  const hi   = kind === 'empty' ? '#8a6e58' : kind === 'loaded' ? '#5ea484' : '#5e84b0';
  const rim  = kind === 'empty' ? '#74594a' : kind === 'loaded' ? '#4a886c' : '#406288';
  const b = ramp(base), h = ramp(hi), r = ramp(rim);
  const x = PX0, y = PY0;

  // glazed body: tapered trapezoid with soft-banded lit left / base / shaded right, bounce light, subtle horizontal throwing lines
  buf.poly([[x - 6, y - 8], [x + 6, y - 8], [x + 5, y], [x - 5, y]], (xd, yd, u, v) => {
    let c = u < 0.16 ? h[2] : u < 0.38 ? b[3] : u < 0.70 ? b[2] : u < 0.90 ? b[1] : b[0];
    if (u > 0.9 && v > 0.55) c = b[1];                                              // bounce light
    if (u > 0.16 && u < 0.9 && ((yd + 1) % (3 * D)) === 0 && v > 0.15 && v < 0.85) c = u < 0.7 ? b[1] : b[0];   // throwing rings
    if (v > 0.93) c = b[0];                                                          // foot
    if (v < 0.14) c = u < 0.5 ? b[1] : b[0];                                         // shadow under the rim
    return c;
  });
  buf.line(x - 4, y - 7, x - 4, y - 3.5, h[3], 0.5);                               // glaze streak (1 dense px wide)
  buf.dot(x - 4, y - 7, h[4]); buf.dot(x - 4, y - 6.5, h[4]); buf.dot(x - 3.5, y - 2.2, h[3]);
  // rim: thick lip seen from slightly above, lit on the left, with a bevel line
  buf.ellipse(x, y - 9, 7.4, 2.6, (nx, ny) => nx < -0.45 ? r[3] : nx > 0.5 ? r[1] : ny > 0.35 ? r[1] : r[2]);
  buf.ellipse(x, y - 9, 7.4, 2.6, (nx, ny, xd, yd, d) => (d > 0.78 && ny < -0.2 && nx < 0.3) ? r[3] : null);
  // soil / interior
  if (kind === 'empty') {
    buf.ellipse(x, y - 9.4, 5.4, 1.6, (nx, ny) => ny > 0.3 ? '#17100c' : '#241711');
    buf.line(x - 4, y - 9, x - 2, y - 9, '#3b2a1d', 0.5); buf.line(x + 1, y - 10, x + 3, y - 10, '#3b2a1d', 0.5);     // rake furrows
    buf.line(x - 4, y - 8.4, x - 2, y - 8.4, '#17100c', 0.5); buf.line(x + 1, y - 8.4, x + 3, y - 8.4, '#17100c', 0.5);
    buf.ellipse(x + 2, y - 10.5, 2.4, 1.6, (nx, ny, xd, yd) => nx < -0.1 && ny < 0.2 ? '#d4cfc2' : ny > 0.3 ? '#6e6a62' : ((xd + yd) % 4 === 0 ? '#8c867a' : '#a09a8e'));
  } else {
    buf.ellipse(x, y - 9.4, 5.4, 1.6, (nx, ny, xd, yd) => (xd + yd) % 3 === 0 ? '#6c4932' : ny > 0.2 ? '#3a2616' : '#4c3222');
    buf.dot(x - 2, y - 10, '#7c5a40'); buf.dot(x + 2, y - 9, '#3a2616');
  }
  buf.outline((n) => mix(n, '#22151e', 0.84));
  return { buf, ax: PX0, ay: PY0 };
}

// Ceramic Roji planter. empty → dark raked soil + stone marker (no foliage);
// unloaded model → healthy Bushy plant; loaded / hot model → Blooming plant + emerald ring.
export function drawGardenPlanter(c, x, y, slot, isHover, isWatering, frameTick) {
  x = Math.round(x); y = Math.round(y);
  ditherShadow(c, x, y + 1, 8.5, 2.6, '34,18,28', 0.36);

  if (slot.loaded) ringPx(c, x, y + 1, 10.5, 5, '#6ee788');
  if (isHover) ringPx(c, x, y + 1, 12.5, 6, '#ffe066');

  const kind = slot.empty ? 'empty' : slot.loaded ? 'loaded' : 'idle';
  drawSprite(c, cachedSprite(POT_CACHE, kind, (D) => buildPot(kind, D), c), x, y);
  if (slot.empty) return;

  const sp = SPECIES[slot.species];
  const stage = slot.stage >= 2 ? 2 : 1;
  const sway = Math.round(Math.sin(frameTick * 0.14 + slot.slotIndex) * 0.6);
  const e = cachedSprite(PLANT_CACHE, sp.id + stage, (D) => buildPlant(sp, stage, D), c);
  drawSwaySprite(c, e, x, y - 10, CUT, sway);
  if (slot.stage >= 2) {
    const pulse = 0.5 + 0.5 * Math.sin(frameTick * 0.35 + slot.slotIndex * 1.7);
    addRadialGlow(c, x + sway, y - 18, 11, sp.accent.join(','), 0.10 + 0.08 * pulse);
  }

  if (isWatering) {
    // Watering-can arc: falling drops (2px, lit tip) + sparkles over the plant
    for (let k = 0; k < 4; k++) {
      const dy = (frameTick * 1.4 + k * 5) % 14;
      const px = x - 6 + k * 2 + sway, py = Math.round(y - 26 + dy);
      c.fillStyle = '#7cc4f0'; c.fillRect(px, py + 1, 1, 1);
      c.fillStyle = k % 2 ? '#a8dcff' : '#e2f6ff'; c.fillRect(px, py, 1, 1);
    }
    const sp2 = Math.floor(frameTick / 2) % 3;
    c.fillStyle = '#fff6b0';
    c.fillRect(x - 7 + sp2 * 6, y - 22 - sp2, 1, 1);
    c.fillRect(x + 6 - sp2 * 4, y - 20 + sp2, 1, 1);
    c.fillStyle = 'rgba(255,246,176,0.55)';
    c.fillRect(x - 8 + sp2 * 6, y - 22 - sp2, 1, 1); c.fillRect(x - 6 + sp2 * 6, y - 22 - sp2, 1, 1);
    c.fillRect(x - 7 + sp2 * 6, y - 23 - sp2, 1, 1); c.fillRect(x - 7 + sp2 * 6, y - 21 - sp2, 1, 1);
  }
}
