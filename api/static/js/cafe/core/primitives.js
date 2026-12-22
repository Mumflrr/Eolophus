// static/js/cafe/core/primitives.js
// Pixel-art drawing primitives (ported unchanged apart from reading rs.* instead of closure vars),
// plus composite furniture helpers: isoBox, isoBoxPx, isoLeg(s), isoTable, isoCounter.
//
// WHY THE NEW HELPERS: the +i (right) and +j (left) faces are the two a 2:1 camera can see.
// Several desks were hand-built from ONE pPoly front face + a top, so the other visible face was
// missing and nothing held the top up. isoTable / isoCounter always draw every visible face and,
// for tables, four legs.

import { rs } from './renderState.js';
import { OLC, EYC } from './constants.js';
import { toIso, TZ } from './iso.js';
import { bandTone, surfShade } from './util.js';

// ── basic primitives ───────────────────────────────────────────────────

// Outlined crisp pixel rectangle (1px border drawn outside the inner fill)
export function pRect(c, x, y, w, h, fill, out = '#2e1b24') {
  if (!rs.primSmooth && c.denseD > 1) {
    const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
    try { pRect(c, x * D, y * D, w * D, h * D, fill, out); } finally { c.restore(); c.denseD = D; }
    return;
  }
  const rx = Math.round(x), ry = Math.round(y);
  const rw = Math.max(0, Math.round(w)), rh = Math.max(0, Math.round(h));
  if (rw === 0 || rh === 0) return;
  if (out) {
    c.fillStyle = out;
    c.fillRect(rx - 1, ry - 1, rw + 2, rh + 2);
  }
  if (fill) {
    if (rs.styleSurface > 0 && !rs.primSmooth && rh >= 5) {
      for (let r = 0; r < rh; r++) { c.fillStyle = bandTone(fill, (r + 0.5) / rh, rh); c.fillRect(rx, ry + r, rw, 1); }
    } else {
      c.fillStyle = fill;
      c.fillRect(rx, ry, rw, rh);
    }
  }
}

// Outlined pixel ellipse (smooth ellipses when AA is on, pixel loop when off)
export function pOval(c, cx, cy, rx, ry, fill, out = '#2e1b24') {
  if (!rs.primSmooth && c.denseD > 1) {
    const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
    try { pOval(c, cx * D, cy * D, rx * D, ry * D, fill, out); } finally { c.restore(); c.denseD = D; }
    return;
  }
  if (rs.primSmooth) {
    if (out) {
      c.fillStyle = out;
      c.beginPath();
      c.ellipse(cx + 0.5, cy + 0.5, Math.max(0.5, rx + 0.85), Math.max(0.5, ry + 0.85), 0, 0, Math.PI * 2);
      c.fill();
    }
    c.fillStyle = fill;
    c.beginPath();
    c.ellipse(cx + 0.5, cy + 0.5, Math.max(0.4, rx), Math.max(0.4, ry), 0, 0, Math.PI * 2);
    c.fill();
    return;
  }
  const x0 = Math.floor(cx - rx - 1), x1 = Math.ceil(cx + rx + 1);
  const y0 = Math.floor(cy - ry - 1), y1 = Math.ceil(cy + ry + 1);
  if (out) {
    c.fillStyle = out;
    for (let py = y0; py <= y1; py++) {
      for (let px = x0; px <= x1; px++) {
        const dx = (px - cx) / (rx + 1), dy = (py - cy) / (ry + 1);
        if (dx * dx + dy * dy <= 1) c.fillRect(px, py, 1, 1);
      }
    }
  }
  c.fillStyle = fill;
  for (let py = y0; py <= y1; py++) {
    for (let px = x0; px <= x1; px++) {
      const dx = (px - cx) / rx, dy = (py - cy) / ry;
      if (dx * dx + dy * dy <= 1) c.fillRect(px, py, 1, 1);
    }
  }
}

// Hard-pixel polygon fill: pixel (x,y) is filled when the integer point (x,y) lies inside the polygon (even-odd, half-open rows).
function fillPolyPixels(c, pts, fill) {
  const n = pts.length;
  let minY = Infinity, maxY = -Infinity;
  for (let k = 0; k < n; k++) { if (pts[k][1] < minY) minY = pts[k][1]; if (pts[k][1] > maxY) maxY = pts[k][1]; }
  const xs = [];
  for (let y = Math.ceil(minY); y <= Math.floor(maxY); y++) {
    xs.length = 0;
    for (let k = 0; k < n; k++) {
      const a = pts[k], b = pts[(k + 1) % n];
      if ((a[1] <= y && b[1] > y) || (b[1] <= y && a[1] > y)) xs.push(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
    }
    xs.sort((p, q) => p - q);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const xa = Math.ceil(xs[i] - 1e-6), xb = Math.floor(xs[i + 1] + 1e-6);
      if (xb >= xa) {
        if (rs.styleSurface > 0) c.fillStyle = bandTone(fill, (y - minY) / Math.max(1, maxY - minY), maxY - minY);
        c.fillRect(xa, y, xb - xa + 1, 1);
      }
    }
  }
}

// Outlined pixel polygon (stroked when smooth, Bresenham when hard-pixel)
export function pPoly(c, pts, fill, out = '#2e1b24') {
  if (!pts || pts.length < 3) return;
  if (!rs.primSmooth && c.denseD > 1) {
    const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
    try { pPoly(c, pts.map((p) => [p[0] * D, p[1] * D]), fill, out); } finally { c.restore(); c.denseD = D; }
    return;
  }
  // Align stroked polygons to pixel centers so axis-aligned walls/ledges resolve cleanly at 1px
  const off = (rs.primSmooth && out) ? 0.5 : 0;
  c.beginPath();
  c.moveTo(pts[0][0] + off, pts[0][1] + off);
  for (let k = 1; k < pts.length; k++) {
    c.lineTo(pts[k][0] + off, pts[k][1] + off);
  }
  c.closePath();
  if (fill) {
    c.fillStyle = fill;
    // Non-smooth + outlined: rasterise the fill on the same pixel grid as the Bresenham outline.
    if (!rs.primSmooth && out) fillPolyPixels(c, pts, fill);
    else c.fill();
  }
  if (out) {
    if (rs.primSmooth) {
      c.strokeStyle = out;
      c.lineWidth = 1;
      c.lineJoin = 'round';
      c.stroke();
    } else {
      for (let k = 0; k < pts.length; k++) {
        const p0 = pts[k];
        const p1 = pts[(k + 1) % pts.length];
        pLine(c, p0[0], p0[1], p1[0], p1[1], out, 1);
      }
    }
  }
}

// Pixel-art line (AA strokes when smooth, integer Bresenham when hard-pixel)
export function pLine(c, x1, y1, x2, y2, col, lw = 1) {
  if (!isFinite(x1) || !isFinite(y1) || !isFinite(x2) || !isFinite(y2)) return;
  if (!rs.primSmooth && c.denseD > 1) {
    const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
    try { pLine(c, x1 * D, y1 * D, x2 * D, y2 * D, col, lw > 1.25 ? Math.max(2, Math.round(lw * D * 0.6)) : 1); } finally { c.restore(); c.denseD = D; }
    return;
  }
  if (!rs.primSmooth && lw <= 1.25) {
    let ix1 = Math.round(x1), iy1 = Math.round(y1);
    const ix2 = Math.round(x2), iy2 = Math.round(y2);
    const dx = Math.abs(ix2 - ix1), dy = Math.abs(iy2 - iy1);
    const sx = ix1 < ix2 ? 1 : -1, sy = iy1 < iy2 ? 1 : -1;
    let err = dx - dy;
    c.fillStyle = col;
    while (true) {
      c.fillRect(ix1, iy1, 1, 1);
      if (ix1 === ix2 && iy1 === iy2) break;
      const e2 = err << 1;
      if (e2 > -dy) { err -= dy; ix1 += sx; }
      if (e2 < dx) { err += dx; iy1 += sy; }
    }
    return;
  }
  if (!rs.primSmooth) {
    // Thick line, hard pixels: Bresenham with an n-pixel span across the minor axis (canvas stroke() would blend edges).
    const n = Math.max(2, Math.round(lw)), lead = n >> 1;
    let ix1 = Math.round(x1), iy1 = Math.round(y1);
    const ix2 = Math.round(x2), iy2 = Math.round(y2);
    const dx = Math.abs(ix2 - ix1), dy = Math.abs(iy2 - iy1);
    const sx = ix1 < ix2 ? 1 : -1, sy = iy1 < iy2 ? 1 : -1;
    let err = dx - dy;
    c.fillStyle = col;
    while (true) {
      if (dx >= dy) c.fillRect(ix1, iy1 - lead, 1, n); else c.fillRect(ix1 - lead, iy1, n, 1);
      if (ix1 === ix2 && iy1 === iy2) break;
      const e2 = err << 1;
      if (e2 > -dy) { err -= dy; ix1 += sx; }
      if (e2 < dx) { err += dx; iy1 += sy; }
    }
    return;
  }
  const off = (rs.primSmooth && lw <= 1.25) ? 0.5 : 0;
  c.strokeStyle = col;
  c.lineWidth = lw;
  c.lineCap = lw <= 1.25 ? 'round' : 'butt';
  c.beginPath();
  c.moveTo(x1 + off, y1 + off);
  c.lineTo(x2 + off, y2 + off);
  c.stroke();
}

export function addRadialGlow(c, x, y, r, rgb, alpha) {
  const g = c.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, `rgba(${rgb},${alpha})`);
  g.addColorStop(0.5, `rgba(${rgb},${alpha * 0.35})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  c.fillStyle = g;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fill();
}

// Blit a 2D RGB sprite grid onto a canvas with optional horizontal flip & top rim light.
// Dense mode: if the grid carries a 2× twin (S.hi, built by hiResGrid in pixelart.js) and the context is dense, the twin is
// drawn on the dense grid (1-dense-px outlines like the furniture); otherwise the 1× grid is drawn exactly as before.
// Rim light now keys on "ink" (luminance < 46) instead of object identity, because polished outlines are body-tinted copies.
const _isInk = (c) => c && (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) < 46;
export function blitNative(ctx, S, ox, oy, fl, warmRim = false) {
  ox = Math.round(ox); oy = Math.round(oy);
  const D = (!rs.primSmooth && ctx.denseD > 1) ? ctx.denseD : 1;
  const hi = (S.hi && D >= S.hi.D) ? S.hi : null;
  const G = hi ? hi.cells : S;
  const k = hi ? D / hi.D : 1;                      // dense pixels per grid cell
  const H2 = G.length, W2 = G[0].length;
  if (D > 1) { ctx.save(); ctx.scale(1 / D, 1 / D); }
  const bx = D > 1 ? ox * D : ox, by = D > 1 ? oy * D : oy;
  const cs = hi ? k : (D > 1 ? D : 1);              // cell size in drawing units
  for (let y = 0; y < H2; y++) {
    let runStyle = null, runX = 0, runLen = 0;
    const flush = () => { if (runLen) { ctx.fillStyle = runStyle; ctx.fillRect(bx + runX * cs, by + y * cs, runLen * cs, cs); } runLen = 0; };
    for (let x = 0; x < W2; x++) {
      const sx = fl ? W2 - 1 - x : x;
      const c = G[y][sx];
      let style = null;
      if (c) {
        let r = c[0], g = c[1], b = c[2];
        if (warmRim && y > 0 && _isInk(G[y - 1][sx]) && !_isInk(c) && c !== EYC) { r = Math.min(255, r + 14); g = Math.min(255, g + 10); }
        style = `rgb(${r},${g},${b})`;
      }
      if (style === runStyle && runLen) { runLen++; continue; }
      flush();
      if (style) { runStyle = style; runX = x; runLen = 1; } else runStyle = null;
    }
    flush();
  }
  if (D > 1) ctx.restore();
}

// Ground contact shadow ellipse
export function cOvalShadow(c, cx, cy, rx, ry) {
  pOval(c, Math.round(cx), Math.round(cy), rx, ry, 'rgba(38,18,32,0.28)', null);
}

// ── boxes ──────────────────────────────────────────────────────────────

// Extruded axis-aligned isometric box. Heights hz / z0 are in tile-height units (x TZ pixels).
// Draws the +j face (left-down), the +i face (right-down) and the top: everything the camera can see.
export function isoBox(c, i0, j0, wi, wj, hz, colTop, colSide, colFront, z0 = 0, out = '#2e1b24') {
  const i1 = i0 + wi, j1 = j0 + wj;
  const zb = z0 * TZ, zt = (z0 + hz) * TZ;
  // Front face (facing bottom-left, j = j1)
  pPoly(c, [toIso(i0, j1, zb), toIso(i1, j1, zb), toIso(i1, j1, zt), toIso(i0, j1, zt)], colFront, out);
  // Right-side face (facing bottom-right, i = i1)
  pPoly(c, [toIso(i1, j0, zb), toIso(i1, j1, zb), toIso(i1, j1, zt), toIso(i1, j0, zt)], colSide, out);
  // Top face (z = zt)
  pPoly(c, [toIso(i0, j0, zt), toIso(i1, j0, zt), toIso(i1, j1, zt), toIso(i0, j1, zt)], colTop, out);
  if (rs.styleSurface > 0 && !rs.primSmooth && out) {
    // Material bevel: lit rim along the top face's two front edges, a bright front corner edge, shaded feet.
    const k = rs.styleSurface, hpx = zt - zb;
    const [a0, a1] = toIso(i0, j1, zt), [b0, b1] = toIso(i1, j1, zt), [d0, d1] = toIso(i1, j0, zt);
    pLine(c, a0 + 2, a1 - 1, b0 - 1, b1 - 1, surfShade(colTop, 0.34 * k), 1);
    pLine(c, b0 - 1, b1 - 1, d0 - 2, d1, surfShade(colTop, 0.22 * k), 1);
    if (Math.abs(hpx) >= 5) {
      const [e0, e1] = toIso(i0, j1, zb), [f0, f1] = toIso(i1, j1, zb), [g0, g1] = toIso(i1, j0, zb);
      pLine(c, a0 + 1, a1 + 2, e0 + 1, e1 - 1, surfShade(colFront, 0.20 * k), 1);
      pLine(c, b0 + 1, b1 + 2, f0 + 1, f1 - 1, surfShade(colSide, 0.16 * k), 1);
      pLine(c, e0 + 2, e1 - 1, f0 - 1, f1 - 1, surfShade(colFront, -0.30 * k), 1);
      pLine(c, f0 + 1, f1 - 1, g0 - 2, g1 - 1, surfShade(colSide, -0.30 * k), 1);
    }
  }
}

// Same box, but z0 / h are plain PIXELS (much easier to reason about than tile-height units).
export const isoBoxPx = (c, i0, j0, wi, wj, z0, h, top, side, front, out = '#2e1b24') =>
  isoBox(c, i0, j0, wi, wj, h / TZ, top, side, front, z0 / TZ, out);

// ── supported furniture ────────────────────────────────────────────────

// One palette to restyle all wood furniture in one place. Per-call `pal` overrides any key.
export const WOOD = {
  top: '#bd824e', topSide: '#56341c', topFront: '#7c4e2e',
  apron: '#8a5934', apronSide: '#4e2e1a', apronFront: '#683f25',
  plinth: '#3a2416', plinthSide: '#221409', plinthFront: '#2e1b10',
  leg: '#3a2214', legHi: '#7a4c2c', legShade: '#2a1710', foot: '#241410',
  out: '#2e1b24', outDark: '#26140c',
};

// A single turned leg from the floor up to height h (px): body, lit left edge, shaded right edge, foot cap.
export function isoLeg(c, i, j, h, p = WOOD, w = 3) {
  const [bx, by] = toIso(i, j, 0), [tx, ty] = toIso(i, j, h);
  pLine(c, bx, by, tx, ty, p.leg, w);
  pLine(c, bx - 1, by - 1, tx - 1, ty, p.legHi, 1);
  if (w >= 3) pLine(c, bx + 1, by - 1, tx + 1, ty, p.legShade, 1);
  c.fillStyle = p.foot; c.fillRect(bx - 1, by, 3, 1);
}

// Four legs on a rectangle, back-to-front.
export function isoLegs(c, i0, j0, i1, j1, h, p = WOOD, w = 3) {
  [[i0, j0], [i1, j0], [i0, j1], [i1, j1]].forEach(([i, j]) => isoLeg(c, i, j, h, p, w));
}

/**
 * Open table / desk: four legs -> apron -> overhanging top. Every visible face is drawn.
 *   i0, j0, wi, wj   footprint of the TOP (tile units)
 *   legH, aprH, topT heights in px; the top surface ends at legH + aprH + topT
 *   ins              how far the legs sit inside the top's edge (default 0.09)
 *   over             how far the top overhangs the apron (default 0.04); keep over < ins
 *   legW             leg thickness in px (2 or 3)
 *   under(c, box)    optional: draw things BETWEEN the legs (shelf, basket). Called after the two
 *                    back legs and before the two front legs + apron, so depth order is right.
 *                    box = { i0, j0, i1, j1 } is the leg footprint.
 * Returns { zTop, frontJ, sideI, apronZ:[z0,z1] } so callers can decorate the visible faces.
 */
export function isoTable(c, o) {
  const p = { ...WOOD, ...(o.pal || {}) };
  const { i0, j0, wi, wj, legH, topT } = o;
  const aprH = o.aprH ?? 0;
  const ins = o.ins ?? 0.09, over = o.over ?? 0.04, lw = o.legW ?? 3;
  const i1 = i0 + wi, j1 = j0 + wj, zT = legH + aprH;
  const box = { i0: i0 + ins, j0: j0 + ins, i1: i1 - ins, j1: j1 - ins };

  isoLeg(c, box.i0, box.j0, zT, p, lw);
  isoLeg(c, box.i1, box.j0, zT, p, lw);
  if (o.under) o.under(c, box);
  isoLeg(c, box.i0, box.j1, zT, p, lw);
  isoLeg(c, box.i1, box.j1, zT, p, lw);

  if (aprH > 0) {
    isoBoxPx(c, i0 + over, j0 + over, wi - 2 * over, wj - 2 * over, legH, aprH, p.apron, p.apronSide, p.apronFront, p.outDark);
  }
  isoBoxPx(c, i0, j0, wi, wj, zT, topT, p.top, p.topSide, p.topFront, p.out);
  return { zTop: zT + topT, frontJ: j1 - over, sideI: i1 - over, apronZ: [legH, zT] };
}

/**
 * Solid counter / cabinet: plinth -> body -> overhanging top (same recipe as the espresso bar).
 *   i0, j0, wi, wj   footprint of the body (tile units)
 *   h                height of the finished top SURFACE in px
 *   plinthH, topT    px (defaults 1.6 / 1.2); over = top overhang (default 0.05)
 * Returns { zTop, frontJ, sideI, zBase, zBodyTop } for decorating the front (+j) and side (+i) faces.
 */
export function isoCounter(c, o) {
  const p = { ...WOOD, ...(o.pal || {}) };
  const { i0, j0, wi, wj, h } = o;
  const plinthH = o.plinthH ?? 1.6, topT = o.topT ?? 1.2, over = o.over ?? 0.05, inset = o.plinthInset ?? 0.04;
  const bodyTop = h - topT;
  isoBoxPx(c, i0 + inset, j0 + inset, wi - 2 * inset, wj - 2 * inset, 0, plinthH, p.plinth, p.plinthSide, p.plinthFront, p.outDark);
  isoBoxPx(c, i0, j0, wi, wj, plinthH, bodyTop - plinthH, p.apron, p.apronSide, p.apronFront, p.outDark);
  isoBoxPx(c, i0 - over, j0 - over, wi + 2 * over, wj + 2 * over, bodyTop, topT, p.top, p.topSide, p.topFront, p.out);
  return { zTop: h, frontJ: j0 + wj, sideI: i0 + wi, zBase: plinthH, zBodyTop: bodyTop };
}
