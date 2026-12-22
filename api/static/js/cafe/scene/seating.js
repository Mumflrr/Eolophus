// static/js/cafe/scene/seating.js
// Customer seating: iso chair, chair front lip, walnut cafe table.
// Moved verbatim from createIsoPixelScene (no closure dependencies); only imports + `export` added.

import { shadeHex } from '../core/util.js';
import { toIso } from '../core/iso.js';
import { cOvalShadow, pLine, pOval, pPoly, pRect } from '../core/primitives.js';

// Café chair: turned legs with stretchers, thick seat edge, piped cushion, and (dir>0) a spindle back with a crest rail.
export function drawIsoChair(c, i, j, facingDir, cushionHex, isHighlighted) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 1, 8, 4);
  if (isHighlighted) {
    c.strokeStyle = '#ffe066';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 10, 5, 0, 0, Math.PI * 2);
    c.stroke();
  }
  const cush = cushionHex || '#b64c3e';
  // back legs first (they sit behind the seat), then stretchers, then front legs
  const leg = (oi, oj, top) => {
    const b2 = toIso(i + oi, j + oj, 0), t = toIso(i + oi, j + oj, top);
    pLine(c, b2[0], b2[1], t[0], t[1], '#4c2c18', 2);
    pLine(c, b2[0] - 1, b2[1] - 1, t[0] - 1, t[1], '#8a5a34', 1);            // lit left edge
    c.fillStyle = '#2e1b24'; c.fillRect(b2[0] - 1, b2[1], 3, 1);               // foot
  };
  leg(-0.25, -0.25, 4.5); leg(0.25, -0.25, 4.5); leg(-0.25, 0.25, 4.5);
  pLine(c, ...toIso(i - 0.25, j + 0.25, 1.8), ...toIso(i + 0.25, j + 0.25, 1.8), '#3a2214', 1);   // side stretcher
  pLine(c, ...toIso(i + 0.25, j - 0.25, 1.8), ...toIso(i + 0.25, j + 0.25, 1.8), '#4a2a16', 1);   // front stretcher
  leg(0.25, 0.25, 4.5);

  // seat slab: thick front edges, then the lit top
  pPoly(c, [toIso(i - 0.32, j + 0.32, 3.6), toIso(i + 0.32, j + 0.32, 3.6), toIso(i + 0.32, j + 0.32, 4.5), toIso(i - 0.32, j + 0.32, 4.5)], '#5e371f', '#2e1b24');
  pPoly(c, [toIso(i + 0.32, j - 0.32, 3.6), toIso(i + 0.32, j + 0.32, 3.6), toIso(i + 0.32, j + 0.32, 4.5), toIso(i + 0.32, j - 0.32, 4.5)], '#4a2a16', '#2e1b24');
  pPoly(c, [toIso(i - 0.32, j - 0.32, 4.5), toIso(i + 0.32, j - 0.32, 4.5), toIso(i + 0.32, j + 0.32, 4.5), toIso(i - 0.32, j + 0.32, 4.5)], '#7c4e2d', '#2e1b24');

  // cushion with a lit back edge, shaded front edges and a centre button
  pPoly(c, [toIso(i - 0.27, j - 0.27, 5.5), toIso(i + 0.27, j - 0.27, 5.5), toIso(i + 0.27, j + 0.27, 5.5), toIso(i - 0.27, j + 0.27, 5.5)], cush, '#2e1b24');
  const [h0x, h0y] = toIso(i - 0.22, j - 0.22, 5.5), [h1x, h1y] = toIso(i + 0.22, j - 0.22, 5.5), [h2x, h2y] = toIso(i - 0.22, j + 0.22, 5.5);
  pLine(c, h0x, h0y + 1, h1x, h1y + 1, shadeHex(cush, 0.38), 1);
  pLine(c, h0x + 1, h0y + 1, h2x + 1, h2y, shadeHex(cush, 0.26), 1);
  const [q0x, q0y] = toIso(i - 0.22, j + 0.24, 5.5), [q1x, q1y] = toIso(i + 0.24, j + 0.24, 5.5), [q2x, q2y] = toIso(i + 0.24, j - 0.22, 5.5);
  pLine(c, q0x, q0y - 1, q1x, q1y - 1, shadeHex(cush, -0.32), 1);
  pLine(c, q1x, q1y - 1, q2x, q2y, shadeHex(cush, -0.22), 1);
  const [bx2, by2] = toIso(i, j, 5.5);
  c.fillStyle = shadeHex(cush, -0.35); c.fillRect(bx2, by2 - 1, 1, 1);

  if (facingDir > 0) {
    const pj = 0.26, bi = -0.28;
    // spindles, then posts, then the crest rail on top
    [-0.13, 0, 0.13].forEach((oj) => pLine(c, ...toIso(i + bi, j + oj, 5.5), ...toIso(i + bi, j + oj, 11), '#6a4024', 1));
    pLine(c, ...toIso(i + bi, j - pj, 5), ...toIso(i + bi, j - pj, 15), '#5a351e', 2);
    pLine(c, ...toIso(i + bi, j + pj, 5), ...toIso(i + bi, j + pj, 15), '#5a351e', 2);
    pLine(c, ...toIso(i + bi, j - pj, 6), ...toIso(i + bi, j - pj, 14), '#8a5a34', 1);
    pLine(c, ...toIso(i + bi, j + pj, 6), ...toIso(i + bi, j + pj, 14), '#8a5a34', 1);
    pPoly(c, [toIso(i - 0.29, j - 0.28, 11), toIso(i - 0.29, j + 0.28, 11), toIso(i - 0.29, j + 0.28, 15.5), toIso(i - 0.29, j - 0.28, 15.5)], '#8c5733', '#2e1b24');
    pLine(c, ...toIso(i - 0.29, j - 0.24, 14.5), ...toIso(i - 0.29, j + 0.24, 14.5), '#c89564', 1);   // crest highlight
    pLine(c, ...toIso(i - 0.29, j - 0.24, 11.8), ...toIso(i - 0.29, j + 0.24, 11.8), '#6a4024', 1);   // underside shade
    const [f1x, f1y] = toIso(i + bi, j - pj, 16), [f2x, f2y] = toIso(i + bi, j + pj, 16);
    c.fillStyle = '#d6a672'; c.fillRect(f1x, f1y, 1, 1); c.fillRect(f2x, f2y, 1, 1);                   // finials
  }
}

// Seat-front lip + low rail drawn in front of a seated customer on chairs that face the camera side.
export function drawIsoChairFrontLip(c, i, j) {
  pLine(c, ...toIso(i + 0.28, j - 0.26, 5), ...toIso(i + 0.28, j - 0.26, 9), '#5a351e', 2);
  pLine(c, ...toIso(i + 0.28, j + 0.26, 5), ...toIso(i + 0.28, j + 0.26, 9), '#5a351e', 2);
  pLine(c, ...toIso(i + 0.28, j - 0.26, 5.5), ...toIso(i + 0.28, j - 0.26, 8.5), '#8a5a34', 1);
  pLine(c, ...toIso(i + 0.28, j + 0.26, 5.5), ...toIso(i + 0.28, j + 0.26, 8.5), '#8a5a34', 1);
  pLine(c, ...toIso(i + 0.28, j - 0.28, 8.5), ...toIso(i + 0.28, j + 0.28, 8.5), '#7c4c2c', 2);
  pLine(c, ...toIso(i + 0.28, j - 0.24, 9.2), ...toIso(i + 0.28, j + 0.24, 9.2), '#b88252', 1);
}

// Café table: three visible turned legs, a thick shaded apron, and a grained top with a lit bevel.
export function drawIsoCafeTable(c, i, j, variant, highlighted, accentHex, tick) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 12, 5.5);
  if (highlighted) {
    c.strokeStyle = accentHex;
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 14, 7, 0, 0, Math.PI * 2);
    c.stroke();
  }
  const h0 = 8, h1 = 11.2, rw = 0.56, rd = 0.56;
  // legs (the back one is hidden): dark body, lit left edge, shaded right edge, dark foot cap
  [[-0.47, 0.47], [0.47, 0.47], [0.47, -0.47]].forEach(([oi, oj]) => {
    const b2 = toIso(i + oi, j + oj, 0), t = toIso(i + oi, j + oj, h0);
    pLine(c, b2[0], b2[1], t[0], t[1], '#3a2214', 3);
    pLine(c, b2[0] - 1, b2[1] - 1, t[0] - 1, t[1], '#7a4c2c', 1);
    pLine(c, b2[0] + 1, b2[1] - 1, t[0] + 1, t[1], '#2a1710', 1);
    c.fillStyle = '#241410'; c.fillRect(b2[0] - 1, b2[1], 3, 1);
  });
  // apron faces: left-front (lit) and right-front (shaded), each with a top light line and a bottom shade line
  const fl = [toIso(i - rw, j + rd, h0), toIso(i + rw, j + rd, h0), toIso(i + rw, j + rd, h1), toIso(i - rw, j + rd, h1)];
  const fr = [toIso(i + rw, j - rd, h0), toIso(i + rw, j + rd, h0), toIso(i + rw, j + rd, h1), toIso(i + rw, j - rd, h1)];
  pPoly(c, fl, '#6a3e22', '#2e1b24');
  pPoly(c, fr, '#56311a', '#2e1b24');
  pLine(c, ...toIso(i - rw + 0.04, j + rd, h1 - 0.9), ...toIso(i + rw - 0.04, j + rd, h1 - 0.9), '#93603a', 1);
  pLine(c, ...toIso(i + rw, j - rd + 0.04, h1 - 0.9), ...toIso(i + rw, j + rd - 0.04, h1 - 0.9), '#744626', 1);
  pLine(c, ...toIso(i - rw + 0.04, j + rd, h0 + 0.9), ...toIso(i + rw - 0.04, j + rd, h0 + 0.9), '#4a2a16', 1);
  pLine(c, ...toIso(i + rw, j - rd + 0.04, h0 + 0.9), ...toIso(i + rw, j + rd - 0.04, h0 + 0.9), '#3a2010', 1);
  // top: base wood, lighter inset, lit front bevel, grain
  pPoly(c, [toIso(i - rw, j - rd, h1), toIso(i + rw, j - rd, h1), toIso(i + rw, j + rd, h1), toIso(i - rw, j + rd, h1)], '#bd824e', '#2e1b24');
  pPoly(c, [toIso(i - 0.40, j - 0.40, h1), toIso(i + 0.40, j - 0.40, h1), toIso(i + 0.40, j + 0.40, h1), toIso(i - 0.40, j + 0.40, h1)], '#d49d68', null);
  [-0.30, -0.12, 0.10, 0.30].forEach((oj, k) => {
    const g0 = toIso(i - 0.50 + k * 0.05, j + oj, h1), g1 = toIso(i + 0.50 - k * 0.07, j + oj, h1);
    pLine(c, g0[0], g0[1], g1[0], g1[1], 'rgba(120,68,30,0.30)', 1);
  });
  const [bl0x, bl0y] = toIso(i - rw + 0.05, j + rd - 0.05, h1), [bl1x, bl1y] = toIso(i + rw - 0.05, j + rd - 0.05, h1), [bl2x, bl2y] = toIso(i + rw - 0.05, j - rd + 0.05, h1);
  pLine(c, bl0x + 1, bl0y - 1, bl1x - 1, bl1y - 1, '#f2c88e', 1);
  pLine(c, bl1x, bl1y - 1, bl2x - 1, bl2y, '#e2b074', 1);

  const steamY = Math.round((tick * 0.25) % 4);
  if (variant === 0) {
    const [c1x, c1y] = toIso(i - 0.22, j - 0.08, h1 + 0.5);
    const [c2x, c2y] = toIso(i + 0.20, j + 0.06, h1 + 0.5);
    pRect(c, c1x - 2, c1y - 3, 3, 3, '#f6eedc', '#3c2a24');
    pRect(c, c2x - 1, c2y - 3, 3, 3, '#f6eedc', '#3c2a24');
    c.fillStyle = '#5a3622'; c.fillRect(c1x - 1, c1y - 2, 1, 1); c.fillRect(c2x, c2y - 2, 1, 1);
    c.fillStyle = 'rgba(255,250,240,0.65)'; c.fillRect(c1x - 1, c1y - 5 - steamY, 1, 1);
    const [nx, ny] = toIso(i + 0.02, j - 0.22, h1 + 0.4);
    pRect(c, nx - 2, ny - 2, 5, 3, '#fff9eb', '#5e4c3a');
    c.fillStyle = accentHex; c.fillRect(nx - 1, ny - 1, 3, 1);
  } else if (variant === 1) {
    const [c1x, c1y] = toIso(i - 0.20, j + 0.12, h1 + 0.5);
    const [c2x, c2y] = toIso(i + 0.22, j - 0.10, h1 + 0.5);
    pOval(c, c1x, c1y - 2, 2.5, 1.8, '#5a8f4c', '#1f381c');
    pRect(c, c2x - 1, c2y - 3, 3, 3, '#efe6d4', '#382a24');
    const [px, py] = toIso(i + 0.02, j + 0.02, h1 + 0.4);
    pOval(c, px, py - 1, 3, 1.6, '#fffdf8', '#68584e');
    c.fillStyle = '#e88b98'; c.fillRect(px - 1, py - 2, 2, 1);
  } else {
    const [c1x, c1y] = toIso(i + 0.12, j - 0.08, h1 + 0.5);
    pRect(c, c1x - 1, c1y - 3, 3, 3, '#f6eedc', '#3c2a24');
    c.fillStyle = 'rgba(255,250,240,0.65)'; c.fillRect(c1x, c1y - 5 - steamY, 1, 1);
    const [bx, by] = toIso(i - 0.16, j + 0.08, h1 + 0.4);
    pRect(c, bx - 3, by - 2, 5, 3, '#7b5ca2', '#2c1e3c');
    c.fillStyle = '#f6eedc'; c.fillRect(bx - 1, by - 1, 2, 1);
  }
}
