// static/js/cafe/scene/furniture.js
// Desks, benches and tables that were missing a visible face / legs, rebuilt on isoTable / isoCounter:
//   drawServiceDesk, drawChabudai, drawTeaCaddyCabinet, drawValidatorDesk, drawBugfixBench, drawCustomWorkbench
// Each takes the canvas context first; none reads engine state (only rs.seasonMode for the desk vase).

import { rs } from '../core/renderState.js';
import { toIso } from '../core/iso.js';
import {
  pRect, pOval, pLine, pPoly, cOvalShadow, addRadialGlow, isoBoxPx, isoTable, isoCounter,
} from '../core/primitives.js';

const ring = (c, sx, sy, rx, ry, col) => {
  c.strokeStyle = col;
  c.lineWidth = 1;
  c.beginPath();
  c.ellipse(sx, sy + 1, rx, ry, 0, 0, Math.PI * 2);
  c.stroke();
};

// Service Desk: paneled reception counter (classifier.py). Was: front wall + top only.
export function drawServiceDesk(c) {
  const g = isoCounter(c, {
    i0: 1.90, j0: 4.35, wi: 1.90, wj: 0.90, h: 11, plinthH: 1.6, topT: 1.2, over: 0.04,
    pal: {
      apron: '#9a6a40', apronSide: '#4e2e1a', apronFront: '#7c4e2e',
      top: '#c89460', topSide: '#58341c', topFront: '#8a5a34',
    },
  });
  // fluted front slats (+j face) and recessed panel lines on the right (+i) face
  for (let pi = 2.15; pi < 3.7; pi += 0.48) {
    pLine(c, ...toIso(pi, g.frontJ, 2.8), ...toIso(pi, g.frontJ, 8.8), '#56321a', 1);
  }
  [3.4, 8.4].forEach((z) => pLine(c, ...toIso(g.sideI, 4.50, z), ...toIso(g.sideI, 5.10, z), '#381e10', 1));

  const [rx, ry] = toIso(2.58, 4.80, 12);
  pRect(c, rx - 4, ry - 6, 7, 5, '#4c382c', '#201410');
  c.fillStyle = '#f2cc64'; c.fillRect(rx - 2, ry - 5, 3, 2);
  const [sx, sy] = toIso(3.15, 4.78, 12);
  pRect(c, sx - 2, sy - 2, 4, 2, '#fbf3df', '#5e4a38');
  const [vx, vy] = toIso(3.52, 4.82, 12);
  pRect(c, vx - 1, vy - 4, 3, 4, '#5a82a4', '#1d2d3c');
  c.fillStyle = rs.seasonMode === 'sakura' ? '#f8a8c6' : '#e87848'; c.fillRect(vx - 1, vy - 6, 3, 2);
}

// Low chabudai tea table on the tatami (customer-only seating). Was: front wall + top only.
export function drawChabudai(c) {
  isoTable(c, {
    i0: 6.50, j0: 6.05, wi: 1.40, wj: 1.20, legH: 3.4, aprH: 1.0, topT: 1.6, ins: 0.12, over: 0.06, legW: 2,
    pal: {
      top: '#9c6638', topSide: '#4a2c16', topFront: '#6e4224',
      apron: '#5c371c', apronSide: '#3c2410', apronFront: '#4c2c16',
      leg: '#3c2414', legHi: '#6e4428', outDark: '#2c1810',
    },
  });
  const [tx, ty] = toIso(7.20, 6.65, 7);
  pOval(c, tx, ty - 2, 3, 2, '#3c4a52', '#1d2228');
  c.fillStyle = '#f6eedc'; c.fillRect(tx - 5, ty, 2, 2); c.fillRect(tx + 4, ty - 1, 2, 2);
}

// Tea Shelf lower caddy cabinet (distiller.py). Was: front wall + top only.
export function drawTeaCaddyCabinet(c) {
  const g = isoCounter(c, {
    i0: 9.05, j0: 0.45, wi: 0.83, wj: 0.70, h: 9, plinthH: 1, topT: 1, over: 0.03,
    pal: {
      apron: '#5a3620', apronSide: '#3c2412', apronFront: '#4c2c18',
      top: '#b88250', topSide: '#52301a', topFront: '#7a4c2c',
    },
  });
  // two doors: centre seam + brass pulls
  pLine(c, ...toIso(9.465, g.frontJ, 2.4), ...toIso(9.465, g.frontJ, 7.6), '#2c180e', 1);
  [9.40, 9.53].forEach((i) => { const [px, py] = toIso(i, g.frontJ, 5); c.fillStyle = '#e8c260'; c.fillRect(px, py, 1, 2); });
  const [kx, ky] = toIso(9.46, 0.78, 9.8);
  pOval(c, kx, ky - 2, 2.5, 2, '#3a4a52', '#1c2428');
  c.fillStyle = '#e8c488'; c.fillRect(kx + 2, ky - 3, 2, 1);
}

// Verification desk with checklist, stamps & glowing pass orb (validator.py). Was: front wall + top only.
export function drawValidatorDesk(c, i, j, isActive, tick, glowOn) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 12, 5);
  if (isActive) ring(c, sx, sy, 14, 6, '#6ee788');

  const g = isoTable(c, {
    i0: i - 0.44, j0: j - 0.30, wi: 0.88, wj: 0.60, legH: 6.2, aprH: 1.8, topT: 1.0, ins: 0.08, over: 0.04,
    pal: {
      top: '#b48a5c', topSide: '#5e3c22', topFront: '#7c5030',
      apron: '#523422', apronSide: '#3a2314', apronFront: '#523422',
      leg: '#4a2e1c', legHi: '#7a5030',
    },
  });
  const [dx, dy] = toIso(i, g.frontJ, 7.1);                       // brass drawer pull on the front apron
  c.fillStyle = '#d8b04c'; c.fillRect(dx - 1, dy, 3, 1);

  // Checklist sheet with emerald checks
  const [cx, cy] = toIso(i - 0.14, j + 0.04, 9.6);
  pRect(c, cx - 3, cy - 2, 6, 4, '#fffaf0', '#4c3e32');
  c.fillStyle = '#3c9e58'; c.fillRect(cx - 2, cy - 1, 1, 1); c.fillRect(cx - 2, cy + 1, 1, 1);
  c.fillStyle = '#6e5e50'; c.fillRect(cx, cy - 1, 2, 1); c.fillRect(cx, cy + 1, 2, 1);
  // Glass pass orb
  const [ox, oy] = toIso(i + 0.24, j - 0.08, 10.2);
  pOval(c, ox, oy - 2, 2.6, 2.4, isActive ? '#6ee788' : '#7ec296', '#22482c');
  if (isActive && glowOn) addRadialGlow(c, ox, oy - 2, 16 + Math.sin(tick * 0.2) * 2, '110,231,136', 0.34);
}

// Tinkering bench with tools & task arm lamp (bugfixer.py). Was: 4 legs + a front strip + a paper-thin top.
export function drawBugfixBench(c, i, j, isActive, glowOn) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 13, 5.4);
  if (isActive) ring(c, sx, sy, 15, 6.4, '#ffaa54');

  isoTable(c, {
    i0: i - 0.52, j0: j - 0.34, wi: 1.04, wj: 0.68, legH: 6.9, aprH: 1.6, topT: 1.3, ins: 0.09, over: 0.04, legW: 2,
    pal: {
      top: '#9c7856', topSide: '#4c3626', topFront: '#6e5440',
      apron: '#5c463a', apronSide: '#3a2a22', apronFront: '#5c463a',
      leg: '#3c2e28', legHi: '#6a5244', outDark: '#241a18',
    },
    under: (cc, b) => {                                           // lower shelf + red toolbox between the legs
      isoBoxPx(cc, b.i0 + 0.03, b.j0 + 0.03, b.i1 - b.i0 - 0.06, b.j1 - b.j0 - 0.06, 2.6, 0.9, '#7a604a', '#3c2c22', '#5c463a', '#241a18');
      const [tx, ty] = toIso((b.i0 + b.i1) / 2 - 0.05, (b.j0 + b.j1) / 2, 3.5);
      pRect(cc, tx - 3, ty - 3, 6, 3, '#b83c30', '#3a1410');
      cc.fillStyle = '#e8c260'; cc.fillRect(tx - 1, ty - 2, 2, 1);
    },
  });

  // Dark green cutting mat, miniature wrench & schematic sheet
  const [mx, my] = toIso(i - 0.14, j + 0.04, 10.4);
  pRect(c, mx - 4, my - 2, 7, 4, '#2d5c46', '#183226');
  c.fillStyle = '#c8ced6'; c.fillRect(mx - 2, my - 1, 4, 1);
  c.fillStyle = '#f28c42'; c.fillRect(mx + 1, my, 2, 1);
  // Articulated warm task arm lamp
  const [lx, ly] = toIso(i + 0.32, j - 0.14, 10.2);
  pLine(c, lx, ly, lx + 2, ly - 6, '#383a44', 1.5);
  pLine(c, lx + 2, ly - 6, lx - 3, ly - 8, '#383a44', 1.5);
  pRect(c, lx - 5, ly - 8, 4, 2, '#f0b848', '#4c3214');
  if (glowOn) addRadialGlow(c, lx - 3, ly - 5, isActive ? 20 : 12, '255,196,104', isActive ? 0.34 : 0.16);
}

// Reusable cedar workbench for custom freeform steps (custom workbench). Same footprint as before, now via isoTable.
export function drawCustomWorkbench(c, i, j, isActive, tick, glowOn) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 14, 5.8);
  if (isActive) ring(c, sx, sy, 16, 6.8, '#52d0a6');

  isoTable(c, {
    i0: i - 0.54, j0: j - 0.40, wi: 1.08, wj: 0.80, legH: 7, aprH: 2, topT: 1.1, ins: 0.08, over: 0.04, legW: 2,
    pal: {
      top: '#c99864', topSide: '#58341c', topFront: '#7c4e2e',
      apron: '#8a5c38', apronSide: '#4c2e19', apronFront: '#6b4225',
      leg: '#462a18', legHi: '#7a4c2c', outDark: '#26140c',
    },
    under: (cc, b) => {                                           // scroll basket tucked under the bench
      const [bkx, bky] = toIso((b.i0 + b.i1) / 2 - 0.18, (b.j0 + b.j1) / 2 + 0.04, 0);
      pRect(cc, bkx - 3, bky - 6, 6, 6, '#9c6e3c', '#2e1b14');
      cc.fillStyle = '#f2e8d2'; cc.fillRect(bkx - 2, bky - 9, 2, 4); cc.fillRect(bkx + 1, bky - 8, 2, 3);
      cc.fillStyle = '#52b896'; cc.fillRect(bkx - 2, bky - 7, 2, 1);
    },
  });

  pPoly(c, [
    toIso(i - 0.36, j - 0.24, 10.2), toIso(i + 0.28, j - 0.24, 10.2),
    toIso(i + 0.28, j + 0.24, 10.2), toIso(i - 0.36, j + 0.24, 10.2),
  ], '#fff9ec', '#5a4636');
  const [px, py] = toIso(i - 0.04, j, 10.3);
  c.fillStyle = '#52b896'; c.fillRect(px - 4, py - 2, 3, 1);
  c.fillStyle = '#f08b4f'; c.fillRect(px, py - 2, 3, 1);
  c.fillStyle = '#7b5ca2'; c.fillRect(px - 4, py, 6, 1);
  c.fillStyle = '#6e5e50'; c.fillRect(px - 3, py + 2, 5, 1);

  const [rx, ry] = toIso(i + 0.34, j - 0.16, 10.5);
  pOval(c, rx, ry - 2, 2.5, 2.2, isActive ? '#7fe2be' : '#4fa888', '#1e4638');
  if (glowOn) addRadialGlow(c, rx, ry - 2, isActive ? 19 + Math.sin(tick * 0.2) * 2 : 12, '82,208,166', isActive ? 0.36 : 0.14);
}
