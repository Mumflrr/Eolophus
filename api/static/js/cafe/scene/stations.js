// static/js/cafe/scene/stations.js
// Station furniture + props that are not in furniture.js: pickup stand, chess table, shoji console, drafting desk, espresso bar, tasting corner, gatekeeper / critics podiums, kitchen hearth.
// Moved verbatim from createIsoPixelScene (no closure dependencies); only imports + `export` added.

import { lerp } from '../core/util.js';
import { TZ, toIso } from '../core/iso.js';
import { addRadialGlow, cOvalShadow, isoBox, pLine, pOval, pPoly, pRect } from '../core/primitives.js';

// Compact lacquer dispatch / pickup stand (finalize.py)
export function drawPickupStand(c, i, j, isActive) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 11, 4.5);
  if (isActive) {
    c.strokeStyle = '#f09840';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 13, 5.6, 0, 0, Math.PI * 2);
    c.stroke();
  }
  isoBox(c, i - 0.38, j - 0.28, 0.76, 0.56, 9.6 / TZ, '#7c4c2a', '#442614', '#5c361e', 0, '#26140c');
  isoBox(c, i - 0.42, j - 0.32, 0.84, 0.64, 1.0 / TZ, '#c48f5a', '#52301a', '#744626', 9.6 / TZ, '#2e1b24');
  pPoly(c, [
    toIso(i - 0.28, j - 0.18, 10.7), toIso(i + 0.14, j - 0.18, 10.7),
    toIso(i + 0.14, j + 0.20, 10.7), toIso(i - 0.28, j + 0.20, 10.7)
  ], '#b43428', '#3c1412');
  isoBox(c, i - 0.20, j - 0.12, 0.28, 0.26, 3.0 / TZ, '#f2e0be', '#9c7e54', '#caa878', 10.8 / TZ, '#4a3622');
  const [rbX, rbY] = toIso(i - 0.06, j + 0.01, 13.8);
  c.fillStyle = '#c83a2c'; c.fillRect(rbX - 2, rbY, 4, 1); c.fillRect(rbX, rbY - 1, 1, 3);
  const [spX, spY] = toIso(i + 0.24, j - 0.14, 10.8);
  pOval(c, spX, spY, 1.8, 1.0, '#3a3a44', '#18181e');
  pLine(c, spX, spY, spX, spY - 5, '#c4ccd4', 1);
  c.fillStyle = '#fff8e8'; c.fillRect(spX - 1, spY - 4, 3, 2);
  const [blX, blY] = toIso(i + 0.24, j + 0.14, 10.8);
  pOval(c, blX, blY - 1, 2.2, 1.6, '#e0b848', '#4c3410');
  c.fillStyle = '#fff2a8'; c.fillRect(blX - 1, blY - 2, 1, 1);
}

// Low wooden hinoki chess / shogi table with flanking goke bowls & clock (chess.py)
export function drawChessTable(c, i, j, isActive) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 13, 5.8);
  if (isActive) {
    c.strokeStyle = '#f09840';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 15, 6.8, 0, 0, Math.PI * 2);
    c.stroke();
  }
  [[-0.36, -0.30], [0.36, -0.30], [-0.36, 0.30], [0.36, 0.30]].forEach(([oi, oj]) => {
    const b = toIso(i + oi, j + oj, 0);
    const top = toIso(i + oi, j + oj, 5.2);
    pLine(c, b[0], b[1], top[0], top[1], '#5c3820', 2);
  });
  isoBox(c, i - 0.44, j - 0.38, 0.88, 0.76, 2.4 / TZ, '#e4ba78', '#8c5c32', '#b27a48', 4.6 / TZ, '#2e1b24');
  for (let gx = 0; gx < 4; gx++) {
    for (let gy = 0; gy < 4; gy++) {
      const ci = i - 0.28 + gx * 0.14;
      const cj = j - 0.24 + gy * 0.12;
      pPoly(c, [
        toIso(ci, cj, 7.05), toIso(ci + 0.14, cj, 7.05),
        toIso(ci + 0.14, cj + 0.12, 7.05), toIso(ci, cj + 0.12, 7.05)
      ], ((gx + gy) & 1) ? '#5a3a22' : '#f4e4c4', null);
    }
  }
  const [p1x, p1y] = toIso(i - 0.12, j - 0.06, 7.5);
  c.fillStyle = '#fffaf0'; c.fillRect(p1x, p1y - 2, 2, 3);
  const [p2x, p2y] = toIso(i + 0.08, j + 0.06, 7.5);
  c.fillStyle = '#2a2220'; c.fillRect(p2x, p2y - 2, 2, 3);
  const [g1x, g1y] = toIso(i - 0.36, j + 0.12, 7.2);
  pOval(c, g1x, g1y - 1, 2.0, 1.4, '#6e4226', '#2a160c');
  c.fillStyle = '#1e1c1e'; c.fillRect(g1x - 1, g1y - 2, 2, 1);
  const [g2x, g2y] = toIso(i + 0.36, j - 0.14, 7.2);
  pOval(c, g2x, g2y - 1, 2.0, 1.4, '#6e4226', '#2a160c');
  c.fillStyle = '#f6eedc'; c.fillRect(g2x - 1, g2y - 2, 2, 1);
  const [clx, cly] = toIso(i + 0.30, j + 0.24, 7.2);
  pRect(c, clx - 2, cly - 3, 4, 3, '#4c2e1c', '#20140c');
  c.fillStyle = '#fff8e8'; c.fillRect(clx - 1, cly - 2, 2, 1);
}

// Cedar viewing & optical inspection console with all 4 legs, shelf & lightbox (vision.py)
export function drawShojiConsole(c, i, j, isActive, glowOn) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 13, 5.2);
  if (isActive) {
    c.strokeStyle = '#6ec2e8';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 15, 6.2, 0, 0, Math.PI * 2);
    c.stroke();
  }
  // Helper to render a grounded timber leg with a crisp 1px dark footpad
  const drawLeg = (oi, oj, col, hiCol) => {
    const b = toIso(i + oi, j + oj, 0);
    const top = toIso(i + oi, j + oj, 7.6);
    pLine(c, b[0], b[1], top[0], top[1], col, 2);
    if (hiCol) pLine(c, b[0] - 1, b[1] - 1, top[0] - 1, top[1], hiCol, 1);
    c.fillStyle = '#26140c';
    c.fillRect(b[0] - 1, b[1] - 1, 3, 2);
  };
  // Rear legs + low stretcher rails drawn behind the lower storage shelf
  drawLeg(-0.42, -0.24, '#3a2214', null);
  drawLeg(0.42, -0.24, '#341e12', null);
  pLine(c, ...toIso(i - 0.42, j - 0.24, 2.8), ...toIso(i + 0.42, j - 0.24, 2.8), '#4a2c1a', 1);
  pLine(c, ...toIso(i - 0.42, j - 0.24, 2.8), ...toIso(i - 0.42, j + 0.24, 2.8), '#4a2c1a', 1);

  // Lower cedar shelf resting between the four legs + rolled print tubes & slide box
  isoBox(c, i - 0.42, j - 0.24, 0.84, 0.48, 0.9 / TZ, '#9d6d42', '#52311b', '#6d4327', 2.8 / TZ, '#26140c');
  const [rlx, rly] = toIso(i - 0.16, j + 0.04, 4.1);
  pRect(c, rlx - 4, rly - 2, 7, 2, '#f2e8d2', '#4c3828');
  c.fillStyle = '#b83c30'; c.fillRect(rlx - 1, rly - 2, 1, 2);
  const [sbx, sby] = toIso(i + 0.20, j - 0.02, 4.1);
  pRect(c, sbx - 3, sby - 3, 5, 3, '#383c4c', '#1c1e28');
  c.fillStyle = '#e0ba58'; c.fillRect(sbx - 1, sby - 1, 2, 1);

  // Front legs drawn crisply in front of the lower shelf
  drawLeg(-0.42, 0.24, '#5a3620', '#7e5032');
  drawLeg(0.42, 0.24, '#4c2c18', null);

  // Solid apron frame with BOTH front (j+0.26) and right-side (i+0.44) faces + drawer pull
  isoBox(c, i - 0.44, j - 0.26, 0.88, 0.52, 2.2 / TZ, '#8a5934', '#4e2e1a', '#683f25', 6.2 / TZ, '#26140c');
  const [dpx, dpy] = toIso(i - 0.04, j + 0.26, 7.2);
  c.fillStyle = '#422514'; c.fillRect(dpx - 4, dpy - 1, 8, 2);
  c.fillStyle = '#e8c25e'; c.fillRect(dpx - 1, dpy, 2, 1);

  // Overhanging polished cedar tabletop with crisp front/right rim bevels
  isoBox(c, i - 0.48, j - 0.30, 0.96, 0.60, 1.1 / TZ, '#c99660', '#58341c', '#7c4e2e', 8.3 / TZ, '#2e1b24');

  // Tilted backlit shoji-style lightbox / slide viewer with tiny landscape thumbnail
  pPoly(c, [
    toIso(i - 0.36, j + 0.06, 9.6), toIso(i + 0.14, j + 0.06, 9.6),
    toIso(i + 0.14, j - 0.24, 14.0), toIso(i - 0.36, j - 0.24, 14.0)
  ], '#2b313e', '#161822');
  pPoly(c, [
    toIso(i - 0.30, j + 0.02, 10.2), toIso(i + 0.08, j + 0.02, 10.2),
    toIso(i + 0.08, j - 0.20, 13.4), toIso(i - 0.30, j - 0.20, 13.4)
  ], '#bcecfb', null);
  const [vx, vy] = toIso(i - 0.11, j - 0.09, 11.8);
  c.fillStyle = '#4f8c56'; c.fillRect(vx - 3, vy, 6, 1);
  c.fillStyle = '#fff5cc'; c.fillRect(vx - 2, vy - 2, 2, 2);
  c.fillStyle = '#364454'; c.fillRect(vx + 1, vy - 1, 2, 1);
  const [ledx, ledy] = toIso(i + 0.10, j + 0.04, 9.9);
  c.fillStyle = isActive ? '#6ee788' : '#e8964e'; c.fillRect(ledx, ledy, 1, 1);

  // Weighted articulated brass magnifying loupe on right edge
  const [lx, ly] = toIso(i + 0.30, j + 0.04, 9.6);
  pOval(c, lx, ly, 2.4, 1.4, '#a67b2e', '#382410');
  pLine(c, lx, ly - 1, lx + 1, ly - 6, '#d4a644', 1);
  pOval(c, lx, ly - 7, 2.8, 2.2, '#e2f6ff', '#9c7226');
  c.fillStyle = '#ffffff'; c.fillRect(lx - 1, ly - 8, 1, 1);
  if (glowOn) addRadialGlow(c, vx, vy, isActive ? 20 : 12, '155,224,244', isActive ? 0.36 : 0.14);
}

// Solid Japanese shosai-zukue writing desk w/ drawer pedestal, blotter & lamp (drafter.py)
export function drawDraftingDesk(c, i, j, isActive, glowOn) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 15, 6);
  if (isActive) {
    c.strokeStyle = '#ffe066';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 17, 6.8, 0, 0, Math.PI * 2);
    c.stroke();
  }
  // Rear modesty panel & back-left leg + low footrest bar
  pPoly(c, [
    toIso(i - 0.48, j - 0.28, 2.6), toIso(i + 0.14, j - 0.28, 2.6),
    toIso(i + 0.14, j - 0.28, 9.6), toIso(i - 0.48, j - 0.28, 9.6)
  ], '#462918', '#26140c');
  const blB = toIso(i - 0.48, j - 0.28, 0), blT = toIso(i - 0.48, j - 0.28, 9.6);
  pLine(c, blB[0], blB[1], blT[0], blT[1], '#3c2214', 2);
  c.fillStyle = '#26140c'; c.fillRect(blB[0] - 1, blB[1] - 1, 3, 2);
  pLine(c, ...toIso(i - 0.48, j - 0.26, 2.6), ...toIso(i + 0.14, j - 0.26, 2.6), '#5e3a22', 1);

  // Small woven wastepaper basket peeking under the left bay with a crumpled draft ball
  const [wbx, wby] = toIso(i - 0.24, j + 0.04, 0);
  pRect(c, wbx - 3, wby - 5, 6, 5, '#8c6036', '#2e1b14');
  c.fillStyle = '#5c3c20'; c.fillRect(wbx - 2, wby - 3, 4, 1);
  c.fillStyle = '#f6eedc'; c.fillRect(wbx - 1, wby - 6, 2, 2);

  // Front-left leg with crisp highlight edge
  const flB = toIso(i - 0.48, j + 0.28, 0), flT = toIso(i - 0.48, j + 0.28, 9.6);
  pLine(c, flB[0], flB[1], flT[0], flT[1], '#5c3820', 2);
  pLine(c, flB[0] - 1, flB[1] - 1, flT[0] - 1, flT[1], '#825232', 1);
  c.fillStyle = '#26140c'; c.fillRect(flB[0] - 1, flB[1] - 1, 3, 2);

  // Right-side 2-drawer wooden pedestal cabinet (solid front + right faces!)
  isoBox(c, i + 0.12, j - 0.30, 0.38, 0.60, 1.0 / TZ, '#382214', '#281810', '#321e12', 0, '#1e100a');
  isoBox(c, i + 0.12, j - 0.30, 0.38, 0.60, 8.6 / TZ, '#8a5834', '#4a2c18', '#683e24', 1.0 / TZ, '#26140c');
  // Drawer divider line + twin gleaming brass cup pulls on front face
  pLine(c, ...toIso(i + 0.14, j + 0.30, 5.2), ...toIso(i + 0.48, j + 0.30, 5.2), '#361e10', 1);
  [3.1, 7.2].forEach(dz => {
    const [px, py] = toIso(i + 0.31, j + 0.30, dz);
    c.fillStyle = '#e8c260'; c.fillRect(px - 1, py, 3, 1);
    c.fillStyle = '#6e4c1a'; c.fillRect(px, py + 1, 1, 1);
  });
  // Center pencil-drawer apron rail spanning the left kneehole bay
  isoBox(c, i - 0.50, j - 0.30, 0.62, 0.60, 2.2 / TZ, '#8a5834', '#4a2c18', '#683e24', 7.4 / TZ, '#26140c');
  const [pkx, pky] = toIso(i - 0.20, j + 0.30, 8.4);
  c.fillStyle = '#e8c260'; c.fillRect(pkx, pky, 2, 1);

  // Overhanging walnut desktop slab
  isoBox(c, i - 0.54, j - 0.34, 1.08, 0.68, 1.1 / TZ, '#be8650', '#54321c', '#7c4e2e', 9.6 / TZ, '#2e1b24');

  // Inset forest-green leather writing blotter with subtle brass corner accents
  pPoly(c, [
    toIso(i - 0.36, j - 0.22, 10.75), toIso(i + 0.24, j - 0.22, 10.75),
    toIso(i + 0.24, j + 0.26, 10.75), toIso(i - 0.36, j + 0.26, 10.75)
  ], '#2b563e', '#183424');
  const [bcx, bcy] = toIso(i - 0.32, j + 0.22, 10.8);
  c.fillStyle = '#d4ac54'; c.fillRect(bcx, bcy, 1, 1);

  // Open genkō yōshi manuscript folio with crisp ink lines & crimson hanko seal
  pPoly(c, [
    toIso(i - 0.28, j - 0.14, 10.85), toIso(i + 0.14, j - 0.14, 10.85),
    toIso(i + 0.14, j + 0.18, 10.85), toIso(i - 0.28, j + 0.18, 10.85)
  ], '#fff8e8', '#5c4a38');
  const [msx, msy] = toIso(i - 0.08, j + 0.02, 10.95);
  c.fillStyle = '#7e6a56';
  c.fillRect(msx - 4, msy - 1, 6, 1);
  c.fillRect(msx - 3, msy + 1, 5, 1);
  c.fillStyle = '#c83a2c';
  c.fillRect(msx + 2, msy + 1, 1, 1);

  // Glass inkwell + angled quill pen beside manuscript
  const [ix, iy] = toIso(i + 0.20, j + 0.12, 11.0);
  pRect(c, ix - 1, iy - 2, 3, 3, '#263042', '#141822');
  c.fillStyle = '#8ec2de'; c.fillRect(ix, iy - 2, 1, 1);
  pLine(c, ix + 1, iy - 1, ix + 4, iy - 5, '#efe4cc', 1);

  // Small stack of bound draft notebooks (indigo + terracotta) on left edge
  isoBox(c, i - 0.50, j - 0.28, 0.22, 0.26, 0.9 / TZ, '#3a567e', '#243652', '#2e4466', 10.7 / TZ, '#182436');
  isoBox(c, i - 0.48, j - 0.26, 0.20, 0.24, 0.8 / TZ, '#c4523e', '#7e2f22', '#a04030', 11.6 / TZ, '#381612');

  // Bamboo pencil cup with tiny colored pencil tips
  const [pcx, pcy] = toIso(i - 0.04, j - 0.26, 11.0);
  pRect(c, pcx - 2, pcy - 4, 3, 4, '#a27a48', '#3c2614');
  c.fillStyle = '#f2cc54'; c.fillRect(pcx - 1, pcy - 6, 1, 2);
  c.fillStyle = '#d44838'; c.fillRect(pcx, pcy - 5, 1, 1);

  // Classic green-shaded brass banker's lamp on back-right casting warm pool on blotter
  const [bx, by] = toIso(i + 0.36, j - 0.14, 11.0);
  pOval(c, bx, by, 2.2, 1.2, '#b88e3a', '#4a3210');
  pLine(c, bx, by, bx, by - 6, '#d4aa48', 1);
  pRect(c, bx - 4, by - 8, 8, 3, '#368c54', '#1a3e26');
  c.fillStyle = '#68c882'; c.fillRect(bx - 3, by - 8, 4, 1);
  c.fillStyle = '#fff0a4'; c.fillRect(bx - 2, by - 5, 4, 1);
  if (glowOn) addRadialGlow(c, bx - 1, by - 3, isActive ? 24 : 15, '255,226,136', isActive ? 0.36 : 0.18);
}

// Vintage Shōwa-era kissaten Espresso & Matcha Bar with full 3D faces & props (ideation.py)
export function drawEspressoBar(c, isActive, tick, glowOn) {
  const [ex, ey] = toIso(2.30, 1.45, 0);
  cOvalShadow(c, ex, ey + 2, 18, 6.8);
  if (isActive) {
    c.strokeStyle = '#ffe066';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(ex, ey + 1, 20, 7.6, 0, 0, Math.PI * 2);
    c.stroke();
  }
  // Stone toe-kick plinth so the counter sits firmly on the floorboards
  isoBox(c, 1.28, 1.00, 2.02, 0.90, 1.7 / TZ, '#4a4242', '#2b2526', '#3a3234', 0, '#1e161a');

  // Solid fluted walnut counter cabinet (BOTH front & right-side faces!)
  isoBox(c, 1.26, 0.98, 2.06, 0.94, 10.3 / TZ, '#8c5a34', '#4f2e19', '#744628', 1.7 / TZ, '#2e1b24');
  // Crisp 1px vertical tambour slats across front face + dark frame rails
  for (let pi = 1.42; pi < 3.28; pi += 0.18) {
    const isDark = Math.round(pi * 10) % 2 === 0;
    pLine(c, ...toIso(pi, 1.92, 2.4), ...toIso(pi, 1.92, 11.4), isDark ? '#4a2a14' : '#8a5834', 1);
  }
  pLine(c, ...toIso(1.30, 1.92, 2.3), ...toIso(3.28, 1.92, 2.3), '#3d2212', 1);
  pLine(c, ...toIso(1.30, 1.92, 11.5), ...toIso(3.28, 1.92, 11.5), '#3d2212', 1);
  // Right-side raised panel trim
  pLine(c, ...toIso(3.32, 1.12, 3.2), ...toIso(3.32, 1.78, 3.2), '#381e10', 1);
  pLine(c, ...toIso(3.32, 1.12, 10.4), ...toIso(3.32, 1.78, 10.4), '#381e10', 1);

  // Gleaming brass footrail bar along the front plinth on 3 iron brackets
  [1.56, 2.28, 3.00].forEach(bi => {
    pLine(c, ...toIso(bi, 1.92, 2.6), ...toIso(bi, 2.06, 2.6), '#2a2830', 1);
  });
  pLine(c, ...toIso(1.38, 2.06, 2.6), ...toIso(3.18, 2.06, 2.6), '#cfa244', 1);

  // Overhanging polished hinoki counter with cream marble brewing-deck inset
  isoBox(c, 1.20, 0.94, 2.18, 1.04, 1.2 / TZ, '#cf9b66', '#56341c', '#825432', 12.0 / TZ, '#2e1b24');
  pPoly(c, [
    toIso(1.28, 0.98, 13.25), toIso(3.28, 0.98, 13.25),
    toIso(3.28, 1.66, 13.25), toIso(1.28, 1.66, 13.25)
  ], '#eee6d6', '#b8ab98');

  // A. Vintage brass & copper lever espresso machine (left deck)
  isoBox(c, 1.40, 1.14, 0.44, 0.40, 7.2 / TZ, '#dfa056', '#844e22', '#bd7a38', 13.2 / TZ, '#2e1b24');
  isoBox(c, 1.44, 1.18, 0.36, 0.32, 1.4 / TZ, '#f2be72', '#a86a32', '#cf8e48', 20.4 / TZ, '#2e1b24');
  // Steel drip tray grate + demitasse cup
  isoBox(c, 1.44, 1.54, 0.36, 0.14, 1.0 / TZ, '#a4acb6', '#525864', '#6c7482', 13.2 / TZ, '#262832');
  const [dcx, dcy] = toIso(1.62, 1.61, 14.3);
  pRect(c, dcx - 1, dcy - 2, 3, 2, '#f8f2e4', '#382a24');
  // White pressure gauge dial + dark grouphead & portafilter handle
  const [gx, gy] = toIso(1.62, 1.54, 18.0);
  pRect(c, gx - 2, gy - 2, 4, 4, '#fffaf0', '#4c3218');
  c.fillStyle = '#c83a2c'; c.fillRect(gx, gy - 1, 1, 2);
  const [phx, phy] = toIso(1.62, 1.54, 16.0);
  pRect(c, phx - 2, phy - 1, 4, 2, '#8c94a0', '#262832');
  pLine(c, phx, phy, phx - 3, phy + 3, '#2e221e', 1);
  // Tall chrome pull-lever with dark walnut ball knob
  const [lvB0, lvB1] = toIso(1.60, 1.34, 21.8);
  const [lvT0, lvT1] = toIso(1.80, 1.24, 26.2);
  pLine(c, lvB0, lvB1, lvT0, lvT1, '#dfe6ee', 1);
  c.fillStyle = '#3c2416'; c.fillRect(lvT0 - 1, lvT1 - 2, 3, 3);
  // Animated delicate steam puff rising from the espresso machine
  const esSteam = Math.round((tick * 0.6) % 7);
  c.fillStyle = 'rgba(255,250,240,0.72)';
  c.fillRect(dcx - 2, dcy - 5 - esSteam, 2, 1);

  // C. Ceremonial matcha slate tray, chawan bowl, bamboo whisk & natsume caddy
  pPoly(c, [
    toIso(2.34, 1.40, 13.35), toIso(2.74, 1.40, 13.35),
    toIso(2.74, 1.74, 13.35), toIso(2.34, 1.74, 13.35)
  ], '#2e3440', '#181c24');
  const [chx, chy] = toIso(2.46, 1.58, 14.0);
  pOval(c, chx, chy - 2, 2.8, 2.0, '#38302e', '#1a1414');
  pOval(c, chx, chy - 2, 2.0, 1.2, '#5ca844', null);
  c.fillStyle = '#92d66a'; c.fillRect(chx - 1, chy - 3, 2, 1);
  const [whx, why] = toIso(2.65, 1.48, 14.0);
  pRect(c, whx - 1, why - 3, 2, 3, '#d8b878', '#5c4220');
  const [ntx, nty] = toIso(2.64, 1.66, 14.0);
  pRect(c, ntx - 1, nty - 3, 3, 3, '#9c3228', '#381414');

  // D. Glass vacuum siphon coffee brewer on brass tripod stand w/ flickering flame
  const [syx, syy] = toIso(3.00, 1.36, 13.6);
  pOval(c, syx, syy, 3.2, 1.6, '#b88a3c', '#3c2610');
  pLine(c, syx - 2, syy, syx - 2, syy - 7, '#a87c32', 1);
  pLine(c, syx + 2, syy, syx + 2, syy - 7, '#a87c32', 1);
  const flameH = (tick & 1) ? 2 : 3;
  c.fillStyle = '#ff9830'; c.fillRect(syx - 1, syy - flameH, 2, flameH);
  c.fillStyle = '#fff0a4'; c.fillRect(syx, syy - 1, 1, 1);
  pOval(c, syx, syy - 4, 3.0, 2.6, 'rgba(220,242,248,0.82)', '#486270');
  c.fillStyle = '#7c361a'; c.fillRect(syx - 2, syy - 4, 4, 2);
  c.fillStyle = '#e08236'; c.fillRect(syx - 1, syy - 4, 2, 1);
  pOval(c, syx, syy - 9, 2.6, 2.4, 'rgba(226,246,252,0.84)', '#486270');
  c.fillStyle = '#ffffff'; c.fillRect(syx - 1, syy - 10, 1, 2);
  const siSteam = Math.round(((tick + 3) * 0.6) % 6);
  c.fillStyle = 'rgba(255,250,240,0.68)';
  c.fillRect(syx, syy - 13 - siSteam, 1, 2);
  if (glowOn) addRadialGlow(c, syx, syy - 2, 14, '255,176,84', isActive ? 0.34 : 0.22);

  // E. Guest-edge latte-art cup on saucer & folded "BREW" menu tent card
  const [lcx, lcy] = toIso(2.16, 1.80, 13.5);
  pOval(c, lcx, lcy, 2.8, 1.4, '#f8f2e4', '#5c4a3c');
  pRect(c, lcx - 2, lcy - 3, 4, 3, '#fff9ee', '#4c382c');
  c.fillStyle = '#6c4224'; c.fillRect(lcx - 1, lcy - 2, 2, 1);
  const [mcx, mcy] = toIso(2.86, 1.78, 13.5);
  pPoly(c, [[mcx - 2, mcy], [mcx + 2, mcy], [mcx + 1, mcy - 4], [mcx - 2, mcy - 4]], '#fbf3df', '#584232');
  c.fillStyle = '#5a3620'; c.fillRect(mcx - 1, mcy - 2, 2, 1);

  // Pair of turned-wood kissaten counter stools with brass footrest rings & oxblood cushions
  [1.46, 3.04].forEach(si => {
    const [stx, sty] = toIso(si, 2.26, 0);
    cOvalShadow(c, stx, sty + 1, 5.2, 2.5);
    pLine(c, stx - 3, sty, stx - 1, sty - 6, '#462816', 1);
    pLine(c, stx + 3, sty, stx + 1, sty - 6, '#462816', 1);
    pLine(c, stx, sty + 1, stx, sty - 6, '#381e10', 1);
    pLine(c, stx - 2, sty - 2, stx + 2, sty - 2, '#c89c42', 1);
    pOval(c, stx, sty - 6, 4.4, 2.2, '#5c3620', '#24140c');
    pOval(c, stx, sty - 7, 4.0, 2.0, '#9c362e', '#361414');
    c.fillStyle = '#d45c4c'; c.fillRect(stx - 2, sty - 8, 2, 1);
  });
}

// Dedicated cupping bar with 3 tasting bowls & cloche dome (appraiser.py)
export function drawTastingCorner(c, i, j, isActive) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 11, 4.8);
  if (isActive) {
    c.strokeStyle = '#ffe066';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 13, 5.8, 0, 0, Math.PI * 2);
    c.stroke();
  }
  pPoly(c, [
    toIso(i - 0.38, j + 0.28, 0), toIso(i + 0.38, j + 0.28, 0),
    toIso(i + 0.38, j + 0.28, 10.5), toIso(i - 0.38, j + 0.28, 10.5)
  ], '#643c22', '#2a160c');
  pPoly(c, [
    toIso(i + 0.38, j - 0.28, 0), toIso(i + 0.38, j + 0.28, 0),
    toIso(i + 0.38, j + 0.28, 10.5), toIso(i + 0.38, j - 0.28, 10.5)
  ], '#4c2c18', '#2a160c');
  pPoly(c, [
    toIso(i - 0.40, j - 0.30, 10.5), toIso(i + 0.40, j - 0.30, 10.5),
    toIso(i + 0.40, j + 0.30, 10.5), toIso(i - 0.40, j + 0.30, 10.5)
  ], '#d4a26a', '#362012');
  // Three cupping bowls (dark roast, amber oolong, ceremonial matcha)
  [[-0.22, '#5a3622'], [-0.02, '#d48a3e'], [0.18, '#5ea24e']].forEach(([oi, brew]) => {
    const [bx, by] = toIso(i + oi, j + 0.08, 11.1);
    pOval(c, bx, by - 1, 2.2, 1.5, '#f6eedc', '#3c2a22');
    c.fillStyle = brew; c.fillRect(bx - 1, by - 2, 2, 1);
  });
  // Domed glass cloche resting on rear plate
  const [cx, cy] = toIso(i + 0.14, j - 0.14, 11.2);
  pOval(c, cx, cy - 2, 3.2, 2.6, 'rgba(222,244,252,0.82)', '#4c6674');
  c.fillStyle = '#d4a84a'; c.fillRect(cx, cy - 5, 1, 1);
}

// Narrow gate-check podium inside the garden doorway (gatekeeper.py)
export function drawGatekeeperPodium(c, i, j, isActive) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 8, 3.8);
  if (isActive) {
    c.strokeStyle = '#f09840';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 10, 4.8, 0, 0, Math.PI * 2);
    c.stroke();
  }
  pRect(c, sx - 4, sy - 11, 8, 11, '#5e3822', '#26140c');
  pPoly(c, [[sx - 5, sy - 13], [sx + 5, sy - 15], [sx + 6, sy - 10], [sx - 4, sy - 8]], '#b6804e', '#2e1b24');
  // Open ledger sheet & tiny pass/deny stamps
  c.fillStyle = '#fbf3df'; c.fillRect(sx - 3, sy - 12, 6, 3);
  c.fillStyle = '#3c8e54'; c.fillRect(sx + 1, sy - 14, 2, 1);
  c.fillStyle = '#c84232'; c.fillRect(sx - 2, sy - 13, 2, 1);
}

// Dual-folio angled walnut lectern: crimson critic_a & sage critic_b (critics.py)
export function drawCriticsPodium(c, i, j, isActive, tick = 0, glowOn = false) {
  const [sx, sy] = toIso(i, j, 0);
  cOvalShadow(c, sx, sy + 2, 12.5, 5.2);
  if (isActive) {
    c.strokeStyle = '#ffe066';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(sx, sy + 1, 14.5, 6.2, 0, 0, Math.PI * 2);
    c.stroke();
  }

  // Tiered beveled walnut pedestal base with subtle brass corner feet
  isoBox(c, i - 0.36, j - 0.24, 0.72, 0.48, 1.4 / TZ, '#5a3620', '#2b1910', '#422616', 0, '#1e100a');
  [[i - 0.34, j + 0.22], [i + 0.34, j + 0.22], [i + 0.34, j - 0.22]].forEach(([fi, fj]) => {
    const [fx, fy] = toIso(fi, fj, 0.4);
    c.fillStyle = '#c9a044'; c.fillRect(fx, fy, 1, 1);
  });
  isoBox(c, i - 0.28, j - 0.20, 0.56, 0.40, 1.2 / TZ, '#7c4c2c', '#3d2415', '#5a3620', 1.4 / TZ, '#24140c');

  // Fluted twin-tone walnut column + stacked crimson & sage briefs resting on base ledge
  isoBox(c, i - 0.20, j - 0.16, 0.40, 0.32, 8.2 / TZ, '#784a2b', '#3f2516', '#613a21', 2.6 / TZ, '#24140c');
  [-0.10, 0, 0.10].forEach(oi => {
    pLine(c, ...toIso(i + oi, j + 0.16, 3.2), ...toIso(i + oi, j + 0.16, 10.2), '#422616', 1);
    pLine(c, ...toIso(i + oi - 0.02, j + 0.16, 3.2), ...toIso(i + oi - 0.02, j + 0.16, 10.2), '#8c5a36', 1);
  });
  // Brass collar trim band around middle of pedestal column
  pLine(c, ...toIso(i - 0.20, j + 0.16, 7.0), ...toIso(i + 0.20, j + 0.16, 7.0), '#c9a044', 1);
  pLine(c, ...toIso(i + 0.20, j - 0.16, 7.0), ...toIso(i + 0.20, j + 0.16, 7.0), '#9c782c', 1);
  // Small crimson (critic_a) & sage (critic_b) review briefs tucked on right plinth step
  isoBox(c, i + 0.20, j - 0.08, 0.15, 0.22, 0.8 / TZ, '#c44234', '#74221a', '#9c3228', 1.4 / TZ, '#2a1210');
  isoBox(c, i + 0.21, j - 0.07, 0.13, 0.20, 0.8 / TZ, '#4e8a5e', '#264a30', '#3a6a46', 2.2 / TZ, '#16281c');

  // Upper lectern apron box with recessed front panel & brass crest medallion
  isoBox(c, i - 0.44, j - 0.24, 0.88, 0.48, 2.0 / TZ, '#8c5632', '#4a2b18', '#683e24', 10.6 / TZ, '#26140c');
  pLine(c, ...toIso(i - 0.34, j + 0.24, 11.6), ...toIso(i + 0.34, j + 0.24, 11.6), '#462816', 1);
  const [crx, cry] = toIso(i, j + 0.24, 11.6);
  c.fillStyle = '#e0b850'; c.fillRect(crx - 1, cry - 1, 3, 2);
  c.fillStyle = '#fff0a4'; c.fillRect(crx, cry - 1, 1, 1);

  // Triangular right-side support cheek under the sloping reading desk
  pPoly(c, [
    toIso(i + 0.44, j - 0.24, 12.6),
    toIso(i + 0.44, j + 0.24, 12.6),
    toIso(i + 0.44, j - 0.24, 15.8)
  ], '#462816', '#24140c');

  // True 2:1 isometric slanted walnut reading surface (back-high to front-low)
  const deskPt = (u, v, dz = 0) => toIso(i + u, j + lerp(-0.28, 0.30, v), lerp(16.4, 12.8, v) + dz);
  // Right edge & front fascia rim of the slanted desk slab
  pPoly(c, [deskPt(0.48, 1, -0.9), deskPt(0.48, 0, -0.9), deskPt(0.48, 0, 0), deskPt(0.48, 1, 0)], '#4c2c18', '#24140c');
  pPoly(c, [deskPt(-0.48, 1, -0.9), deskPt(0.48, 1, -0.9), deskPt(0.48, 1, 0), deskPt(-0.48, 1, 0)], '#744626', '#24140c');
  // Top slanted desk plane
  pPoly(c, [deskPt(-0.48, 0), deskPt(0.48, 0), deskPt(0.48, 1), deskPt(-0.48, 1)], '#a87042', '#2e1b24');

  // Left open crimson leather folio (critic_a) with ink lines, red mark & ribbon
  pPoly(c, [deskPt(-0.42, 0.14, 0.2), deskPt(-0.06, 0.14, 0.2), deskPt(-0.06, 0.86, 0.2), deskPt(-0.42, 0.86, 0.2)], '#b83a2d', '#3c1412');
  pPoly(c, [deskPt(-0.38, 0.20, 0.45), deskPt(-0.10, 0.20, 0.45), deskPt(-0.10, 0.80, 0.45), deskPt(-0.38, 0.80, 0.45)], '#fff8e8', '#6b5044');
  pLine(c, ...deskPt(-0.34, 0.34, 0.55), ...deskPt(-0.14, 0.34, 0.55), '#6e5a4c', 1);
  pLine(c, ...deskPt(-0.34, 0.50, 0.55), ...deskPt(-0.16, 0.50, 0.55), '#6e5a4c', 1);
  const [amx, amy] = deskPt(-0.16, 0.66, 0.55);
  c.fillStyle = '#d4382c'; c.fillRect(amx, amy, 2, 1);
  pLine(c, ...deskPt(-0.24, 0.84, 0.45), ...deskPt(-0.24, 1.08, -0.3), '#d84838', 1);

  // Right open sage-emerald leather folio (critic_b) with ink lines, green check & gold ribbon
  pPoly(c, [deskPt(0.06, 0.14, 0.2), deskPt(0.42, 0.14, 0.2), deskPt(0.42, 0.86, 0.2), deskPt(0.06, 0.86, 0.2)], '#407c52', '#183220');
  pPoly(c, [deskPt(0.10, 0.20, 0.45), deskPt(0.38, 0.20, 0.45), deskPt(0.38, 0.80, 0.45), deskPt(0.10, 0.80, 0.45)], '#fff8e8', '#4a5a4e');
  pLine(c, ...deskPt(0.14, 0.34, 0.55), ...deskPt(0.34, 0.34, 0.55), '#5e665c', 1);
  pLine(c, ...deskPt(0.14, 0.50, 0.55), ...deskPt(0.32, 0.50, 0.55), '#5e665c', 1);
  const [bmx, bmy] = deskPt(0.30, 0.66, 0.55);
  c.fillStyle = '#3aa058'; c.fillRect(bmx, bmy, 2, 1);
  pLine(c, ...deskPt(0.24, 0.84, 0.45), ...deskPt(0.24, 1.08, -0.3), '#e8be56', 1);

  // Central brass spine divider & raised front book-stop lip
  pLine(c, ...deskPt(0, 0.08, 0.55), ...deskPt(0, 0.90, 0.55), '#e0b850', 1.4);
  pLine(c, ...deskPt(-0.46, 0.94, 0.55), ...deskPt(0.46, 0.94, 0.55), '#e0b850', 1.5);

  // Curved brass twin-folio reading lamp mounted behind the spine crest
  const [lmx, lmy] = deskPt(0, 0.04, 0.6);
  pOval(c, lmx, lmy, 2.0, 1.0, '#a88232', '#3c280e');
  pLine(c, lmx, lmy, lmx, lmy - 6, '#d8ae4a', 1);
  pRect(c, lmx - 5, lmy - 8, 10, 2, '#c89a3c', '#422c10');
  c.fillStyle = '#f0ca68'; c.fillRect(lmx - 4, lmy - 8, 7, 1);
  c.fillStyle = '#fff2a8'; c.fillRect(lmx - 4, lmy - 6, 8, 1);
  if (glowOn) {
    const pulse = isActive ? (0.30 + Math.sin(tick * 0.2) * 0.05) : 0.18;
    addRadialGlow(c, lmx, lmy - 3, isActive ? 24 : 15, '255,222,140', pulse);
  }
}

// Traditional plastered masonry kamado hearth w/ twin fireboxes, hagama & seiro (planner.py)
export function drawKitchenHearth(c, isActive, tick = 0, glowOn = false) {
  const [hx0, hy0] = toIso(7.40, 1.34, 0);
  cOvalShadow(c, hx0, hy0 + 2, 24, 8.5);
  if (isActive) {
    c.strokeStyle = '#ffe066';
    c.lineWidth = 1;
    c.beginPath();
    c.ellipse(hx0, hy0 + 1, 26, 9.5, 0, 0, Math.PI * 2);
    c.stroke();
  }

  // Basalt stone toe-kick plinth & warm lime-plastered masonry kamado body
  isoBox(c, 6.06, 0.82, 2.68, 0.96, 1.8 / TZ, '#4d4a4d', '#2b282b', '#3a373a', 0, '#1e181c');
  isoBox(c, 6.08, 0.84, 2.64, 0.94, 9.4 / TZ, '#928b85', '#4f4a48', '#726b67', 1.8 / TZ, '#261e20');

  // Subtle masonry course seams, bay pilasters & right-side mortar line
  pLine(c, ...toIso(6.12, 1.78, 6.6), ...toIso(8.68, 1.78, 6.6), '#524c48', 1);
  [7.22, 8.08].forEach(pi => {
    pLine(c, ...toIso(pi, 1.78, 2.0), ...toIso(pi, 1.78, 11.0), '#524c48', 1);
    pLine(c, ...toIso(pi - 0.04, 1.78, 2.0), ...toIso(pi - 0.04, 1.78, 11.0), '#8a837d', 1);
  });
  pLine(c, ...toIso(8.72, 0.88, 6.6), ...toIso(8.72, 1.74, 6.6), '#383434', 1);
  // Light soot darkening above the firebox arches
  pPoly(c, [toIso(6.30, 1.78, 7.6), toIso(7.04, 1.78, 7.6), toIso(6.98, 1.78, 10.6), toIso(6.36, 1.78, 10.6)], 'rgba(34,26,24,0.22)', null);
  pPoly(c, [toIso(7.38, 1.78, 7.2), toIso(7.92, 1.78, 7.2), toIso(7.86, 1.78, 9.6), toIso(7.44, 1.78, 9.6)], 'rgba(34,26,24,0.16)', null);

  // Left arched firebox: active oak fire, glowing coals & protruding iron ash lip
  pPoly(c, [
    toIso(6.28, 1.78, 1.9), toIso(7.06, 1.78, 1.9), toIso(7.06, 1.78, 5.8),
    toIso(6.88, 1.78, 7.7), toIso(6.46, 1.78, 7.7), toIso(6.28, 1.78, 5.8)
  ], '#2b292e', '#181418');
  pPoly(c, [
    toIso(6.36, 1.78, 2.2), toIso(6.98, 1.78, 2.2), toIso(6.98, 1.78, 5.6),
    toIso(6.82, 1.78, 7.0), toIso(6.52, 1.78, 7.0), toIso(6.36, 1.78, 5.6)
  ], '#201614', null);
  pLine(c, ...toIso(6.42, 1.78, 2.9), ...toIso(6.90, 1.78, 3.6), '#5e3420', 1.5);
  pLine(c, ...toIso(6.46, 1.78, 3.6), ...toIso(6.92, 1.78, 2.7), '#442416', 1.5);
  const [emx, emy] = toIso(6.67, 1.78, 2.9);
  const flLift = (tick % 3 === 0) ? 1 : 0;
  c.fillStyle = '#d63e1e'; c.fillRect(emx - 3, emy - 1, 6, 2);
  c.fillStyle = '#ff8c2c'; c.fillRect(emx - 2, emy - 2 - flLift, 4, 2 + flLift);
  c.fillStyle = '#ffe67a'; c.fillRect(emx - 1, emy - 1 - flLift, 2, 2);
  c.fillStyle = '#fff9d6'; c.fillRect(emx, emy - flLift, 1, 1);
  isoBox(c, 6.26, 1.78, 0.82, 0.12, 0.6 / TZ, '#4e4c54', '#28262c', '#3c3a42', 1.8 / TZ, '#181418');
  if (glowOn) {
    const [gx, gy] = toIso(6.67, 1.94, 2.0);
    addRadialGlow(c, gx, gy, isActive ? 24 : 16, '255,148,60', isActive ? 0.34 : 0.22);
  }

  // Right firebox: low glowing coals & slightly ajar hinged cast-iron ash door
  pPoly(c, [
    toIso(7.36, 1.78, 1.9), toIso(7.94, 1.78, 1.9), toIso(7.94, 1.78, 5.4),
    toIso(7.78, 1.78, 7.0), toIso(7.52, 1.78, 7.0), toIso(7.36, 1.78, 5.4)
  ], '#2b292e', '#181418');
  pPoly(c, [
    toIso(7.42, 1.78, 2.2), toIso(7.88, 1.78, 2.2), toIso(7.88, 1.78, 5.2),
    toIso(7.74, 1.78, 6.3), toIso(7.56, 1.78, 6.3), toIso(7.42, 1.78, 5.2)
  ], '#201614', null);
  const [c2x, c2y] = toIso(7.54, 1.78, 2.8);
  c.fillStyle = '#b84220'; c.fillRect(c2x - 2, c2y, 3, 1);
  c.fillStyle = '#ff9c38'; c.fillRect(c2x - 1, c2y - ((tick & 3) === 0 ? 1 : 0), 1, 1);
  pPoly(c, [toIso(7.62, 1.78, 2.2), toIso(7.92, 1.78, 2.2), toIso(7.92, 1.78, 6.0), toIso(7.62, 1.78, 6.0)], '#484a54', '#1c1c22');
  const [dlx, dly] = toIso(7.67, 1.78, 4.1);
  c.fillStyle = '#d8b04c'; c.fillRect(dlx, dly, 1, 1);

  // Front-right neatly stacked firewood niche
  pPoly(c, [toIso(8.18, 1.78, 1.9), toIso(8.62, 1.78, 1.9), toIso(8.62, 1.78, 6.4), toIso(8.18, 1.78, 6.4)], '#221a18', '#141010');
  [[8.29, 2.7], [8.49, 2.7], [8.30, 4.1], [8.50, 4.1], [8.40, 5.4]].forEach(([li, lz]) => {
    const [lx, ly] = toIso(li, 1.78, lz);
    pOval(c, lx, ly, 1.8, 1.5, '#c99866', '#4a2c16');
    c.fillStyle = '#7c4c28'; c.fillRect(lx, ly, 1, 1);
  });

  // Overhanging beveled granite slab, low stone backsplash & draped indigo tenugui cloth
  isoBox(c, 6.00, 0.78, 2.80, 1.06, 1.4 / TZ, '#aba49c', '#565250', '#7c7672', 11.2 / TZ, '#241c1e');
  pLine(c, ...toIso(6.02, 1.82, 12.6), ...toIso(8.78, 1.82, 12.6), '#cfc8be', 1);
  isoBox(c, 6.02, 0.78, 2.76, 0.16, 2.4 / TZ, '#9e978f', '#524d4a', '#6e6864', 12.6 / TZ, '#261e20');
  pPoly(c, [toIso(6.06, 1.54, 12.68), toIso(6.28, 1.54, 12.68), toIso(6.28, 1.84, 12.68), toIso(6.06, 1.84, 12.68)], '#314c70', '#182438');
  pPoly(c, [toIso(6.06, 1.84, 8.6), toIso(6.28, 1.84, 8.6), toIso(6.28, 1.84, 12.68), toIso(6.06, 1.84, 12.68)], '#284060', '#182438');
  pLine(c, ...toIso(6.09, 1.84, 9.4), ...toIso(6.25, 1.84, 9.4), '#f3ebd8', 1);

  // Sunken iron burner seat flanges (kudo)
  [6.67, 7.65].forEach(bi => {
    const [bx, by] = toIso(bi, 1.30, 12.65);
    pOval(c, bx, by, 6.2, 2.8, '#2c2b32', '#52525e');
  });

  // Top item 1: Heavy cast-iron hagama pot w/ flared flange & cypress drop-lid (otoshibuta)
  const [hx, hy] = toIso(6.67, 1.30, 12.8);
  pOval(c, hx, hy - 3, 6.2, 4.6, '#363842', '#1a1a20');
  pOval(c, hx, hy - 3, 7.2, 3.0, '#4c505e', '#1a1a20');
  pOval(c, hx, hy - 6, 5.2, 2.5, '#3f4350', '#1a1a20');
  c.fillStyle = '#747a8c'; c.fillRect(hx - 3, hy - 7, 2, 1);
  pOval(c, hx, hy - 7, 4.6, 2.2, '#c8985a', '#4a2e16');
  c.fillStyle = '#e2ba82'; c.fillRect(hx - 3, hy - 8, 5, 1);
  c.fillStyle = '#7c4e24'; c.fillRect(hx - 2, hy - 9, 4, 2);
  const s1 = Math.round((tick * 0.55) % 8);
  c.fillStyle = 'rgba(255,250,240,0.78)';
  c.fillRect(hx - 1, hy - 11 - s1, 2, 2);
  c.fillStyle = 'rgba(255,250,240,0.45)';
  c.fillRect(hx + 2, hy - 13 - ((s1 + 4) % 8), 1, 2);

  // Top item 2: Two-tier woven bamboo seiro steamer w/ domed lid & loop handle
  const [stx, sty] = toIso(7.65, 1.30, 12.8);
  pRect(c, stx - 5, sty - 5, 10, 5, '#c49654', '#482d16');
  c.fillStyle = '#8c5f2e'; c.fillRect(stx - 5, sty - 1, 10, 1); c.fillRect(stx - 5, sty - 5, 10, 1);
  c.fillStyle = '#e0b878'; c.fillRect(stx - 3, sty - 4, 2, 3);
  pRect(c, stx - 5, sty - 10, 10, 5, '#d1a460', '#482d16');
  c.fillStyle = '#8f6230'; c.fillRect(stx - 5, sty - 6, 10, 1); c.fillRect(stx - 5, sty - 10, 10, 1);
  c.fillStyle = '#e8c488'; c.fillRect(stx - 3, sty - 9, 2, 3);
  pOval(c, stx, sty - 11, 5.5, 2.4, '#e0b872', '#482d16');
  c.fillStyle = '#a6763a'; c.fillRect(stx - 2, sty - 13, 4, 1); c.fillRect(stx - 2, sty - 12, 1, 1); c.fillRect(stx + 1, sty - 12, 1, 1);
  const s2 = Math.round(((tick + 4) * 0.45) % 7);
  c.fillStyle = 'rgba(255,250,240,0.68)';
  c.fillRect(stx + 1, sty - 15 - s2, 2, 1);

  // Top item 3: Glazed stoneware miso crock w/ crimson cord & shamoji rice paddle rest
  const [mx, my] = toIso(8.38, 1.24, 12.8);
  pOval(c, mx, my - 3, 3.2, 3.4, '#703d22', '#28150c');
  c.fillStyle = '#b8764c'; c.fillRect(mx - 2, my - 4, 1, 2);
  pOval(c, mx, my - 6, 2.8, 1.3, '#f4ebd6', '#4a3828');
  c.fillStyle = '#b83a2c'; c.fillRect(mx - 2, my - 5, 4, 1);
  pRect(c, mx - 5, my + 1, 3, 2, '#5c7ea4', '#223244');
  pLine(c, mx - 6, my + 1, mx - 2, my, '#e4c288', 1);
}
