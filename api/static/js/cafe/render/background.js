// static/js/cafe/render/background.js
// Static background bake: floor, back wall + roof, garden, stream, fixed furniture, drawn once per season /
// supersample setting into bgCanvas (and pre-resolved into bgResolved for 'bg' AA mode).
// Moved verbatim from createIsoPixelScene. `hooks.onBake()` replaces the engine's bakeCount++.
// Pixel-art pass (density-aware): the exterior ground is sampled per DENSE pixel of the bake (Q = bc.denseD: a whole logical pixel at
// 1×, half a logical pixel at 2×) so grass, dirt and gravel read as crisp art with clustered tones instead of fine noise; grass gets hand-placed blade tufts, the dirt path pebbles, the
// gravel two-tone rake ridges; rocks / stepping stones / deck planks / the corner post are rebuilt as shaded pixel sprites.
// The river branch, lily pads, reeds, layout and tree order are untouched; room.js (floor + back wall) is not part of this file.

import { H, W } from '../core/constants.js';
import { rs } from '../core/renderState.js';
import { bayer, clamp, hash2, vNoise } from '../core/util.js';
import { OX, OY, fromIso, toIso } from '../core/iso.js';
import { pLine, pOval, pPoly, pRect } from '../core/primitives.js';
import { PxBuf, ramp, mix, css, cachedSprite, drawSprite, ditherShadowPx, densityOf } from '../core/pixelart.js';
import { BRIDGE_J, CAMPFIRE_POS, RIVER_HALF, WALL_END_I, WH, streamI, streamInfo } from '../scene/layout.js';
import { drawIsoAzalea, drawIsoBamboo, drawIsoMushroom, drawIsoTakegaki, drawIsoTree } from '../scene/garden.js';
import { drawBackWallAndRoof, sampleFloorPixel } from '../scene/room.js';

// Shaded pixel rock / stepping stone. kind 0 = boulder (lit dome), kind 1 = flat slab with a visible rim thickness.
const ROCK_CACHE = {};
function rockSprite(c, rx, ry, base, hi, ink, kind) {
  return cachedSprite(ROCK_CACHE, `${rx}:${ry}:${base}:${kind}`, (D) => {
    const pad = 3, w = Math.ceil(rx * 2) + pad * 2, h = Math.ceil(ry * 2) + pad * 2 + 3;
    const ax = w >> 1, ay = pad + Math.ceil(ry) + 1;
    const buf = new PxBuf(w, h, D), r = ramp(base), l = ramp(hi);
    if (kind === 1) buf.ellipse(ax, ay + 1, rx, ry, (nx, ny) => ny > 0.1 ? r[1] : r[2]);                   // slab side
    buf.ellipse(ax, ay, rx, ry, (nx, ny, x, y) => {
      let c = kind === 0
        ? (ny > 0.45 ? r[1] : (nx < -0.1 && ny < 0.2) ? r[3] : nx > 0.45 ? r[1] : r[2])
        : (nx < -0.2 && ny < 0.3 ? l[2] : r[2]);
      const hsh = hash2(x * 5 + 1, y * 3 + 7);
      if (hsh > 0.93) c = r[1]; else if (hsh < 0.05 && nx < 0.3) c = r[3];                               // granite speckle
      return c;
    });
    if (kind === 0) buf.ellipse(ax - rx * 0.25, ay - ry * 0.35, rx * 0.5, ry * 0.4, (nx, ny) => (nx < 0 && ny < 0.2) ? hi : l[2]);
    else buf.ellipse(ax - 1, ay - 1, rx * 0.58, ry * 0.48, (nx, ny) => ny < -0.1 ? hi : l[2]);
    buf.dot(ax - rx * 0.4, ay - ry * 0.5, '#ffffff'); buf.dot(ax - rx * 0.4 + 0.5, ay - ry * 0.5, '#f2efe8');
    buf.outline(() => ink);
    return { buf, ax, ay, pre: (g, D2) => ditherShadowPx(g, (ax + 1) * D2, (ay + (kind ? 3 : 2)) * D2, rx * 0.95 * D2, ry * 0.7 * D2, '40,34,28', 0.24) };
  }, c);
}

export function createBackground(post, hooks = {}) {
  const { effD, bgScale } = post;

  let bgCanvas = document.createElement('canvas');
  bgCanvas.width = W * 2; bgCanvas.height = H * 2;
  let bakedSeason = null;
  let bakedSS = 0;
  const bgResolved = document.createElement('canvas');   // 'bg' mode: background pre-resolved to W·outScale × H·outScale
  bgResolved.width = W; bgResolved.height = H;
  let bgResolvedOk = false;

  // The baked background is smooth-primitive 2× whenever AA is on ('bg' or 'full'), regardless of how
  // the moving sprites are drawn afterwards.
  function bakeBackground() {
    const prev = rs.primSmooth, prevD = rs.primDensity;
    rs.primSmooth = rs.ssaaMode !== 'pixel' && bgScale() > 1;
    rs.primDensity = effD();
    try { bakeBackgroundInner(); } finally { rs.primSmooth = prev; rs.primDensity = prevD; }
    bgResolvedOk = false;
  }

  function bakeBackgroundInner() {
    if (hooks.onBake) hooks.onBake();
    const SS = bgScale();
    const bw = W * SS, bh = H * SS;
    if (bgCanvas.width !== bw || bgCanvas.height !== bh) {
      bgCanvas.width = bw;
      bgCanvas.height = bh;
    }
    bakedSeason = rs.seasonMode;
    bakedSS = SS;
    const bc = bgCanvas.getContext('2d');
    bc.denseD = effD();
    const Q = densityOf(bc);                                                       // ground texture grid: dense pixels of the bake
    bc.setTransform(1, 0, 0, 1, 0, 0);
    const img = bc.createImageData(bw, bh);
    const d = img.data;
    const isM = rs.seasonMode === 'momiji';
    const grassBase = isM ? [212,118,42] : [112,134,86];
    const grassMoss = isM ? [162,74,38]  : [86,114,74];
    const grassSun  = isM ? [236,162,54] : [140,156,98];
    const dirtBase  = isM ? [178,102,64] : [164,140,108];

    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        const fx = (x + 0.5) / SS;
        const fy = (y + 0.5) / SS;
        const ux = fx - 0.5;
        const uy = fy - 0.5;
        const u = (ux - OX) + 2 * (uy - OY);
        const v = 2 * (uy - OY) - (ux - OX);
        const [i, j] = fromIso(fx, fy);
        const qfx = (Math.floor(fx * Q) + 0.5) / Q, qfy = (Math.floor(fy * Q) + 0.5) / Q;
        const [qi, qj] = fromIso(qfx, qfy);                                        // dense-pixel centre: ground texture is authored at the frame's density
        const dthG = bayer(Math.floor(fx * Q), Math.floor(fy * Q)) - 0.5;
        const idx = (y * bw + x) * 4;
        const dth = bayer(Math.floor(fx), Math.floor(fy)) - 0.5;
        let r, g, b;

        // Sub-pixel sample directly into the SS×SS background buffer (2× = 960×600)
        if (u <= 336 && v >= 0) {   // 336 (i=10.5) not 328: the deck step starts at i=10.5 raised 2px, so floor must reach under it or ground shows between
          const col = sampleFloorPixel(u, v);
          r = col[0]; g = col[1]; b = col[2];
        } else if (i >= 10.40 && i <= 12.65 && j >= -2.45 && j <= -0.58) {   // gravel runs under the takegaki base lines (j=-2.35, i=10.5) so no ground shows between
          const dRock = Math.hypot((qi - 11.65) * 1.1, qj + 1.40);
          const rake = dRock < 0.92 ? Math.sin(dRock * 30) : Math.sin((qi + qj * 0.15) * 26);
          const rg = rake > 0.55 ? 1 : rake < -0.55 ? -1 : 0;                          // two-tone ridges: lit crest, shaded furrow
          let v = 212 + rg * 14 + dthG * 4;
          const gs = hash2(Math.floor(fx * Q) * 3 + 1, Math.floor(fy * Q) * 5 + 2);           // sparse gravel grains
          if (gs > 0.93) v -= 18; else if (gs < 0.04) v += 12;
          r = v; g = v - 6; b = v - 16;
        } else {
          const sInfo = streamInfo(i, j);
          const sd = sInfo.d;
          if (sd < RIVER_HALF + 0.30) {
            if (sd < RIVER_HALF) {
              const depth = 1 - sd / RIVER_HALF;
              const pebble = vNoise(i * 8, j * 8) * 12;
              const edgeAO = sd > RIVER_HALF - 0.14 ? 0.74 : 1.0;
              r = (56 - depth * 18 + pebble * 0.5) * edgeAO + dth * 7;
              g = (122 - depth * 22 + pebble * 0.6) * edgeAO + dth * 7;
              b = (144 - depth * 10 + pebble * 0.5) * edgeAO + dth * 9;
            } else {
              const stn = vNoise(i * 6.5, j * 6.5);
              const moss = vNoise(i * 3.2 + 9, j * 3.2) > 0.54;
              if (moss) {
                if (isM) { r = 152 + stn * 28 + dth * 8; g = 82 + stn * 20 + dth * 8; b = 42 + stn * 14; }
                else { r = 82 + stn * 24 + dth * 8; g = 108 + stn * 22 + dth * 8; b = 66 + stn * 16; }
              } else {
                r = 118 + stn * 30 + dth * 8; g = 114 + stn * 26 + dth * 8; b = 108 + stn * 24;
              }
            }
          } else {
            const n1 = vNoise(qi * 0.55, qj * 0.55);
            const n2 = vNoise(qi * 1.9 + 14.3, qj * 1.9 - 7.1);
            const n3 = vNoise(qi * 6.5 - 3.2, qj * 6.5 + 11.4);
            const tv = n1 * 0.55 + n2 * 0.30 + n3 * 0.15 + dthG * 0.14;

            const dCamp = Math.hypot(qi - CAMPFIRE_POS[0], qj - CAMPFIRE_POS[1]);
            const dPath = Math.abs(qj - BRIDGE_J) * 1.25;
            const isDirt = dCamp < 1.3 + (n2 - 0.5) * 0.45 ||
                           (qi > 11.0 && qi < 14.8 && dPath < 0.62 + (n2 - 0.5) * 0.30);

            if (isDirt) {
              let dv = n2 < 0.40 ? -14 : n2 > 0.62 ? 10 : 0;                              // banded tones, dithered at the seams by dth
              dv += dthG * 10;
              const pb = hash2(Math.floor(fx * Q) * 7 + 3, Math.floor(fy * Q) * 11 + 5);          // pebbles + dark crumbs
              if (pb > 0.975) dv += 34; else if (pb < 0.018) dv -= 26;
              r = dirtBase[0] + dv; g = dirtBase[1] + dv * 0.85; b = dirtBase[2] + dv * 0.65;
            } else if (tv < 0.38 || (sd < RIVER_HALF + 0.85 && n2 > 0.48)) {
              r = grassMoss[0] + n3 * 7; g = grassMoss[1] + n3 * 8; b = grassMoss[2] + n3 * 6;
            } else if (tv > 0.68) {
              r = grassSun[0] + n3 * 7; g = grassSun[1] + n3 * 7; b = grassSun[2] + n3 * 5;
            } else {
              r = grassBase[0] + n3 * 7; g = grassBase[1] + n3 * 8; b = grassBase[2] + n3 * 5;
            }

            const speck = hash2(Math.floor(qi * 5.2), Math.floor(qj * 5.2));
            if (isM && speck > 0.935 && !isDirt) {
              if (speck > 0.978) { r = 255; g = 224; b = 88; }
              else if (speck > 0.956) { r = 200; g = 60; b = 43; }
              else { r = 158; g = 48; b = 36; }
            } else if (!isM && speck > 0.968 && !isDirt) {
              r = 242; g = 182; b = 206;
            }
          }
        }

        d[idx] = clamp(Math.round(r), 0, 255);
        d[idx + 1] = clamp(Math.round(g), 0, 255);
        d[idx + 2] = clamp(Math.round(b), 0, 255);
        d[idx + 3] = 255;
      }
    }
    bc.putImageData(img, 0, 0);
    bc.save();
    bc.scale(SS, SS);
    bc.imageSmoothingEnabled = false;

    // Hand-placed grass tufts: tiny 3-blade fans, dark root pixel + body tone + lit tip (dry orange blades in momiji).
    const gKind = (fx, fy) => {
      const [gi, gj] = fromIso(fx, fy);
      const gu = (fx - 0.5 - OX) + 2 * (fy - 0.5 - OY), gv = 2 * (fy - 0.5 - OY) - (fx - 0.5 - OX);
      if (gu <= 336 && gv >= 0) return 0;
      if (gi >= 10.40 && gi <= 12.65 && gj >= -2.45 && gj <= -0.58) return 0;
      if (streamInfo(gi, gj).d < RIVER_HALF + 0.85) return 0;
      if (Math.hypot(gi - CAMPFIRE_POS[0], gj - CAMPFIRE_POS[1]) < 1.9) return 0;
      if (gi > 10.9 && gi < 14.9 && Math.abs(gj - BRIDGE_J) * 1.25 < 0.95) return 0;
      return 1;
    };
    const blade = [isM ? '#8a3a1c' : '#46683a', isM ? '#c4682a' : '#6d8d4c', isM ? '#f2b04a' : '#9ab466'];
    const u1 = 1 / Q, thr = 1 - 0.0185 / (Q * Q);                                   // same tuft density per logical area at any density
    for (let ty = 8 * Q; ty < (H - 2) * Q; ty++) {
      for (let tx = 4 * Q; tx < (W - 4) * Q; tx++) {
        const hv = hash2(tx * 13 + 7, ty * 17 + 3);
        if (hv < thr || !gKind((tx + 0.5) / Q, (ty + 0.5) / Q)) continue;
        const lean = hv > 1 - (1 - thr) * 0.4 ? 1 : -1;
        const P = (dx, dy, col) => { bc.fillStyle = col; bc.fillRect((tx + dx) * u1, (ty + dy) * u1, u1, u1); };
        P(0, 0, blade[0]); P(-1, -1, blade[1]); P(1, -1, blade[1]); P(lean, -2, blade[2]);
        if (Q > 1) { P(0, -1, blade[1]); P(lean, -3, blade[2]); }                  // taller, finer blades on the dense grid
      }
    }

    [-5.5, -3.5, -1.5, 0.4, 4.1, 5.9, 7.5].forEach((lj, idx) => {
      const li = streamI(lj) + (idx % 2 === 0 ? -0.45 : 0.42);
      const [lx, ly] = toIso(li, lj, 0);
      if (lx > 250 && lx < W - 4 && ly > 90 && ly < H - 4) {
        pOval(bc, lx, ly, 3.8, 2.0, '#4f8249', '#233b22');
        bc.fillStyle = '#336a82'; bc.fillRect(lx + 1, ly, 2, 1);
      }
    });
    [[streamI(-0.6) + 0.95, -0.6], [streamI(5.2) + 0.95, 5.2]].forEach(([ri, rj]) => {
      const [rx, ry] = toIso(ri, rj, 0);
      bc.fillStyle = '#36683a';
      bc.fillRect(rx, ry - 7, 1, 8); bc.fillRect(rx + 2, ry - 9, 1, 10);
      bc.fillStyle = '#6e3d28'; bc.fillRect(rx + 2, ry - 9, 2, 3);
    });

    [[11.65, -1.40, 8, 5], [12.05, -1.58, 4.5, 3], [11.25, -1.14, 4, 2.8]].forEach(([ri, rj, rx, ry]) => {
      const [sx, sy] = toIso(ri, rj, 0);
      drawSprite(bc, rockSprite(bc, rx, ry, '#7a7878', '#a8a4a2', '#2e1b24', 0), sx, sy - 2);
    });

    const stones = [
      [12.45, 4.1, 6, 3.2], [13.35, 3.6, 5.5, 3.0],
      [14.25, 3.1, 6, 3.2], [15.15, 2.6, 5.5, 3.0],
      [13.45, 2.4, 5, 2.6], [13.85, 1.8, 5, 2.6],
      [13.7, 5.3, 5.2, 2.8], [13.85, 6.4, 5.5, 3.0], [14.0, 7.2, 5.5, 3.0],
      [18.7, 2.2, 6, 3.0], [19.6, 2.3, 5.5, 2.8]
    ];
    stones.forEach(([si, sj, rx, ry]) => {
      const [sx, sy] = toIso(si, sj, 0);
      drawSprite(bc, rockSprite(bc, rx, ry, '#9e9b95', '#c2beb5', '#3e3836', 1), sx, sy);
    });

    [[13.5, 0.05], [14.7, 7.2], [12.9, 10.6]].forEach(([mi, mj]) => {
      const [mx, my] = toIso(mi, mj, 0);
      drawIsoMushroom(bc, mx, my);
    });

    [
      [10,  () => drawIsoTree(bc, 218, 10, 21, 0)],
      [12,  () => drawIsoTree(bc, 276, 12, 22, 1)],
      [14,  () => drawIsoTree(bc, 330, 14, 23, 2)],
      [14,  () => drawIsoTree(bc, 386, 14, 24, 0)],
      [16,  () => drawIsoTree(bc, 444, 16, 23, 2)],
      [18,  () => drawIsoTree(bc, 162, 18, 19, 2)],
      [24,  () => drawIsoTree(bc, 476, 24, 21, 0)],
      [26,  () => drawIsoTree(bc, 190, 26, 20, 1)],
      [30,  () => drawIsoTree(bc, 246, 30, 22, 2)],
      [34,  () => drawIsoTree(bc, 414, 34, 25, 1)],
      [42,  () => drawIsoTree(bc, 300, 42, 21, 0)],
      [42,  () => drawIsoTree(bc, 352, 42, 23, 0)],
      [52,  () => drawIsoTree(bc, 380, 52, 20, 1)],
      [56,  () => drawIsoTree(bc, 462, 56, 22, 2)],
      [66,  () => drawIsoTree(bc, 434, 66, 19, 0)],
      [82,  () => drawIsoTree(bc, 332, 82, 18, 1)],
      [86,  () => drawIsoTree(bc, 384, 86, 18, 2)],
      [96,  () => drawIsoTree(bc, 424, 96, 17, 2)],
      [118, () => drawIsoBamboo(bc, 398, 118, 4)],
      [124, () => drawIsoBamboo(bc, 358, 124, 4)],
      [152, () => drawIsoBamboo(bc, 456, 152, 3)]
    ].sort((a, b) => a[0] - b[0]).forEach(it => it[1]());

    // Cedar corner support post & knee-brace descending from the kawara roofline
    const [supBx, supBy] = toIso(WALL_END_I, -2.25, 0);
    const [supTx, supTy] = toIso(WALL_END_I, -2.25, WH);
    pRect(bc, supBx - 3, supBy - 3, 6, 4, '#8d8882', '#2e1b24');                       // granite footing: lit top, shaded front, grain
    bc.fillStyle = '#b4aea6'; bc.fillRect(supBx - 3, supBy - 3, 5, 1);
    bc.fillStyle = '#6a655f'; bc.fillRect(supBx - 3, supBy, 6, 1); bc.fillRect(supBx + 2, supBy - 2, 1, 2);
    bc.fillStyle = '#a49e96'; bc.fillRect(supBx, supBy - 1, 1, 1);
    pRect(bc, supTx - 2, supTy, 4, supBy - supTy - 1, '#5a3622', '#24140c');
    bc.fillStyle = '#825438';
    bc.fillRect(supTx - 1, supTy + 1, 1, supBy - supTy - 3);
    bc.fillStyle = '#3b2215';
    bc.fillRect(supTx + 1, supTy + 1, 1, supBy - supTy - 3);
    for (let gy = supTy + 3; gy < supBy - 4; gy += 5) { bc.fillStyle = '#4a2c1a'; bc.fillRect(supTx, gy, 1, 2); }   // wood grain
    bc.fillStyle = '#a06c46'; bc.fillRect(supTx - 1, supTy + 1, 1, 1);                                              // top glint
    bc.fillStyle = '#2e1b24'; bc.fillRect(supTx - 2, supTy + 2, 4, 1);                                              // beam joint
    const [brAx, brAy] = toIso(WALL_END_I, -2.25, WH - 9);
    const [brBx, brBy] = toIso(WALL_END_I, -1.75, WH - 2);
    pLine(bc, brAx, brAy, brBx, brBy, '#422719', 2);

    drawIsoTakegaki(bc, 10.5, -0.40, 10.5, -2.35, 1.35);   // start at -0.40 so the fence butts against the café's end post
    drawIsoTakegaki(bc, 10.5, -2.35, 12.65, -2.35, 1.35);

    [[13.2,-1.6,0],[13.85,-0.2,1],[11.55,-0.15,1],[15.2,3.1,0],[15.0,6.2,1],[13.6,11.2,0],[12.5,12.0,1],[18.8,4.4,0],[17.6,-1.8,1]].forEach(([si, sj, v]) => {
      const [sx, sy] = toIso(si, sj, 0);
      drawIsoAzalea(bc, sx, sy, v);
    });

    for (let j = -0.3; j <= 22.0; j += 0.55) {
      const pA = toIso(10.50, j, 2);
      const pB = toIso(11.18, j, 2);
      const pC = toIso(11.18, j + 0.58, 2);
      const pD = toIso(10.50, j + 0.58, 2);
      const shade = ((Math.round(j * 2) % 2) === 0) ? '#ad7446' : '#9a643a';
      pPoly(bc, [pA, pB, pC, pD], shade, '#56341c');
      pLine(bc, pA[0] + 1, pA[1], pB[0] - 1, pB[1], ((Math.round(j * 2) % 2) === 0) ? '#c9915c' : '#b8814e', 1);    // lit back edge of each board
      const gx = Math.round((pA[0] + pC[0]) / 2), gy = Math.round((pA[1] + pC[1]) / 2);
      bc.fillStyle = '#8c5a34'; bc.fillRect(gx - 2, gy, 3, 1); bc.fillRect(gx + 2, gy - 1, 2, 1);                   // grain dashes
      bc.fillStyle = '#3a2414'; bc.fillRect(pA[0] + 3, pA[1] + 1, 1, 1); bc.fillRect(pB[0] - 3, pB[1] + 1, 1, 1);   // nail heads
      const pE = toIso(11.18, j + 0.58, 0);
      const pF = toIso(11.18, j, 0);
      pPoly(bc, [pB, pC, pE, pF], '#683f24', '#382012');
    }
    const [ksx, ksy] = toIso(11.45, 4.4, 0);
    pPoly(bc, [[ksx - 10, ksy - 3], [ksx + 6, ksy - 8], [ksx + 12, ksy - 2], [ksx - 4, ksy + 3]], '#a8a298', '#3c3430');
    bc.fillStyle = '#d4cec2'; bc.fillRect(ksx - 3, ksy - 4, 8, 2);
    pLine(bc, ksx - 10, ksy - 3, ksx + 6, ksy - 8, '#e4dfd2', 1);                                                  // lit back edge
    pLine(bc, ksx - 4, ksy + 3, ksx + 12, ksy - 2, '#6a645c', 1);                                                  // shaded front lip
    bc.fillStyle = '#8e887e'; bc.fillRect(ksx + 2, ksy - 2, 1, 1); bc.fillRect(ksx - 6, ksy - 1, 1, 1); bc.fillRect(ksx + 6, ksy - 4, 1, 1);

    drawBackWallAndRoof(bc);
    bc.restore();
  }

  return {
    bake: bakeBackground,
    get canvas() { return bgCanvas; }, set canvas(v) { bgCanvas = v; },
    get resolved() { return bgResolved; }, set resolved(v) { bgResolved = v; },
    get resolvedOk() { return bgResolvedOk; }, set resolvedOk(v) { bgResolvedOk = v; },
    get season() { return bakedSeason; }, set season(v) { bakedSeason = v; },
    get ss() { return bakedSS; }, set ss(v) { bakedSS = v; },
  };
}
