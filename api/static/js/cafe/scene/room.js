// static/js/cafe/scene/room.js
// Room shell: procedural floor sampler (tatami / wood / garden ground) and the back wall + tiled roof.
// Moved verbatim from createIsoPixelScene (no closure dependencies); only imports + `export` added.

import { clamp, hash2, lerp, vNoise } from '../core/util.js';
import { toIso } from '../core/iso.js';
import { pLine, pOval, pPoly, pRect } from '../core/primitives.js';
import { WALL_END_I, WH } from './layout.js';

// 2:1 isometric floor sampling (rounds fractional 2× sub-pixels so seams/trims anti-alias cleanly)
export function sampleFloorPixel(u, v) {
  const iu = Math.floor(u + 0.5);
  const iv = Math.floor(v + 0.5);
  // Tatami Salon: exact integer iso-steps (u: 148..284, v: 140..268) matching 4.625..8.875 × 4.375..8.375
  if (iu >= 148 && iu <= 284 && iv >= 140 && iv <= 268) {
    const li = iu - 148, lj = iv - 140;
    // Crisp 1px-thick (2 iso-step) outer & inter-mat dark borders
    const isEdgeLine = li <= 1 || li >= 135 || lj <= 1 || lj >= 127 ||
                       li === 67 || li === 68 || lj === 63 || lj === 64;
    if (isEdgeLine) return [22, 30, 50];
    // Crisp indigo heri brocade border with trim & woven checker pattern
    const isHeri = li < 7 || li > 129 || lj < 7 || lj > 121 ||
                   (li >= 62 && li <= 73) || (lj >= 58 && lj <= 69);
    if (isHeri) {
      const isTrim = li === 6 || li === 130 || lj === 6 || lj === 122 ||
                     li === 62 || li === 73 || lj === 58 || lj === 69;
      if (isTrim) return [58, 78, 120];
      return (((li >> 1) + (lj >> 1)) & 1) ? [44, 62, 102] : [32, 46, 78];
    }
    // Perpendicular crisp igusa rush weave (zero moiré on 2:1 isometric grid)
    const matIdx = (li >= 69 ? 1 : 0) + (lj >= 65 ? 2 : 0);
    const reed = ((matIdx & 1) === 0 ? ((li >> 1) & 1) : ((lj >> 1) & 1)) ? 6 : -6;
    const nVal = vNoise(u / 48, v / 48) - 0.5;
    const warm = nVal > 0.16 ? 7 : nVal < -0.16 ? -7 : 0;
    return [
      clamp(182 + reed + warm, 0, 255),
      clamp(180 + reed + warm, 0, 255),
      clamp(108 + (reed >> 1) + (warm >> 1), 0, 255)
    ];
  }

  // 2:1 isometric wooden kissaten floorboards (2× supersampled edges when SSAA is enabled)
  const plankU = 20;
  const plankIdx = Math.floor(iu / plankU);
  const uMod = ((iu % plankU) + plankU) % plankU;
  const plankV = 96;
  const stagV = iv + (plankIdx & 1) * 48 + ((plankIdx * 16) & 30);
  const segIdx = Math.floor(stagV / plankV);
  const vMod = ((stagV % plankV) + plankV) % plankV;

  // Quantized plank tone for clean pixel-art palette cohesion
  const rawTone = (hash2(plankIdx * 17, segIdx * 29) - 0.5) * 26;
  const tone = Math.round(rawTone / 4) * 4;

  // Stepped contact ambient occlusion near back wall & right low wall
  const ao = (v < 14 || u > 316) ? 0.78 : (v < 30 || u > 304) ? 0.90 : 1.0;

  // Razor-sharp continuous 1px (2 iso-step) plank side seams & butt-joint end seams
  if (uMod <= 1 || vMod <= 1) {
    return [
      clamp(Math.round((102 + tone * 0.6) * ao), 0, 255),
      clamp(Math.round((66 + tone * 0.45) * ao), 0, 255),
      clamp(Math.round((38 + tone * 0.3) * ao), 0, 255)
    ];
  }

  // Crisp 1px dowel pegs near each butt-joint end & plank-parallel woodgrain streaks
  const isPeg = vMod === 6 && (uMod === 6 || uMod === 14);
  const gHash = hash2(plankIdx * 31 + (uMod >> 1), segIdx * 13 + Math.floor(vMod / 24));
  const grain = gHash > 0.76 ? -7 : gHash < 0.22 ? 6 : 0;
  const hi = ((uMod === 2 || uMod === 3) ? 8 : 0) + ((vMod === 2 || vMod === 3) ? 5 : 0);
  const pegOff = isPeg ? -22 : 0;

  return [
    clamp(Math.round((176 + tone + grain + hi + pegOff) * ao), 0, 255),
    clamp(Math.round((122 + tone * 0.76 + grain * 0.75 + hi * 0.7 + pegOff * 0.72) * ao), 0, 255),
    clamp(Math.round((74 + tone * 0.50 + grain * 0.5 + hi * 0.45 + pegOff * 0.45) * ao), 0, 255)
  ];
}

export function drawBackWallAndRoof(bc) {
  const wl = toIso(-12, 0, 0), wr = toIso(WALL_END_I, 0, 0);
  const wlt = toIso(-12, 0, WH), wrt = toIso(WALL_END_I, 0, WH);

  pPoly(bc, [wl, wr, wrt, wlt], '#f1e7d4', '#2e1b24');
  for (let k = 0; k < 48; k++) {
    const wi = -4 + hash2(k, 11) * 14;
    const wz = 7 + hash2(k, 23) * 18;
    const [px, py] = toIso(wi, 0, wz);
    bc.fillStyle = k % 2 ? 'rgba(184,162,130,0.22)' : 'rgba(255,250,238,0.35)';
    bc.fillRect(px, py, 2, 1);
  }

  pPoly(bc, [wl, wr, toIso(WALL_END_I, 0, 6), toIso(-12, 0, 6)], '#5c3926', '#2c1810');
  pPoly(bc, [toIso(-12, 0, 26), toIso(WALL_END_I, 0, 26), toIso(WALL_END_I, 0, 29), toIso(-12, 0, 29)], '#4c2f1f', '#24140c');

  for (let i = -9.5; i <= WALL_END_I + 0.01; i += 2.6) {
    const pb = toIso(i, 0, 0), pt = toIso(i, 0, WH);
    pLine(bc, pb[0], pb[1], pt[0], pt[1], '#422719', 3);
  }

  const drawShojiWindow = (i0, i1, z0, z1) => {
    const p1 = toIso(i0, 0, z0), p2 = toIso(i1, 0, z0);
    const p3 = toIso(i1, 0, z1), p4 = toIso(i0, 0, z1);
    pPoly(bc, [p1, p2, p3, p4], '#fce6a6', '#462a1a');
    pPoly(bc, [toIso(i0 + 0.25, 0, z0 + 2), toIso(i1 - 0.25, 0, z0 + 2), toIso(i1 - 0.25, 0, z1 - 2), toIso(i0 + 0.25, 0, z1 - 2)], '#fff2c2', null);
    // Subtle seasonal branch silhouette cast behind tall shoji panes
    if (z1 - z0 >= 10) {
      pLine(bc, ...toIso(i0 + 0.28, 0, z0 + 4), ...toIso(i0 + 1.05, 0, z0 + 8.5), 'rgba(196,136,78,0.28)', 1);
      pLine(bc, ...toIso(i0 + 0.62, 0, z0 + 6.2), ...toIso(i0 + 0.85, 0, z0 + 10.5), 'rgba(196,136,78,0.24)', 1);
    }
    // Projecting cedar sill ledge & outer jamb frames
    pPoly(bc, [toIso(i0 - 0.08, 0.14, z0), toIso(i1 + 0.08, 0.14, z0), toIso(i1 + 0.08, 0.14, z0 - 1.2), toIso(i0 - 0.08, 0.14, z0 - 1.2)], '#6b4126', '#2c1810');
    pLine(bc, ...toIso(i0 - 0.08, 0, z0), ...toIso(i0 - 0.08, 0, z1), '#462a1a', 2);
    pLine(bc, ...toIso(i1 + 0.08, 0, z0), ...toIso(i1 + 0.08, 0, z1), '#462a1a', 2);
    for (let k = 1; k <= 3; k++) {
      const gi = lerp(i0, i1, k / 4);
      pLine(bc, ...toIso(gi, 0, z0), ...toIso(gi, 0, z1), '#6e452b', 1);
    }
    for (let k = 1; k <= 2; k++) {
      const gz = lerp(z0, z1, k / 3);
      pLine(bc, ...toIso(i0, 0, gz), ...toIso(i1, 0, gz), '#6e452b', 1);
    }
  };
  drawShojiWindow(1.2, 3.6, 11, 25);
  drawShojiWindow(6.0, 8.4, 11, 25);
  drawShojiWindow(-3.6, -1.2, 11, 25);
  drawShojiWindow(6.0, 8.4, 30, 34);

  pPoly(bc, [toIso(4.45, 0, 11), toIso(5.35, 0, 11), toIso(5.35, 0, 24), toIso(4.45, 0, 24)], '#efe5ce', '#3c2618');
  pLine(bc, ...toIso(4.65, 0, 14), ...toIso(5.15, 0, 21), '#56443d', 1);
  pLine(bc, ...toIso(4.70, 0, 17), ...toIso(5.05, 0, 14), '#56443d', 1);
  const [hcx, hcy] = toIso(5.12, 0, 13.5);
  bc.fillStyle = '#c83a2c'; bc.fillRect(hcx, hcy, 2, 2);

  // Menu plaques & chalk slate (describe.py station)
  [0.32, 0.72].forEach((mi, idx) => {
    pPoly(bc, [toIso(mi, 0, 15), toIso(mi + 0.30, 0, 15), toIso(mi + 0.30, 0, 23.5), toIso(mi, 0, 23.5)], '#cfa06c', '#3c2414');
    const [tx, ty] = toIso(mi + 0.15, 0, 20.5);
    bc.fillStyle = '#4c3426';
    bc.fillRect(tx - 1, ty, 2, 1); bc.fillRect(tx - 1, ty + 2, 2, 1);
    bc.fillStyle = idx === 0 ? '#c83a2c' : '#3c7e56';
    bc.fillRect(tx - 1, ty + 4, 2, 1);
  });
  pPoly(bc, [toIso(0.28, 0, 7.5), toIso(0.98, 0, 7.5), toIso(0.98, 0, 13.5), toIso(0.28, 0, 13.5)], '#343c44', '#6c4428');
  const [slx, sly] = toIso(0.62, 0, 10.5);
  bc.fillStyle = '#eee8dc'; bc.fillRect(slx - 3, sly - 1, 6, 1); bc.fillRect(slx - 2, sly + 1, 4, 1);

  // Tea canister shelf & lower caddy rack (distiller.py station)
  pPoly(bc, [toIso(8.85, 0, 18), toIso(9.95, 0, 18), toIso(9.95, 0, 19.6), toIso(8.85, 0, 19.6)], '#6e4226', '#2c1810');
  pPoly(bc, [toIso(8.85, 0, 12.5), toIso(9.95, 0, 12.5), toIso(9.95, 0, 14.0), toIso(8.85, 0, 14.0)], '#6e4226', '#2c1810');
  const [yc1, yc2] = toIso(9.05, 0, 20.5);
  bc.fillStyle = '#c83a2c'; bc.fillRect(yc1, yc2 - 3, 2, 4);
  bc.fillStyle = '#5c9652'; bc.fillRect(yc1 + 3, yc2 - 3, 2, 4);
  bc.fillStyle = '#3b5e8a'; bc.fillRect(yc1 + 6, yc2 - 3, 2, 4);
  const [yc3, yc4] = toIso(9.18, 0, 14.8);
  bc.fillStyle = '#f4eee0'; bc.fillRect(yc3, yc4 - 2, 3, 3);
  bc.fillStyle = '#d4a64a'; bc.fillRect(yc3 + 5, yc4 - 3, 2, 4);

  const e0 = toIso(WALL_END_I, 0, 0), e1 = toIso(WALL_END_I, -0.62, 0);
  const e2 = toIso(WALL_END_I, -0.62, WH), e3 = toIso(WALL_END_I, 0, WH);
  pPoly(bc, [e0, e1, toIso(WALL_END_I, -0.62, 6), toIso(WALL_END_I, 0, 6)], '#8d8882', '#2e1b24');
  pPoly(bc, [toIso(WALL_END_I, 0, 6), toIso(WALL_END_I, -0.62, 6), toIso(WALL_END_I, -0.62, 19), toIso(WALL_END_I, 0, 19)], '#404452', '#241820');
  const midA = toIso(WALL_END_I, -0.31, 6), midB = toIso(WALL_END_I, 0, 12.5);
  const midC = toIso(WALL_END_I, -0.31, 19), midD = toIso(WALL_END_I, -0.62, 12.5);
  pLine(bc, midA[0], midA[1], midB[0], midB[1], '#f0ebe0', 1.4);
  pLine(bc, midB[0], midB[1], midC[0], midC[1], '#f0ebe0', 1.4);
  pLine(bc, midC[0], midC[1], midD[0], midD[1], '#f0ebe0', 1.4);
  pLine(bc, midD[0], midD[1], midA[0], midA[1], '#f0ebe0', 1.4);
  pPoly(bc, [toIso(WALL_END_I, 0, 19), toIso(WALL_END_I, -0.62, 19), e2, e3], '#e8dcc4', '#2e1b24');
  pLine(bc, e0[0], e0[1], e3[0], e3[1], '#3b2416', 2);
  pLine(bc, e1[0], e1[1], e2[0], e2[1], '#3b2416', 2);
  const [wsx, wsy] = toIso(WALL_END_I, -0.31, 25);
  pRect(bc, wsx - 2, wsy - 2, 4, 5, '#ffd966', '#5a3a18');

  const rfFrontL = toIso(-12, 0.25, WH - 2), rfFrontR = toIso(WALL_END_I + 0.25, 0.25, WH - 2);
  const rfPeakL  = toIso(-12, -1.35, WH + 16), rfPeakR  = toIso(WALL_END_I + 0.25, -1.35, WH + 16);
  const rfBackR  = toIso(WALL_END_I + 0.25, -2.55, WH - 2);

  pPoly(bc, [rfFrontL, rfFrontR, rfPeakR, rfPeakL], '#3c404e', '#1d1f28');
  for (let ti = -11.5; ti <= WALL_END_I + 0.1; ti += 0.62) {
    const b1 = toIso(ti, 0.22, WH - 1), t1 = toIso(ti, -1.33, WH + 15.5);
    pLine(bc, b1[0], b1[1], t1[0], t1[1], '#242733', 1);
    pLine(bc, b1[0] + 2, b1[1], t1[0] + 2, t1[1], '#585f76', 1);
    bc.fillStyle = '#6c738c'; bc.fillRect(b1[0], b1[1], 3, 2);
    bc.fillStyle = '#20222c'; bc.fillRect(b1[0], b1[1] + 2, 3, 1);
  }
  [0.33, 0.66].forEach(k => {
    const sl = toIso(-12, lerp(0.22, -1.33, k), lerp(WH - 1, WH + 15.5, k));
    const sr = toIso(WALL_END_I + 0.1, lerp(0.22, -1.33, k), lerp(WH - 1, WH + 15.5, k));
    pLine(bc, sl[0], sl[1], sr[0], sr[1], 'rgba(26,28,36,0.45)', 1);
  });
  pLine(bc, rfPeakL[0], rfPeakL[1], rfPeakR[0], rfPeakR[1], '#6c738a', 4);
  pLine(bc, rfPeakL[0], rfPeakL[1] - 2, rfPeakR[0], rfPeakR[1] - 2, '#22242e', 1);

  pPoly(bc, [e3, toIso(WALL_END_I, -2.30, WH), toIso(WALL_END_I, -1.25, WH + 15)], '#e6dac4', '#2e1b24');
  const [vx, vy] = toIso(WALL_END_I, -1.20, WH + 6);
  pRect(bc, vx - 3, vy - 2, 6, 4, '#4c3424', '#241812');
  bc.fillStyle = '#261812'; bc.fillRect(vx - 2, vy, 4, 1);
  pPoly(bc, [rfFrontR, rfPeakR, rfBackR], '#4a4e5e', '#1f212c');
  pLine(bc, rfFrontR[0], rfFrontR[1], rfPeakR[0], rfPeakR[1], '#2c1b12', 2);
  pLine(bc, rfPeakR[0], rfPeakR[1], rfBackR[0], rfBackR[1], '#2c1b12', 2);
  pOval(bc, rfPeakR[0], rfPeakR[1], 2.8, 2.8, '#7c829b', '#20222c');

  for (let nf = 0; nf < 3; nf++) {
    const ni = 4.35 + nf * 0.52;
    pPoly(bc, [toIso(ni, 0.25, 29), toIso(ni + 0.45, 0.25, 29), toIso(ni + 0.45, 0.25, 34), toIso(ni, 0.25, 34)], '#2c4466', '#182438');
    const [cx, cy] = toIso(ni + 0.22, 0.25, 31.5);
    bc.fillStyle = '#f4eee0'; bc.fillRect(cx, cy, 2, 2);
  }
}
