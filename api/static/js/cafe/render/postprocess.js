// static/js/cafe/render/postprocess.js
// Output-resolution pipeline: supersample resolve + sharpen ('bg' / 'full'), 1x pixel frame, art-style pass and
// edge-aware pixel-AA expansion ('pixel'). Moved verbatim from createIsoPixelScene; the scratch canvases are
// private to one post-processor instance (one per scene). Options are read from rs.*.

import { H, W } from '../core/constants.js';
import { rs } from '../core/renderState.js';

export function createPostProcessor() {
  // CPU work surface for the sharpen pass (readbacks stay off the visible canvas)
  const workCanvas = document.createElement('canvas');   // resized to the output resolution in resolveInto
  workCanvas.width = W; workCanvas.height = H;
  let workCtx = null, workOut = null;
  const SHARPEN_MAX = 0.225;  // kernel strength at softness 0

  // 3×3 cross sharpen: out = c + a·(4c − N − S − E − W). Alpha untouched; borders copied.
  function sharpenWork(a) {
    const w = workCanvas.width, h = workCanvas.height;
    if (!workCtx) {
      workCtx = workCanvas.getContext('2d', { willReadFrequently: true });
      workOut = workCtx.createImageData(w, h);
    }
    const src = workCtx.getImageData(0, 0, w, h).data;
    const out = workOut.data;
    out.set(src);
    const stride = w * 4;
    for (let y = 1; y < h - 1; y++) {
      let i = y * stride + 4;
      for (let x = 1; x < w - 1; x++, i += 4) {
        for (let c = 0; c < 3; c++) {
          const k = i + c;
          out[k] = src[k] + a * (4 * src[k] - src[k - 4] - src[k + 4] - src[k - stride] - src[k + stride]);
        }
      }
    }
    workCtx.putImageData(workOut, 0, 0);
  }

  // Resolve a supersampled canvas into an ow×oh context (ow = W·outScale) with a box average (true AA).
  // softness 1 = that plain result; lower values add an unsharp pass so edges and fine texture come back crisper.
  function resolveInto(dst, src, ow, oh) {
    const amt = (1 - rs.ssaaSoftness) * SHARPEN_MAX;
    const useWork = amt > 0.01;
    let target = dst;
    if (useWork) {
      if (workCanvas.width !== ow || workCanvas.height !== oh) {
        workCanvas.width = ow; workCanvas.height = oh;
        workCtx = null; workOut = null;                 // ImageData must match the new size
      }
      target = workCanvas.getContext('2d', { willReadFrequently: true });
    }
    target.setTransform(1, 0, 0, 1, 0, 0);
    target.clearRect(0, 0, ow, oh);
    target.imageSmoothingEnabled = true;
    target.imageSmoothingQuality = rs.ssaaScale > 2 ? 'high' : 'low';
    target.drawImage(src, 0, 0, ow, oh);
    if (useWork) {
      sharpenWork(amt);
      dst.setTransform(1, 0, 0, 1, 0, 0);
      dst.clearRect(0, 0, ow, oh);
      dst.imageSmoothingEnabled = false;
      dst.drawImage(workCanvas, 0, 0);
    }
    dst.imageSmoothingEnabled = false;
  }

  // Background bake resolution (pixels per logical pixel): output resolution, times the AA factor when AA is on.
  const effD = () => (rs.ssaaMode === 'pixel' ? Math.min(rs.density, rs.outScale) : 1);       // dense grid only when the output can show it
  const bgScale = () => (rs.ssaaMode === 'off' ? rs.outScale : rs.ssaaMode === 'pixel' ? effD() : rs.outScale * rs.ssaaScale);

  // ── 'pixel' mode: edge-aware anti-aliasing of a 1× pixel-art frame ─────────────────────────────
  // Flat areas, straight edges and dither patterns stay hard. Only a convex/diagonal corner is touched: where a pixel's
  // two neighbours on one side match each other and differ from the pixel's other two neighbours (the Scale2x/EPX test),
  // the pixel's corner is cut along the implied diagonal. The cut is a right triangle with legs `leg` (≤ ½ pixel); each
  // output sub-pixel gets the neighbour colour in proportion to the triangle's exact coverage of it, i.e. real AA.
  // Guard: the pixel must have body on the far side (its down/right or up/left neighbour is the same colour). Without it a
  // 1-px outline would get its corners eaten by the colour outside it, letting that colour "cross" the line.
  const pxCanvas = document.createElement('canvas');          // the 1× frame lives here in 'pixel' mode
  pxCanvas.width = W; pxCanvas.height = H;
  const pxCtx = pxCanvas.getContext('2d', { willReadFrequently: true });
  pxCtx.imageSmoothingEnabled = false;
  let paaImg = null, paaO32 = null, paaKey = '', paaCells = [];

  function buildPaaCells(R, leg) {
    const N = 8, cells = [];                                  // coverage of {u+v<leg} for each top-left-corner sub-pixel
    for (let sy = 0; sy < R; sy++) for (let sx = 0; sx < R; sx++) {
      let hit = 0;
      for (let iy = 0; iy < N; iy++) for (let ix = 0; ix < N; ix++) {
        if ((sx + (ix + 0.5) / N) / R + (sy + (iy + 0.5) / N) / R < leg) hit++;
      }
      if (hit) cells.push([sx, sy, hit / (N * N)]);
    }
    return cells;
  }

  // ── art-style pass (see styleOutline / styleLight / styleGrade) ───────────────────────────────
  let styleBuf = null, styleInk = null;
  const q8 = (v) => (v < 0 ? 0 : v > 255 ? 248 : v & 0xF8);    // snap to a 32-level ramp so equal inputs stay equal (AA relies on it)
  function stylePass(s32, W, H) {
    const n = W * H;
    if (!styleBuf || styleBuf.length !== n) { styleBuf = new Uint32Array(n); styleInk = new Uint8Array(n); }
    const out = styleBuf, ink = styleInk;
    for (let i = 0; i < n; i++) {
      const p = s32[i];
      ink[i] = (0.2126 * (p & 255) + 0.7152 * ((p >> 8) & 255) + 0.0722 * ((p >> 16) & 255)) < 46 ? 1 : 0;   // luminance < ~0.18
    }
    const so = rs.styleOutline, sl = rs.styleLight, sg = rs.styleGrade;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let p = s32[i];
        let r = p & 255, g = (p >> 8) & 255, b = (p >> 16) & 255;
        const hasU = y > 0, hasD = y < H - 1, hasL = x > 0, hasR = x < W - 1;
        if (ink[i]) {
          if (so > 0) {
            let sr = 0, sg2 = 0, sb = 0, sw = 0;
            const add = (j, w) => { if (!ink[j]) { const c = s32[j]; sr += (c & 255) * w; sg2 += ((c >> 8) & 255) * w; sb += ((c >> 16) & 255) * w; sw += w; } };
            if (hasU) add(i - W, 1); if (hasD) add(i + W, 1); if (hasL) add(i - 1, 1); if (hasR) add(i + 1, 1);
            if (sw > 0) {
              const ar = sr / sw, ag = sg2 / sw, ab = sb / sw;
              const tr = Math.min(ar * 0.34 + 16, 98), tg = Math.min(ag * 0.19 + 5, 54), tb = Math.min(ab * 0.17 + 9, 56);   // warm maroon, not violet
              r += (tr - r) * so; g += (tg - g) * so; b += (tb - b) * so;
            }
          }
        } else if (sl > 0) {
          const u = hasU && ink[i - W], d = hasD && ink[i + W], l = hasL && ink[i - 1], rt = hasR && ink[i + 1];
          if (!((u && d) || (l && rt))) {                      // skip 1-px slivers
            const lit = u || l, shade = d || rt;
            if (lit && !shade) {                               // rim light: warm, brighter
              const k = 0.24 * sl; r += (255 - r) * k; g += (228 - g) * k; b += (160 - b) * k;
            } else if (shade && !lit) {                        // shade: darker and pushed toward violet
              const k = 0.22 * sl; r += (46 - r) * k; g += (22 - g) * k; b += (72 - b) * k;
            }
          }
        }
        if (sg > 0) {
          const dx = (x / W - 0.5) * 2, dy = (y / H - 0.5) * 2;
          const vig = 1 - 0.20 * sg * Math.min(1, (dx * dx + dy * dy) * 0.5);
          const k = 1 + 0.10 * sg;
          r = ((r - 128) * k + 128) * vig * (1 + 0.05 * sg);
          g = ((g - 128) * k + 128) * vig;
          b = ((b - 128) * k + 128) * vig * (1 - 0.07 * sg);
        }
        out[i] = (0xff000000 | (q8(b) << 16) | (q8(g) << 8) | q8(r)) >>> 0;
      }
    }
    return out;
  }

  function expandPixelAA(dst, ow, oh) {
    const D = effD(), SW = W * D, SH = H * D, R = Math.max(1, Math.round(ow / SW)), leg = 0.5 * rs.pixelEdge;   // R = expansion of the (dense) frame
    const src = pxCtx.getImageData(0, 0, SW, SH).data;
    let s32 = new Uint32Array(src.buffer, src.byteOffset, SW * SH);
    if (rs.styleOutline > 0 || rs.styleLight > 0 || rs.styleGrade > 0) s32 = stylePass(s32, SW, SH);
    if (!paaImg || paaImg.width !== ow || paaImg.height !== oh) {
      paaImg = dst.createImageData(ow, oh);
      paaO32 = new Uint32Array(paaImg.data.buffer);
    }
    const o8 = paaImg.data, o32 = paaO32;
    const key = `${R}:${leg}`;
    if (key !== paaKey) { paaCells = buildPaaCells(R, leg); paaKey = key; }
    const cells = paaCells, nCells = cells.length, doAA = nCells > 0;

    // blend one corner of pixel (x,y): fx/fy mirror the top-left table into that corner
    const corner = (x, y, p, nc, fx, fy) => {
      const pr = p & 255, pg = (p >> 8) & 255, pb = (p >> 16) & 255;
      const dr = (nc & 255) - pr, dg = ((nc >> 8) & 255) - pg, db = ((nc >> 16) & 255) - pb;
      for (let k = 0; k < nCells; k++) {
        const c = cells[k];
        const ox = x * R + (fx ? R - 1 - c[0] : c[0]);
        const oy = y * R + (fy ? R - 1 - c[1] : c[1]);
        const i = (oy * ow + ox) * 4, cv2 = c[2];
        o8[i] = pr + dr * cv2; o8[i + 1] = pg + dg * cv2; o8[i + 2] = pb + db * cv2; o8[i + 3] = 255;
      }
    };

    for (let y = 0; y < SH; y++) {
      for (let x = 0; x < SW; x++) {
        const i = y * SW + x, p = s32[i];
        const base = y * R * ow + x * R;
        for (let sy = 0; sy < R; sy++) o32.fill(p, base + sy * ow, base + sy * ow + R);
        if (!doAA) continue;
        const up = y > 0 ? s32[i - SW] : p, dn = y < SH - 1 ? s32[i + SW] : p;
        const lf = x > 0 ? s32[i - 1] : p, rt = x < SW - 1 ? s32[i + 1] : p;
        if (up === lf && up !== dn && lf !== rt && up !== p && (dn === p || rt === p)) corner(x, y, p, up, false, false);   // top-left
        if (up === rt && up !== dn && rt !== lf && up !== p && (dn === p || lf === p)) corner(x, y, p, up, true, false);    // top-right
        if (lf === dn && lf !== up && dn !== rt && lf !== p && (up === p || rt === p)) corner(x, y, p, lf, false, true);    // bottom-left
        if (dn === rt && dn !== up && rt !== lf && dn !== p && (up === p || lf === p)) corner(x, y, p, dn, true, true);     // bottom-right
      }
    }

    const amt = (1 - rs.ssaaSoftness) * SHARPEN_MAX;           // optional unsharp pass, same as the other AA modes
    if (amt > 0.01) {
      if (workCanvas.width !== ow || workCanvas.height !== oh) {
        workCanvas.width = ow; workCanvas.height = oh;
        workCtx = null; workOut = null;
      }
      const wctx = workCanvas.getContext('2d', { willReadFrequently: true });
      wctx.putImageData(paaImg, 0, 0);
      sharpenWork(amt);
      dst.setTransform(1, 0, 0, 1, 0, 0);
      dst.imageSmoothingEnabled = false;
      dst.drawImage(workCanvas, 0, 0);
    } else {
      dst.putImageData(paaImg, 0, 0);
    }
  }

  return { effD, bgScale, pxCanvas, pxCtx, resolveInto, expandPixelAA };
}
