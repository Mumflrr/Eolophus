// static/js/cafe/sprites/fx.js
// Screen-space effects: drifting season leaves, barista work sparkles, chat / decision bubbles, chat-link arc.
// Pixel-art pass, density-aware: everything is drawn through withDense(), i.e. on the frame's dense grid, so outlines, tails, beads and
// sparkles are 1 dense px like the furniture (a whole pixel at 1×). Two-tone tumbling leaves / petals, wispy steam, twinkling glints,
// notch-cornered bubbles with a drop shadow and bevel, haloed arc beads with end nodes. Motion, timing, sizes (in logical px),
// colours and all signatures are unchanged:
//   drawWorkFx(ctx, cx, cy, tick, busy, target)   seasonMode -> rs.seasonMode

import { rs } from '../core/renderState.js';
import { W, H } from '../core/constants.js';
import { hash2 } from '../core/util.js';
import { mix, css, withDense } from '../core/pixelart.js';
import { pOval } from '../core/primitives.js';

export function makeParticles(seed) {
  const arr = [];
  for (let k = 0; k < 22; k++) {
    arr.push({
      x: hash2(k * 7, seed) * W,
      y: hash2(k * 13, seed + 5) * H,
      sp: 0.22 + hash2(k, seed + 9) * 0.36,
      ph: hash2(k * 3, seed + 17) * Math.PI * 2
    });
  }
  return arr;
}
const leavesFx = makeParticles(41);

// 1-dense-px dot at a logical position
const dpx = (ctx, D, x, y, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(x * D), Math.round(y * D), 1, 1); };

export function drawDriftingLeaves(ctx, timeSec) {
  const isM = rs.seasonMode === 'momiji';
  const cols = isM ? ['#d84324', '#f28c28', '#ffcf48', '#b42b24'] : ['#ffd4e4', '#f5a8c6', '#ffeaf2'];
  leavesFx.forEach((p, idx) => {
    const x = Math.round((p.x + timeSec * 14 * p.sp + Math.sin(timeSec * 1.8 + p.ph) * 9) % W);
    const y = Math.round((p.y + timeSec * 11 * p.sp) % H);
    const base = cols[idx % cols.length];
    const hi = css(mix(base, '#fff4d0', 0.5)), lo = css(mix(base, '#3a1428', 0.38));
    const flip = Math.floor(timeSec * 2.2 + p.ph) & 1;                     // tumble between two poses
    if (idx % 3 === 0) {                                                    // large: small shaded ellipse (leaf / petal)
      pOval(ctx, x + 1, y + 1, flip ? 1.0 : 1.35, flip ? 1.35 : 1.0, base, null);
      withDense(ctx, (D) => { dpx(ctx, D, x + (flip ? 0.4 : 0.1), y + (flip ? 0.1 : 0.4), hi); dpx(ctx, D, x + (flip ? 1.1 : 1.6), y + (flip ? 1.6 : 1.1), lo); });
    } else if (idx % 3 === 1 || isM) {                                      // medium
      pOval(ctx, x + 0.5, y + 0.5, flip ? 0.7 : 1.0, flip ? 1.0 : 0.7, base, null);
      withDense(ctx, (D) => dpx(ctx, D, x + 0.15, y + 0.15, flip ? hi : lo));
    } else {                                                                // small: single glint
      withDense(ctx, (D) => { ctx.fillStyle = base; ctx.fillRect(Math.round(x * D), Math.round(y * D), Math.max(1, D >> 1) + 1, Math.max(1, D >> 1)); });
    }
  });
}

export function drawWorkFx(ctx, cx, cy, tick, busy, target) {
  if (!busy) return;
  if (target === 1 || target === 2 || target === 9 || target === 10 || target === 11) {
    const steam = (target === 2 || target === 11) ? '#b6f08c' : '#fff8e8';
    for (let k = 0; k < 3; k++) {
      const rise = (tick * 1.6 + k * 7) % 18;
      const sy = cy - 26 - rise;
      const sx = cx + Math.sin(tick * 0.22 + k * 2) * 5;
      const a = 1 - rise / 20;
      // wisp: a lit head, then a curl of fading dots that sway opposite ways
      pOval(ctx, Math.round(sx) + 1, Math.round(sy) + 0.5, 1.2, 0.6, steam, null);
      withDense(ctx, (D) => {
        ctx.fillStyle = steam;
        ctx.globalAlpha = 0.7 * a; ctx.fillRect(Math.round((sx + (k % 2 ? 1.2 : -0.6)) * D), Math.round((sy + 1) * D), Math.max(1, D >> 1) + 1, 1);
        ctx.globalAlpha = 0.45 * a; ctx.fillRect(Math.round((sx + (k % 2 ? -0.5 : 1.3)) * D), Math.round((sy + 1.8) * D), 1, 1);
        ctx.globalAlpha = 0.25 * a; ctx.fillRect(Math.round((sx + (k % 2 ? 0.8 : 0)) * D), Math.round((sy + 2.6) * D), 1, 1);
        ctx.globalAlpha = 1;
      });
    }
  } else if (target === 3 || target === 5 || target >= 12) {
    const off = Math.round(Math.sin(tick * 0.3) * 2);
    const col = target === 5 ? '#7fe2be' : '#ffe878';
    const x = cx + 13.5, y = cy - 22 + off + 1.5;
    const big = Math.floor(tick / 6) % 2 === 0;                             // twinkle: short plus ↔ long four-point star
    withDense(ctx, (D) => {
      const X = Math.round(x * D), Y = Math.round(y * D), a = (big ? 2.5 : 1.5) * D, b = 1;
      ctx.fillStyle = col;
      ctx.fillRect(X, Y - Math.round(a), 1, Math.round(a) * 2 + 1);
      ctx.fillRect(X - Math.round(a), Y, Math.round(a) * 2 + 1, 1);
      ctx.fillRect(X - 1, Y - 1, 3, 3);
      ctx.fillStyle = '#fffbea'; ctx.fillRect(X, Y, 1, 1);
      if (D > 1) { ctx.fillStyle = 'rgba(255,248,200,0.45)'; ctx.fillRect(X - 2, Y - 2, 1, 1); ctx.fillRect(X + 2, Y + 2, 1, 1); ctx.fillRect(X + 2, Y - 2, 1, 1); ctx.fillRect(X - 2, Y + 2, 1, 1); }
    });
  }
}

// Notch-cornered speech bubble in dense pixels: drop shadow, 1-dense-px outline, fill with a lit top row / shaded bottom row, pointed tail.
function bubbleBody(ctx, D, x, y, w, h, edge, fill, hiCol, loCol, tailX) {
  const X = Math.round(x * D), Y = Math.round(y * D), Wd = Math.round(w * D), Hd = Math.round(h * D), TX = Math.round(tailX * D);
  const R = (a, b, c2, d) => ctx.fillRect(a, b, c2, d);
  ctx.fillStyle = 'rgba(46,27,36,0.26)';                                      // drop shadow
  R(X + 1, Y, Wd, Hd + 1); R(X, Y + 1, Wd + 2, Hd);
  ctx.fillStyle = edge;
  R(X, Y - 1, Wd, Hd + 2); R(X - 1, Y, Wd + 2, Hd);
  ctx.fillStyle = fill; R(X, Y, Wd, Hd);
  ctx.fillStyle = hiCol; R(X + 1, Y, Wd - 2, 1);
  ctx.fillStyle = loCol; R(X + 1, Y + Hd - 1, Wd - 2, 1);
  // tail: a downward triangle, edge colour outside, fill inside (3 rows at 1×, scaled with D)
  const Tl = Math.round(2.5 * D) + 1;
  for (let r = 0; r < Tl; r++) {
    const tw = Math.max(1, Math.round((Tl - r) / Tl * 3 * D));
    ctx.fillStyle = edge; R(TX - (tw >> 1) - 1, Y + Hd + r, tw + 2, 1);
    ctx.fillStyle = fill; if (r < Tl - 1) R(TX - (tw >> 1), Y + Hd + r, tw, 1);
  }
}

// Tiny crisp pixel speech bubble for ongoing mini-cat chats
export function drawChatBubble(ctx, bx, by, accentHex, mode, tick, highlighted) {
  const x = Math.round(bx - 6);
  const y = Math.round(by - 8);
  const w = 13, h = 8;
  const bob = highlighted ? Math.round(Math.sin(tick * 0.25)) : 0;
  const oy = y + bob;
  withDense(ctx, (D) => {
    const R = (a, b, c2, d, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(a * D), Math.round(b * D), Math.max(1, Math.round(c2 * D)), Math.max(1, Math.round(d * D))); };
    if (highlighted) {                                                      // soft halo: stepped, not a flat box
      R(x - 2, oy - 1, w + 4, h + 2, 'rgba(255,240,170,0.34)'); R(x - 1, oy - 2, w + 2, h + 4, 'rgba(255,240,170,0.34)');
      R(x - 3, oy, w + 6, h, 'rgba(255,240,170,0.22)');
    }
    bubbleBody(ctx, D, x, oy, w, h, highlighted ? accentHex : '#2e1b24', '#fffaf0', '#ffffff', '#eadfca', x + 6);
    R(x + 1.5, oy + 1.5, 2, 0.5, accentHex);                                // sender tag
    if (mode === 'dots') {
      const active = Math.floor(tick / 4) % 3;
      for (let k = 0; k < 3; k++) {
        const on = k === active, dy = on ? -1 : 0;
        const cx2 = (x + 4 + k * 3) * D, cy2 = (oy + 5 + dy) * D, rr = 1.0 * D;
        for (let py = Math.floor(cy2 - rr); py <= Math.ceil(cy2 + rr); py++) for (let px = Math.floor(cx2 - rr); px <= Math.ceil(cx2 + rr); px++) {
          const d = Math.hypot((px + 0.5 - cx2) / rr, (py + 0.5 - cy2) / rr);
          if (d > 1) continue;
          ctx.fillStyle = (px + 0.5 - cx2) + (py + 0.5 - cy2) < -0.4 * D ? (on ? '#ffffff' : '#a89484') : (on ? accentHex : '#8a7262');
          ctx.fillRect(px, py, 1, 1);
        }
      }
    } else if (mode === 'reply') {
      R(x + 3, oy + 3, 7, 0.5, '#6c564a'); R(x + 3, oy + 4, 3, 0.5, '#8a7262'); R(x + 3, oy + 5, 5, 0.5, accentHex);
      R(x + 3, oy + 3.5, 5, 0.5, '#8a7262'); R(x + 3, oy + 4.5, 6, 0.5, '#6c564a');
    } else {
      R(x + 6, oy + 2, 1, 4, '#f2be44'); R(x + 4, oy + 3, 5, 1, '#f2be44');
      R(x + 6, oy + 3, 1, 1, '#fff2a8'); R(x + 6, oy + 4, 1, 1, accentHex);
    }
  });
}

// Compact amber branching bubble drawn above the barista cat for hidden decision nodes
export function drawDecisionBubble(ctx, bx, by, tick) {
  const x = Math.round(bx - 7);
  const y = Math.round(by - 9 + Math.round(Math.sin(tick * 0.35)));
  const w = 15, h = 9;
  withDense(ctx, (D) => {
    const R = (a, b, c2, d, col) => { ctx.fillStyle = col; ctx.fillRect(Math.round(a * D), Math.round(b * D), Math.max(1, Math.round(c2 * D)), Math.max(1, Math.round(d * D))); };
    R(x - 2, y - 1, w + 4, h + 2, 'rgba(255,204,92,0.30)'); R(x - 1, y - 2, w + 2, h + 4, 'rgba(255,204,92,0.30)');
    bubbleBody(ctx, D, x, y, w, h, '#c4721c', '#fff6df', '#ffffff', '#f0dcb4', x + 7);
    // split-arrow glyph: trunk, fork, two heads with lit tips (lines 0.5 logical = 1 dense px at 2×)
    const t = D > 1 ? 0.5 : 1;
    R(x + 3, y + 4, 4, t, '#9c4c14'); R(x + 7, y + 2, t, 5, '#9c4c14');
    R(x + 8, y + 2, 3, t, '#9c4c14'); R(x + 8, y + 6, 3, t, '#9c4c14');
    R(x + 11, y + 1, 1, 3, '#e89024'); R(x + 11, y + 5, 1, 3, '#e89024');
    R(x + 11, y + 1, 1, 1, '#ffd06a'); R(x + 11, y + 5, 1, 1, '#ffd06a');
    R(x + 12, y + 2, 0.5, 0.5, '#ffd06a'); R(x + 12, y + 6, 0.5, 0.5, '#ffd06a');
  });
}

// Subtle marching dotted quadratic curve linking related ongoing chats & decision loop-backs
export function drawChatLinkArc(ctx, x1, y1, x2, y2, ctrlX, ctrlY, colorHex, tick, highlighted) {
  ctx.save();
  ctx.globalAlpha = highlighted ? 0.94 : 0.50;
  const steps = 28;
  const shift = (tick * 0.08) % 1;
  const hi = css(mix(colorHex, '#ffffff', 0.55));
  withDense(ctx, (D) => {
    for (let s = 0; s < steps; s++) {
      const u = (s + shift) / steps;
      if (u > 1) continue;
      const inv = 1 - u;
      const X = Math.round((inv * inv * x1 + 2 * inv * u * ctrlX + u * u * x2)) * D;
      const Y = Math.round((inv * inv * y1 + 2 * inv * u * ctrlY + u * u * y2)) * D;
      if (s % 2 === 0) {
        if (highlighted) {                                                  // 2×2 bead, 1-dense-px ink halo, lit corner
          ctx.fillStyle = '#2e1b24'; ctx.fillRect(X - 1, Y - 1, 2 * D + 2, 2 * D + 2);
          ctx.fillStyle = colorHex; ctx.fillRect(X, Y, 2 * D, 2 * D);
          ctx.fillStyle = hi; ctx.fillRect(X, Y, Math.max(1, D >> 1) + 0, Math.max(1, D >> 1) + 0);
        } else {
          ctx.fillStyle = '#2e1b24'; ctx.fillRect(X - 1, Y, D + 2, D); ctx.fillRect(X, Y - 1, D, D + 2);
          ctx.fillStyle = colorHex; ctx.fillRect(X, Y, D, D);
        }
      }
    }
    [[x1, y1], [x2, y2]].forEach(([ex, ey]) => {                            // end nodes: a tiny diamond where the arc docks
      const X = Math.round(ex) * D, Y = Math.round(ey) * D;
      ctx.fillStyle = '#2e1b24'; ctx.fillRect(X - 1, Y, D + 2, D); ctx.fillRect(X, Y - 1, D, D + 2);
      ctx.fillStyle = colorHex; ctx.fillRect(X, Y, D, D);
    });
  });
  ctx.restore();
}
