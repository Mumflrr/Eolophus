// static/js/cafe/scene/isoScene.js
// createIsoPixelScene(cv, S): the per-frame compositor (drawFrame), hit-testing and chat-speaker logic.
// Everything it needs from the engine comes through `S`, a live view object built by cafeEngine.js
// (getters read the CURRENT value of the engine's state; nothing here holds a stale copy).
// Static drawing lives in scene/*.js, the bake in render/background.js, resolve / pixel-AA in render/postprocess.js.

import { H, W } from '../core/constants.js';
import { rs } from '../core/renderState.js';
import { TZ, toIso } from '../core/iso.js';
import { addRadialGlow, blitNative, cOvalShadow, pLine, pOval, pPoly, pRect } from '../core/primitives.js';
import { buildMiniCat } from '../sprites/cats.js';
import { drawGardenPlanter } from '../sprites/plants.js';
import { drawCampfire, drawChochin, drawJapaneseTree, drawShrub } from '../sprites/props.js';
import { drawChatBubble, drawChatLinkArc, drawDecisionBubble, drawDriftingLeaves, drawWorkFx } from '../sprites/fx.js';
import { BENCH_POS, BRIDGE_J, CAFE_TABLES, CAMPFIRE_POS, CHAT_LEAD_IN, CHAT_ROTATION, CHAT_SLOT_TICKS, CHAT_SPEAK_TICKS, FOUNTAIN_POS, RIVER_HALF, SEATS, STATION_HIT_ORDER, TABLE_HITS, TORO_POS, WALL_END_I, YUKIMI_POS, bridgeCenterI, isUnderBridge, streamI } from './layout.js';
import { drawBugfixBench, drawChabudai, drawCustomWorkbench, drawServiceDesk, drawTeaCaddyCabinet, drawValidatorDesk } from './furniture.js';
import { drawIsoBridgeShadow, drawIsoCampfire, drawIsoKoi, drawIsoMosenBench, drawIsoShishiOdoshi, drawIsoToro, drawIsoTree, drawIsoYukimi, drawLowWallSegment, drawTaikoBridge, isoFireflies } from './garden.js';
import { drawChessTable, drawCriticsPodium, drawDraftingDesk, drawEspressoBar, drawGatekeeperPodium, drawKitchenHearth, drawPickupStand, drawShojiConsole, drawTastingCorner } from './stations.js';
import { drawIsoCafeTable, drawIsoChair, drawIsoChairFrontLip } from './seating.js';
import { createPostProcessor } from '../render/postprocess.js';
import { createBackground } from '../render/background.js';

export function createIsoPixelScene(cv, S) {
  const post = createPostProcessor();
  const { effD, bgScale, pxCanvas, pxCtx, resolveInto, expandPixelAA } = post;
  const bg = createBackground(post, { onBake: () => { S.bakeCount++; } });

  const dispCtx = cv.getContext('2d');
  dispCtx.imageSmoothingEnabled = false;
  let ctx = dispCtx;

  // Offscreen supersampling render buffer (sized per frame: W·outScale·ssaaScale, resolved to W·outScale)
  const ssCanvas = document.createElement('canvas');
  ssCanvas.width = W * 2;
  ssCanvas.height = H * 2;
  const ssCtx = ssCanvas.getContext('2d');

  const seatIndexOf = (uuid) => S.seatByIndex.findIndex(sc => sc && sc.runUuid === uuid);

  // Seat index whose quiet speaking turn is active (-1 = nobody). A running active chat always "speaks".
  function computeSpeaker() {
    if (S.activeRunUuid && S.activeIsRunning()) {
      const k = seatIndexOf(S.activeRunUuid);
      if (k >= 0) return k;
    }
    const order = CHAT_ROTATION.filter(k => S.seatByIndex[k]);
    if (!order.length) return -1;
    const cyclePos = S.t % (CHAT_SLOT_TICKS * order.length);
    const slotIdx = Math.floor(cyclePos / CHAT_SLOT_TICKS);
    const slotPos = cyclePos % CHAT_SLOT_TICKS;
    return (slotPos >= CHAT_LEAD_IN && slotPos < CHAT_LEAD_IN + CHAT_SPEAK_TICKS) ? order[slotIdx] : -1;
  }

  // Selected chat + the seated chats directly linked to it
  function computeHighlighted() {
    const hs = new Set();
    if (!S.selectedRunUuid || seatIndexOf(S.selectedRunUuid) < 0) return hs;
    hs.add(S.selectedRunUuid);
    S.linkPairs.forEach(([a, b]) => {
      if (a === S.selectedRunUuid) hs.add(b);
      if (b === S.selectedRunUuid) hs.add(a);
    });
    return hs;
  }

  // CPU work surface for the sharpen pass (readbacks stay off the visible canvas)

  // 3×3 cross sharpen: out = c + a·(4c − N − S − E − W). Alpha untouched; borders copied.

  // Resolve a supersampled canvas into an ow×oh context (ow = W·outScale) with a box average (true AA).
  // softness 1 = that plain result; lower values add an unsharp pass so edges and fine texture come back crisper.

  // Background bake resolution (pixels per logical pixel): output resolution, times the AA factor when AA is on.

  // ── 'pixel' mode: edge-aware anti-aliasing of a 1× pixel-art frame ─────────────────────────────
  // Flat areas, straight edges and dither patterns stay hard. Only a convex/diagonal corner is touched: where a pixel's
  // two neighbours on one side match each other and differ from the pixel's other two neighbours (the Scale2x/EPX test),
  // the pixel's corner is cut along the implied diagonal. The cut is a right triangle with legs `leg` (≤ ½ pixel); each
  // output sub-pixel gets the neighbour colour in proportion to the triangle's exact coverage of it, i.e. real AA.
  // Guard: the pixel must have body on the far side (its down/right or up/left neighbour is the same colour). Without it a
  // 1-px outline would get its corners eaten by the colour outside it, letting that colour "cross" the line.

  // ── art-style pass (see styleOutline / styleLight / styleGrade) ───────────────────────────────

  function drawFrame(glowOn) {
    const SS = bgScale();                                                   // background bake resolution
    const dispScale = rs.outScale;                                             // visible canvas = W·outScale
    const pixel = rs.ssaaMode === 'pixel';                                     // 1× pixel-art frame, expanded afterwards
    const D = effD();                                                       // pixel-mode grid density (1 | 2)
    const frameSS = pixel ? D : rs.ssaaMode === 'full' ? rs.outScale * rs.ssaaScale : rs.outScale;  // moving-sprite render resolution
    const useSS = !pixel && frameSS > dispScale;                            // render big, then resolve down
    const styled = rs.styleOutline > 0 || rs.styleLight > 0 || rs.styleGrade > 0;
    const pixelExpand = pixel && (dispScale > 1 || styled);                 // render 1×, then style + edge-aware expand
    if (cv.width !== W * dispScale) {
      cv.width = W * dispScale; cv.height = H * dispScale;
      cv.style.imageRendering = dispScale > 1 ? 'auto' : 'pixelated';       // dense canvas: let the browser scale smoothly
      bg.resolved.width = W * dispScale; bg.resolved.height = H * dispScale;
      bg.resolvedOk = false;
    }
    if (useSS && ssCanvas.width !== W * frameSS) { ssCanvas.width = W * frameSS; ssCanvas.height = H * frameSS; }
    if (bg.season !== rs.seasonMode || bg.ss !== SS) bg.bake();
    if (rs.ssaaMode === 'bg' && !bg.resolvedOk) { resolveInto(bg.resolved.getContext('2d'), bg.canvas, W * dispScale, H * dispScale); bg.resolvedOk = true; }
    rs.primSmooth = !pixel && frameSS > 1;
    rs.primDensity = pixel ? D : 1;
    if (pixelExpand && (pxCanvas.width !== W * D || pxCanvas.height !== H * D)) { pxCanvas.width = W * D; pxCanvas.height = H * D; pxCtx.imageSmoothingEnabled = false; }
    const timeSec = S.t / 60;
    const showLinks = rs.chatLinksOn;
    const highlighted = computeHighlighted();
    const speaker = computeSpeaker();
    const drawCtx = pixelExpand ? pxCtx : useSS ? ssCtx : dispCtx;
    ctx = drawCtx;
    drawCtx.denseD = pixel ? D : 1;
    drawCtx.setTransform(1, 0, 0, 1, 0, 0);
    drawCtx.clearRect(0, 0, W * frameSS, H * frameSS);
    drawCtx.save();
    drawCtx.scale(frameSS, frameSS);
    drawCtx.imageSmoothingEnabled = false;
    ctx.drawImage(rs.ssaaMode === 'bg' ? bg.resolved : bg.canvas, 0, 0, W, H);

    // Subtle floor highlight ellipse under the currently active non-garden station
    if (S.target !== 4 && S.STOPS[S.target] && S.STOPS[S.target].anchor) {
      const [ax, ay] = toIso(S.STOPS[S.target].anchor[0], S.STOPS[S.target].anchor[1], 0);
      const pulse = 0.55 + 0.35 * Math.sin(timeSec * 5.0);
      ctx.save();
      ctx.strokeStyle = S.target === 5
        ? `rgba(82,208,166,${pulse.toFixed(2)})`
        : (S.target === 10 || S.target === 12 || S.target === 15)
          ? `rgba(240,152,64,${pulse.toFixed(2)})`
          : `rgba(255,224,102,${pulse.toFixed(2)})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.ellipse(ax, ay + 1, 14, 6.2, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Natural curving river flow ribbons following streamI(j)
    ctx.lineCap = 'round';
    for (let lane = -1; lane <= 1; lane++) {
      const latOff = lane * 0.28;
      const ribbonCol = lane === 0 ? 'rgba(182,238,252,0.34)' : 'rgba(220,248,255,0.24)';
      for (let r = 0; r < 6; r++) {
        const jStart = -5.6 + ((r * 2.55 + timeSec * (0.54 + Math.abs(lane) * 0.08) + (lane + 1) * 0.7) % 15.2);
        ctx.strokeStyle = ribbonCol;
        ctx.lineWidth = 1;
        ctx.beginPath();
        let started = false;
        for (let seg = 0; seg <= 6; seg++) {
          const jCur = jStart + seg * 0.16;
          const iCur = streamI(jCur) + latOff + Math.sin(jCur * 1.4 + lane) * 0.05;
          if (isUnderBridge(iCur, jCur)) { started = false; continue; }
          const [rx, ry] = toIso(iCur, jCur, 0);
          if (rx < 240 || rx > W || ry < 90 || ry > H) { started = false; continue; }
          if (!started) { ctx.moveTo(rx, ry); started = true; }
          else ctx.lineTo(rx, ry);
        }
        ctx.stroke();
      }
    }
    // Bank-hugging foam ticks & occasional water glints
    ctx.fillStyle = 'rgba(228,250,255,0.44)';
    for (let r = 0; r < 14; r++) {
      const rj = -5.2 + ((r * 1.15 + timeSec * 0.34) % 14.5);
      const side = r % 2 === 0 ? -1 : 1;
      const ri = streamI(rj) + side * (RIVER_HALF - 0.14);
      if (isUnderBridge(ri, rj)) continue;
      const [rx, ry] = toIso(ri, rj, 0);
      if (rx > 240 && rx < W && ry > 90 && ry < H) ctx.fillRect(rx, ry, 2, 1);
    }
    // Expanding ripple ring just downstream from the taiko bridge
    const brRipple = (timeSec * 0.55) % 1;
    const [brx, bry] = toIso(streamI(BRIDGE_J + 1.05), BRIDGE_J + 1.05, 0);
    ctx.strokeStyle = `rgba(220,248,255,${((1 - brRipple) * 0.45).toFixed(2)})`;
    ctx.beginPath();
    ctx.ellipse(brx, bry, 2 + brRipple * 6.5, 1 + brRipple * 3.0, 0, 0, Math.PI * 2);
    ctx.stroke();
    for (let g = 0; g < 6; g++) {
      const blink = Math.sin(timeSec * 3.6 + g * 2.1);
      if (blink < 0.65) continue;
      const gj = -2.0 + g * 1.85;
      const gi = streamI(gj) + Math.sin(g * 3.2) * 0.35;
      if (isUnderBridge(gi, gj)) continue;
      const [gx, gy] = toIso(gi, gj, 0);
      if (gx > 240 && gx < W && gy > 95 && gy < H) {
        ctx.fillStyle = 'rgba(255,255,255,0.78)';
        ctx.fillRect(gx, gy, 1, 1);
      }
    }

    for (let k = 0; k < 4; k++) {
      const sd = k % 2 === 0 ? 1 : -1;
      const raw = ((timeSec * 0.44 + k * 3.1) % 13.5) - 4.6;
      const kj = sd > 0 ? raw : 8.8 - (raw + 4.6);
      const ki = streamI(kj) + (k - 1.5) * 0.20;
      if (isUnderBridge(ki, kj)) continue;
      const [kx, ky] = toIso(ki, kj, 0);
      const [nx, ny] = toIso(streamI(kj + 0.1 * sd) + (k - 1.5) * 0.20, kj + 0.1 * sd, 0);
      if (kx > 240 && kx < W - 4 && ky > 105 && ky < H - 4) {
        drawIsoKoi(ctx, kx, ky, Math.atan2(ny - ky, nx - kx), k % 3, timeSec);
      }
    }

    drawIsoBridgeShadow(ctx);

    const list = [];
    const add = (depth, fn) => list.push({ depth, fn });

    // Garden nature props
    add(YUKIMI_POS[0] + YUKIMI_POS[1], () => drawIsoYukimi(ctx, ...toIso(YUKIMI_POS[0], YUKIMI_POS[1], 0), glowOn));
    add(FOUNTAIN_POS[0] + FOUNTAIN_POS[1], () => drawIsoShishiOdoshi(ctx, FOUNTAIN_POS[0], FOUNTAIN_POS[1], timeSec));
    add(TORO_POS[0] + TORO_POS[1], () => drawIsoToro(ctx, ...toIso(TORO_POS[0], TORO_POS[1], 0), glowOn));
    add(bridgeCenterI + BRIDGE_J + 0.1, () => drawTaikoBridge(ctx));
    add(CAMPFIRE_POS[0] + CAMPFIRE_POS[1], () => drawIsoCampfire(ctx, CAMPFIRE_POS[0], CAMPFIRE_POS[1], timeSec));
    add(BENCH_POS[0] + BENCH_POS[1], () => drawIsoMosenBench(ctx, BENCH_POS[0], BENCH_POS[1]));
    add(25.6, () => drawIsoTree(ctx, 464, 228, 19, 1));
    add(26.8, () => drawIsoTree(ctx, 468, 276, 18, 2));
    add(27.8, () => drawIsoTree(ctx, 392, 294, 17, 0));
    add(28.5, () => drawIsoTree(ctx, 188, 298, 15, 2));

    add(21.6, () => {
      const [bx, by] = toIso(19.4, 2.2, 0);
      cOvalShadow(ctx, bx, by + 2, 12, 4);
      pRect(ctx, bx - 10, by - 4, 20, 6, '#58341e', '#26140c');
      pRect(ctx, bx - 10, by - 7, 20, 4, '#c43228', '#3c1414');
      pRect(ctx, bx - 9, by - 7, 18, 2, '#e24a3a', null);
      pRect(ctx, bx - 3, by - 9, 6, 3, '#6e4226', '#2a160c');
      ctx.fillStyle = '#f6eedc'; ctx.fillRect(bx - 2, by - 10, 2, 2);
      ctx.fillStyle = '#6ca852'; ctx.fillRect(bx + 1, by - 10, 1, 1);
    });
    add(23.8, () => {
      const [cfx, cfy] = toIso(19.8, 4.0, 0);
      drawCampfire(ctx, cfx, cfy, S.f, glowOn);
    });
    add(26.0, () => drawJapaneseTree(ctx, 454, 282, 20, 1));   // trunk base sits between the tree at (464,228) [25.6] and (468,276) [26.8]
    add(26.2, () => { const [shx, shy] = toIso(15.6, 7.6, 0); drawShrub(ctx, shx, shy, 13, 8, true); });
    add(12.2, () => { const [shx, shy] = toIso(11.3, -0.6, 0); drawShrub(ctx, shx, shy, 10, 7, false); });

    const wallSegs = [
      [0.0, 1.6], [1.6, 3.18],
      [5.66, 7.2], [7.2, 8.8], [8.8, 10.4], [10.4, 12.0], [12.0, 13.6], [13.6, 15.2], [15.2, 16.8], [16.8, 18.4], [18.4, 20.0], [20.0, 22.0]
    ];
    wallSegs.forEach(([j0, j1]) => {
      add(10.45 + (j0 + j1) * 0.5, () => drawLowWallSegment(ctx, j0, j1));
    });
    [3.18, 5.66].forEach(gj => {
      add(10.48 + gj, () => {
        const [gx, gy] = toIso(10.4, gj, 0);
        pRect(ctx, gx - 3, gy - 20, 6, 20, '#5a3622', '#26140c');
        pRect(ctx, gx - 4, gy - 23, 8, 3, '#444858', '#1e202a');
        if (glowOn) {
          ctx.fillStyle = '#ffe082'; ctx.fillRect(gx - 1, gy - 17, 2, 2);
          addRadialGlow(ctx, gx, gy - 16, 16, '255,204,102', 0.24);
        }
      });
    });

    add(17.2, () => {
      const [spx, spy] = toIso(11.1, 5.9, 0);
      pRect(ctx, spx - 1, spy - 14, 2, 14, '#5a3822', '#26140c');
      pRect(ctx, spx - 7, spy - 13, 14, 5, '#d6aa76', '#462a18');
      ctx.fillStyle = '#4c2c18'; ctx.fillRect(spx - 5, spy - 11, 10, 1);
    });
    add(18.0, () => {
      const [wcx, wcy] = toIso(11.2, 6.8, 0);
      pRect(ctx, wcx - 3, wcy - 5, 6, 4, '#c87d4b', '#382012');
      ctx.fillStyle = '#efb07d'; ctx.fillRect(wcx - 2, wcy - 4, 2, 2);
      pLine(ctx, wcx + 3, wcy - 3, wcx + 6, wcy - 6, '#96542c', 1.5);
    });

    add(2.0, () => {
      [[1.1, 0.2, 27], [5.7, 0.2, 27], [8.8, 0.2, 27]].forEach(([li, lj, lz]) => {
        const [lx, ly] = toIso(li, lj, lz);
        drawChochin(ctx, lx, ly, glowOn);
      });
    });

    // Espresso & Matcha Bar (ideation.py)
    add(2.30 + 1.45, () => {
      drawEspressoBar(ctx, S.target === 2, S.f, glowOn);
    });

    // Dedicated Shoji Window viewing console (vision.py)
    add(-2.40 + 0.85, () => {
      drawShojiConsole(ctx, -2.40, 0.85, S.target === 6, glowOn);
    });

    // Dedicated Drafting Desk (drafter.py)
    add(-0.75 + 1.10, () => {
      drawDraftingDesk(ctx, -0.75, 1.10, S.target === 7, glowOn);
    });

    // Dedicated Tasting Corner cupping bar (appraiser.py)
    add(4.12 + 1.55, () => {
      drawTastingCorner(ctx, 4.12, 1.55, S.target === 9);
    });

    // Tea Shelf lower caddy cabinet (distiller.py)
    add(9.45 + 0.90, () => {
      drawTeaCaddyCabinet(ctx);
    });

    // Custom Workbench (reusable station for custom freeform steps)
    add(0.35 + 5.20, () => {
      drawCustomWorkbench(ctx, 0.35, 5.20, S.target === 5, S.f, glowOn);
    });

    // Compact Lacquer Pickup / Dispatch Stand (finalize.py)
    add(5.38 + 1.45, () => {
      drawPickupStand(ctx, 5.38, 1.45, S.target === 10);
    });

    // Gatekeeper ledger podium inside garden doorway (gatekeeper.py)
    add(9.75 + 3.55, () => {
      drawGatekeeperPodium(ctx, 9.75, 3.55, S.target === 12);
    });

    // Critics' Podium with dual crimson/sage folios (critics.py)
    add(4.80 + 3.70, () => {
      drawCriticsPodium(ctx, 4.80, 3.70, S.target === 3, S.f, glowOn);
    });

    // Kitchen Hearth kamado stove (planner.py)
    add(7.42 + 1.30, () => {
      drawKitchenHearth(ctx, S.target === 1, S.f, glowOn);
    });

    // Service Desk paneled reception counter (classifier.py)
    add(2.85 + 4.80, () => {
      drawServiceDesk(ctx);
    });

    // Low Wooden Chess / Shogi Table with goke bowls & clock (chess.py)
    add(2.32 + 7.65, () => {
      drawChessTable(ctx, 2.32, 7.65, S.target === 15);
    });

    // Dedicated Validator Desk (validator.py)
    add(4.65 + 7.55, () => {
      drawValidatorDesk(ctx, 4.65, 7.55, S.target === 13, S.f, glowOn);
    });

    // Dedicated Bugfix Bench (bugfixer.py)
    add(4.80 + 10.60, () => {
      drawBugfixBench(ctx, 4.80, 10.60, S.target === 14, glowOn);
    });

    // Customer-only Tatami Salon cushions (around moved table 7.2, 6.65)
    [[6.10, 5.80, '#c43e32', '#e46254'], [8.25, 5.80, '#c43e32', '#e46254'], [6.10, 7.55, '#4e7c44', '#72a862'], [8.25, 7.55, '#4e7c44', '#72a862']].forEach(([ci, cj, col, hi]) => {
      add(ci + cj - 0.12, () => {
        pPoly(ctx, [toIso(ci - 0.52, cj - 0.42, 1), toIso(ci + 0.52, cj - 0.42, 1), toIso(ci + 0.52, cj + 0.42, 1), toIso(ci - 0.52, cj + 0.42, 1)], col, '#2e1b24');
        const [cx, cy] = toIso(ci, cj, 1);
        ctx.fillStyle = hi; ctx.fillRect(cx - 2, cy - 1, 4, 1);
      });
    });

    // Tatami low chabudai tea table (customer-only seating)
    add(7.20 + 6.65, () => {
      drawChabudai(ctx);
    });

    // Walnut kissaten café tables (accent = first seated cat's collar; ring when its chat cluster is highlighted)
    CAFE_TABLES.forEach(tbl => {
      const here = SEATS.map((s, k) => (s.table === tbl.id ? S.seatByIndex[k] : null)).filter(Boolean);
      const accent = here.length ? here[0].collar : '#c9a27a';
      const isHi = here.some(sc => highlighted.has(sc.runUuid));
      add(tbl.i + tbl.j, () => {
        drawIsoCafeTable(ctx, tbl.i, tbl.j, tbl.variant, isHi, accent, S.f);
      });
    });

    // Seats: chairs are always drawn; a mini cat only where a real chat is seated (no placeholder cats)
    SEATS.forEach((seat, k) => {
      const sc = S.seatByIndex[k];
      const isHi = !!sc && highlighted.has(sc.runUuid);
      add(seat.i + seat.j + 0.05, () => {
        if (seat.seat === 'chair') {
          drawIsoChair(ctx, seat.i, seat.j, seat.dir, seat.cushion, isHi);
        }
        if (!sc) return;
        if (sc.runUuid === S.activeRunUuid) {
          const [fx, fy] = toIso(seat.i, seat.j, 0);
          ctx.strokeStyle = 'rgba(255,224,102,0.55)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.ellipse(fx, fy + 1, 9, 4.5, 0, 0, Math.PI * 2);
          ctx.stroke();
        }
        const [cx, cy] = toIso(seat.i, seat.j, seat.z);
        const pulse = (sc.runUuid === S.activeRunUuid && S.activeIsRunning()) ? ((Math.floor(S.t / 18) % 2) ? -1 : 0) : 0;
        const turn = speaker === k && (!highlighted.size || isHi);
        const talkOpen = turn && ((S.f + Math.floor(seat.phase / 10)) % 4 < 2);
        const blink = ((S.f + seat.phase) % 64) < 3;
        const wag = ((S.f + Math.floor(seat.phase / 7)) % 8) < 4;
        const grid = buildMiniCat(sc.coat, talkOpen, blink, wag, sc.collar);
        blitNative(ctx, grid, cx - 8, cy - 12 + pulse, seat.dir < 0, false);
        if (seat.seat === 'chair' && seat.dir < 0) {
          drawIsoChairFrontLip(ctx, seat.i, seat.j);
        }
      });
    });

    // Velvet cat bed + yarn ball & south-gate andōn lamp (clear of Validator Desk & Garden Gate)
    add(3.35 + 9.90, () => {
      const [cx, cy] = toIso(3.35, 9.90, 0);
      pOval(ctx, cx, cy, 8, 4.5, '#b84852', '#3c1820');
      pOval(ctx, cx, cy - 1, 5.5, 3, '#e8969e', null);
      pOval(ctx, cx + 8, cy + 2, 2.5, 2, '#f2d060', '#5a4412');
    });
    add(9.75 + 5.25, () => {
      const [ax, ay] = toIso(9.75, 5.25, 0);
      pRect(ctx, ax - 3, ay - 14, 6, 14, '#5a3620', '#24140c');
      ctx.fillStyle = glowOn ? '#ffe48a' : '#ece2ca';
      ctx.fillRect(ax - 2, ay - 12, 4, 9);
      if (glowOn) addRadialGlow(ctx, ax, ay - 8, 30, '255,212,110', 0.28);
    });

    // Ten synced ceramic Roji garden planters (empty / bushy / blooming)
    S.slots.forEach(s => {
      add(s.i + s.j + 0.1, () => {
        const [px, py] = toIso(s.i, s.j, 0);
        const watering = !!(S.gardenAction && S.gardenAction.type === 'water' && s.modelId != null && s.modelId === S.gardenAction.modelId);
        drawGardenPlanter(ctx, px, py, s, s.slotIndex === S.hoverSlot, watering, S.f);
      });
    });

    // Baby chick companion
    add(S.cp[0] + S.cp[1], () => {
      const [chx, chy] = toIso(S.cp[0], S.cp[1], 0);
      ctx.fillStyle = 'rgba(38,18,32,0.3)';
      ctx.fillRect(chx - 4, chy - 1, 8, 2);
      if (S.CHK) blitNative(ctx, S.CHK, chx - 5, chy - 11 + (S.moving() ? (S.f % 2 ? -1 : 0) : 0), S.dir > 0, false);
    });

    // Live barista cat
    add(S.pos[0] + S.pos[1], () => {
      const [catX, catY] = toIso(S.pos[0], S.pos[1], 0);
      const w = S.moving();
      const bob = w ? (S.f % 2 ? -1 : 0) : 0;
      ctx.fillStyle = 'rgba(38,18,32,0.34)';
      ctx.fillRect(catX - 15, catY - 2, 30, 4);
      ctx.fillRect(catX - 12, catY + 1, 24, 2);
      if (S.pk === 'custom' && S.CUS) {
        blitNative(ctx, S.CUS.g, catX - (S.CUS.w >> 1), catY - S.CUS.h + bob, S.dir > 0, false);
      } else {
        const sp = S.getActiveCatSprite();
        const extBob = S.catStyle === 'stacked' ? 0 : bob;
        blitNative(ctx, sp.grid, catX - (sp.grid[0].length >> 1), catY - 24 + extBob, sp.nativeDir !== S.dir, glowOn && S.catStyle === 'loaf');
      }
      drawWorkFx(ctx, catX, catY, S.f, S.busy, S.target);
    });

    list.sort((a, b) => a.depth - b.depth);
    list.forEach(item => item.fn());
    // Dotted chat-link arcs between seated chats: drawn only when toggled on, or when the pair
    // touches the active / selected chat (hidden by default).
    S.linkPairs.forEach(([a, b]) => {
      const ka = seatIndexOf(a), kb = seatIndexOf(b);
      if (ka < 0 || kb < 0) return;
      const touchesActive = a === S.activeRunUuid || b === S.activeRunUuid;
      const touchesSel = a === S.selectedRunUuid || b === S.selectedRunUuid;
      if (!(showLinks || touchesActive || touchesSel)) return;
      const sa = SEATS[ka], sb = SEATS[kb];
      const [x1, y1] = toIso(sa.i, sa.j, sa.z + 10);
      const [x2, y2] = toIso(sb.i, sb.j, sb.z + 10);
      const dist = Math.hypot(x2 - x1, y2 - y1);
      const ctrlX = (x1 + x2) * 0.5;
      const ctrlY = Math.min(y1, y2) - 18 - Math.min(34, dist * 0.18);
      const anchorK = touchesSel ? (a === S.selectedRunUuid ? ka : kb) : touchesActive ? (a === S.activeRunUuid ? ka : kb) : ka;
      drawChatLinkArc(ctx, x1, y1, x2, y2, ctrlX, ctrlY, S.seatByIndex[anchorK].collar, S.f, touchesSel || touchesActive);
    });

    // Transient hidden decision loop-back arc + branching bubble above the cat
    if (S.activeDecision && S.activeDecision.ttl > 0) {
      const fromA = (S.STOPS[S.activeDecision.fromStop] || S.STOPS[S.target]).anchor;
      const toA = (S.STOPS[S.activeDecision.toStop] || S.STOPS[S.target]).anchor;
      const [x1, y1] = toIso(fromA[0], fromA[1], 14);
      const [x2, y2] = toIso(toA[0], toA[1], 14);
      drawChatLinkArc(ctx, x1, y1, x2, y2, (x1 + x2) * 0.5, Math.min(y1, y2) - 24, '#f2aa38', S.f, true);
      const [catX, catY] = toIso(S.pos[0], S.pos[1], 0);
      drawDecisionBubble(ctx, catX, catY - 26, S.f);
    }

    // Crisp animated speech bubbles: max 1 at a time during idle (or the whole selected cluster)
    SEATS.forEach((seat, k) => {
      const sc = S.seatByIndex[k];
      if (!sc) return;
      const isHi = highlighted.has(sc.runUuid);
      if (highlighted.size ? !isHi : speaker !== k) return;
      const mode = (speaker === k && sc.runUuid === S.activeRunUuid && S.activeIsRunning()) ? 'dots' : sc.mode;
      const [cx, cy] = toIso(seat.i, seat.j, seat.z);
      drawChatBubble(ctx, cx, cy - 16, sc.collar, mode, S.f, isHi);
    });

    if (glowOn) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      addRadialGlow(ctx, ...toIso(WALL_END_I, -0.31, 25), 30, '255,224,132', 0.24);
      addRadialGlow(ctx, ...toIso(TORO_POS[0], TORO_POS[1], 1.1 * TZ), 36, '255,212,120', 0.30);
      addRadialGlow(ctx, ...toIso(YUKIMI_POS[0], YUKIMI_POS[1], 0.6 * TZ), 28, '255,212,120', 0.25);
      addRadialGlow(ctx, ...toIso(CAMPFIRE_POS[0], CAMPFIRE_POS[1], 0.3 * TZ), 42 + Math.sin(timeSec * 10) * 3, '255,152,72', 0.34);
      isoFireflies.forEach(ff => {
        const pulse = 0.5 + 0.5 * Math.sin(timeSec * 2.6 + ff.ph);
        if (pulse < 0.25) return;
        const [fx, fy] = toIso(
          ff.i + Math.sin(timeSec * 0.7 + ff.ph) * 0.35,
          ff.j + Math.cos(timeSec * 0.6 + ff.ph) * 0.35,
          (0.7 + Math.sin(timeSec * 1.1 + ff.ph) * 0.3) * TZ
        );
        ctx.fillStyle = `rgba(255,246,158,${(pulse * 0.90).toFixed(2)})`;
        ctx.fillRect(fx, fy, 2, 2);
      });
      ctx.restore();
    }

    drawDriftingLeaves(ctx, timeSec);

    // 'full': box-resolve the supersampled frame down to the output resolution (optionally sharpened)
    if (useSS) {
      ssCtx.restore();
      resolveInto(dispCtx, ssCanvas, W * dispScale, H * dispScale);
    } else if (pixelExpand) {
      pxCtx.restore();
      expandPixelAA(dispCtx, W * dispScale, H * dispScale);
    } else {
      dispCtx.restore();
    }
    rs.primDensity = 1;                                   // hit-testing and everything outside a frame uses the logical grid
    ctx = dispCtx;
  }

  // Pointer hit-test in 480×300 virtual coordinates. Returns null or
  // { type: 'planter', slotIndex } | { type: 'chat', seatIndex } | { type: 'station', stopIndex }.
  function hitTest(x, y) {
    for (const s of S.slots) {
      const [px, py] = toIso(s.i, s.j, 0);
      if (Math.hypot(x - px, y - (py - 8)) < 12) return { type: 'planter', slotIndex: s.slotIndex };
    }
    for (let k = 0; k < SEATS.length; k++) {
      if (!S.seatByIndex[k]) continue;
      const [cx, cy] = toIso(SEATS[k].i, SEATS[k].j, SEATS[k].z);
      if (Math.hypot(x - cx, y - (cy - 7)) < 12) return { type: 'chat', seatIndex: k };
    }
    for (const stopIdx of STATION_HIT_ORDER) {
      const st = S.STOPS[stopIdx];
      const [sx, sy] = toIso(st.anchor[0], st.anchor[1], st.hitZ);
      if (Math.hypot(x - sx, y - sy) < st.hitRadius) return { type: 'station', stopIndex: stopIdx };
    }
    for (const tb of TABLE_HITS) {
      const [tx, ty] = toIso(tb.i, tb.j, 6);
      if (Math.hypot(x - tx, y - ty) < tb.r) {
        const k = tb.seats.find(s => S.seatByIndex[s]);
        if (k !== undefined) return { type: 'chat', seatIndex: k };
      }
    }
    return null;
  }
  return { draw: drawFrame, invalidate: () => { bg.season = null; bg.ss = 0; }, reresolve: () => { bg.resolvedOk = false; }, hitTest };
}
