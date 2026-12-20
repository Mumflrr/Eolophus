// static/js/cafe/cafeEngine.js
// Headless-API 2.75D isometric Kissaten renderer, extracted from cat-cafe-harness.html.
//
//  • Zero global DOM coupling: no document.getElementById, no window load hook. The only DOM
//    touched is the <canvas> created in mount() and the offscreen canvases used for baking / SSAA.
//  • No fetch() / EventSource. All data arrives through setModels / setChats / onStageEvent.
//  • Contract: shared context §4.3 (CafeEngine) + Bot 2 playbook §2.2.
//
// All pixel-art primitives, sprites and station props below are ported unchanged from the harness.

import { STATION_STOPS, PLANTER_SLOTS, mapStageEvent } from './stageMapper.js';

export function createCafeEngine() {

  const W = 480, H = 300;
  const OLC = [74,38,62], EYC = [38,22,34], PKC = [242,140,158], BLUSH = [248,166,178], WHC = [255,255,255];

  // Eight unified cat coats (exact pasted hex palettes for Stacked + matching RGBs for Loaf)
  const COATS = {
    tabby:   { id: 'tabby',   n: 'Saba Tabby',    base: '#969da6', dark: '#5e6670', light: '#e8e4dc', belly: '#ebe5db', nose: '#e08b8b', eye: '#2a2220', swatch: '#969da6', b: [150,157,166], d: [94,102,112],  c: [235,229,219], x: [150,157,166], p: [224,139,139], e: [42,34,32] },
    orange:  { id: 'orange',  n: 'Cha-tora',      base: '#dc8f4e', dark: '#a65e2a', light: '#f6d8ab', belly: '#f7ebda', nose: '#e38782', eye: '#2e2418', swatch: '#dc8f4e', b: [240,154,72],  d: [201,107,40],  c: [255,225,179], x: [240,154,72] },
    calico:  { id: 'calico',  n: 'Mike Calico',   base: '#f4eee3', dark: '#4a3d38', patch: '#d97b38', light: '#fffdf8', belly: '#fffdf8', nose: '#e69090', eye: '#2a2220', swatch: '#d97b38', b: [255,244,226], d: [238,149,66],  c: [255,250,240], x: [86,61,52] },
    tuxedo:  { id: 'tuxedo',  n: 'Hachiware',     base: '#3a3842', dark: '#232128', light: '#f4efe6', belly: '#f4efe6', nose: '#df8c90', eye: '#20261e', swatch: '#3a3842', b: [63,52,66],    d: [42,33,46],    c: [255,250,242], x: [63,52,66] },
    black:   { id: 'black',   n: 'Kuro',          base: '#36323d', dark: '#1e1b22', light: '#575063', belly: '#423d4a', nose: '#875c60', eye: '#e9c85b', swatch: '#2e2a35', b: [54,50,61],    d: [30,27,34],    c: [66,61,74],    x: [54,50,61],   p: [135,92,96],  e: [233,200,91] },
    cream:   { id: 'cream',   n: 'Shiro',         base: '#f0e7d6', dark: '#c9bba3', light: '#fffaf0', belly: '#fffaf0', nose: '#e89b9b', eye: '#3b4a5e', swatch: '#f0e7d6', b: [240,231,214], d: [201,187,163], c: [255,250,240], x: [240,231,214], p: [232,155,155], e: [59,74,94] },
    siamese: { id: 'siamese', n: 'Siamese',       base: '#eedec2', dark: '#704e3a', light: '#fcf6ea', belly: '#fcf6ea', nose: '#8c6252', eye: '#4f7fa8', swatch: '#b99976', b: [238,222,194], d: [112,78,58],   c: [252,246,234], x: [96,66,50] },
    tortie:  { id: 'tortie',  n: 'Tortoiseshell', base: '#543830', dark: '#2d1d18', patch: '#de8032', light: '#f4ca8a', belly: '#a46e48', nose: '#d47c70', eye: '#e0b048', swatch: '#7a4834', b: [84,56,48],    d: [222,128,50],  c: [244,202,138], x: [172,88,44] }
  };

  // Matcha-green café barista apron colors (Loaf style)
  const APRON = {
    g: [52,138,80],
    h: [92,178,114],
    f: [32,92,52],
    s: [44,118,68]
  };

  // Four interactive tea/garden species mapped to LLM harness parameters
  const SPECIES = {
    coffee:   { id: 'coffee',   name: 'Coffee Arabica',    model: 'Frontier-Reasoner', baseTemp: 0.25, workMult: 1.15, role: 'High Reasoning',        leaf: [38,118,60],   leafHi: [66,154,84],   accent: [216,48,54] },
    lavender: { id: 'lavender', name: 'French Lavender',   model: 'Creative-Muse',     baseTemp: 0.85, workMult: 1.00, role: 'Expressive / Ideation', leaf: [112,146,124], leafHi: [148,176,158], accent: [146,92,216] },
    matcha:   { id: 'matcha',   name: 'Ceremonial Matcha', model: 'Local-Fast-8B',     baseTemp: 0.50, workMult: 0.85, role: 'Balanced / Coding',     leaf: [36,148,74],   leafHi: [132,214,82],  accent: [162,232,96] },
    mint:     { id: 'mint',     name: 'Peppermint',        model: 'Rapid-Lite-3B',     baseTemp: 0.10, workMult: 0.65, role: 'Fast / Low Latency',    leaf: [42,158,136],  leafHi: [86,196,174],  accent: [248,252,250] }
  };
  const SPECIES_KEYS = Object.keys(SPECIES);
  const STAGE_NAMES = ['Sprout', 'Bushy', 'Blooming'];


  // =========================================================================
  // ENGINE STATE (replaces the harness's DOM-bound globals)
  // =========================================================================
  const MAX_SLOTS = 10;
  const MAX_SEATS = 9;
  const RUNNING_STATUSES = new Set(['running', 'queued', 'active', 'in_progress', 'starting']);

  // Mutable copy of the canonical stations: STOPS[4].p moves to whichever planter is being tended.
  const STOPS = STATION_STOPS.map(s => ({ ...s, p: [...s.p], anchor: [...s.anchor] }));
  const GARDEN_DEFAULT_P = [...STATION_STOPS[4].p];

  let callbacks = {};
  let mounted = false, containerEl = null, canvasEl = null, scene = null, rafId = null, domHandlers = null;
  let bakeCount = 0, drawErrors = 0;

  let pk = 'orange', lastCoat = 'orange';
  let catStyle = 'loaf'; // 'loaf' (matcha apron) | 'stacked' (indigo maekake apron)
  let CUS = null;
  let pos = [...STOPS[0].p];
  let cp = [2.7, 7.1]; // baby chick follower position
  let target = 0;
  let busy = false;
  let paused = false;
  let gardenAction = null;     // { type: 'water', modelId } while a model_swap is being tended
  let activeDecision = null;   // transient { fromStop, toStop, ttl, msg }
  let workTick = 0;
  let statusText = STOPS[0].say;
  let t = 0, f = 0, dir = 1;
  let seasonMode = 'momiji';   // 'momiji' | 'sakura'
  // Anti-aliasing: 'pixel' (1× pixel art expanded to outScale with soft pixel edges) | 'off' (native 480×300) | 'bg' (baked background supersampled 2×, moving sprites native)
  //                | 'full' (whole frame rendered at 960×600, then resolved to 480×300)
  let ssaaMode = 'full';   // 'hires' (experimental): present the supersampled frame 1:1 (canvas = W·scale × H·scale), no resolve
  // 1 = plain 2×2 box resolve (softest AA); lower values sharpen the resolved image (0 = crispest).
  // Applies to 'bg' and 'full' resolves.
  let ssaaScale = 2;       // supersample factor (2..4) for 'bg' / 'full'; resolved down by this factor
  // Output resolution: pixels per logical café pixel (1 | 2 | 4). The canvas keeps the same on-screen size;
  // its backing store is W·outScale × H·outScale. AA modes supersample ON TOP of this and resolve back down to it.
  let outScale = 1;
  // 'pixel' AA mode: the frame is drawn exactly as the 1× pixel art, then expanded to outScale× with edge-aware anti-aliasing
  // (see expandPixelAA). pixelEdge (0..1) scales how far diagonal corners are cut: 0 = hard pixels, 1 = half-pixel corner cut.
  let pixelEdge = 1;
  // 'pixel' mode art-style pass (0..1 each; 0 = off). Works on the 1× frame before expansion:
  //  styleOutline: near-black outlines take a dark, hue-shifted tint of the colour they enclose (selective outlining)
  //  styleLight:   pixels just inside an outline get a warm top-left rim light / cool bottom-right shade (bevel)
  //  styleGrade:   warm grade, a touch of contrast and a soft vignette
  let styleOutline = 0, styleLight = 0, styleGrade = 0;
  //  styleSurface: tall outlined fills (polygons/rects) get 3 hard tone bands, lit at the top and shaded/violet at the bottom
  let styleSurface = 0;
  // Pixel density (1 | 2) for 'pixel' mode: the frame is drawn on a grid `density`× finer than the logical one. Outlined
  // primitives (pLine/pPoly/pOval/pRect) rasterise on that finer grid with 1-device-px outlines; raw fillRect details keep
  // their logical size. Layout, hit-testing and every logical coordinate are unchanged.
  let density = 1;
  let primDensity = 1;               // 1/density grid used by toIso rounding while a dense frame/bake is being drawn
  const surfCache = new Map();
  function surfShade(hex, f) {                     // lighten toward warm cream (f>0) / darken toward violet-brown (f<0)
    const key = hex + f;
    let v = surfCache.get(key);
    if (v) return v;
    const n = parseInt(hex.slice(1), 16);
    let r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
    const [tr, tg, tb] = f > 0 ? [255, 232, 190] : [40, 20, 44], k = Math.abs(f);
    r = Math.round(r + (tr - r) * k); g = Math.round(g + (tg - g) * k); b = Math.round(b + (tb - b) * k);
    v = '#' + ((1 << 24) | (r << 16) | (g << 8) | b).toString(16).slice(1);
    surfCache.set(key, v);
    return v;
  }
  // tone for row `t` (0 top .. 1 bottom) of a surface that is `rows` tall; flat when shading is off or the fill isn't #rrggbb
  const bandTone = (fill, t, rows) => {
    if (!(styleSurface > 0) || rows < 5 || typeof fill !== 'string' || fill.length !== 7 || fill[0] !== '#') return fill;
    return t < 0.34 ? surfShade(fill, 0.10 * styleSurface) : t < 0.67 ? fill : surfShade(fill, -0.14 * styleSurface);
  };
  let ssaaSoftness = 1;
  let primSmooth = true;       // primitives draw smooth ellipses/lines (true) vs. pixel-loop (false)
  let glowOn = true;
  let chatLinksOn = false;
  let liveRun = false;         // true while stage events are driving the barista cat

  // Roji Garden: 10 slot records backed by PLANTER_SLOTS
  const emptySlot = (ps) => ({
    slotIndex: ps.slotIndex, i: ps.i, j: ps.j,
    species: 'mint', stage: 0, empty: true, loaded: false, modelId: null, model: null,
  });
  let slots = PLANTER_SLOTS.map(emptySlot);
  let modelCount = 0;
  let hoverSlot = -1;

  // Customer seating
  let seatByIndex = new Array(MAX_SEATS).fill(null); // seated-cat records
  let linkPairs = [];                                // [[uuidA, uuidB], …] both seated
  let allRuns = [];
  let activeRunUuid = null;
  let selectedRunUuid = null;
  let activeStatus = null;

  const moving = () => Math.hypot(STOPS[target].p[0] - pos[0], STOPS[target].p[1] - pos[1]) > 0.03;

  function emit(name, payload) {
    const fn = callbacks && callbacks[name];
    if (typeof fn !== 'function') return;
    try { fn(payload); } catch (err) { console.error(`[cafeEngine] callback ${name} threw:`, err); }
  }

  function setStatus(msg) {
    if (msg == null || msg === statusText) return;
    statusText = msg;
    emit('onStatusChange', msg);
  }

  const activeIsRunning = () => liveRun || (activeStatus != null && RUNNING_STATUSES.has(String(activeStatus).toLowerCase()));

  // =========================================================================
  // 2. 38x28 "LOAF" (MATCHA) & "STACKED" (INDIGO MAEKAKE) CAT + CHICK SPRITES
  // =========================================================================
  const BASE_LOAF = [
    '......................................', // 0
    '......................................', // 1
    '......OO......OO...............OOO....', // 2
    '.....ObO.....ObO..............OdddO...', // 3
    '....ObpO....ObpO.............ObbbbO...', // 4
    '....ObpO...OObpOOO..........ObbbddO...', // 5
    '...ObbpOOOOObbpOghOOOO.....ObbbbOO....', // 6
    '...ObdbbdbdbdbbbghbbbOOOOOObbbbO......', // 7
    '..ObbbbbdbdbbbbbghbbddbbbbbdddO.......', // 8
    '..ObbbbbbbbbbbbghbbbddbbbxxbbOO.......', // 9
    '.ObbbbbbbbbbbbbghbbbbbbbxxxbbbO.......', // 10
    '.ObbewbbbbewbbbghbbbbbbbxxxbbdO.......', // 11
    '.ObbeebbbbeebbghbbbbbbbddbbbbdO.......', // 12
    'O.ObbkbbppbbkbghbbbbbbddbbbbbbO.......', // 13
    '.ObbcccceccccbghbbbbbbbbbbbbbbO.......', // 14
    'O.OghccccccccbghgbbbbbbbbbbbbdO.......', // 15
    '..OggbccccccbghhggbbbbbbbbbbbbO.......', // 16
    '...OgghhhhhhhgggggfbbbbbbbbbbO........', // 17
    '...OgggggfhfggggggfbbbbbbbbbO.........', // 18
    '...OgggggfffggggggfbbbbbbdbO..........', // 19
    '....OgggggggggggggfbbbccbbO...........', // 20
    '.....OfffffffffffffccccObbO...........', // 21
    '......OOOOOOOOOOOOOOOOOOOOO...........', // 22
    '......................................', // 23
    '......................................', // 24
    '......................................', // 25
    '......................................', // 26
    '......................................'  // 27
  ];

  const SPRITE_CACHE = {};
  const STACKED_CACHE = {};
  const HEX_RGB_CACHE = {};

  function hexRgb(h) {
    if (HEX_RGB_CACHE[h]) return HEX_RGB_CACHE[h];
    const v = [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
    HEX_RGB_CACHE[h] = v;
    return v;
  }

  // Builds and caches a 38x28 RGB grid for the given coat & animation pose (Loaf style)
  function buildLoafSprite(coatKey, pose) {
    const loafPose = pose === 'water0' ? 'work0' : pose === 'water1' ? 'work1' : pose;
    const cacheKey = coatKey + ':' + loafPose;
    if (SPRITE_CACHE[cacheKey]) return SPRITE_CACHE[cacheKey];

    const coat = COATS[coatKey] || COATS.orange;
    const rows = BASE_LOAF.map(r => r.split(''));
    const H2 = rows.length, W2 = rows[0].length;
    const setPx = (x, y, ch) => { if (y >= 0 && y < H2 && x >= 0 && x < W2) rows[y][x] = ch; };
    const putStr = (x, y, str) => { for (let i = 0; i < str.length; i++) setPx(x + i, y, str[i]); };

    // Upright perky tail during walk & work poses
    if (loafPose.startsWith('walk') || loafPose === 'work0') {
      for (let y = 0; y <= 6; y++) for (let x = 25; x <= 36; x++) rows[y][x] = '.';
      if (loafPose === 'walk1' || loafPose === 'walk3') {
        putStr(26, 0, 'OOO'); putStr(25, 1, 'OdddO'); putStr(25, 2, 'ObbbbO');
        putStr(26, 3, 'ObbbO'); putStr(26, 4, 'ObbddO'); putStr(26, 5, 'ObbbbO');
        putStr(26, 6, 'ObbbbO'); putStr(25, 7, 'ObbbbbO.');
      } else {
        putStr(27, 1, 'OOO'); putStr(26, 2, 'OdddO'); putStr(26, 3, 'ObbbO');
        putStr(26, 4, 'ObbddO'); putStr(26, 5, 'ObbbbO'); putStr(26, 6, 'ObbbbO');
        putStr(25, 7, 'ObbbbbO.');
      }
    }

    // Eye expressions for blink & happy purr squint
    if (loafPose === 'blink') {
      setPx(4, 11, 'b'); setPx(5, 11, 'b'); setPx(10, 11, 'b'); setPx(11, 11, 'b');
      setPx(4, 12, 'e'); setPx(5, 12, 'e'); setPx(10, 12, 'e'); setPx(11, 12, 'e');
    } else if (loafPose === 'work0' || loafPose === 'work1') {
      setPx(4, 11, 'e'); setPx(5, 11, 'e'); setPx(10, 11, 'e'); setPx(11, 11, 'e');
      setPx(4, 12, 'b'); setPx(5, 12, 'b'); setPx(10, 12, 'b'); setPx(11, 12, 'b');
    }

    // Grounded & animated paw helpers (all 4 paws visible in every pose)
    const drawFrontLeg = (x, lift) => {
      if (lift) { putStr(x - 2, 21, 'ObbO'); putStr(x - 3, 22, 'OccO'); putStr(x - 2, 23, 'OO'); }
      else { putStr(x - 1, 22, 'ObbO'); putStr(x - 2, 23, 'OccO'); putStr(x - 1, 24, 'OO'); }
    };
    const drawFarHindLeg = (x, lift) => {
      if (lift) { putStr(x - 2, 21, 'OddO'); putStr(x - 3, 22, 'OccO'); putStr(x - 2, 23, 'OO'); }
      else { putStr(x - 1, 21, 'OddO'); putStr(x - 1, 22, 'OddO'); putStr(x - 2, 23, 'OccO'); putStr(x - 1, 24, 'OO'); }
    };
    const drawNearHindLeg = (dx, lift) => {
      if (lift) { putStr(21, 21, 'ObbbO.'); putStr(21, 22, 'OcccOO'); putStr(22, 23, 'OOO'); }
      else if (dx > 0) { putStr(23, 21, 'ObbbO'); putStr(23, 22, 'OObbO'); putStr(23, 23, 'OcccO'); putStr(24, 24, 'OOO'); }
      else { putStr(23, 22, 'ObbO'); putStr(22, 23, 'OcccO'); putStr(23, 24, 'OOO'); }
    };

    if (loafPose === 'idle' || loafPose === 'blink') {
      drawFrontLeg(7, false); drawFrontLeg(13, false); drawFarHindLeg(19, false); drawNearHindLeg(0, false);
    } else if (loafPose === 'work0') {
      drawFrontLeg(7, true); drawFrontLeg(13, false); drawFarHindLeg(19, false); drawNearHindLeg(0, false);
    } else if (loafPose === 'work1') {
      drawFrontLeg(7, false); drawFrontLeg(13, true); drawFarHindLeg(19, false); drawNearHindLeg(0, false);
    } else if (loafPose.startsWith('walk')) {
      const step = Number(loafPose[4]);
      if (step === 0) {
        drawFrontLeg(7, true); drawFrontLeg(14, false); drawFarHindLeg(20, false); drawNearHindLeg(-1, true);
      } else if (step === 2) {
        drawFrontLeg(8, false); drawFrontLeg(13, true); drawFarHindLeg(19, true); drawNearHindLeg(1, false);
      } else {
        drawFrontLeg(7, false); drawFrontLeg(13, false); drawFarHindLeg(19, false); drawNearHindLeg(0, false);
      }
    }

    const colorMap = {
      O: OLC, b: coat.b, d: coat.d, c: coat.c, x: coat.x,
      p: coat.p || PKC, k: BLUSH, e: coat.e || EYC, w: WHC,
      g: APRON.g, h: APRON.h, f: APRON.f, s: APRON.s
    };
    const grid = rows.map(row => row.map(ch => colorMap[ch] || null));
    SPRITE_CACHE[cacheKey] = grid;
    return grid;
  }

  // Exact copy of the 38x28 Stacked Maekake-apron cat sprite generator (faces right natively)
  function buildStackedSprite(coatKey, pose, frameIdx) {
    const coat = COATS[coatKey] || COATS.tabby;
    const cacheKey = `${coat.id}|${pose}|${frameIdx}`;
    if (STACKED_CACHE[cacheKey]) return STACKED_CACHE[cacheKey];

    const cw = 38, ch = 28;
    const grid = Array.from({ length: ch }, () => Array(cw).fill(null));
    const outline = '#261a20';
    const blink = pose === 'idle' && frameIdx === 1;
    const bob = pose === 'walk'
      ? (frameIdx % 2 === 0 ? 0 : -1)
      : (pose === 'work' || pose === 'water')
        ? (frameIdx % 2 === 0 ? 0 : -1)
        : (frameIdx === 2 ? -1 : 0);
    const by = 4 + bob;

    const px = (x, y, col) => {
      const rx = Math.round(x), ry = Math.round(y);
      if (ry >= 0 && ry < ch && rx >= 0 && rx < cw) grid[ry][rx] = hexRgb(col);
    };
    const rect = (x, y, w, h, col) => {
      const rgb = hexRgb(col);
      const rx = Math.round(x), ry = Math.round(y);
      for (let dy = 0; dy < h; dy++) {
        const py = ry + dy;
        if (py < 0 || py >= ch) continue;
        for (let dx = 0; dx < w; dx++) {
          const px2 = rx + dx;
          if (px2 >= 0 && px2 < cw) grid[py][px2] = rgb;
        }
      }
    };

    // Gentle animated tail curling behind the loaf
    const tailLift = frameIdx % 2 === 0 ? 0 : -1;
    rect(6, by + 11 + tailLift, 4, 2, outline);
    rect(5, by + 9 + tailLift, 3, 3, outline);
    rect(6, by + 10 + tailLift, 2, 2, coat.base);
    px(5, by + 9 + tailLift, coat.dark);
    px(7, by + 11 + tailLift, coat.base);
    rect(8, by + 12, 3, 2, coat.base);
    px(8, by + 11, outline); px(8, by + 14, outline);

    // Chubby sushi-loaf body outline
    rect(10, by + 10, 19, 10, outline);
    rect(9, by + 12, 21, 7, outline);
    rect(11, by + 19, 17, 2, outline);

    // Body base coat fill
    rect(11, by + 11, 17, 8, coat.base);
    rect(10, by + 12, 19, 6, coat.base);
    rect(12, by + 18, 15, 2, coat.base);

    // Stripes / Calico / Tortie / Tuxedo / Siamese markings
    if (coat.id === 'tabby' || coat.id === 'orange') {
      rect(13, by + 11, 2, 4, coat.dark);
      rect(17, by + 11, 2, 3, coat.dark);
      rect(21, by + 11, 2, 4, coat.dark);
      px(11, by + 14, coat.dark);
      px(15, by + 15, coat.dark);
    } else if (coat.id === 'calico') {
      rect(11, by + 11, 5, 5, coat.patch);
      rect(17, by + 11, 4, 3, coat.dark);
    } else if (coat.id === 'tortie') {
      rect(11, by + 11, 4, 4, coat.patch);
      rect(16, by + 12, 3, 3, coat.dark);
      px(14, by + 15, coat.patch);
      px(22, by + 11, coat.patch);
      px(12, by + 16, coat.light);
    } else if (coat.id === 'tuxedo') {
      rect(16, by + 14, 7, 5, coat.light);
    } else if (coat.id === 'siamese') {
      rect(10, by + 12, 3, 4, coat.dark);
    }

    // Belly cream glow
    rect(13, by + 17, 13, 2, coat.belly);

    // Crisp indigo Japanese kissaten maekake waist apron + cream cord
    rect(16, by + 13, 10, 6, '#2c4261');
    rect(17, by + 14, 8, 4, '#365178');
    rect(15, by + 13, 12, 1, '#f3ebd8');
    px(19, by + 15, '#f3ebd8'); px(20, by + 15, '#f3ebd8');
    px(19, by + 16, '#f3ebd8'); px(22, by + 15, '#f3ebd8');

    // Little tucked / trotting loaf paws
    const pawCol = coat.id === 'siamese' ? coat.dark : coat.light;
    if (pose === 'walk' && frameIdx % 2 === 1) {
      rect(12, by + 20, 3, 2, outline); px(13, by + 20, pawCol);
      rect(23, by + 20, 3, 2, outline); px(24, by + 20, pawCol);
    } else {
      rect(13, by + 19, 3, 2, outline); px(14, by + 19, pawCol);
      rect(22, by + 19, 3, 2, outline); px(23, by + 19, pawCol);
    }

    // Rounded head + cute triangular ears stacked atop the loaf body
    const hx = 17, hy = by + 2;
    const earInner = coat.id === 'siamese' ? coat.dark : coat.nose;
    rect(hx + 1, hy - 2, 3, 3, outline);
    rect(hx + 9, hy - 2, 3, 3, outline);
    px(hx + 2, hy - 1, earInner);
    px(hx + 10, hy - 1, earInner);

    rect(hx, hy + 1, 13, 10, outline);
    rect(hx - 1, hy + 3, 15, 7, outline);
    rect(hx + 1, hy, 11, 11, outline);

    // Head fill
    rect(hx + 1, hy + 1, 11, 9, coat.base);
    rect(hx, hy + 3, 13, 6, coat.base);

    // Forehead markings / ear color
    if (coat.id === 'tabby' || coat.id === 'orange') {
      px(hx + 5, hy + 1, coat.dark); px(hx + 7, hy + 1, coat.dark);
      px(hx + 6, hy + 2, coat.dark);
    } else if (coat.id === 'calico') {
      rect(hx + 1, hy + 1, 4, 4, coat.patch);
      rect(hx + 8, hy + 1, 4, 3, coat.dark);
    } else if (coat.id === 'tortie') {
      rect(hx + 1, hy + 1, 3, 3, coat.patch);
      rect(hx + 8, hy + 2, 3, 3, coat.dark);
      px(hx + 5, hy + 1, coat.patch);
    } else if (coat.id === 'tuxedo') {
      rect(hx + 5, hy + 5, 4, 5, coat.light);
      rect(hx + 4, hy + 7, 6, 3, coat.light);
    } else if (coat.id === 'siamese') {
      rect(hx + 3, hy + 4, 8, 5, coat.dark);
    }

    // Cheeks & muzzle highlight
    rect(hx + 4, hy + 6, 6, 3, coat.id === 'siamese' ? coat.dark : coat.light);
    px(hx + 2, hy + 7, '#f29ea0');
    px(hx + 10, hy + 7, '#f29ea0');

    // Eyes & nose
    if (blink) {
      px(hx + 3, hy + 6, coat.eye); px(hx + 4, hy + 6, coat.eye);
      px(hx + 9, hy + 6, coat.eye); px(hx + 10, hy + 6, coat.eye);
    } else {
      rect(hx + 3, hy + 5, 2, 2, coat.eye);
      rect(hx + 9, hy + 5, 2, 2, coat.eye);
      px(hx + 3, hy + 5, '#ffffff');
      px(hx + 9, hy + 5, '#ffffff');
    }
    px(hx + 6, hy + 7, coat.nose);
    px(hx + 7, hy + 7, coat.nose);
    px(hx + 6, hy + 8, '#3b242a');

    // Subtle whiskers
    px(hx - 1, hy + 7, outline);
    px(hx + 13, hy + 7, outline);

    // Pose props: watering can or steaming matcha sparkle
    if (pose === 'water') {
      rect(29, by + 11, 5, 4, '#c87d4b');
      rect(30, by + 12, 3, 2, '#efb07d');
      px(34, by + 11, '#8c4c26'); px(35, by + 10, '#8c4c26');
      const dy = frameIdx % 2;
      px(35, by + 13 + dy, '#76c7eb');
      px(36, by + 15 + dy, '#76c7eb');
    } else if (pose === 'work') {
      px(30, by + 9 - (frameIdx % 2), '#ffe180');
      px(32, by + 12 + (frameIdx % 2), '#fff5cf');
      px(29, by + 13, '#8fcf72');
    }

    STACKED_CACHE[cacheKey] = grid;
    return grid;
  }

  // Mini seated customer cat sprite (16×13 native pixels, faces RIGHT natively)
  const MINI_CAT_CACHE = {};
  function buildMiniCat(coatKey, talkOpen, blink, wag, collarHex) {
    const key = `${coatKey}|${talkOpen ? 1 : 0}|${blink ? 1 : 0}|${wag ? 1 : 0}|${collarHex}`;
    if (MINI_CAT_CACHE[key]) return MINI_CAT_CACHE[key];

    const coat = COATS[coatKey] || COATS.tabby;
    const cw = 16, ch = 13;
    const grid = Array.from({ length: ch }, () => Array(cw).fill(null));
    const OL = [46, 27, 36];
    const B = hexRgb(coat.base);
    const D = hexRgb(coat.dark);
    const L = hexRgb(coat.light);
    const C = hexRgb(coat.belly);
    const P = hexRgb(coat.patch || coat.dark);
    const N = hexRgb(coat.nose);
    const E = hexRgb(coat.eye);
    const K = [242, 160, 166];
    const CL = hexRgb(collarHex || '#f08b4f');

    const put = (x, y, rgb) => {
      if (x >= 0 && x < cw && y >= 0 && y < ch) grid[y][x] = rgb;
    };
    const hline = (x0, x1, y, rgb) => { for (let x = x0; x <= x1; x++) put(x, y, rgb); };

    const shape = [
      '.....OO...OO....', // 0 ears
      '....ObpO.ObpO...', // 1
      '....ObbOObbbO...', // 2
      '...ObbbbbbbbbO..', // 3 forehead
      '...ObbbbbbbbbO..', // 4 eyes
      '...ObbbbbbbbbO..', // 5 blush & nose
      '...ObbbbbbbbbO..', // 6 chin & meow
      '....ObbbbbbbO...', // 7 collar ribbon & bell
      '...ObbbbbbbbbO..', // 8 body
      '...ObbbbbbbbbO..', // 9
      '...ObbbbbbbbbO..', // 10
      '...ObbbbbbbbbO..', // 11 tucked paws
      '....OOOOOOOOO...'  // 12 base outline
    ];
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const ch0 = shape[y][x];
        if (ch0 === 'O') put(x, y, OL);
        else if (ch0 === 'b') put(x, y, B);
        else if (ch0 === 'p') put(x, y, coat.id === 'siamese' ? D : N);
      }
    }

    // Animated curling tail on left side
    if (wag) {
      put(1, 5, OL); put(2, 5, OL);
      put(0, 6, OL); put(1, 6, coat.id === 'siamese' ? D : B); put(2, 6, OL);
      put(0, 7, OL); put(1, 7, B); put(2, 7, OL);
      put(1, 8, OL); put(2, 8, B);
      put(1, 9, OL); put(2, 9, B);
      put(2, 10, OL);
    } else {
      put(1, 6, OL); put(2, 6, OL);
      put(0, 7, OL); put(1, 7, coat.id === 'siamese' ? D : B); put(2, 7, OL);
      put(0, 8, OL); put(1, 8, B); put(2, 8, OL);
      put(1, 9, OL); put(2, 9, B);
      put(2, 10, OL);
    }

    // Coat markings
    if (coat.id === 'tabby' || coat.id === 'orange') {
      put(7, 2, D); put(9, 2, D); put(8, 3, D);
      put(4, 8, D); put(5, 8, D); put(4, 10, D); put(6, 9, D);
    } else if (coat.id === 'calico') {
      put(5, 1, P); put(5, 2, P); put(4, 3, P); put(5, 3, P); put(6, 3, P);
      put(10, 2, D); put(11, 2, D); put(11, 3, D);
      put(4, 8, P); put(5, 8, P); put(4, 9, P); put(5, 9, P);
      put(4, 10, D); put(5, 10, D);
    } else if (coat.id === 'tortie') {
      put(5, 2, P); put(6, 3, P); put(10, 3, D);
      put(4, 8, P); put(5, 9, P); put(6, 10, D); put(4, 10, L);
    } else if (coat.id === 'tuxedo') {
      hline(7, 11, 5, L); hline(8, 10, 6, L);
      hline(8, 10, 8, L); hline(8, 10, 9, L); hline(8, 10, 10, L);
    } else if (coat.id === 'siamese') {
      hline(6, 11, 3, D); hline(6, 11, 4, D); hline(7, 11, 5, D);
      put(5, 1, D); put(10, 1, D);
    }

    // Cream chest & front tucked paws
    hline(8, 10, 8, C); hline(8, 10, 9, C); hline(7, 10, 10, C);
    put(10, 11, coat.id === 'siamese' ? D : L);
    put(11, 11, coat.id === 'siamese' ? D : L);
    put(6, 11, coat.id === 'siamese' ? D : L);
    put(7, 11, coat.id === 'siamese' ? D : L);

    // Chat-thread color ribbon collar + tiny brass bell
    hline(5, 11, 7, CL);
    put(9, 7, [255, 240, 178]);

    // Expressive eyes, blush, nose & optional talking meow
    if (blink) {
      put(6, 4, E); put(7, 4, E);
      put(10, 4, E); put(11, 4, E);
    } else {
      put(7, 4, E);
      put(11, 4, E);
    }
    if (coat.id !== 'black' && coat.id !== 'siamese') {
      put(6, 5, K); put(12, 5, K);
    }
    put(9, 5, N);
    if (talkOpen) {
      put(9, 6, [218, 86, 98]);
    }

    MINI_CAT_CACHE[key] = grid;
    return grid;
  }

  // Baby chick companion sprite
  let CHK = null;
  function mkChick() {
    const gr = Array.from({ length: 12 }, () => Array(11).fill(null));
    const inBody = (x, y) => ((x + 0.5 - 5.5) / 4.9) ** 2 + ((y + 0.5 - 5) / 4.5) ** 2 <= 1;
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 11; x++) {
        if (inBody(x, y)) {
          gr[y][x] = !inBody(x - 1, y) || !inBody(x + 1, y) || !inBody(x, y - 1) || !inBody(x, y + 1) ? OLC : [255,205,40];
        }
      }
    }
    gr[4][3] = EYC;
    [[6,6],[7,6],[6,7]].forEach(([x,y]) => gr[y][x] = [235,160,30]);
    [[0,5],[0,6],[1,6]].forEach(([x,y]) => gr[y][x] = [255,110,30]);
    [[4,10],[7,10],[3,11],[4,11],[7,11],[8,11]].forEach(([x,y]) => gr[y][x] = [255,110,30]);
    return gr;
  }

  function currentPose() {
    if (moving()) return 'walk' + (f & 3);
    if (busy) {
      if (target === 4 && gardenAction && gardenAction.type === 'water') {
        return (f % 6 < 3) ? 'water0' : 'water1';
      }
      return (f % 6 < 3) ? 'work0' : 'work1';
    }
    if (f % 56 < 3) return 'blink';
    return 'idle';
  }

  // Resolves the live cat grid and its native facing direction (-1 = left, +1 = right)
  function getActiveCatSprite() {
    const pose = currentPose();
    if (catStyle === 'stacked') {
      if (pose.startsWith('walk')) return { grid: buildStackedSprite(pk, 'walk', f & 1), nativeDir: 1 };
      if (pose.startsWith('water')) return { grid: buildStackedSprite(pk, 'water', pose === 'water0' ? 0 : 1), nativeDir: 1 };
      if (pose.startsWith('work')) return { grid: buildStackedSprite(pk, 'work', pose === 'work0' ? 0 : 1), nativeDir: 1 };
      if (pose === 'blink') return { grid: buildStackedSprite(pk, 'idle', 1), nativeDir: 1 };
      const breathe = (f % 32 >= 14 && f % 32 < 22) ? 2 : 0;
      return { grid: buildStackedSprite(pk, 'idle', breathe), nativeDir: 1 };
    }
    return { grid: buildLoafSprite(pk, pose), nativeDir: -1 };
  }

  // =========================================================================
  // 3. SHARED PIXEL-ART PRIMITIVES, TREES, CLEAN BAMBOO & GARDEN PROPS
  // =========================================================================
  const BAYER4 = [
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5]
  ];
  const bayer = (x, y) => (BAYER4[y & 3][x & 3] + 0.5) / 16;

  // Deterministic 2D hash for woodgrain, stone variation & foliage clusters
  const hash2 = (x, y) => {
    let n = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263)) ^ Math.imul(x | 0, 1274126177);
    n = Math.imul(n ^ (n >>> 13), 1274126177);
    return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
  };

  // Shared numeric & CSS color helpers
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const lerp = (a, b, u) => a + (b - a) * u;
  const rgbCss = c => `rgb(${c[0]},${c[1]},${c[2]})`;

  // Smooth value noise for organic woodland ground, tatami variation & creek pebbles
  function vNoise(x, y) {
    const xi = Math.floor(x), yi = Math.floor(y);
    const xf = x - xi, yf = y - yi;
    const u = xf * xf * (3 - 2 * xf);
    const v = yf * yf * (3 - 2 * yf);
    const n00 = hash2(xi, yi);
    const n10 = hash2(xi + 1, yi);
    const n01 = hash2(xi, yi + 1);
    const n11 = hash2(xi + 1, yi + 1);
    return lerp(lerp(n00, n10, u), lerp(n01, n11, u), v);
  }

  // Outlined crisp pixel rectangle (1px border drawn outside the inner fill)
  function pRect(c, x, y, w, h, fill, out = '#2e1b24') {
    if (!primSmooth && c.denseD > 1) {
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
      if (styleSurface > 0 && !primSmooth && rh >= 5) {
        for (let r = 0; r < rh; r++) { c.fillStyle = bandTone(fill, (r + 0.5) / rh, rh); c.fillRect(rx, ry + r, rw, 1); }
      } else {
        c.fillStyle = fill;
        c.fillRect(rx, ry, rw, rh);
      }
    }
  }

  // Outlined pixel ellipse (uses smooth ellipses under 2× SSAA, pixel loop when off)
  function pOval(c, cx, cy, rx, ry, fill, out = '#2e1b24') {
    if (!primSmooth && c.denseD > 1) {
      const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
      try { pOval(c, cx * D, cy * D, rx * D, ry * D, fill, out); } finally { c.restore(); c.denseD = D; }
      return;
    }
    if (primSmooth) {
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
          if (styleSurface > 0) c.fillStyle = bandTone(fill, (y - minY) / Math.max(1, maxY - minY), maxY - minY);
          c.fillRect(xa, y, xb - xa + 1, 1);
        }
      }
    }
  }

  // Outlined pixel polygon helper (2× supersampled stroke when SSAA is on, Bresenham when off)
  function pPoly(c, pts, fill, out = '#2e1b24') {
    if (!pts || pts.length < 3) return;
    if (!primSmooth && c.denseD > 1) {
      const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
      try { pPoly(c, pts.map((p) => [p[0] * D, p[1] * D]), fill, out); } finally { c.restore(); c.denseD = D; }
      return;
    }
    // Align stroked polygons to pixel centers so axis-aligned walls/ledges resolve cleanly at 1px
    const off = (primSmooth && out) ? 0.5 : 0;
    c.beginPath();
    c.moveTo(pts[0][0] + off, pts[0][1] + off);
    for (let k = 1; k < pts.length; k++) {
      c.lineTo(pts[k][0] + off, pts[k][1] + off);
    }
    c.closePath();
    if (fill) {
      c.fillStyle = fill;
      // Non-smooth + outlined: rasterise the fill on the same pixel grid as the Bresenham outline. The browser's path
      // fill() anti-aliases and sits half a pixel off that outline, which left blended pixels outside the line.
      if (!primSmooth && out) fillPolyPixels(c, pts, fill);
      else c.fill();
    }
    if (out) {
      if (primSmooth) {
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

  // Pixel-art line helper (2× supersampled AA strokes when SSAA is on, integer Bresenham when off)
  function pLine(c, x1, y1, x2, y2, col, lw = 1) {
    if (!isFinite(x1) || !isFinite(y1) || !isFinite(x2) || !isFinite(y2)) return;
    if (!primSmooth && c.denseD > 1) {
      const D = c.denseD; c.denseD = 1; c.save(); c.scale(1 / D, 1 / D);
      try { pLine(c, x1 * D, y1 * D, x2 * D, y2 * D, col, lw > 1.25 ? Math.max(2, Math.round(lw * D * 0.6)) : 1); } finally { c.restore(); c.denseD = D; }
      return;
    }
    if (!primSmooth && lw <= 1.25) {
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
        if (e2 < dx)  { err += dx; iy1 += sy; }
      }
      return;
    }
    if (!primSmooth) {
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
        if (e2 < dx)  { err += dx; iy1 += sy; }
      }
      return;
    }
    const off = (primSmooth && lw <= 1.25) ? 0.5 : 0;
    c.strokeStyle = col;
    c.lineWidth = lw;
    c.lineCap = lw <= 1.25 ? 'round' : 'butt';
    c.beginPath();
    c.moveTo(x1 + off, y1 + off);
    c.lineTo(x2 + off, y2 + off);
    c.stroke();
  }

  function addRadialGlow(c, x, y, r, rgb, alpha) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, `rgba(${rgb},${alpha})`);
    g.addColorStop(0.5, `rgba(${rgb},${alpha * 0.35})`);
    g.addColorStop(1, `rgba(${rgb},0)`);
    c.fillStyle = g;
    c.beginPath();
    c.arc(x, y, r, 0, Math.PI * 2);
    c.fill();
  }

  // Blit a 2D RGB sprite grid onto a canvas with optional horizontal flip & top rim light
  function blitNative(ctx, S, ox, oy, fl, warmRim = false) {
    ox = Math.round(ox); oy = Math.round(oy);
    const H2 = S.length, W2 = S[0].length;
    for (let y = 0; y < H2; y++) {
      for (let x = 0; x < W2; x++) {
        const sx = fl ? W2 - 1 - x : x;
        const c = S[y][sx];
        if (!c) continue;
        let r = c[0], g = c[1], b = c[2];
        if (warmRim && y > 0 && S[y - 1][sx] === OLC && c !== OLC && c !== EYC) {
          r = Math.min(255, r + 14);
          g = Math.min(255, g + 10);
        }
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(ox + x, oy + y, 1, 1);
      }
    }
  }

  // Original 6-tone scalloped Japanese Maple (Momiji) / Cherry Blossom (Sakura) Tree
  const TREE_CACHE = {};
  function drawJapaneseTree(c, cx, cy, size, variant) {
    const key = `${seasonMode}:${size}:${variant}:${primSmooth ? 1 : 0}`;
    if (!TREE_CACHE[key]) {
      const isMomiji = seasonMode === 'momiji';
      const palettes = isMomiji
        ? [
            ['#481b28', '#8c2824', '#c94322', '#eb7b28', '#f8b93a', '#ffe678'],
            ['#421626', '#7a1f28', '#b82b24', '#e04f2a', '#f5893b', '#ffc964'],
            ['#4f2426', '#9e4c22', '#db7d24', '#f2b134', '#ffdc4e', '#fff49c']
          ]
        : [
            ['#5e2c44', '#9e4f70', '#d87fa2', '#f2acc6', '#ffd6e6', '#fff2f7'],
            ['#522a40', '#8c4466', '#cc7096', '#ec9fbb', '#fccce0', '#fff0f6'],
            ['#1b3d2c', '#295c3e', '#3c804e', '#58a85e', '#86cc74', '#c2ec92']
          ];
      const pal = palettes[variant % palettes.length];
      const r = size;
      const th = Math.round(r * 0.90);
      const pad = Math.ceil(r * 1.45) + 8;
      const cw = pad * 2, ch = Math.ceil(th + r * 1.7) + 18;
      const ax = pad, ay = ch - 10;

      const off = document.createElement('canvas');
      off.width = cw; off.height = ch;
      const g = off.getContext('2d');
      g.imageSmoothingEnabled = false;

      g.fillStyle = 'rgba(38,18,32,0.34)';
      g.fillRect(ax - r + 3, ay + 1, r * 2 - 6, 5);
      g.fillRect(ax - r + 7, ay + 5, r * 2 - 14, 3);

      const tw = Math.max(6, Math.round(r * 0.34));
      const tx = ax - (tw >> 1);
      pRect(g, tx, ay - th, tw, th + 2, '#6c493e', '#2e1b24');
      pRect(g, tx - 3, ay - 3, tw + 6, 4, '#5e3d34', '#2e1b24');
      g.fillStyle = '#926756'; g.fillRect(tx + 1, ay - th + 1, Math.max(2, tw >> 2), th);
      g.fillStyle = '#4a2f28'; g.fillRect(tx + tw - 2, ay - th + 1, 2, th + 1);
      g.fillStyle = '#b49e8a';
      for (let by = ay - th + 4; by < ay - 3; by += 5) {
        g.fillRect(tx + 1 + (by % Math.max(2, tw - 3)), by, 2, 1);
      }

      const lobes = [
        [0, -th - r * 0.56, r * 0.94],
        [-r * 0.56, -th - r * 0.14, r * 0.72],
        [r * 0.56, -th - r * 0.10, r * 0.68],
        [-r * 0.25, -th - r * 0.95, r * 0.62],
        [r * 0.28, -th - r * 0.88, r * 0.58],
        [0, -th - r * 0.10, r * 0.58]
      ];
      g.fillStyle = '#2e1b24';
      lobes.forEach(([dx, dy, rad]) => {
        for (let py = -Math.ceil(rad) - 1; py <= Math.ceil(rad) + 1; py++) {
          for (let px = -Math.ceil(rad) - 1; px <= Math.ceil(rad) + 1; px++) {
            const ang = Math.atan2(py, px);
            const sc = rad + 1.1 + Math.sin(ang * 7 + variant) * 0.85;
            if (px * px + py * py <= sc * sc) g.fillRect(Math.round(ax + dx + px), Math.round(ay + dy + py), 1, 1);
          }
        }
      });
      lobes.forEach(([dx, dy, rad]) => {
        for (let py = -Math.ceil(rad) - 1; py <= Math.ceil(rad) + 1; py++) {
          for (let px = -Math.ceil(rad) - 1; px <= Math.ceil(rad) + 1; px++) {
            const ang = Math.atan2(py, px);
            const sc = rad + Math.sin(ang * 7 + variant) * 0.8;
            if (px * px + py * py > sc * sc) continue;
            const gx = Math.round(ax + dx + px), gy = Math.round(ay + dy + py);
            const cluster = (hash2(gx >> 1, gy >> 1) - 0.5) * 0.36;
            const dth = (bayer(gx, gy) - 0.5) * 0.22;
            const v = 0.52 - ((py / rad) * 0.44 + (px / rad) * 0.22) + cluster + dth;
            const idx = Math.max(0, Math.min(pal.length - 1, Math.floor(v * pal.length)));
            g.fillStyle = pal[idx];
            g.fillRect(gx, gy, 1, 1);
          }
        }
      });
      TREE_CACHE[key] = { off, ax, ay };
    }
    const entry = TREE_CACHE[key];
    c.drawImage(entry.off, Math.round(cx - entry.ax), Math.round(cy - entry.ay));
  }

  // One small leaf: a pointed rhombus from base (bx,by) to tip (tx,ty), `w` px wide, with a light midrib highlight.
  function pLeaf(c, bx, by, tx, ty, w, fill, hi, out) {
    const dx = tx - bx, dy = ty - by, len = Math.hypot(dx, dy) || 1, k = (w / 2) / len;
    const mx = bx + dx * 0.45, my = by + dy * 0.45, nx = -dy * k, ny = dx * k;
    const r = Math.round;
    pPoly(c, [[r(bx), r(by)], [r(mx + nx), r(my + ny)], [r(tx), r(ty)], [r(mx - nx), r(my - ny)]], fill, out);
    if (hi) pLine(c, r(bx + dx * 0.3), r(by + dy * 0.3), r(bx + dx * 0.72), r(by + dy * 0.72), hi, 1);
  }

  // Species-specific plant art for the Roji planters. (x, by) is the soil centre; y grows upward (negative offsets).
  // stage 1 = healthy foliage, stage 2 = in flower/fruit. Upper parts take the idle sway.
  function drawPlantArt(c, x, by, sp, stage, sway) {
    const OL = '#16261c';
    const leaf = rgbCss(sp.leaf), hi = rgbCss(sp.leafHi), acc = rgbCss(sp.accent);
    const dk = rgbCss(sp.leaf.map(v => Math.round(v * 0.72)));
    const X = (dx, dy) => x + dx + (dy < -8 ? sway : 0);
    const L = (b, t, w, fill = leaf, h = hi) => pLeaf(c, X(b[0], b[1]), by + b[1], X(t[0], t[1]), by + t[1], w, fill, h, OL);
    const S = (a, b, col, lw = 1) => pLine(c, X(a[0], a[1]), by + a[1], X(b[0], b[1]), by + b[1], col, lw);
    const dot = (dx, dy, col) => { c.fillStyle = col; c.fillRect(X(dx, dy), by + dy, 1, 1); };

    if (sp.id === 'coffee') {
      // Coffea arabica: upright woody stem, glossy dark paired leaves in tiers, red cherries in the leaf axils
      S([0, 0], [0, -13], '#5a3d26');
      L([0, -1], [-7, -3], 4, dk); L([0, -1], [7, -3], 4, dk);
      L([0, -4], [-6, -8], 4); L([0, -4], [6, -8], 4);
      L([0, -7], [-5, -12], 4); L([0, -7], [5, -12], 4);
      L([0, -10], [-3, -16], 3); L([0, -10], [3, -16], 3);
      L([0, -11], [0, -17], 3, hi, '#d8f2d2');
      if (stage >= 2) {
        [[-4, -6], [3, -7], [-2, -11], [2, -3]].forEach(([dx, dy]) => {
          const px = X(dx, dy), py = by + dy;
          pRect(c, px, py, 2, 2, acc, '#3a1018');
          c.fillStyle = '#ff8a8a'; c.fillRect(px, py, 1, 1);
        });
        dot(-1, -14, '#fff6ee'); dot(0, -15, '#fff6ee'); dot(1, -14, '#fff6ee'); dot(0, -13, '#f4e2a0');
      }
    } else if (sp.id === 'lavender') {
      // Lavandula: clump of narrow grey-green blades, tall wiry stems topped with purple flower spikes
      pOval(c, x, by - 2, 5, 2.4, dk, OL);
      [[-6, -9], [-4, -12], [-2, -13], [0, -14], [2, -13], [4, -12], [6, -9]].forEach(([tx, ty], k) => {
        S([(k - 3) * 0.7, -2], [tx, ty], k % 2 ? hi : leaf);
      });
      if (stage >= 2) {
        [[-7, -15], [-3, -18], [1, -20], [5, -17], [8, -13]].forEach(([tx, ty], k) => {
          S([(k - 2) * 0.9, -3], [tx, ty + 6], hi);              // bare stem, then the flower spike above it
          for (let r = 0; r < 6; r++) {
            const py = by + ty + r, px = X(tx, ty + r);
            c.fillStyle = r === 0 ? '#d7bdf7' : r % 2 ? acc : '#7a46b8';
            c.fillRect(px - (r % 2 ? 0 : 1), py, 2, 1);
          }
        });
      }
    } else if (sp.id === 'matcha') {
      // Camellia sinensis: dense dome of serrated bright leaves; in flower: pale new-growth tips and a white blossom
      pOval(c, x, by - 5, 7, 5, dk, OL);
      [[-7, -5], [-6, -9], [-3, -12], [0, -13], [3, -12], [6, -9], [7, -5], [-4, -6], [4, -6], [0, -8]].forEach(([tx, ty], k) => {
        const bx = tx * 0.25, byy = -3 + (k > 6 ? -1 : 0);
        L([bx, byy], [tx, ty], 4, k % 2 ? leaf : '#2a8a52', hi);
      });
      if (stage >= 2) {
        L([0, -12], [-4, -17], 3, acc, '#e8ffc8'); L([0, -12], [4, -17], 3, acc, '#e8ffc8'); L([0, -12], [0, -19], 3, acc, '#e8ffc8');
        const fx = 4, fy = -10;                              // white blossom with a yellow centre
        [[0, -1], [-1, 0], [1, 0], [0, 1]].forEach(([ox, oy]) => dot(fx + ox, fy + oy, '#fffaf0'));
        dot(fx, fy, '#f2c230');
      }
    } else {
      // Mentha: three upright stems, staggered pairs of pointed serrated leaves; in flower: pale whorled heads at the tips
      [[-5, -11, [-3, -6, -9]], [0, -15, [-4, -7, -10, -13]], [5, -11, [-3, -6, -9]]].forEach(([sx0, ty, hs]) => {
        S([sx0, 0], [sx0, ty], '#2f7a60');
        hs.forEach((h, k) => {
          L([sx0, h], [sx0 - 4, h - 2], 3, k % 2 ? leaf : hi, hi);
          L([sx0, h], [sx0 + 4, h - 2], 3, k % 2 ? hi : leaf, hi);
        });
        L([sx0, ty + 1], [sx0, ty - 3], 3, hi, '#d8f4ec');
        if (stage >= 2) {
          pOval(c, X(sx0, ty - 5), by + ty - 5, 2.2, 1.8, '#f4eefc', '#8f7cb4');
          dot(sx0 - 1, ty - 6, '#ffffff'); dot(sx0 + 1, ty - 4, '#c9b8ec');
        }
      });
    }
  }

  // Ceramic Roji planter. empty → dark raked soil + stone marker (no foliage);
  // unloaded model → healthy Bushy plant; loaded / hot model → Blooming plant + emerald ring.
  function drawGardenPlanter(c, x, y, slot, isHover, isWatering, frameTick) {
    x = Math.round(x); y = Math.round(y);
    c.fillStyle = 'rgba(34,18,28,0.36)';
    c.fillRect(x - 8, y - 1, 16, 4);

    if (slot.loaded) {
      c.strokeStyle = '#6ee788';
      c.lineWidth = 1;
      c.beginPath();
      c.ellipse(x, y + 1, 10.5, 5, 0, 0, Math.PI * 2);
      c.stroke();
    }
    if (isHover) {
      c.strokeStyle = '#ffe066';
      c.lineWidth = 1;
      c.beginPath();
      c.ellipse(x, y + 1, 12.5, 6, 0, 0, Math.PI * 2);
      c.stroke();
    }

    const potBase = slot.empty ? '#5e4a3c' : slot.loaded ? '#386e56' : '#324d6e';
    const potHi   = slot.empty ? '#8a6e58' : slot.loaded ? '#5ea484' : '#5e84b0';
    const potRim  = slot.empty ? '#74594a' : slot.loaded ? '#4a886c' : '#406288';
    pPoly(c, [[x - 6, y - 8], [x + 6, y - 8], [x + 5, y], [x - 5, y]], potBase, '#22151e');
    c.fillStyle = potHi; c.fillRect(x - 4, y - 7, 2, 6);
    c.fillStyle = 'rgba(255,255,255,0.22)'; c.fillRect(x - 4, y - 7, 1, 4);
    pRect(c, x - 7, y - 10, 14, 3, potRim, '#22151e');

    if (slot.empty) {
      // Dark raked soil: two faint rake furrows and a tiny stone marker
      c.fillStyle = '#241711'; c.fillRect(x - 5, y - 9, 10, 2);
      c.fillStyle = '#3b2a1d';
      c.fillRect(x - 4, y - 9, 8, 1);
      c.fillStyle = '#17100c';
      c.fillRect(x - 4, y - 8, 3, 1); c.fillRect(x + 1, y - 8, 3, 1);
      pOval(c, x + 2, y - 10, 2.2, 1.5, '#a09a8e', '#3a3632');
      c.fillStyle = '#d4cfc2'; c.fillRect(x + 1, y - 11, 1, 1);
      return;
    }

    c.fillStyle = '#4c3222'; c.fillRect(x - 5, y - 9, 10, 2);
    c.fillStyle = '#6c4932'; c.fillRect(x - 3, y - 9, 3, 1);

    const sp = SPECIES[slot.species];
    const sway = Math.round(Math.sin(frameTick * 0.14 + slot.slotIndex) * 0.6);
    drawPlantArt(c, x, y - 10, sp, slot.stage, sway);
    if (slot.stage >= 2) {
      const pulse = 0.5 + 0.5 * Math.sin(frameTick * 0.35 + slot.slotIndex * 1.7);
      addRadialGlow(c, x + sway, y - 18, 11, sp.accent.join(','), 0.10 + 0.08 * pulse);
    }

    if (isWatering) {
      // Watering-can arc: falling drops + sparkles over the plant
      for (let k = 0; k < 4; k++) {
        const dy = (frameTick * 1.4 + k * 5) % 14;
        c.fillStyle = k % 2 ? '#a8dcff' : '#e2f6ff';
        c.fillRect(x - 6 + k * 2 + sway, Math.round(y - 26 + dy), 1, 2);
      }
      const sp2 = Math.floor(frameTick / 2) % 3;
      c.fillStyle = '#fff6b0';
      c.fillRect(x - 7 + sp2 * 6, y - 22 - sp2, 1, 1);
      c.fillRect(x + 6 - sp2 * 4, y - 20 + sp2, 1, 1);
    }
  }

  function drawShrub(c, sx, sy, w, h, hasBlossom) {
    sx = Math.round(sx); sy = Math.round(sy);
    c.fillStyle = 'rgba(34,18,28,0.3)';
    c.fillRect(sx - (w >> 1) + 1, sy, w, 3);
    pOval(c, sx, sy - Math.round(h * 0.44), w * 0.54, h * 0.54, '#244e2b', '#1c2c20');
    pOval(c, sx, sy - Math.round(h * 0.48), w * 0.46, h * 0.46, '#336b37', null);
    pOval(c, sx - 1, sy - Math.round(h * 0.58), w * 0.36, h * 0.34, '#4e9148', null);
    pOval(c, sx - 2, sy - Math.round(h * 0.68), w * 0.22, h * 0.20, '#78be5c', null);
    c.fillStyle = '#9cd876';
    c.fillRect(sx - 3, sy - Math.round(h * 0.78), 2, 1);
    if (hasBlossom) {
      const col = seasonMode === 'sakura' ? '#ffc4dc' : '#e85a40';
      const hi = seasonMode === 'sakura' ? '#fff0f6' : '#ffad76';
      [[sx - 3, sy - 6],[sx + 2, sy - 5],[sx, sy - 9],[sx - 1, sy - 4]].forEach(([bx, by]) => {
        c.fillStyle = col; c.fillRect(bx, by, 2, 2);
        c.fillStyle = hi; c.fillRect(bx, by, 1, 1);
      });
    }
  }

  function drawChochin(c, x, y, glowOn) {
    x = Math.round(x); y = Math.round(y);
    if (glowOn) addRadialGlow(c, x, y, 24, '255,156,74', 0.28);
    pLine(c, x, y - 7, x, y - 4, '#2e1b24', 1);
    pOval(c, x, y, 3.8, 4.8, '#d43828', '#2a161c');
    c.fillStyle = glowOn ? '#ffe08a' : '#f2d0aa';
    c.fillRect(x - 3, y - 1, 6, 2);
    if (glowOn) { c.fillStyle = '#fff8cf'; c.fillRect(x - 1, y - 1, 2, 2); }
    c.fillStyle = '#9e221c';
    c.fillRect(x - 2, y - 2, 4, 1);
    c.fillRect(x - 2, y + 2, 4, 1);
    c.fillStyle = '#26161c';
    c.fillRect(x - 2, y - 5, 4, 1);
    c.fillRect(x - 2, y + 4, 4, 1);
  }

  function drawCampfire(c, x, y, tick, glowOn) {
    x = Math.round(x); y = Math.round(y);
    if (glowOn) addRadialGlow(c, x, y - 2, 42, '255,168,66', 0.30);
    c.fillStyle = 'rgba(30,16,18,0.38)';
    c.fillRect(x - 9, y - 1, 18, 6);
    const ring = [[-7,0],[-5,2],[-1,3],[3,3],[6,1],[7,-1],[4,-3],[0,-3],[-4,-3],[-6,-1]];
    ring.forEach(([ox, oy], idx) => {
      pRect(c, x + ox - 1, y + oy - 1, 3, 2, idx % 2 ? '#848078' : '#706c66', '#2a1c20');
      c.fillStyle = '#bab6ae'; c.fillRect(x + ox - 1, y + oy - 1, 1, 1);
    });
    pOval(c, x, y, 4.5, 2.2, '#3a221c', null);
    c.fillStyle = '#e86824'; c.fillRect(x - 2, y - 1, 4, 2);
    pLine(c, x - 4, y + 1, x + 4, y - 1, '#583220', 2);
    pLine(c, x - 3, y - 2, x + 4, y + 1, '#442416', 2);
    const fl = Math.sin(tick * 0.45) * 1.5;
    const fl2 = Math.cos(tick * 0.62) * 1.3;
    pPoly(c, [[x - 4, y], [x - 1, y - 9 - fl], [x + 3, y - 1]], '#d63e22', null);
    pPoly(c, [[x - 2, y], [x + 1, y - 12 - fl2], [x + 4, y - 1]], '#f58824', null);
    c.fillStyle = '#ffe878'; c.fillRect(x - 1, Math.round(y - 5 - Math.abs(fl) * 0.5), 3, 4);
    c.fillStyle = '#fff9d8'; c.fillRect(x, Math.round(y - 3 - Math.abs(fl) * 0.3), 1, 2);
    const s1 = (tick * 1.2) % 18;
    const s2 = (tick * 1.5 + 9) % 18;
    c.fillStyle = '#ffd662';
    c.fillRect(x + Math.round(Math.sin(tick * 0.2) * 3), Math.round(y - 11 - s1), 1, 1);
    c.fillRect(x + Math.round(Math.cos(tick * 0.25) * 4), Math.round(y - 10 - s2), 1, 1);
  }

  function makeParticles(seed) {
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

  function drawDriftingLeaves(ctx, timeSec) {
    const isM = seasonMode === 'momiji';
    const cols = isM ? ['#d84324', '#f28c28', '#ffcf48', '#b42b24'] : ['#ffd4e4', '#f5a8c6', '#ffeaf2'];
    leavesFx.forEach((p, idx) => {
      const px = (p.x + timeSec * 14 * p.sp + Math.sin(timeSec * 1.8 + p.ph) * 9) % W;
      const py = (p.y + timeSec * 11 * p.sp) % H;
      ctx.fillStyle = cols[idx % cols.length];
      ctx.fillRect(Math.round(px), Math.round(py), idx % 3 === 0 ? 2 : 1, idx % 2 === 0 ? 2 : 1);
    });
  }

  function drawWorkFx(ctx, cx, cy, tick) {
    if (!busy) return;
    if (target === 1 || target === 2 || target === 9 || target === 10 || target === 11) {
      for (let k = 0; k < 3; k++) {
        const sy = cy - 26 - ((tick * 1.6 + k * 7) % 18);
        const sx = cx + Math.round(Math.sin(tick * 0.22 + k * 2) * 5);
        ctx.fillStyle = (target === 2 || target === 11) ? '#b6f08c' : '#fff8e8';
        ctx.fillRect(sx, Math.round(sy), 2, 2);
      }
    } else if (target === 3 || target === 5 || target >= 12) {
      const off = Math.round(Math.sin(tick * 0.3) * 2);
      ctx.fillStyle = target === 5 ? '#7fe2be' : '#ffe878';
      ctx.fillRect(cx + 12, cy - 22 + off, 3, 1);
      ctx.fillRect(cx + 13, cy - 23 + off, 1, 3);
    }
  }

  // Tiny crisp pixel speech bubble for ongoing mini-cat chats
  function drawChatBubble(ctx, bx, by, accentHex, mode, tick, highlighted) {
    const x = Math.round(bx - 6);
    const y = Math.round(by - 8);
    const w = 13, h = 8;
    const bob = highlighted ? Math.round(Math.sin(tick * 0.25)) : 0;
    const oy = y + bob;

    if (highlighted) {
      ctx.fillStyle = 'rgba(255,240,170,0.52)';
      ctx.fillRect(x - 2, oy - 2, w + 4, h + 4);
    }

    ctx.fillStyle = highlighted ? accentHex : '#2e1b24';
    ctx.fillRect(x, oy - 1, w, h + 2);
    ctx.fillRect(x - 1, oy, w + 2, h);
    ctx.fillStyle = '#fffaf0';
    ctx.fillRect(x, oy, w, h);

    ctx.fillStyle = highlighted ? accentHex : '#2e1b24';
    ctx.fillRect(x + 5, oy + h + 1, 3, 1);
    ctx.fillRect(x + 6, oy + h + 2, 1, 1);
    ctx.fillStyle = '#fffaf0';
    ctx.fillRect(x + 6, oy + h, 1, 1);

    ctx.fillStyle = accentHex;
    ctx.fillRect(x + 1, oy + 1, 2, 1);

    if (mode === 'dots') {
      const active = Math.floor(tick / 4) % 3;
      for (let k = 0; k < 3; k++) {
        ctx.fillStyle = k === active ? accentHex : '#8a7262';
        const dy = k === active ? -1 : 0;
        ctx.fillRect(x + 3 + k * 3, oy + 4 + dy, 2, 2);
      }
    } else if (mode === 'reply') {
      ctx.fillStyle = '#6c564a';
      ctx.fillRect(x + 3, oy + 3, 7, 1);
      ctx.fillStyle = accentHex;
      ctx.fillRect(x + 3, oy + 5, 5, 1);
    } else {
      ctx.fillStyle = '#f2be44';
      ctx.fillRect(x + 6, oy + 2, 1, 4);
      ctx.fillRect(x + 4, oy + 3, 5, 1);
      ctx.fillStyle = accentHex;
      ctx.fillRect(x + 6, oy + 3, 1, 2);
    }
  }

  // Compact amber branching bubble drawn above the barista cat for hidden decision nodes
  function drawDecisionBubble(ctx, bx, by, tick) {
    const x = Math.round(bx - 7);
    const y = Math.round(by - 9 + Math.round(Math.sin(tick * 0.35)));
    const w = 15, h = 9;
    ctx.fillStyle = 'rgba(255,204,92,0.45)';
    ctx.fillRect(x - 2, y - 2, w + 4, h + 4);
    ctx.fillStyle = '#c4721c';
    ctx.fillRect(x, y - 1, w, h + 2);
    ctx.fillRect(x - 1, y, w + 2, h);
    ctx.fillStyle = '#fff6df';
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = '#c4721c';
    ctx.fillRect(x + 6, y + h + 1, 3, 1);
    ctx.fillRect(x + 7, y + h + 2, 1, 1);
    ctx.fillStyle = '#fff6df';
    ctx.fillRect(x + 7, y + h, 1, 1);
    // Tiny pixel split-arrow glyph
    ctx.fillStyle = '#9c4c14';
    ctx.fillRect(x + 3, y + 4, 4, 1);
    ctx.fillRect(x + 7, y + 2, 1, 5);
    ctx.fillRect(x + 8, y + 2, 4, 1);
    ctx.fillRect(x + 8, y + 6, 4, 1);
    ctx.fillStyle = '#e89024';
    ctx.fillRect(x + 11, y + 1, 1, 3);
    ctx.fillRect(x + 11, y + 5, 1, 3);
  }

  // Subtle marching dotted quadratic curve linking related ongoing chats & decision loop-backs
  function drawChatLinkArc(ctx, x1, y1, x2, y2, ctrlX, ctrlY, colorHex, tick, highlighted) {
    ctx.save();
    ctx.globalAlpha = highlighted ? 0.94 : 0.50;
    const steps = 28;
    const shift = (tick * 0.08) % 1;
    for (let s = 0; s < steps; s++) {
      const u = (s + shift) / steps;
      if (u > 1) continue;
      const inv = 1 - u;
      const px = inv * inv * x1 + 2 * inv * u * ctrlX + u * u * x2;
      const py = inv * inv * y1 + 2 * inv * u * ctrlY + u * u * y2;
      if (s % 2 === 0) {
        ctx.fillStyle = '#2e1b24';
        ctx.fillRect(Math.round(px) - 1, Math.round(py) - 1, highlighted ? 4 : 3, highlighted ? 4 : 3);
        ctx.fillStyle = colorHex;
        ctx.fillRect(Math.round(px), Math.round(py), highlighted ? 2 : 1, highlighted ? 2 : 1);
      }
    }
    ctx.restore();
  }

  // =========================================================================
  // 4. SCENE A — 2.75D ISOMETRIC KISSATEN (ALL 16 STATIONS + CHATTING CATS)
  // =========================================================================
  function createIsoPixelScene(cv) {
    const dispCtx = cv.getContext('2d');
    dispCtx.imageSmoothingEnabled = false;
    let ctx = dispCtx;

    // Offscreen supersampling render buffer (sized per frame: W·outScale·ssaaScale, resolved to W·outScale)
    const ssCanvas = document.createElement('canvas');
    ssCanvas.width = W * 2;
    ssCanvas.height = H * 2;
    const ssCtx = ssCanvas.getContext('2d');

    const TX = 16, TY = 8, OX = 148, OY = 84;
    const toIso = (i, j, z = 0) => (primDensity > 1
      ? [Math.round((OX + (i - j) * TX) * primDensity) / primDensity, Math.round((OY + (i + j) * TY - z) * primDensity) / primDensity]
      : [Math.round(OX + (i - j) * TX), Math.round(OY + (i + j) * TY - z)]);
    const fromIso = (x, y) => {
      const dx = (x - OX) / TX;
      const dy = (y - OY) / TY;
      return [(dx + dy) * 0.5, (dy - dx) * 0.5];
    };

    // Garden focal coordinates & uniform-width koi creek
    const TZ = 14;
    const CAMPFIRE_POS = [14.1, 8.2];
    const BENCH_POS    = [12.3, 9.8];
    const TORO_POS     = [15.4, 4.0];
    const YUKIMI_POS   = [14.3, 0.2];
    const FOUNTAIN_POS = [14.2, 1.5];
    const BRIDGE_J     = 2.2;
    const RIVER_HALF   = 0.88;

    const streamI = j => 15.1 + 0.34 * j + 1.15 * Math.sin(j * 0.42 + 0.7);
    const streamSlope = j => 0.34 + 1.15 * 0.42 * Math.cos(j * 0.42 + 0.7);
    function streamInfo(wi, wj) {
      let j = wj;
      for (let k = 0; k < 2; k++) {
        const fi = streamI(j) - wi;
        const df = streamSlope(j);
        j -= (fi * df + (j - wj)) / (df * df + 1);
      }
      return { d: Math.hypot(wi - streamI(j), wj - j), j };
    }
    const bridgeCenterI = streamI(BRIDGE_J);
    const isUnderBridge = (wi, wj) => Math.abs(wj - BRIDGE_J) < 0.62 && Math.abs(wi - bridgeCenterI) < 1.38;

    const WH = 36;
    const WALL_END_I = 10.5;

    // 9 customer-only seats. Array index == seatIndex in every callback / getState payload:
    // 0-1 Table A, 2-3 Tatami Salon, 4-5 Table B, 6-7 Outdoor Mōsen Bench, 8 Window Table.
    const SEATS = [
      { id: 'a1', table: 'tblA',  i: 7.05,  j: 10.50, z: 5, dir:  1, phase: 0,   seat: 'chair', cushion: '#b64c3e' },
      { id: 'a2', table: 'tblA',  i: 9.35,  j: 10.50, z: 5, dir: -1, phase: 110, seat: 'chair', cushion: '#b64c3e' },
      { id: 't1', table: 'tblT',  i: 6.10,  j: 5.80,  z: 1, dir:  1, phase: 55,  seat: 'none' },
      { id: 't2', table: 'tblT',  i: 8.25,  j: 5.80,  z: 1, dir: -1, phase: 165, seat: 'none' },
      { id: 'b1', table: 'tblB',  i: 6.70,  j: 13.40, z: 5, dir:  1, phase: 30,  seat: 'chair', cushion: '#527c5e' },
      { id: 'b2', table: 'tblB',  i: 8.90,  j: 13.40, z: 5, dir: -1, phase: 140, seat: 'chair', cushion: '#527c5e' },
      { id: 'o1', table: 'bench', i: 12.30, j: 9.30,  z: 6, dir: -1, phase: 80,  seat: 'none' },
      { id: 'o2', table: 'bench', i: 12.30, j: 10.28, z: 6, dir:  1, phase: 190, seat: 'none' },
      { id: 'w1', table: 'tblW',  i: -2.75, j: 3.30,  z: 5, dir:  1, phase: 20,  seat: 'chair', cushion: '#7a6094' }
    ];
    // Click targets for tables / bench → the seats they own (first occupied seat is reported).
    const TABLE_HITS = [
      { id: 'tblA',  i: 8.20,  j: 10.50, seats: [0, 1], r: 15 },
      { id: 'tblT',  i: 7.20,  j: 6.65,  seats: [2, 3], r: 15 },
      { id: 'tblB',  i: 7.80,  j: 13.40, seats: [4, 5], r: 15 },
      { id: 'bench', i: 12.30, j: 9.80,  seats: [6, 7], r: 14 },
      { id: 'tblW',  i: -1.90, j: 3.30,  seats: [8],    r: 15 }
    ];

    // Calm staggered chat schedule: at most one idle speaker at a time, rotating over occupied seats
    const CHAT_ROTATION = [0, 3, 4, 8, 1, 6, 2, 5, 7];
    const CHAT_SLOT_TICKS = 320;  // ~5.3s between individual turns at 60fps
    const CHAT_SPEAK_TICKS = 96;  // ~1.6s bubble display, followed by ~3.7s quiet pause
    const CHAT_LEAD_IN = 30;      // brief 0.5s calm gap before each turn starts

    const seatIndexOf = (uuid) => seatByIndex.findIndex(sc => sc && sc.runUuid === uuid);

    // Seat index whose quiet speaking turn is active (-1 = nobody). A running active chat always "speaks".
    function computeSpeaker() {
      if (activeRunUuid && activeIsRunning()) {
        const k = seatIndexOf(activeRunUuid);
        if (k >= 0) return k;
      }
      const order = CHAT_ROTATION.filter(k => seatByIndex[k]);
      if (!order.length) return -1;
      const cyclePos = t % (CHAT_SLOT_TICKS * order.length);
      const slotIdx = Math.floor(cyclePos / CHAT_SLOT_TICKS);
      const slotPos = cyclePos % CHAT_SLOT_TICKS;
      return (slotPos >= CHAT_LEAD_IN && slotPos < CHAT_LEAD_IN + CHAT_SPEAK_TICKS) ? order[slotIdx] : -1;
    }

    // Selected chat + the seated chats directly linked to it
    function computeHighlighted() {
      const hs = new Set();
      if (!selectedRunUuid || seatIndexOf(selectedRunUuid) < 0) return hs;
      hs.add(selectedRunUuid);
      linkPairs.forEach(([a, b]) => {
        if (a === selectedRunUuid) hs.add(b);
        if (b === selectedRunUuid) hs.add(a);
      });
      return hs;
    }

    // Customer-only wooden kissaten café tables (separated from pipeline stations)
    const CAFE_TABLES = [
      { id: 'tblA', i: 8.20,  j: 10.50, variant: 0 },
      { id: 'tblB', i: 7.80,  j: 13.40, variant: 1 },
      { id: 'tblW', i: -1.90, j: 3.30,  variant: 2 }
    ];

    let bgCanvas = document.createElement('canvas');
    bgCanvas.width = W * 2; bgCanvas.height = H * 2;
    let bakedSeason = null;
    let bakedSS = 0;
    const bgResolved = document.createElement('canvas');   // 'bg' mode: background pre-resolved to W·outScale × H·outScale
    bgResolved.width = W; bgResolved.height = H;
    let bgResolvedOk = false;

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
      const amt = (1 - ssaaSoftness) * SHARPEN_MAX;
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
      target.imageSmoothingQuality = ssaaScale > 2 ? 'high' : 'low';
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
    const effD = () => (ssaaMode === 'pixel' ? Math.min(density, outScale) : 1);       // dense grid only when the output can show it
    const bgScale = () => (ssaaMode === 'off' ? outScale : ssaaMode === 'pixel' ? effD() : outScale * ssaaScale);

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
      const so = styleOutline, sl = styleLight, sg = styleGrade;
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
      const D = effD(), SW = W * D, SH = H * D, R = Math.max(1, Math.round(ow / SW)), leg = 0.5 * pixelEdge;   // R = expansion of the (dense) frame
      const src = pxCtx.getImageData(0, 0, SW, SH).data;
      let s32 = new Uint32Array(src.buffer, src.byteOffset, SW * SH);
      if (styleOutline > 0 || styleLight > 0 || styleGrade > 0) s32 = stylePass(s32, SW, SH);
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

      const amt = (1 - ssaaSoftness) * SHARPEN_MAX;           // optional unsharp pass, same as the other AA modes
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

    // Scene-A-only nature helpers
    const ISO_TREE_CACHE = {};
    function drawIsoTree(c, cx, cy, size, variant) {
      const v = ((variant | 0) % 3 + 3) % 3;
      const key = `${seasonMode}:${size}:${v}:${primSmooth ? 1 : 0}`;
      let cached = ISO_TREE_CACHE[key];
      if (!cached) {
        const isMomiji = seasonMode === 'momiji';
        const palettes = isMomiji
          ? [
              ['#481b28', '#8c2824', '#c94322', '#eb7b28', '#f8b93a', '#ffe678'],
              ['#421626', '#7a1f28', '#b82b24', '#e04f2a', '#f5893b', '#ffc964'],
              ['#4f2426', '#9e4c22', '#db7d24', '#f2b134', '#ffdc4e', '#fff49c']
            ]
          : [
              ['#5e2c44', '#9e4f70', '#d87fa2', '#f2acc6', '#ffd6e6', '#fff2f7'],
              ['#522a40', '#8c4466', '#cc7096', '#ec9fbb', '#fccce0', '#fff0f6'],
              ['#1e342c', '#2d5240', '#3f7354', '#5c9a68', '#86c484', '#bae8ad']
            ];
        const pal = palettes[v];
        const ax = Math.ceil(size * 1.18) + 3;
        const ay = Math.ceil(size * 1.02) + 3;
        const botPad = Math.ceil(size * 1.28) + 4;
        const off = document.createElement('canvas');
        off.width = ax * 2;
        off.height = ay + botPad;
        const tc = off.getContext('2d');
        tc.imageSmoothingEnabled = false;

        const trunkTop = Math.round(ay + size * 0.14);
        const trunkBot = Math.round(ay + size * 1.02);
        const halfBase = Math.max(2, Math.round(size * 0.15));

        tc.fillStyle = 'rgba(32,18,28,0.28)';
        tc.beginPath();
        tc.ellipse(ax + 1, trunkBot + 1, Math.round(size * 0.72), Math.max(3, Math.round(size * 0.22)), 0, 0, Math.PI * 2);
        tc.fill();

        for (let py = trunkTop; py <= trunkBot; py++) {
          const u = clamp((py - trunkTop) / Math.max(1, trunkBot - trunkTop), 0, 1);
          const sway = Math.round(Math.sin(u * Math.PI * 0.9 + v) * (size * 0.05));
          const flare = u > 0.72 ? (u - 0.72) / 0.28 : 0;
          const hw = Math.max(2, Math.round(size * 0.095 + u * size * 0.045 + flare * halfBase * 0.75));
          const tx = ax + sway;
          tc.fillStyle = '#2e1b24'; tc.fillRect(tx - hw - 1, py, hw * 2 + 2, 1);
          tc.fillStyle = '#5a3a2d'; tc.fillRect(tx - hw, py, hw * 2, 1);
          tc.fillStyle = '#805742'; tc.fillRect(tx - hw, py, Math.max(1, Math.floor(hw * 0.65)), 1);
          tc.fillStyle = '#3d251d'; tc.fillRect(tx + Math.max(0, hw - Math.max(1, Math.floor(hw * 0.55))), py, Math.max(1, Math.floor(hw * 0.55)), 1);
        }
        pLine(tc, ax - 1, trunkTop + 4, ax - Math.round(size * 0.36), trunkTop - Math.round(size * 0.12), '#3d251d', 2);
        pLine(tc, ax + 1, trunkTop + 3, ax + Math.round(size * 0.34), trunkTop - Math.round(size * 0.14), '#3d251d', 2);

        const jOff = (v - 1) * 0.06;
        const lobes = [
          { ox:  0.00 + jOff, oy: -0.34, rx: 0.54, ry: 0.42 },
          { ox: -0.50,        oy: -0.06, rx: 0.46, ry: 0.36 },
          { ox:  0.50,        oy: -0.04, rx: 0.46, ry: 0.36 },
          { ox: -0.32,        oy: -0.42, rx: 0.40, ry: 0.32 },
          { ox:  0.32,        oy: -0.40, rx: 0.40, ry: 0.32 },
          { ox: -0.36,        oy:  0.18, rx: 0.42, ry: 0.30 },
          { ox:  0.36,        oy:  0.20, rx: 0.42, ry: 0.30 },
          { ox:  0.00,        oy:  0.08, rx: 0.56, ry: 0.38 }
        ].map((lb, li) => ({
          lx: ax + lb.ox * size, ly: ay + lb.oy * size,
          rx: Math.max(3, lb.rx * size), ry: Math.max(3, lb.ry * size),
          phase: v * 1.9 + li * 2.3
        }));

        const x0 = Math.floor(ax - size * 1.12), x1 = Math.ceil(ax + size * 1.12);
        const y0 = Math.floor(ay - size * 0.96), y1 = Math.ceil(ay + size * 0.62);
        const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
        const mask = new Uint8Array(bw * bh);
        const tones = new Uint8Array(bw * bh);

        for (let gy = 0; gy < bh; gy++) {
          const py = y0 + gy;
          for (let gx = 0; gx < bw; gx++) {
            const px = x0 + gx;
            let bestDist = 99, bnx = 0, bny = 0;
            for (let li = 0; li < lobes.length; li++) {
              const lb = lobes[li];
              const nx = (px - lb.lx) / lb.rx, ny = (py - lb.ly) / lb.ry;
              const ang = Math.atan2(ny, nx);
              const scallop = 0.08 * Math.sin(ang * 7 + lb.phase) + 0.04 * (hash2(px >> 1, py >> 1) - 0.5);
              const dist = Math.hypot(nx, ny) + scallop;
              if (dist < bestDist) { bestDist = dist; bnx = nx; bny = ny; }
            }
            if (bestDist <= 1.0) {
              const id = gy * bw + gx;
              mask[id] = 1;
              const gLight = 0.58 - ((px - ax) / size) * 0.24 - ((py - ay) / size) * 0.34;
              const lLight = (-bnx * 0.20 - bny * 0.30) + (0.20 - bestDist * 0.16);
              const leafNoise = (hash2(px >> 1, py >> 1) - 0.5) * 0.18;
              const dith = (bayer(px, py) - 0.5) * 0.22;
              const tVal = gLight + lLight * 0.65 + leafNoise + dith;
              tones[id] = tVal < 0.22 ? 1 : tVal < 0.42 ? 2 : tVal < 0.62 ? 3 : tVal < 0.80 ? 4 : 5;
            }
          }
        }
        for (let gy = 0; gy < bh; gy++) {
          const py = y0 + gy;
          for (let gx = 0; gx < bw; gx++) {
            const px = x0 + gx, id = gy * bw + gx;
            if (!mask[id]) continue;
            const isEdge = gx === 0 || gx === bw - 1 || gy === 0 || gy === bh - 1 ||
              !mask[id - 1] || !mask[id + 1] || !mask[id - bw] || !mask[id + bw];
            tc.fillStyle = isEdge ? pal[0] : pal[tones[id]];
            tc.fillRect(px, py, 1, 1);
          }
        }
        cached = { cv: off, ax, ay };
        ISO_TREE_CACHE[key] = cached;
      }
      c.drawImage(cached.cv, Math.round(cx) - cached.ax, Math.round(cy) - cached.ay);
    }

    function drawIsoBamboo(c, bx, by, stalks = 4) {
      const gap = 6, half = (stalks - 1) * 0.5;
      const culms = Array.from({ length: stalks }, (_, i) => {
        const seed = Math.round(bx) * 13 + Math.round(by) * 7 + i * 31;
        return {
          i,
          sx: Math.round(bx + (i - half) * gap),
          sy: Math.round(by + Math.round((hash2(seed, 11) - 0.5) * 4)),
          h: 26 + Math.floor(hash2(seed, 17) * 14),
          lean: i === 0 ? -1 : i === stalks - 1 ? 1 : 0,
          nodeStep: 7 + (i % 3),
          nodeOff: 4 + (i % 3),
          bright: i % 2 === 0
        };
      }).sort((a, b) => a.sy - b.sy);

      c.fillStyle = 'rgba(32,20,26,0.26)';
      c.fillRect(Math.round(bx - half * gap - 4), Math.round(by), Math.round(stalks * gap + 4), 3);

      culms.forEach(s => {
        const col = s.bright ? '#669650' : '#4f7a3f';
        const hi  = s.bright ? '#9fce7e' : '#80b368';
        const topY = s.sy - s.h;
        for (let py = s.sy; py >= topY; py--) {
          const u = (s.sy - py) / s.h;
          const cx = s.sx + (u > 0.55 ? s.lean : 0);
          c.fillStyle = '#24301f'; c.fillRect(cx - 2, py, 1, 1); c.fillRect(cx + 1, py, 1, 1);
          c.fillStyle = hi; c.fillRect(cx - 1, py, 1, 1);
          c.fillStyle = col; c.fillRect(cx, py, 1, 1);
        }
        const tx = s.sx + s.lean;
        c.fillStyle = '#24301f'; c.fillRect(tx - 1, topY - 1, 2, 1);
        for (let ny = s.sy - s.nodeOff; ny > topY + 2; ny -= s.nodeStep) {
          const u = (s.sy - ny) / s.h;
          const cx = s.sx + (u > 0.55 ? s.lean : 0);
          c.fillStyle = '#2e4727'; c.fillRect(cx - 1, ny, 2, 1);
          c.fillStyle = '#c4e69e'; c.fillRect(cx - 1, ny + 1, 2, 1);
        }
      });

      const drawLeafSpray = (ax, ay, side, len) => {
        c.fillStyle = '#263820';
        for (let k = 0; k < len; k++) c.fillRect(ax + side * k, ay - (k >= 2 ? 1 : 0) + 1, 1, 1);
        for (let k = 0; k < len; k++) {
          c.fillStyle = k < 2 ? '#a6db84' : k < len - 1 ? '#70aa58' : '#4a7a3a';
          c.fillRect(ax + side * k, ay - (k >= 2 ? 1 : 0), 1, 1);
        }
        const len2 = Math.max(3, len - 1);
        for (let k = 1; k < len2; k++) {
          c.fillStyle = k < 2 ? '#7cb562' : '#4a7a3a';
          c.fillRect(ax + side * k, ay + 1 + (k >= 3 ? 1 : 0), 1, 1);
        }
      };
      culms.forEach(s => {
        const topY = s.sy - s.h, tx = s.sx + s.lean, dirX = s.i % 2 === 0 ? 1 : -1;
        drawLeafSpray(tx + (dirX > 0 ? 1 : -2), topY + 2, dirX, 5);
        drawLeafSpray(tx + (dirX > 0 ? -2 : 1), topY + 6, -dirX, 4);
        if (s.h >= 31) drawLeafSpray(s.sx + (dirX > 0 ? 1 : -2), topY + 13, dirX, 4);
      });
    }

    function drawIsoAzalea(c, sx, sy, variant = 0) {
      sx = Math.round(sx); sy = Math.round(sy);
      const isMomiji = seasonMode === 'momiji';
      const cols = isMomiji
        ? ['#5c1e28', '#992e2b', '#d9582c', '#f59c42']
        : (variant % 2 === 0
            ? ['#214a32', '#337044', '#509e5a', '#f7b2cc']
            : ['#1e4530', '#2d6640', '#488c52', '#ffe6f0']);
      c.fillStyle = 'rgba(32,18,28,0.30)';
      c.fillRect(sx - 9, sy + 2, 18, 4);
      pOval(c, sx, sy, 9, 6, cols[0], '#2e1b24');
      pOval(c, sx - 3, sy - 2, 6, 4, cols[1], null);
      pOval(c, sx + 3, sy - 1, 5, 3, cols[1], null);
      pOval(c, sx - 2, sy - 3, 4, 2.5, cols[2], null);
      c.fillStyle = cols[3];
      c.fillRect(sx - 5, sy - 4, 2, 2);
      c.fillRect(sx + 1, sy - 3, 2, 2);
      c.fillRect(sx + 4, sy - 1, 2, 1);
      c.fillRect(sx - 1, sy, 2, 1);
    }

    function drawIsoMushroom(c, mx, my) {
      mx = Math.round(mx); my = Math.round(my);
      c.fillStyle = '#2e1b24';
      c.fillRect(mx - 3, my - 4, 7, 4); c.fillRect(mx - 1, my, 3, 3);
      c.fillStyle = '#d93a32'; c.fillRect(mx - 2, my - 3, 5, 2);
      c.fillStyle = '#f2624b'; c.fillRect(mx - 1, my - 4, 3, 1);
      c.fillStyle = '#fff6e6';
      c.fillRect(mx - 1, my - 3, 1, 1); c.fillRect(mx + 1, my - 2, 1, 1); c.fillRect(mx, my, 1, 2);
    }

    // Ground contact shadow ellipse helper
    function cOvalShadow(c, cx, cy, rx, ry) {
      pOval(c, Math.round(cx), Math.round(cy), rx, ry, 'rgba(38,18,32,0.28)', null);
    }

    // Extruded axis-aligned isometric box (heights z0, hz in tile-height units * TZ)
    function isoBox(c, i0, j0, wi, wj, hz, colTop, colSide, colFront, z0 = 0, out = '#2e1b24') {
      const i1 = i0 + wi, j1 = j0 + wj;
      const zb = z0 * TZ, zt = (z0 + hz) * TZ;
      // Front face (facing bottom-left, j = j1)
      pPoly(c, [toIso(i0, j1, zb), toIso(i1, j1, zb), toIso(i1, j1, zt), toIso(i0, j1, zt)], colFront, out);
      // Right-side face (facing bottom-right, i = i1)
      pPoly(c, [toIso(i1, j0, zb), toIso(i1, j1, zb), toIso(i1, j1, zt), toIso(i1, j0, zt)], colSide, out);
      // Top face (z = zt)
      pPoly(c, [toIso(i0, j0, zt), toIso(i1, j0, zt), toIso(i1, j1, zt), toIso(i0, j1, zt)], colTop, out);
      if (styleSurface > 0 && !primSmooth && out) {
        // Material bevel: lit rim along the top face's two front edges, a bright front corner edge, shaded feet.
        const k = styleSurface, hpx = zt - zb;
        const [a0, a1] = toIso(i0, j1, zt), [b0, b1] = toIso(i1, j1, zt), [d0, d1] = toIso(i1, j0, zt);
        pLine(c, a0 + 2, a1 - 1, b0 - 1, b1 - 1, surfShade(colTop, 0.34 * k), 1);
        pLine(c, b0 - 1, b1 - 1, d0 - 2, d1, surfShade(colTop, 0.22 * k), 1);
        if (Math.abs(hpx) >= 5) {
          const [e0, e1] = toIso(i0, j1, zb), [f0, f1] = toIso(i1, j1, zb), [g0, g1] = toIso(i1, j0, zb);
          pLine(c, a0 + 1, a1 + 2, e0 + 1, e1 - 1, surfShade(colFront, 0.20 * k), 1);        // lit left edge of the front face
          pLine(c, b0 + 1, b1 + 2, f0 + 1, f1 - 1, surfShade(colSide, 0.16 * k), 1);         // lit corner edge of the side face
          pLine(c, e0 + 2, e1 - 1, f0 - 1, f1 - 1, surfShade(colFront, -0.30 * k), 1);       // shaded base, front face
          pLine(c, f0 + 1, f1 - 1, g0 - 2, g1 - 1, surfShade(colSide, -0.30 * k), 1);        // shaded base, side face
        }
      }
    }

    // Woven bamboo fence (takegaki) framing the karesansui rock garden
    function drawIsoTakegaki(c, i0, j0, i1, j1, h = 1.35) {
      const hz = h * TZ;
      const b0 = toIso(i0, j0, 0), b1 = toIso(i1, j1, 0);
      const t0 = toIso(i0, j0, hz), t1 = toIso(i1, j1, hz);
      pPoly(c, [b0, b1, t1, t0], '#7a8a52', '#26301f');
      const len = Math.hypot(i1 - i0, j1 - j0);
      const steps = Math.max(4, Math.round(len * 4.5));
      for (let s = 1; s < steps; s++) {
        const u = s / steps;
        const ii = lerp(i0, i1, u), jj = lerp(j0, j1, u);
        pLine(c, ...toIso(ii, jj, 1), ...toIso(ii, jj, hz - 1), s % 2 === 0 ? '#5c6e3b' : '#94a664', 1);
      }
      [0.28, 0.72].forEach(zf => {
        const z = hz * zf;
        pLine(c, ...toIso(i0, j0, z), ...toIso(i1, j1, z), '#4c5e32', 2);
        for (let s = 1; s < steps; s += 2) {
          const u = s / steps;
          const [kx, ky] = toIso(lerp(i0, i1, u), lerp(j0, j1, u), z);
          c.fillStyle = '#261a16';
          c.fillRect(kx, ky, 1, 2);
        }
      });
      pLine(c, t0[0], t0[1], t1[0], t1[1], '#8fa662', 2);
      pLine(c, b0[0], b0[1], t0[0], t0[1], '#58402a', 2);
      pLine(c, b1[0], b1[1], t1[0], t1[1], '#58402a', 2);
    }

    // Low snow-viewing stone lantern (yukimi-dōrō)
    function drawIsoYukimi(c, x, y, glowOn) {
      x = Math.round(x); y = Math.round(y);
      cOvalShadow(c, x, y + 1, 7, 3.2);
      pLine(c, x - 4, y + 1, x - 2, y - 5, '#787470', 2);
      pLine(c, x + 4, y + 1, x + 2, y - 5, '#686460', 2);
      pLine(c, x, y + 2, x, y - 4, '#5e5a56', 1);
      pRect(c, x - 3, y - 10, 6, 5, '#8a8680', '#2e1b24');
      c.fillStyle = glowOn ? '#ffe68c' : '#4a4644';
      c.fillRect(x - 1, y - 9, 2, 3);
      pPoly(c, [[x - 8, y - 10], [x + 8, y - 10], [x + 4, y - 14], [x - 4, y - 14]], '#9c9892', '#2e1b24');
      pLine(c, x - 4, y - 14, x + 4, y - 14, '#c4c0b8', 1);
      pRect(c, x - 1, y - 16, 2, 2, '#b0aca4', '#2e1b24');
    }

    // Standing granite garden lantern (tōrō)
    function drawIsoToro(c, x, y, glowOn) {
      x = Math.round(x); y = Math.round(y);
      cOvalShadow(c, x, y + 1, 6.5, 3);
      pOval(c, x, y, 5, 2.4, '#7a7672', '#2e1b24');
      pRect(c, x - 2, y - 11, 4, 11, '#8c8882', '#2e1b24');
      c.fillStyle = '#aba7a0'; c.fillRect(x - 1, y - 10, 1, 9);
      pRect(c, x - 4, y - 13, 8, 2, '#9a9690', '#2e1b24');
      pRect(c, x - 3, y - 18, 6, 5, '#7c7874', '#2e1b24');
      c.fillStyle = glowOn ? '#ffea92' : '#423e3c';
      c.fillRect(x - 1, y - 17, 2, 3);
      pPoly(c, [[x - 6, y - 18], [x + 6, y - 18], [x + 3, y - 22], [x - 3, y - 22]], '#9e9a94', '#2e1b24');
      pLine(c, x - 3, y - 22, x + 3, y - 22, '#c8c4bc', 1);
      pRect(c, x - 1, y - 24, 2, 2, '#b2aea6', '#2e1b24');
    }

    // Animated miniature koi fish swimming along the curved creek
    function drawIsoKoi(c, x, y, angle, variant, timeSec) {
      x = Math.round(x); y = Math.round(y);
      const bodies = ['#e86234', '#f8f2e4', '#f2b838'];
      const spots  = ['#fffaf0', '#d83828', '#2a2224'];
      const body = bodies[variant % bodies.length];
      const spot = spots[variant % spots.length];
      const sway = Math.sin(timeSec * 6.5 + variant * 2.1) * 0.35;
      const dx = Math.cos(angle), dy = Math.sin(angle);
      const tx = Math.cos(angle + Math.PI + sway), ty = Math.sin(angle + Math.PI + sway);
      c.fillStyle = 'rgba(18,40,52,0.34)';
      c.fillRect(x - 1, y + 1, 3, 2);
      c.fillStyle = spot;
      c.fillRect(Math.round(x + tx * 4), Math.round(y + ty * 4), 2, 1);
      c.fillStyle = body;
      c.fillRect(Math.round(x + tx * 2), Math.round(y + ty * 2), 2, 2);
      c.fillRect(x - 1, y - 1, 2, 2);
      c.fillRect(Math.round(x + dx * 2), Math.round(y + dy * 2), 2, 2);
      c.fillStyle = spot;
      c.fillRect(x, y, 1, 1);
    }

    // Outdoor tea-house bench draped with crimson mōsen felt cloth (customer seating #2B)
    function drawIsoMosenBench(c, i, j) {
      const [sx, sy] = toIso(i, j, 0);
      cOvalShadow(c, sx, sy + 2, 13, 6.2);
      [[-0.24, -0.62], [0.24, -0.62], [-0.24, 0.62], [0.24, 0.62]].forEach(([oi, oj]) => {
        const b = toIso(i + oi, j + oj, 0);
        const top = toIso(i + oi, j + oj, 5.2);
        pLine(c, b[0], b[1], top[0], top[1], '#4c2c18', 2);
      });
      isoBox(c, i - 0.34, j - 0.80, 0.68, 1.60, 1.0 / TZ, '#9e683e', '#56341c', '#744828', 4.6 / TZ, '#2e1b24');
      pPoly(c, [
        toIso(i - 0.32, j - 0.78, 5.8), toIso(i + 0.32, j - 0.78, 5.8),
        toIso(i + 0.32, j + 0.78, 5.8), toIso(i - 0.32, j + 0.78, 5.8)
      ], '#c8342a', '#421412');
      pPoly(c, [
        toIso(i + 0.32, j - 0.78, 3.8), toIso(i + 0.32, j + 0.78, 3.8),
        toIso(i + 0.32, j + 0.78, 5.8), toIso(i + 0.32, j - 0.78, 5.8)
      ], '#9c221c', '#361010');
      pPoly(c, [
        toIso(i - 0.32, j + 0.78, 3.8), toIso(i + 0.32, j + 0.78, 3.8),
        toIso(i + 0.32, j + 0.78, 5.8), toIso(i - 0.32, j + 0.78, 5.8)
      ], '#b22c24', '#361010');
      pLine(c, ...toIso(i - 0.24, j - 0.72, 5.9), ...toIso(i - 0.24, j + 0.72, 5.9), '#e8584a', 1);
      const [tx, ty] = toIso(i, j - 0.02, 6.2);
      pRect(c, tx - 3, ty - 2, 6, 3, '#52341e', '#26140c');
      c.fillStyle = '#f6eedc'; c.fillRect(tx - 2, ty - 2, 1, 2); c.fillRect(tx + 1, ty - 2, 1, 2);
    }

    // Reusable cedar workbench for custom freeform steps (scroll basket & colored step tabs)
    function drawCustomWorkbench(c, i, j, isActive, tick, glowOn) {
      const [sx, sy] = toIso(i, j, 0);
      cOvalShadow(c, sx, sy + 2, 14, 5.8);
      if (isActive) {
        c.strokeStyle = '#52d0a6';
        c.lineWidth = 1;
        c.beginPath();
        c.ellipse(sx, sy + 1, 16, 6.8, 0, 0, Math.PI * 2);
        c.stroke();
      }
      [[-0.46, -0.32], [0.46, -0.32], [-0.46, 0.32], [0.46, 0.32]].forEach(([oi, oj]) => {
        const b = toIso(i + oi, j + oj, 0);
        const top = toIso(i + oi, j + oj, 8.8);
        pLine(c, b[0], b[1], top[0], top[1], '#462a18', 2);
      });
      const [bkx, bky] = toIso(i - 0.38, j + 0.36, 0);
      pRect(c, bkx - 3, bky - 6, 6, 6, '#9c6e3c', '#2e1b14');
      c.fillStyle = '#f2e8d2'; c.fillRect(bkx - 2, bky - 9, 2, 4); c.fillRect(bkx + 1, bky - 8, 2, 3);
      c.fillStyle = '#52b896'; c.fillRect(bkx - 2, bky - 7, 2, 1);

      isoBox(c, i - 0.50, j - 0.36, 1.00, 0.72, 2.0 / TZ, '#8a5c38', '#4c2e19', '#6b4225', 7.0 / TZ, '#26140c');
      isoBox(c, i - 0.54, j - 0.40, 1.08, 0.80, 1.1 / TZ, '#c99864', '#58341c', '#7c4e2e', 9.0 / TZ, '#2e1b24');

      pPoly(c, [
        toIso(i - 0.36, j - 0.24, 10.2), toIso(i + 0.28, j - 0.24, 10.2),
        toIso(i + 0.28, j + 0.24, 10.2), toIso(i - 0.36, j + 0.24, 10.2)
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

    // Compact lacquer dispatch / pickup stand (finalize.py)
    function drawPickupStand(c, i, j, isActive) {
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
    function drawChessTable(c, i, j, isActive) {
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

    // Ambient glowing fireflies drifting over the koi stream and garden moss
    const isoFireflies = Array.from({ length: 12 }, (_, k) => ({
      i: 12.2 + hash2(k * 5, 31) * 5.6,
      j: -0.6 + hash2(k * 11, 47) * 10.2,
      ph: hash2(k * 3, 59) * Math.PI * 2
    }));

    // Cedar viewing & optical inspection console with all 4 legs, shelf & lightbox (vision.py)
    function drawShojiConsole(c, i, j, isActive, glowOn) {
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
    function drawDraftingDesk(c, i, j, isActive, glowOn) {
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
    function drawEspressoBar(c, isActive, tick, glowOn) {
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
    function drawTastingCorner(c, i, j, isActive) {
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
    function drawGatekeeperPodium(c, i, j, isActive) {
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
    function drawCriticsPodium(c, i, j, isActive, tick = 0, glowOn = false) {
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
    function drawKitchenHearth(c, isActive, tick = 0, glowOn = false) {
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

    // Verification desk with checklist, stamps & glowing pass orb (validator.py)
    function drawValidatorDesk(c, i, j, isActive, tick, glowOn) {
      const [sx, sy] = toIso(i, j, 0);
      cOvalShadow(c, sx, sy + 2, 12, 5);
      if (isActive) {
        c.strokeStyle = '#6ee788';
        c.lineWidth = 1;
        c.beginPath();
        c.ellipse(sx, sy + 1, 14, 6, 0, 0, Math.PI * 2);
        c.stroke();
      }
      pPoly(c, [
        toIso(i - 0.42, j + 0.30, 0), toIso(i + 0.42, j + 0.30, 0),
        toIso(i + 0.42, j + 0.30, 9), toIso(i - 0.42, j + 0.30, 9)
      ], '#523422', '#26140c');
      pPoly(c, [
        toIso(i - 0.44, j - 0.30, 9), toIso(i + 0.44, j - 0.30, 9),
        toIso(i + 0.44, j + 0.30, 9), toIso(i - 0.44, j + 0.30, 9)
      ], '#b48a5c', '#2e1b24');
      // Checklist sheet with emerald checks
      const [cx, cy] = toIso(i - 0.14, j + 0.04, 9.6);
      pRect(c, cx - 3, cy - 2, 6, 4, '#fffaf0', '#4c3e32');
      c.fillStyle = '#3c9e58'; c.fillRect(cx - 2, cy - 1, 1, 1); c.fillRect(cx - 2, cy + 1, 1, 1);
      c.fillStyle = '#6e5e50'; c.fillRect(cx, cy - 1, 2, 1); c.fillRect(cx, cy + 1, 2, 1);
      // Red/green ink stamp pads + glass pass orb
      const [ox, oy] = toIso(i + 0.24, j - 0.08, 10.2);
      pOval(c, ox, oy - 2, 2.6, 2.4, isActive ? '#6ee788' : '#7ec296', '#22482c');
      if (isActive && glowOn) addRadialGlow(c, ox, oy - 2, 16 + Math.sin(tick * 0.2) * 2, '110,231,136', 0.34);
    }

    // Compact tinkering bench with tools & task arm lamp (bugfixer.py)
    function drawBugfixBench(c, i, j, isActive, glowOn) {
      const [sx, sy] = toIso(i, j, 0);
      cOvalShadow(c, sx, sy + 2, 13, 5.4);
      if (isActive) {
        c.strokeStyle = '#ffaa54';
        c.lineWidth = 1;
        c.beginPath();
        c.ellipse(sx, sy + 1, 15, 6.4, 0, 0, Math.PI * 2);
        c.stroke();
      }
      [[-0.46, -0.28], [0.46, -0.28], [-0.46, 0.28], [0.46, 0.28]].forEach(([oi, oj]) => {
        const b = toIso(i + oi, j + oj, 0);
        const top = toIso(i + oi, j + oj, 8.5);
        pLine(c, b[0], b[1], top[0], top[1], '#3c2e28', 2);
      });
      pPoly(c, [
        toIso(i - 0.50, j + 0.32, 7.5), toIso(i + 0.50, j + 0.32, 7.5),
        toIso(i + 0.50, j + 0.32, 9.8), toIso(i - 0.50, j + 0.32, 9.8)
      ], '#5c463a', '#241a18');
      pPoly(c, [
        toIso(i - 0.52, j - 0.32, 9.8), toIso(i + 0.52, j - 0.32, 9.8),
        toIso(i + 0.52, j + 0.32, 9.8), toIso(i - 0.52, j + 0.32, 9.8)
      ], '#9c7856', '#2e1b24');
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

    // Isometric bentwood kissaten café chair + velvet seat cushion
    // Lighten (f>0, toward warm cream) or darken (f<0, toward violet-brown) a #rrggbb colour.
    function shadeHex(hex, f) {
      const n = parseInt(hex.slice(1), 16);
      let r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
      const [tr, tg, tb] = f > 0 ? [255, 232, 190] : [40, 20, 44];
      const k = Math.abs(f);
      r = Math.round(r + (tr - r) * k); g = Math.round(g + (tg - g) * k); b = Math.round(b + (tb - b) * k);
      return '#' + ((1 << 24) | (r << 16) | (g << 8) | b).toString(16).slice(1);
    }

    // Café chair: turned legs with stretchers, thick seat edge, piped cushion, and (dir>0) a spindle back with a crest rail.
    function drawIsoChair(c, i, j, facingDir, cushionHex, isHighlighted) {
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
    function drawIsoChairFrontLip(c, i, j) {
      pLine(c, ...toIso(i + 0.28, j - 0.26, 5), ...toIso(i + 0.28, j - 0.26, 9), '#5a351e', 2);
      pLine(c, ...toIso(i + 0.28, j + 0.26, 5), ...toIso(i + 0.28, j + 0.26, 9), '#5a351e', 2);
      pLine(c, ...toIso(i + 0.28, j - 0.26, 5.5), ...toIso(i + 0.28, j - 0.26, 8.5), '#8a5a34', 1);
      pLine(c, ...toIso(i + 0.28, j + 0.26, 5.5), ...toIso(i + 0.28, j + 0.26, 8.5), '#8a5a34', 1);
      pLine(c, ...toIso(i + 0.28, j - 0.28, 8.5), ...toIso(i + 0.28, j + 0.28, 8.5), '#7c4c2c', 2);
      pLine(c, ...toIso(i + 0.28, j - 0.24, 9.2), ...toIso(i + 0.28, j + 0.24, 9.2), '#b88252', 1);
    }

    // Café table: three visible turned legs, a thick shaded apron, and a grained top with a lit bevel.
    function drawIsoCafeTable(c, i, j, variant, highlighted, accentHex, tick) {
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

    function drawIsoShishiOdoshi(c, i, j, sec) {
      const [x, y] = toIso(i, j, 0);
      pOval(c, x, y, 7.5, 4.2, '#737073', '#2e1b24');
      pOval(c, x, y - 1, 5.2, 2.5, '#4d7f94', null);
      const rp = (sec * 0.85) % 1;
      c.strokeStyle = `rgba(215,245,255,${(1 - rp).toFixed(2)})`;
      c.lineWidth = 1;
      c.beginPath();
      c.ellipse(x, y - 1, 1.4 + rp * 3.4, 0.7 + rp * 1.7, 0, 0, Math.PI * 2);
      c.stroke();
      pLine(c, x + 7, y - 1, x + 7, y - 13, '#6c8c50', 2);
      pLine(c, x + 9, y, x + 9, y - 12, '#506e3b', 2);
      const tilt = (sec % 3.6) > 3.1 ? 3 : 0;
      pLine(c, x + 2, y - 7 - tilt, x + 12, y - 10 + tilt, '#8bb068', 2.5);
      if (tilt === 0) pLine(c, x + 2, y - 7, x, y - 2, '#9ce0f5', 1);
    }

    function drawIsoBridgeShadow(c) {
      const iC = bridgeCenterI, span = 1.44;
      pPoly(c, [
        toIso(iC - span, BRIDGE_J - 0.52, 0),
        toIso(iC + span, BRIDGE_J - 0.52, 0),
        toIso(iC + span + 0.16, BRIDGE_J + 0.78, 0),
        toIso(iC - span + 0.12, BRIDGE_J + 0.78, 0)
      ], 'rgba(18,30,42,0.28)', null);
      pPoly(c, [
        toIso(iC - span * 0.78, BRIDGE_J - 0.34, 0),
        toIso(iC + span * 0.78, BRIDGE_J - 0.34, 0),
        toIso(iC + span * 0.85, BRIDGE_J + 0.58, 0),
        toIso(iC - span * 0.72, BRIDGE_J + 0.58, 0)
      ], 'rgba(12,22,34,0.30)', null);
    }

    function drawIsoCampfire(c, i, j, sec) {
      const [x, y] = toIso(i, j, 0);
      pOval(c, x, y, 8.5, 4.5, '#4f322a', '#2e1b24');
      [[-8,-1],[8,-1],[-5,-4],[5,-4],[0,-5],[-5,3],[5,3],[0,4]].forEach(([dx, dy]) => {
        pRect(c, x + dx - 2, y + dy - 1, 4, 3, '#9c9392', '#2e1b24');
        c.fillStyle = '#cfc7c2'; c.fillRect(x + dx - 1, y + dy - 1, 2, 1);
      });
      c.fillStyle = '#663c24'; c.fillRect(x - 4, y - 1, 8, 2);
      const flick = Math.sin(sec * 13) * 1.5;
      pPoly(c, [[x - 4, y], [x + 4, y], [x + Math.cos(sec * 10), y - 9 - Math.abs(flick)]], '#e35e2b', null);
      pPoly(c, [[x - 2, y], [x + 2, y], [x + Math.sin(sec * 14), y - 6 - Math.abs(flick * 0.7)]], '#ffca4f', null);
      c.fillStyle = '#fff7cc';
      c.fillRect(x, Math.round(y - 3 - Math.abs(flick * 0.3)), 1, 2);
      const s1 = (sec * 16) % 14;
      const s2 = (sec * 21 + 7) % 14;
      c.fillStyle = '#ffd966';
      c.fillRect(Math.round(x + Math.sin(sec * 4) * 3), Math.round(y - 10 - s1), 1, 1);
      c.fillRect(Math.round(x + Math.cos(sec * 5) * 4), Math.round(y - 9 - s2), 1, 1);
    }

    // 2:1 isometric floor sampling (rounds fractional 2× sub-pixels so seams/trims anti-alias cleanly)
    function sampleFloorPixel(u, v) {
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

    // The baked background is smooth-primitive 2× whenever AA is on ('bg' or 'full'), regardless of how
    // the moving sprites are drawn afterwards.
    function bakeBackground() {
      const prev = primSmooth, prevD = primDensity;
      primSmooth = ssaaMode !== 'pixel' && bgScale() > 1;
      primDensity = effD();
      try { bakeBackgroundInner(); } finally { primSmooth = prev; primDensity = prevD; }
      bgResolvedOk = false;
    }

    function bakeBackgroundInner() {
      bakeCount++;
      const SS = bgScale();
      const bw = W * SS, bh = H * SS;
      if (bgCanvas.width !== bw || bgCanvas.height !== bh) {
        bgCanvas.width = bw;
        bgCanvas.height = bh;
      }
      bakedSeason = seasonMode;
      bakedSS = SS;
      const bc = bgCanvas.getContext('2d');
      bc.denseD = effD();
      bc.setTransform(1, 0, 0, 1, 0, 0);
      const img = bc.createImageData(bw, bh);
      const d = img.data;
      const isM = seasonMode === 'momiji';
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
          const idx = (y * bw + x) * 4;
          const dth = bayer(Math.floor(fx), Math.floor(fy)) - 0.5;
          let r, g, b;

          // Sub-pixel sample directly into the SS×SS background buffer (2× = 960×600)
          if (u <= 336 && v >= 0) {   // 336 (i=10.5) not 328: the deck step starts at i=10.5 raised 2px, so floor must reach under it or ground shows between
            const col = sampleFloorPixel(u, v);
            r = col[0]; g = col[1]; b = col[2];
          } else if (i >= 10.40 && i <= 12.65 && j >= -2.45 && j <= -0.58) {   // gravel runs under the takegaki base lines (j=-2.35, i=10.5) so no ground shows between
            const dRock = Math.hypot((i - 11.65) * 1.1, j + 1.40);
            const rake = dRock < 0.92 ? Math.sin(dRock * 30) : Math.sin((i + j * 0.15) * 26);
            const v = 212 + rake * 12 + dth * 7;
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
              const n1 = vNoise(i * 0.55, j * 0.55);
              const n2 = vNoise(i * 1.9 + 14.3, j * 1.9 - 7.1);
              const n3 = vNoise(i * 6.5 - 3.2, j * 6.5 + 11.4);
              const tv = n1 * 0.55 + n2 * 0.30 + n3 * 0.15 + dth * 0.14;

              const dCamp = Math.hypot(i - CAMPFIRE_POS[0], j - CAMPFIRE_POS[1]);
              const dPath = Math.abs(j - BRIDGE_J) * 1.25;
              const isDirt = dCamp < 1.3 + (n2 - 0.5) * 0.45 ||
                             (i > 11.0 && i < 14.8 && dPath < 0.62 + (n2 - 0.5) * 0.30);

              if (isDirt) {
                const dv = (n2 - 0.5) * 20 + dth * 8;
                r = dirtBase[0] + dv; g = dirtBase[1] + dv * 0.85; b = dirtBase[2] + dv * 0.65;
              } else if (tv < 0.38 || (sd < RIVER_HALF + 0.85 && n2 > 0.48)) {
                r = grassMoss[0] + n3 * 18; g = grassMoss[1] + n3 * 22; b = grassMoss[2] + n3 * 14;
              } else if (tv > 0.68) {
                r = grassSun[0] + n3 * 16; g = grassSun[1] + n3 * 16; b = grassSun[2] + n3 * 12;
              } else {
                r = grassBase[0] + n3 * 16; g = grassBase[1] + n3 * 18; b = grassBase[2] + n3 * 12;
              }

              const speck = hash2(Math.floor(i * 5.2), Math.floor(j * 5.2));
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
        pOval(bc, sx + 1, sy + 1, rx, ry * 0.72, 'rgba(60,55,48,0.22)', null);
        pOval(bc, sx, sy - 2, rx, ry, '#7a7878', '#2e1b24');
        pOval(bc, sx - 1, sy - 3, rx * 0.55, ry * 0.5, '#a8a4a2', null);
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
        pOval(bc, sx, sy + 1, rx, ry, 'rgba(30,22,18,0.18)', null);
        pOval(bc, sx, sy, rx, ry, '#9e9b95', '#3e3836');
        pOval(bc, sx - 1, sy - 1, rx * 0.58, ry * 0.48, '#c2beb5', null);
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
      pRect(bc, supBx - 3, supBy - 3, 6, 4, '#8d8882', '#2e1b24');
      pRect(bc, supTx - 2, supTy, 4, supBy - supTy - 1, '#5a3622', '#24140c');
      bc.fillStyle = '#825438';
      bc.fillRect(supTx - 1, supTy + 1, 1, supBy - supTy - 3);
      bc.fillStyle = '#3b2215';
      bc.fillRect(supTx + 1, supTy + 1, 1, supBy - supTy - 3);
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
        const pE = toIso(11.18, j + 0.58, 0);
        const pF = toIso(11.18, j, 0);
        pPoly(bc, [pB, pC, pE, pF], '#683f24', '#382012');
      }
      const [ksx, ksy] = toIso(11.45, 4.4, 0);
      pPoly(bc, [[ksx - 10, ksy - 3], [ksx + 6, ksy - 8], [ksx + 12, ksy - 2], [ksx - 4, ksy + 3]], '#a8a298', '#3c3430');
      bc.fillStyle = '#d4cec2'; bc.fillRect(ksx - 3, ksy - 4, 8, 2);

      drawBackWallAndRoof(bc);
      bc.restore();
    }

    function drawBackWallAndRoof(bc) {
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

    function drawLowWallSegment(c, j0, j1) {
      const iIn = 10.26, iOut = 10.52;
      const WHL = 13;
      const b0 = toIso(iOut, j0, 0), b1 = toIso(iOut, j1, 0);
      const t1 = toIso(iOut, j1, WHL), t0 = toIso(iOut, j0, WHL);
      pPoly(c, [b0, b1, toIso(iOut, j1, 3), toIso(iOut, j0, 3)], '#8e8880', '#2d2424');
      pPoly(c, [toIso(iOut, j0, 3), toIso(iOut, j1, 3), toIso(iOut, j1, 8), toIso(iOut, j0, 8)], '#3f4452', '#231c24');
      const jm = (j0 + j1) * 0.5;
      pLine(c, ...toIso(iOut, jm, 3), ...toIso(iOut, j1, 5.5), '#ede8dc', 1);
      pLine(c, ...toIso(iOut, j1, 5.5), ...toIso(iOut, jm, 8), '#ede8dc', 1);
      pLine(c, ...toIso(iOut, jm, 8), ...toIso(iOut, j0, 5.5), '#ede8dc', 1);
      pLine(c, ...toIso(iOut, j0, 5.5), ...toIso(iOut, jm, 3), '#ede8dc', 1);
      pPoly(c, [toIso(iOut, j0, 8), toIso(iOut, j1, 8), t1, t0], '#efe4cf', '#2d2424');
      pPoly(c, [t0, t1, toIso(iIn, j1, WHL), toIso(iIn, j0, WHL)], '#4e5364', '#222430');
      pLine(c, b0[0], b0[1], t0[0], t0[1], '#422a1b', 1.5);
    }

    function drawTaikoBridge(c) {
      const iC = bridgeCenterI;
      const span = 1.48, halfD = 0.58, archH = 0.58;
      const segs = 12;
      const arch = u => Math.sin(u * Math.PI) * archH;

      for (let s = 0; s < segs; s++) {
        const u0 = s / segs, u1 = (s + 1) / segs;
        const i0 = iC - span + u0 * span * 2, i1 = iC - span + u1 * span * 2;
        const a = toIso(i0, BRIDGE_J - halfD, (arch(u0) + 0.55) * TZ);
        const b = toIso(i1, BRIDGE_J - halfD, (arch(u1) + 0.55) * TZ);
        pLine(c, a[0], a[1], b[0], b[1], '#b83c2d', 2.5);
        if (s % 3 === 0) {
          const p0 = toIso(i0, BRIDGE_J - halfD, arch(u0) * TZ);
          pLine(c, p0[0], p0[1], a[0], a[1], '#8c281f', 2);
          pRect(c, a[0] - 1, a[1] - 2, 3, 2, '#f0c459', '#381e1c');
        }
      }
      for (let s = 0; s < segs; s++) {
        const u0 = s / segs, u1 = (s + 1) / segs;
        const i0 = iC - span + u0 * span * 2, i1 = iC - span + u1 * span * 2;
        const z0 = (arch(u0) + 0.08) * TZ, z1 = (arch(u1) + 0.08) * TZ;
        pPoly(c, [
          toIso(i0, BRIDGE_J - halfD, z0), toIso(i1, BRIDGE_J - halfD, z1),
          toIso(i1, BRIDGE_J + halfD, z1), toIso(i0, BRIDGE_J + halfD, z0)
        ], s % 2 === 0 ? '#c9935f' : '#ba8452', '#5e3c28');
        pPoly(c, [
          toIso(i0, BRIDGE_J + halfD, z0 - 0.14 * TZ), toIso(i1, BRIDGE_J + halfD, z1 - 0.14 * TZ),
          toIso(i1, BRIDGE_J + halfD, z1), toIso(i0, BRIDGE_J + halfD, z0)
        ], '#9e3326', '#301414');
      }
      for (let s = 0; s <= segs; s++) {
        const u = s / segs;
        const i = iC - span + u * span * 2;
        const z = (arch(u) + 0.08) * TZ;
        if (s % 3 === 0 || s === segs) {
          const b = toIso(i, BRIDGE_J + halfD, z);
          const top = toIso(i, BRIDGE_J + halfD, z + 0.48 * TZ);
          pLine(c, b[0], b[1], top[0], top[1], '#b83c2d', 2);
          pRect(c, top[0] - 1, top[1] - 2, 3, 2, '#f2cc68', '#381e1c');
        }
      }
      for (let s = 0; s < segs; s++) {
        const u0 = s / segs, u1 = (s + 1) / segs;
        const i0 = iC - span + u0 * span * 2, i1 = iC - span + u1 * span * 2;
        const a = toIso(i0, BRIDGE_J + halfD, (arch(u0) + 0.56) * TZ);
        const b = toIso(i1, BRIDGE_J + halfD, (arch(u1) + 0.56) * TZ);
        pLine(c, a[0], a[1], b[0], b[1], '#d14a38', 2.5);
      }
    }

    function drawFrame(glowOn) {
      const SS = bgScale();                                                   // background bake resolution
      const dispScale = outScale;                                             // visible canvas = W·outScale
      const pixel = ssaaMode === 'pixel';                                     // 1× pixel-art frame, expanded afterwards
      const D = effD();                                                       // pixel-mode grid density (1 | 2)
      const frameSS = pixel ? D : ssaaMode === 'full' ? outScale * ssaaScale : outScale;  // moving-sprite render resolution
      const useSS = !pixel && frameSS > dispScale;                            // render big, then resolve down
      const styled = styleOutline > 0 || styleLight > 0 || styleGrade > 0;
      const pixelExpand = pixel && (dispScale > 1 || styled);                 // render 1×, then style + edge-aware expand
      if (cv.width !== W * dispScale) {
        cv.width = W * dispScale; cv.height = H * dispScale;
        cv.style.imageRendering = dispScale > 1 ? 'auto' : 'pixelated';       // dense canvas: let the browser scale smoothly
        bgResolved.width = W * dispScale; bgResolved.height = H * dispScale;
        bgResolvedOk = false;
      }
      if (useSS && ssCanvas.width !== W * frameSS) { ssCanvas.width = W * frameSS; ssCanvas.height = H * frameSS; }
      if (bakedSeason !== seasonMode || bakedSS !== SS) bakeBackground();
      if (ssaaMode === 'bg' && !bgResolvedOk) { resolveInto(bgResolved.getContext('2d'), bgCanvas, W * dispScale, H * dispScale); bgResolvedOk = true; }
      primSmooth = !pixel && frameSS > 1;
      primDensity = pixel ? D : 1;
      if (pixelExpand && (pxCanvas.width !== W * D || pxCanvas.height !== H * D)) { pxCanvas.width = W * D; pxCanvas.height = H * D; pxCtx.imageSmoothingEnabled = false; }
      const timeSec = t / 60;
      const showLinks = chatLinksOn;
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
      ctx.drawImage(ssaaMode === 'bg' ? bgResolved : bgCanvas, 0, 0, W, H);

      // Subtle floor highlight ellipse under the currently active non-garden station
      if (target !== 4 && STOPS[target] && STOPS[target].anchor) {
        const [ax, ay] = toIso(STOPS[target].anchor[0], STOPS[target].anchor[1], 0);
        const pulse = 0.55 + 0.35 * Math.sin(timeSec * 5.0);
        ctx.save();
        ctx.strokeStyle = target === 5
          ? `rgba(82,208,166,${pulse.toFixed(2)})`
          : (target === 10 || target === 12 || target === 15)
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
        drawCampfire(ctx, cfx, cfy, f, glowOn);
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
        drawEspressoBar(ctx, target === 2, f, glowOn);
      });

      // Dedicated Shoji Window viewing console (vision.py)
      add(-2.40 + 0.85, () => {
        drawShojiConsole(ctx, -2.40, 0.85, target === 6, glowOn);
      });

      // Dedicated Drafting Desk (drafter.py)
      add(-0.75 + 1.10, () => {
        drawDraftingDesk(ctx, -0.75, 1.10, target === 7, glowOn);
      });

      // Dedicated Tasting Corner cupping bar (appraiser.py)
      add(4.12 + 1.55, () => {
        drawTastingCorner(ctx, 4.12, 1.55, target === 9);
      });

      // Tea Shelf lower caddy cabinet (distiller.py)
      add(9.45 + 0.90, () => {
        pPoly(ctx, [toIso(9.05, 0.45, 0), toIso(9.88, 0.45, 0), toIso(9.88, 1.15, 0), toIso(9.05, 1.15, 0)], '#5a3620', '#26140c');
        pPoly(ctx, [toIso(9.05, 1.15, 0), toIso(9.88, 1.15, 0), toIso(9.88, 1.15, 9), toIso(9.05, 1.15, 9)], '#4c2c18', '#26140c');
        pPoly(ctx, [toIso(9.05, 0.45, 9), toIso(9.88, 0.45, 9), toIso(9.88, 1.15, 9), toIso(9.05, 1.15, 9)], '#b88250', '#2e1b24');
        const [kx, ky] = toIso(9.46, 0.78, 9.8);
        pOval(ctx, kx, ky - 2, 2.5, 2, '#3a4a52', '#1c2428');
        ctx.fillStyle = '#e8c488'; ctx.fillRect(kx + 2, ky - 3, 2, 1);
      });

      // Custom Workbench (reusable station for custom freeform steps)
      add(0.35 + 5.20, () => {
        drawCustomWorkbench(ctx, 0.35, 5.20, target === 5, f, glowOn);
      });

      // Compact Lacquer Pickup / Dispatch Stand (finalize.py)
      add(5.38 + 1.45, () => {
        drawPickupStand(ctx, 5.38, 1.45, target === 10);
      });

      // Gatekeeper ledger podium inside garden doorway (gatekeeper.py)
      add(9.75 + 3.55, () => {
        drawGatekeeperPodium(ctx, 9.75, 3.55, target === 12);
      });

      // Critics' Podium with dual crimson/sage folios (critics.py)
      add(4.80 + 3.70, () => {
        drawCriticsPodium(ctx, 4.80, 3.70, target === 3, f, glowOn);
      });

      // Kitchen Hearth kamado stove (planner.py)
      add(7.42 + 1.30, () => {
        drawKitchenHearth(ctx, target === 1, f, glowOn);
      });

      // Service Desk paneled reception counter (classifier.py)
      add(2.85 + 4.80, () => {
        pPoly(ctx, [toIso(1.90, 5.25, 0), toIso(3.80, 5.25, 0), toIso(3.80, 5.25, 11), toIso(1.90, 5.25, 11)], '#7c4e2e', '#2e1b24');
        for (let pi = 2.15; pi < 3.7; pi += 0.48) {
          pLine(ctx, ...toIso(pi, 5.25, 1.5), ...toIso(pi, 5.25, 9.5), '#56321a', 1);
        }
        pPoly(ctx, [toIso(1.90, 4.35, 11), toIso(3.80, 4.35, 11), toIso(3.80, 5.25, 11), toIso(1.90, 5.25, 11)], '#c89460', '#382012');
        const [rx, ry] = toIso(2.58, 4.80, 12);
        pRect(ctx, rx - 4, ry - 6, 7, 5, '#4c382c', '#201410');
        ctx.fillStyle = '#f2cc64'; ctx.fillRect(rx - 2, ry - 5, 3, 2);
        const [sx, sy] = toIso(3.15, 4.78, 12);
        pRect(ctx, sx - 2, sy - 2, 4, 2, '#fbf3df', '#5e4a38');
        const [vx, vy] = toIso(3.52, 4.82, 12);
        pRect(ctx, vx - 1, vy - 4, 3, 4, '#5a82a4', '#1d2d3c');
        ctx.fillStyle = seasonMode === 'sakura' ? '#f8a8c6' : '#e87848'; ctx.fillRect(vx - 1, vy - 6, 3, 2);
      });

      // Low Wooden Chess / Shogi Table with goke bowls & clock (chess.py)
      add(2.32 + 7.65, () => {
        drawChessTable(ctx, 2.32, 7.65, target === 15);
      });

      // Dedicated Validator Desk (validator.py)
      add(4.65 + 7.55, () => {
        drawValidatorDesk(ctx, 4.65, 7.55, target === 13, f, glowOn);
      });

      // Dedicated Bugfix Bench (bugfixer.py)
      add(4.80 + 10.60, () => {
        drawBugfixBench(ctx, 4.80, 10.60, target === 14, glowOn);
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
        pPoly(ctx, [toIso(6.50, 6.05, 6), toIso(7.90, 6.05, 6), toIso(7.90, 7.25, 6), toIso(6.50, 7.25, 6)], '#8e5a32', '#2c1810');
        pPoly(ctx, [toIso(6.50, 7.25, 0), toIso(7.90, 7.25, 0), toIso(7.90, 7.25, 6), toIso(6.50, 7.25, 6)], '#663c1e', '#2c1810');
        const [tx, ty] = toIso(7.20, 6.65, 7);
        pOval(ctx, tx, ty - 2, 3, 2, '#3c4a52', '#1d2228');
        ctx.fillStyle = '#f6eedc'; ctx.fillRect(tx - 5, ty, 2, 2); ctx.fillRect(tx + 4, ty - 1, 2, 2);
      });

      // Walnut kissaten café tables (accent = first seated cat's collar; ring when its chat cluster is highlighted)
      CAFE_TABLES.forEach(tbl => {
        const here = SEATS.map((s, k) => (s.table === tbl.id ? seatByIndex[k] : null)).filter(Boolean);
        const accent = here.length ? here[0].collar : '#c9a27a';
        const isHi = here.some(sc => highlighted.has(sc.runUuid));
        add(tbl.i + tbl.j, () => {
          drawIsoCafeTable(ctx, tbl.i, tbl.j, tbl.variant, isHi, accent, f);
        });
      });

      // Seats: chairs are always drawn; a mini cat only where a real chat is seated (no placeholder cats)
      SEATS.forEach((seat, k) => {
        const sc = seatByIndex[k];
        const isHi = !!sc && highlighted.has(sc.runUuid);
        add(seat.i + seat.j + 0.05, () => {
          if (seat.seat === 'chair') {
            drawIsoChair(ctx, seat.i, seat.j, seat.dir, seat.cushion, isHi);
          }
          if (!sc) return;
          if (sc.runUuid === activeRunUuid) {
            const [fx, fy] = toIso(seat.i, seat.j, 0);
            ctx.strokeStyle = 'rgba(255,224,102,0.55)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.ellipse(fx, fy + 1, 9, 4.5, 0, 0, Math.PI * 2);
            ctx.stroke();
          }
          const [cx, cy] = toIso(seat.i, seat.j, seat.z);
          const pulse = (sc.runUuid === activeRunUuid && activeIsRunning()) ? ((Math.floor(t / 18) % 2) ? -1 : 0) : 0;
          const turn = speaker === k && (!highlighted.size || isHi);
          const talkOpen = turn && ((f + Math.floor(seat.phase / 10)) % 4 < 2);
          const blink = ((f + seat.phase) % 64) < 3;
          const wag = ((f + Math.floor(seat.phase / 7)) % 8) < 4;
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
      slots.forEach(s => {
        add(s.i + s.j + 0.1, () => {
          const [px, py] = toIso(s.i, s.j, 0);
          const watering = !!(gardenAction && gardenAction.type === 'water' && s.modelId != null && s.modelId === gardenAction.modelId);
          drawGardenPlanter(ctx, px, py, s, s.slotIndex === hoverSlot, watering, f);
        });
      });

      // Baby chick companion
      add(cp[0] + cp[1], () => {
        const [chx, chy] = toIso(cp[0], cp[1], 0);
        ctx.fillStyle = 'rgba(38,18,32,0.3)';
        ctx.fillRect(chx - 4, chy - 1, 8, 2);
        if (CHK) blitNative(ctx, CHK, chx - 5, chy - 11 + (moving() ? (f % 2 ? -1 : 0) : 0), dir > 0, false);
      });

      // Live barista cat
      add(pos[0] + pos[1], () => {
        const [catX, catY] = toIso(pos[0], pos[1], 0);
        const w = moving();
        const bob = w ? (f % 2 ? -1 : 0) : 0;
        ctx.fillStyle = 'rgba(38,18,32,0.34)';
        ctx.fillRect(catX - 15, catY - 2, 30, 4);
        ctx.fillRect(catX - 12, catY + 1, 24, 2);
        if (pk === 'custom' && CUS) {
          blitNative(ctx, CUS.g, catX - (CUS.w >> 1), catY - CUS.h + bob, dir > 0, false);
        } else {
          const sp = getActiveCatSprite();
          const extBob = catStyle === 'stacked' ? 0 : bob;
          blitNative(ctx, sp.grid, catX - (sp.grid[0].length >> 1), catY - 24 + extBob, sp.nativeDir !== dir, glowOn && catStyle === 'loaf');
        }
        drawWorkFx(ctx, catX, catY, f);
      });

      list.sort((a, b) => a.depth - b.depth);
      list.forEach(item => item.fn());
      // Dotted chat-link arcs between seated chats: drawn only when toggled on, or when the pair
      // touches the active / selected chat (hidden by default).
      linkPairs.forEach(([a, b]) => {
        const ka = seatIndexOf(a), kb = seatIndexOf(b);
        if (ka < 0 || kb < 0) return;
        const touchesActive = a === activeRunUuid || b === activeRunUuid;
        const touchesSel = a === selectedRunUuid || b === selectedRunUuid;
        if (!(showLinks || touchesActive || touchesSel)) return;
        const sa = SEATS[ka], sb = SEATS[kb];
        const [x1, y1] = toIso(sa.i, sa.j, sa.z + 10);
        const [x2, y2] = toIso(sb.i, sb.j, sb.z + 10);
        const dist = Math.hypot(x2 - x1, y2 - y1);
        const ctrlX = (x1 + x2) * 0.5;
        const ctrlY = Math.min(y1, y2) - 18 - Math.min(34, dist * 0.18);
        const anchorK = touchesSel ? (a === selectedRunUuid ? ka : kb) : touchesActive ? (a === activeRunUuid ? ka : kb) : ka;
        drawChatLinkArc(ctx, x1, y1, x2, y2, ctrlX, ctrlY, seatByIndex[anchorK].collar, f, touchesSel || touchesActive);
      });

      // Transient hidden decision loop-back arc + branching bubble above the cat
      if (activeDecision && activeDecision.ttl > 0) {
        const fromA = (STOPS[activeDecision.fromStop] || STOPS[target]).anchor;
        const toA = (STOPS[activeDecision.toStop] || STOPS[target]).anchor;
        const [x1, y1] = toIso(fromA[0], fromA[1], 14);
        const [x2, y2] = toIso(toA[0], toA[1], 14);
        drawChatLinkArc(ctx, x1, y1, x2, y2, (x1 + x2) * 0.5, Math.min(y1, y2) - 24, '#f2aa38', f, true);
        const [catX, catY] = toIso(pos[0], pos[1], 0);
        drawDecisionBubble(ctx, catX, catY - 26, f);
      }

      // Crisp animated speech bubbles: max 1 at a time during idle (or the whole selected cluster)
      SEATS.forEach((seat, k) => {
        const sc = seatByIndex[k];
        if (!sc) return;
        const isHi = highlighted.has(sc.runUuid);
        if (highlighted.size ? !isHi : speaker !== k) return;
        const mode = (speaker === k && sc.runUuid === activeRunUuid && activeIsRunning()) ? 'dots' : sc.mode;
        const [cx, cy] = toIso(seat.i, seat.j, seat.z);
        drawChatBubble(ctx, cx, cy - 16, sc.collar, mode, f, isHi);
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
      primDensity = 1;                                   // hit-testing and everything outside a frame uses the logical grid
      ctx = dispCtx;
    }

    // Station click order (overlap precedence) — all 15 indoor stations; the garden is handled by planters.
    const STATION_HIT_ORDER = [5, 10, 15, 6, 7, 8, 9, 11, 12, 3, 13, 14, 0, 1, 2];

    // Pointer hit-test in 480×300 virtual coordinates. Returns null or
    // { type: 'planter', slotIndex } | { type: 'chat', seatIndex } | { type: 'station', stopIndex }.
    function hitTest(x, y) {
      for (const s of slots) {
        const [px, py] = toIso(s.i, s.j, 0);
        if (Math.hypot(x - px, y - (py - 8)) < 12) return { type: 'planter', slotIndex: s.slotIndex };
      }
      for (let k = 0; k < SEATS.length; k++) {
        if (!seatByIndex[k]) continue;
        const [cx, cy] = toIso(SEATS[k].i, SEATS[k].j, SEATS[k].z);
        if (Math.hypot(x - cx, y - (cy - 7)) < 12) return { type: 'chat', seatIndex: k };
      }
      for (const stopIdx of STATION_HIT_ORDER) {
        const st = STOPS[stopIdx];
        const [sx, sy] = toIso(st.anchor[0], st.anchor[1], st.hitZ);
        if (Math.hypot(x - sx, y - sy) < st.hitRadius) return { type: 'station', stopIndex: stopIdx };
      }
      for (const tb of TABLE_HITS) {
        const [tx, ty] = toIso(tb.i, tb.j, 6);
        if (Math.hypot(x - tx, y - ty) < tb.r) {
          const k = tb.seats.find(s => seatByIndex[s]);
          if (k !== undefined) return { type: 'chat', seatIndex: k };
        }
      }
      return null;
    }
    return { draw: drawFrame, invalidate: () => { bakedSeason = null; bakedSS = 0; }, reresolve: () => { bgResolvedOk = false; }, hitTest };
  }

  // =========================================================================
  // SIMULATION STEP + RENDER LOOP
  // =========================================================================
  function stepSim() {
    t++;
    if (t % 7 === 0) f++;
    if (activeDecision && activeDecision.ttl > 0) {
      activeDecision.ttl--;
      if (activeDecision.ttl === 0) activeDecision = null;
    }

    const dest = STOPS[target].p;
    const dx = dest[0] - pos[0], dy = dest[1] - pos[1];
    const dist = Math.hypot(dx, dy);
    if (dist > 0.03) {
      const spd = 0.068;
      pos[0] += (dx / dist) * Math.min(spd, dist);
      pos[1] += (dy / dist) * Math.min(spd, dist);
      dir = (dx - dy) >= 0 ? 1 : -1;
      busy = false;
    } else {
      pos[0] = dest[0];
      pos[1] = dest[1];
      if (workTick > 0) workTick--;
      // Keep working while a live run is driving the cat or a planter is being watered
      busy = workTick > 0 || !!gardenAction || (liveRun && target !== 0);
    }

    const ctX = pos[0] - 0.55 * (dir >= 0 ? 1 : -1);
    const ctY = pos[1] + 0.62;
    cp[0] += (ctX - cp[0]) * 0.06;
    cp[1] += (ctY - cp[1]) * 0.06;
  }

  function reportDrawError(err) {
    drawErrors++;
    if (drawErrors <= 3) console.error('[cafeEngine] render loop error:', err);
  }

  function loop() {
    rafId = null; // this frame is now executing
    if (!mounted || paused) return;
    try {
      stepSim();
      scene.draw(glowOn);
    } catch (err) {
      reportDrawError(err);
    }
    if (mounted && !paused) rafId = requestAnimationFrame(loop);
  }

  // =========================================================================
  // STATIONS, GARDEN & STAGE EVENTS
  // =========================================================================
  function goToStop(idx, msg = null, work = null) {
    target = idx;
    busy = false;
    workTick = work !== null ? work : (STOPS[idx].work || 0);
    setStatus(msg || STOPS[idx].say);
  }

  // Point the garden stop at a planter (barista stands just west of it) or reset to the default spot.
  function setGardenTarget(slot) {
    STOPS[4].p = slot ? [slot.i - 0.65, slot.j] : [...GARDEN_DEFAULT_P];
  }

  function applyStageEvent(ev) {
    switch (ev.kind) {
      case 'stage': {
        liveRun = true;
        gardenAction = null;
        if (ev.stopIndex != null && STOPS[ev.stopIndex]) goToStop(ev.stopIndex, ev.statusText, STOPS[ev.stopIndex].work || 40);
        else setStatus(ev.statusText);
        break;
      }
      case 'model_swap': {
        liveRun = true;
        const slot = ev.modelId != null ? slots.find(s => s.modelId === ev.modelId) : null;
        setGardenTarget(slot || null);
        gardenAction = slot ? { type: 'water', modelId: slot.modelId } : null;
        goToStop(4, ev.statusText, slot ? 0 : 48);
        break;
      }
      case 'decision': {
        const from = ev.fromStopIndex != null ? ev.fromStopIndex : target;
        const to = ev.toStopIndex != null ? ev.toStopIndex : target;
        activeDecision = { fromStop: from, toStop: to, ttl: 110, msg: ev.statusText };
        setStatus(ev.statusText);
        break;
      }
      case 'clarification':
      case 'complete': {
        liveRun = false;
        gardenAction = null;
        goToStop(0, ev.statusText, 0);
        break;
      }
      case 'truncated':
      case 'error':
      default: {
        liveRun = false;
        gardenAction = null;
        setStatus(ev.statusText);
      }
    }
  }

  function onStageEvent(evt) {
    const isNormalized = evt && typeof evt === 'object' && typeof evt.kind === 'string' && 'stopIndex' in evt;
    const ev = isNormalized ? evt : mapStageEvent(evt);
    if (!ev) return;
    applyStageEvent(ev);
  }

  function goToStation(stopIndex, text) {
    const idx = Number(stopIndex);
    if (!Number.isInteger(idx) || idx < 0 || idx >= STOPS.length) return;
    gardenAction = null;
    activeDecision = null;
    if (idx === 4) setGardenTarget(null);
    goToStop(idx, text || null);
  }

  // =========================================================================
  // MODELS (Roji Garden)
  // =========================================================================
  const SPECIES_RULES = [
    ['coffee',   ['planner', 'reasoner', 'synthesise', 'synthesize']],
    ['matcha',   ['drafter', 'bugfix', 'coder']],
    ['lavender', ['ideation', 'critic', 'creative']]
  ];
  // Deterministic species from roles + id + name; default (classifier / fast / describe / anything else) → mint
  function pickSpecies(m) {
    const hay = [].concat(Array.isArray(m.roles) ? m.roles : [], m.id, m.name)
      .filter(Boolean).join(' ').toLowerCase();
    for (const [species, words] of SPECIES_RULES) {
      if (words.some(w => hay.includes(w))) return species;
    }
    return 'mint';
  }

  function setModels(list) {
    const models = Array.isArray(list) ? list.filter(m => m && typeof m === 'object').slice(0, MAX_SLOTS) : [];
    modelCount = models.length;
    slots = PLANTER_SLOTS.map((ps, k) => {
      const m = models[k];
      if (!m) return emptySlot(ps);
      const loaded = m.status === 'loaded' || m.is_hot === true;
      return {
        slotIndex: ps.slotIndex, i: ps.i, j: ps.j,
        species: pickSpecies(m), stage: loaded ? 2 : 1,
        empty: false, loaded, modelId: m.id != null ? m.id : null, model: m,
      };
    });
    // A pending watering pose ends once the model it was tending is confirmed loaded
    if (gardenAction && gardenAction.type === 'water') {
      const s = slots.find(x => x.modelId != null && x.modelId === gardenAction.modelId);
      if (!s || s.loaded) gardenAction = null;
    }
    if (hoverSlot >= 0 && hoverSlot >= slots.length) hoverSlot = -1;
  }

  // =========================================================================
  // CHATS (customer seating)
  // =========================================================================
  function hashStr(s) {
    let h = 0x811c9dc5;
    for (let k = 0; k < s.length; k++) { h ^= s.charCodeAt(k); h = Math.imul(h, 0x01000193); }
    return h >>> 0;
  }
  const COAT_KEYS = Object.keys(COATS);
  const COLLAR_COLORS = ['#f08b4f', '#58b6cf', '#a884d8', '#e8c248', '#6cc28a', '#e86c8c', '#5c8ce0', '#c8a06a'];
  const CHAT_MODES = ['dots', 'reply', 'dots', 'reply', 'idea'];

  const shortId = (uuid) => String(uuid).slice(0, 8);
  const runTitle = (run) => String((run && (run.title || run.prompt)) || '').replace(/\s+/g, ' ').trim();
  const truncate = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

  const refsOf = (run) => {
    const ids = new Set();
    if (run && Array.isArray(run.linked_runs)) run.linked_runs.forEach(l => { if (l && l.run_uuid) ids.add(l.run_uuid); });
    if (run && run.parent_run_uuid) ids.add(run.parent_run_uuid);
    return ids;
  };
  const runStamp = (r) => {
    let best = NaN;
    ['updated_at', 'created_at', 'started_at', 'timestamp'].forEach(k => {
      const v = Date.parse(r[k]);
      if (!Number.isNaN(v) && !(v <= best)) best = v;
    });
    return best;
  };

  function setChats(runs, activeUuid) {
    const list = Array.isArray(runs) ? runs.filter(r => r && typeof r.run_uuid === 'string' && r.run_uuid) : [];
    allRuns = list;
    activeRunUuid = typeof activeUuid === 'string' && activeUuid ? activeUuid : null;
    const byId = new Map(list.map(r => [r.run_uuid, r]));
    const activeRun = activeRunUuid ? byId.get(activeRunUuid) || null : null;
    activeStatus = activeRun ? activeRun.status || null : null;

    // Priority: 1) active run  2) runs directly linked to/from it  3) most-recent runs
    const chosen = [];
    const used = new Set();
    const take = (r) => {
      if (r && !used.has(r.run_uuid) && chosen.length < MAX_SEATS) { used.add(r.run_uuid); chosen.push(r); }
    };
    take(activeRun);
    if (activeRun) {
      const mine = refsOf(activeRun);
      list.forEach(r => {
        if (mine.has(r.run_uuid) || refsOf(r).has(activeRunUuid)) take(r);
      });
    }
    const recent = list.map((r, idx) => ({ r, idx, ts: runStamp(r) }));
    recent.sort((a, b) => {
      const an = Number.isNaN(a.ts), bn = Number.isNaN(b.ts);
      if (an !== bn) return an ? 1 : -1;       // runs with timestamps first
      if (!an && a.ts !== b.ts) return b.ts - a.ts; // newest first
      return a.idx - b.idx;                    // otherwise keep API order
    });
    recent.forEach(x => take(x.r));

    // Stable seating: runs that were already seated keep their chair; newcomers fill free seats in order.
    const prev = new Map();
    seatByIndex.forEach((sc, k) => { if (sc) prev.set(sc.runUuid, k); });
    const next = new Array(MAX_SEATS).fill(null);
    const waiting = [];
    chosen.forEach(r => {
      const k = prev.get(r.run_uuid);
      if (k !== undefined) next[k] = r; else waiting.push(r);
    });
    waiting.forEach(r => { const k = next.indexOf(null); if (k >= 0) next[k] = r; });

    seatByIndex = next.map((r, k) => {
      if (!r) return null;
      const h = hashStr(r.run_uuid);
      return {
        seatIndex: k, runUuid: r.run_uuid, run: r,
        coat: COAT_KEYS[h % COAT_KEYS.length],
        baseCollar: COLLAR_COLORS[(h >>> 8) % COLLAR_COLORS.length],
        collar: COLLAR_COLORS[(h >>> 8) % COLLAR_COLORS.length],
        mode: CHAT_MODES[(h >>> 16) % CHAT_MODES.length],
      };
    });

    // Unique undirected link pairs where both ends are seated
    const seatedIds = new Set(seatByIndex.filter(Boolean).map(sc => sc.runUuid));
    const seen = new Set();
    linkPairs = [];
    seatByIndex.forEach(sc => {
      if (!sc) return;
      refsOf(sc.run).forEach(other => {
        if (other === sc.runUuid || !seatedIds.has(other)) return;
        const key = [sc.runUuid, other].sort().join('|');
        if (!seen.has(key)) { seen.add(key); linkPairs.push([sc.runUuid, other]); }
      });
    });

    // Linked clusters share a harmonizing accent: collars follow the selected (else active) chat
    const accentUuid = (selectedRunUuid && seatedIds.has(selectedRunUuid)) ? selectedRunUuid
      : (activeRunUuid && seatedIds.has(activeRunUuid)) ? activeRunUuid : null;
    if (accentUuid) {
      const accent = seatByIndex[seatIndexOfUuid(accentUuid)].baseCollar;
      linkPairs.forEach(([a, b]) => {
        if (a !== accentUuid && b !== accentUuid) return;
        const other = a === accentUuid ? b : a;
        seatByIndex[seatIndexOfUuid(other)].collar = accent;
      });
    }
    if (selectedRunUuid && !seatedIds.has(selectedRunUuid)) selectedRunUuid = null;
  }
  function seatIndexOfUuid(uuid) { return seatByIndex.findIndex(sc => sc && sc.runUuid === uuid); }

  // Every run directly linked to/from `uuid` among all known runs (not only seated ones)
  function linkedRunUuidsOf(uuid) {
    const out = new Set();
    const run = allRuns.find(r => r.run_uuid === uuid);
    if (run) refsOf(run).forEach(id => out.add(id));
    allRuns.forEach(r => { if (r.run_uuid !== uuid && refsOf(r).has(uuid)) out.add(r.run_uuid); });
    out.delete(uuid);
    return [...out];
  }

  // =========================================================================
  // POINTER INTERACTION (hover tooltips + clicks)
  // =========================================================================
  function tooltipFor(hit) {
    if (!hit) return null;
    if (hit.type === 'planter') {
      const s = slots[hit.slotIndex];
      const n = hit.slotIndex + 1;
      if (s.empty) return `Empty Planter #${n} · Available Model Slot`;
      const label = (s.model && s.model.name) || s.modelId;
      return `Planter #${n} · ${label} (${s.loaded ? 'Loaded' : 'Unloaded'})`;
    }
    if (hit.type === 'chat') {
      const sc = seatByIndex[hit.seatIndex];
      return `Chat ${shortId(sc.runUuid)} · "${truncate(runTitle(sc.run), 36)}"`;
    }
    const st = STOPS[hit.stopIndex];
    return `${st.label} (${st.file})`;
  }

  function pointerToCanvas(evt) {
    if (!canvasEl) return null;
    const rect = canvasEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return [((evt.clientX - rect.left) / rect.width) * W, ((evt.clientY - rect.top) / rect.height) * H];
  }

  let lastHoverText = null;
  function setHover(hit) {
    const text = tooltipFor(hit);
    hoverSlot = hit && hit.type === 'planter' ? hit.slotIndex : -1;
    if (canvasEl) canvasEl.style.cursor = hit ? 'pointer' : 'default';
    if (text !== lastHoverText) {   // changed-only
      lastHoverText = text;
      emit('onHoverChange', text);
    }
  }

  function onPointerMove(evt) {
    const p = pointerToCanvas(evt);
    setHover(p && scene ? scene.hitTest(p[0], p[1]) : null);
  }
  function onPointerLeave() { setHover(null); }

  function onPointerClick(evt) {
    const p = pointerToCanvas(evt);
    const hit = p && scene ? scene.hitTest(p[0], p[1]) : null;
    if (!hit) return;

    if (hit.type === 'planter') {
      const s = slots[hit.slotIndex];
      if (!liveRun) {
        setGardenTarget(s);
        gardenAction = null;
        activeDecision = null;
        goToStop(4, s.empty
          ? `Roji Garden: Planter #${hit.slotIndex + 1} is an empty model slot`
          : `Roji Garden: inspecting Planter #${hit.slotIndex + 1} (${(s.model && s.model.name) || s.modelId})`, 26);
      }
      emit('onClickPlanter', { slotIndex: s.slotIndex, modelId: s.modelId, model: s.model, isEmpty: s.empty });
    } else if (hit.type === 'chat') {
      const sc = seatByIndex[hit.seatIndex];
      selectedRunUuid = selectedRunUuid === sc.runUuid ? null : sc.runUuid;
      setChats(allRuns, activeRunUuid); // refresh the harmonizing accent for the new selection
      setStatus(selectedRunUuid
        ? `Chat ${shortId(sc.runUuid)} · "${truncate(runTitle(sc.run), 60)}"`
        : 'Cleared chat highlight — click any mini cat or station to inspect');
      emit('onClickChat', { runUuid: sc.runUuid, seatIndex: sc.seatIndex, linkedRunUuids: linkedRunUuidsOf(sc.runUuid) });
    } else {
      const st = STOPS[hit.stopIndex];
      if (!liveRun) {
        gardenAction = null;
        activeDecision = null;
        goToStop(hit.stopIndex);
      }
      emit('onClickStation', { stopIndex: st.index, stationId: st.id, label: st.label });
    }
  }

  // =========================================================================
  // PUBLIC API
  // =========================================================================
  function mount(el, cbs = {}) {
    if (!el) throw new Error('cafeEngine.mount: containerEl is required');
    if (mounted) unmount();
    callbacks = cbs || {};
    containerEl = el;

    const cv = document.createElement('canvas');
    cv.className = 'cafe-canvas';
    cv.width = W; cv.height = H;
    Object.assign(cv.style, {
      imageRendering: 'pixelated', aspectRatio: '8 / 5', width: '100%', display: 'block', touchAction: 'manipulation',
    });
    el.textContent = '';
    el.appendChild(cv);
    canvasEl = cv;

    scene = createIsoPixelScene(cv);
    domHandlers = { click: onPointerClick, mousemove: onPointerMove, mouseleave: onPointerLeave };
    Object.entries(domHandlers).forEach(([type, fn]) => cv.addEventListener(type, fn));
    mounted = true;
    lastHoverText = null;

    try { scene.draw(glowOn); } catch (err) { reportDrawError(err); }
    if (!paused) rafId = requestAnimationFrame(loop);
    emit('onStatusChange', statusText);
  }

  function unmount() {
    if (rafId != null) { cancelAnimationFrame(rafId); rafId = null; }
    if (canvasEl && domHandlers) {
      Object.entries(domHandlers).forEach(([type, fn]) => canvasEl.removeEventListener(type, fn));
    }
    if (containerEl) containerEl.textContent = '';
    domHandlers = null; canvasEl = null; containerEl = null; scene = null;
    mounted = false;
    hoverSlot = -1;
  }

  // Halts / resumes RAF only. The baked 2× isometric background lives in the scene and is untouched.
  function setPaused(p) {
    paused = !!p;
    if (paused) {
      if (rafId != null) { cancelAnimationFrame(rafId); rafId = null; }
    } else if (mounted && rafId == null) {
      rafId = requestAnimationFrame(loop);
    }
  }

  function setOptions(o = {}) {
    let rebake = false;
    if (typeof o.glow === 'boolean') glowOn = o.glow;
    if (typeof o.chatLinks === 'boolean') chatLinksOn = o.chatLinks;
    // ssaa: true → 'full', false → 'off' (back-compat) or an explicit 'off' | 'bg' | 'full'.
    // Switching modes only re-bakes when the background resolution changes (off ↔ bg/full).
    if (o.ssaa === true || o.ssaa === false || o.ssaa === 'off' || o.ssaa === 'bg' || o.ssaa === 'full' || o.ssaa === 'pixel') {
      ssaaMode = o.ssaa === true ? 'full' : o.ssaa === false ? 'off' : o.ssaa;
    } else if (o.ssaa === 'hires') {                    // legacy experimental mode = AA off at a denser output
      ssaaMode = 'off';
      if (typeof o.outScale !== 'number') outScale = ssaaScale >= 3 ? 4 : 2;
    }
    if (typeof o.outScale === 'number' && Number.isFinite(o.outScale)) {
      outScale = o.outScale >= 3 ? 4 : o.outScale >= 1.5 ? 2 : 1;
      if (scene) scene.reresolve();
    }
    if (typeof o.ssaaScale === 'number' && Number.isFinite(o.ssaaScale)) {
      ssaaScale = Math.min(4, Math.max(2, Math.round(o.ssaaScale)));
      if (scene) scene.reresolve();
    }
    if (typeof o.ssaaSoftness === 'number' && Number.isFinite(o.ssaaSoftness)) {
      ssaaSoftness = Math.min(1, Math.max(0, o.ssaaSoftness));
      if (scene) scene.reresolve();
    }
    if (o.density === 1 || o.density === 2) { if (o.density !== density) { density = o.density; rebake = true; } }
    if (typeof o.styleSurface === 'number' && Number.isFinite(o.styleSurface)) {
      const v = Math.min(1, Math.max(0, o.styleSurface));
      if (v !== styleSurface) { styleSurface = v; rebake = true; }        // bands are baked into the background layer
    }
    for (const [k, set] of [['styleOutline', (v) => { styleOutline = v; }], ['styleLight', (v) => { styleLight = v; }], ['styleGrade', (v) => { styleGrade = v; }]]) {
      if (typeof o[k] === 'number' && Number.isFinite(o[k])) { set(Math.min(1, Math.max(0, o[k]))); if (scene) scene.reresolve(); }
    }
    if (typeof o.pixelEdge === 'number' && Number.isFinite(o.pixelEdge)) {
      pixelEdge = Math.min(1, Math.max(0, o.pixelEdge));
      if (scene) scene.reresolve();
    }
    if ((o.season === 'momiji' || o.season === 'sakura') && o.season !== seasonMode) { seasonMode = o.season; rebake = true; }
    if (rebake && scene) scene.invalidate();
    // While paused no RAF runs, so repaint once to show the change (handy when tuning AA/resolution).
    if (mounted && paused && scene) { try { scene.draw(glowOn); } catch (err) { reportDrawError(err); } }
  }

  function setCatAppearance(o = {}) {
    if (o.style === 'loaf' || o.style === 'stacked') catStyle = o.style;
    if (Object.prototype.hasOwnProperty.call(o, 'customSprite')) {
      const cs = o.customSprite;
      if (cs && Array.isArray(cs.g) && cs.g.length) {
        CUS = { w: cs.w || cs.g[0].length, h: cs.h || cs.g.length, g: cs.g };
        pk = 'custom';
      } else {
        CUS = null;
        if (pk === 'custom') pk = lastCoat;
      }
    }
    if (typeof o.coat === 'string' && COATS[o.coat]) { lastCoat = o.coat; pk = o.coat; }
  }

  function getState() {
    return {
      paused,
      targetStop: target,
      activeRunUuid,
      options: { glow: glowOn, chatLinks: chatLinksOn, ssaa: ssaaMode !== 'off', ssaaMode, ssaaScale, ssaaSoftness, outScale, pixelEdge, styleOutline, styleLight, styleGrade, styleSurface, density, season: seasonMode },
      modelSlotCount: modelCount,
      seatedChatCount: seatByIndex.filter(Boolean).length,
      // extras (diagnostics for tests / Bot 3)
      mounted, bakeCount, selectedRunUuid, liveRun, statusText,
      seatedRunUuids: seatByIndex.map(sc => (sc ? sc.runUuid : null)),
    };
  }

  CHK = mkChick();

  return {
    mount, unmount, setPaused, setModels, setChats, onStageEvent,
    setOptions, setCatAppearance, goToStation, getState,
  };
}