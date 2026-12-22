// static/js/cafe/sprites/cats.js
// Coat palettes, barista cat (Loaf + Stacked), seated mini customer cats and the baby chick.
// Pixel-art pass: silhouettes, poses, palettes, grid sizes and function signatures are unchanged (the engine blits these grids as
// before). Each finished grid now goes through polishGrid(): soft shade/light bevel bands, softened inner outlines and a faint
// body-tinted silhouette ink. The baby chick is re-built with a lit form and a wing. Pure: no engine state, no canvas.

import { OLC, EYC, PKC, BLUSH, WHC } from '../core/constants.js';
import { hexRgb } from '../core/util.js';
import { polishGrid, hiResGrid, keyLight, mix, ramp } from '../core/pixelart.js';

// Eight unified cat coats (exact pasted hex palettes for Stacked + matching RGBs for Loaf)
export const COATS = {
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
export const APRON = {
  g: [52,138,80],
  h: [92,178,114],
  f: [32,92,52],
  s: [44,118,68]
};

// =========================================================================
// 38x28 "LOAF" (MATCHA) & "STACKED" (INDIGO MAEKAKE) CAT + CHICK SPRITES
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

// Builds and caches a 38x28 RGB grid for the given coat & animation pose (Loaf style)
export function buildLoafSprite(coatKey, pose) {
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
  const raw = rows.map(row => row.map(ch => colorMap[ch] || null));
  const grid = polishGrid(raw, { outline: OLC, shadeable: [coat.b, coat.c, coat.x], reach: 2 });
  grid.hi = hiResGrid(grid, raw, OLC);          // 2× twin for dense mode (blitNative picks it up)
  SPRITE_CACHE[cacheKey] = grid;
  return grid;
}

// Exact copy of the 38x28 Stacked Maekake-apron cat sprite generator (faces right natively)
export function buildStackedSprite(coatKey, pose, frameIdx) {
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

  const polished = polishGrid(grid, { outline: hexRgb(outline), shadeable: [hexRgb(coat.base), hexRgb(coat.belly), hexRgb(coat.light)], reach: 2 });
  polished.hi = hiResGrid(polished, grid, hexRgb(outline));
  STACKED_CACHE[cacheKey] = polished;
  return polished;
}

// Mini seated customer cat sprite (16×13 native pixels, faces RIGHT natively)
const MINI_CAT_CACHE = {};
export function buildMiniCat(coatKey, talkOpen, blink, wag, collarHex) {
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

  const polished = polishGrid(grid, { outline: OL, shadeable: [B, C], reach: 1, strength: 0.9 });
  polished.hi = hiResGrid(polished, grid, OL);
  MINI_CAT_CACHE[key] = polished;
  return polished;
}

// Baby chick companion sprite (call once per engine and keep the grid). Same 11×12 footprint, face-left, beak and feet in the
// original oranges; now lit from the top-left, with a tucked wing, a head tuft, a belly highlight and a blush.
export function mkChick() {
  const gr = Array.from({ length: 12 }, () => Array(11).fill(null));
  const inBody = (x, y) => ((x + 0.5 - 5.5) / 4.9) ** 2 + ((y + 0.5 - 5) / 4.5) ** 2 <= 1;
  const Y = ramp([255, 205, 40]);
  for (let y = 0; y < 12; y++) {
    for (let x = 0; x < 11; x++) {
      if (!inBody(x, y)) continue;
      const edge = !inBody(x - 1, y) || !inBody(x + 1, y) || !inBody(x, y - 1) || !inBody(x, y + 1);
      if (edge) { gr[y][x] = OLC; continue; }
      const nx = (x + 0.5 - 5.5) / 4.9, ny = (y + 0.5 - 5) / 4.5;
      const v = keyLight(nx, ny) + ((x * 7 + y * 3) % 5 - 2) * 0.02;
      gr[y][x] = v < 0.30 ? Y[1] : v < 0.80 ? Y[2] : Y[3];
    }
  }
  [[4, 0], [5, 0], [5, 1]].forEach(([x, y]) => { if (!gr[y][x] || gr[y][x] === OLC) gr[y][x] = y === 0 ? OLC : Y[3]; });   // head tuft
  gr[0][4] = OLC; gr[0][5] = OLC; gr[1][4] = Y[3];
  gr[4][3] = EYC; gr[3][3] = [255, 255, 255];                                                                          // eye + glint
  gr[6][3] = [255, 150, 110];                                                                                           // blush
  [[6, 6], [7, 6], [6, 7]].forEach(([x, y]) => gr[y][x] = [235, 160, 30]);                                              // wing
  [[7, 7], [8, 7]].forEach(([x, y]) => gr[y][x] = [205, 138, 24]);
  [[0, 5], [0, 6], [1, 6]].forEach(([x, y]) => gr[y][x] = [255, 110, 30]);                                              // beak
  gr[5][1] = [255, 160, 70];
  [[4, 10], [7, 10], [3, 11], [4, 11], [7, 11], [8, 11]].forEach(([x, y]) => gr[y][x] = [255, 110, 30]);                // feet
  gr[9][5] = Y[3]; gr[8][5] = Y[3];                                                                                     // belly highlight
  gr.hi = hiResGrid(gr, gr, OLC);
  return gr;
}
