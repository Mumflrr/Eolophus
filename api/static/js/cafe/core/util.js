// static/js/cafe/core/util.js
// Pure helpers: numeric, colour, noise, dithering, surface shading.

import { rs } from './renderState.js';

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export const lerp = (a, b, u) => a + (b - a) * u;
export const rgbCss = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

const BAYER4 = [
  [0, 8, 2, 10],
  [12, 4, 14, 6],
  [3, 11, 1, 9],
  [15, 7, 13, 5],
];
export const bayer = (x, y) => (BAYER4[y & 3][x & 3] + 0.5) / 16;

// Deterministic 2D hash for woodgrain, stone variation & foliage clusters
export const hash2 = (x, y) => {
  let n = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263)) ^ Math.imul(x | 0, 1274126177);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
};

// Smooth value noise for ground, tatami variation & creek pebbles
export function vNoise(x, y) {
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

const HEX_RGB_CACHE = {};
export function hexRgb(h) {
  if (HEX_RGB_CACHE[h]) return HEX_RGB_CACHE[h];
  const v = [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  HEX_RGB_CACHE[h] = v;
  return v;
}

// Lighten toward warm cream (f>0) / darken toward violet-brown (f<0). Cached.
// (This replaces BOTH surfShade and shadeHex from the old file; they were the same maths.)
const surfCache = new Map();
export function surfShade(hex, f) {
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
export const shadeHex = surfShade;

// tone for row `t` (0 top .. 1 bottom) of a surface `rows` tall; flat when surface shading is off or the fill isn't #rrggbb
export const bandTone = (fill, t, rows) => {
  if (!(rs.styleSurface > 0) || rows < 5 || typeof fill !== 'string' || fill.length !== 7 || fill[0] !== '#') return fill;
  return t < 0.34 ? surfShade(fill, 0.10 * rs.styleSurface) : t < 0.67 ? fill : surfShade(fill, -0.14 * rs.styleSurface);
};
