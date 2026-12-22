// static/js/cafe/core/iso.js
// 2:1 isometric projection. Screen x grows with (i - j), screen y with (i + j), z lifts in pixels.
// Camera sees the +i face (right-down) and the +j face (left-down) of every box.

import { rs } from './renderState.js';

export const TX = 16, TY = 8, OX = 148, OY = 84;
export const TZ = 14;   // pixels per "tile height" unit (isoBox heights are in these units)

export function toIso(i, j, z = 0) {
  const D = rs.primDensity;
  return D > 1
    ? [Math.round((OX + (i - j) * TX) * D) / D, Math.round((OY + (i + j) * TY - z) * D) / D]
    : [Math.round(OX + (i - j) * TX), Math.round(OY + (i + j) * TY - z)];
}

export const fromIso = (x, y) => {
  const dx = (x - OX) / TX;
  const dy = (y - OY) / TY;
  return [(dx + dy) * 0.5, (dy - dx) * 0.5];
};
