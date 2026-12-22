// static/js/cafe/scene/layout.js
// Scene geometry + data: landmark positions, stream/bridge maths, wall extents, seats, table hit boxes, chat timing constants, hit-test order. Pure data, no drawing.
// Moved verbatim from createIsoPixelScene (no closure dependencies); only imports + `export` added.

export const CAMPFIRE_POS = [14.1, 8.2];

export const BENCH_POS    = [12.3, 9.8];

export const TORO_POS     = [15.4, 4.0];

export const YUKIMI_POS   = [14.3, 0.2];

export const FOUNTAIN_POS = [14.2, 1.5];

export const BRIDGE_J     = 2.2;

export const RIVER_HALF   = 0.88;

export const streamI = j => 15.1 + 0.34 * j + 1.15 * Math.sin(j * 0.42 + 0.7);

export const streamSlope = j => 0.34 + 1.15 * 0.42 * Math.cos(j * 0.42 + 0.7);

export function streamInfo(wi, wj) {
  let j = wj;
  for (let k = 0; k < 2; k++) {
    const fi = streamI(j) - wi;
    const df = streamSlope(j);
    j -= (fi * df + (j - wj)) / (df * df + 1);
  }
  return { d: Math.hypot(wi - streamI(j), wj - j), j };
}

export const bridgeCenterI = streamI(BRIDGE_J);

export const isUnderBridge = (wi, wj) => Math.abs(wj - BRIDGE_J) < 0.62 && Math.abs(wi - bridgeCenterI) < 1.38;

export const WH = 36;

export const WALL_END_I = 10.5;

// 9 customer-only seats. Array index == seatIndex in every callback / getState payload:
// 0-1 Table A, 2-3 Tatami Salon, 4-5 Table B, 6-7 Outdoor Mōsen Bench, 8 Window Table.
export const SEATS = [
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
export const TABLE_HITS = [
  { id: 'tblA',  i: 8.20,  j: 10.50, seats: [0, 1], r: 15 },
  { id: 'tblT',  i: 7.20,  j: 6.65,  seats: [2, 3], r: 15 },
  { id: 'tblB',  i: 7.80,  j: 13.40, seats: [4, 5], r: 15 },
  { id: 'bench', i: 12.30, j: 9.80,  seats: [6, 7], r: 14 },
  { id: 'tblW',  i: -1.90, j: 3.30,  seats: [8],    r: 15 }
];

// Calm staggered chat schedule: at most one idle speaker at a time, rotating over occupied seats
export const CHAT_ROTATION = [0, 3, 4, 8, 1, 6, 2, 5, 7];

export const CHAT_SLOT_TICKS = 320;  // ~5.3s between individual turns at 60fps

export const CHAT_SPEAK_TICKS = 96;  // ~1.6s bubble display, followed by ~3.7s quiet pause

export const CHAT_LEAD_IN = 30;      // brief 0.5s calm gap before each turn starts

// Customer-only wooden kissaten café tables (separated from pipeline stations)
export const CAFE_TABLES = [
  { id: 'tblA', i: 8.20,  j: 10.50, variant: 0 },
  { id: 'tblB', i: 7.80,  j: 13.40, variant: 1 },
  { id: 'tblW', i: -1.90, j: 3.30,  variant: 2 }
];

// Station click order (overlap precedence) — all 15 indoor stations; the garden is handled by planters.
export const STATION_HIT_ORDER = [5, 10, 15, 6, 7, 8, 9, 11, 12, 3, 13, 14, 0, 1, 2];
