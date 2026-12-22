// static/js/cafe/core/constants.js
// Virtual canvas size + the shared outline/eye/accent colours.
// NOTE: OLC and EYC are compared BY IDENTITY in blitNative (rim light), so every sprite
// module must import these exact arrays instead of redeclaring [74,38,62].

export const W = 480, H = 300;
export const OLC = [74, 38, 62], EYC = [38, 22, 34], PKC = [242, 140, 158], BLUSH = [248, 166, 178], WHC = [255, 255, 255];
