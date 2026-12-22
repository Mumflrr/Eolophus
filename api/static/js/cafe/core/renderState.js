// static/js/cafe/core/renderState.js
// ONE shared, mutable object replacing the closure variables the primitives used to read
// (primSmooth, primDensity, styleSurface, seasonMode, ...). ES module `let` exports can't be
// assigned by importers, so anything that changes at runtime lives on this object:
//
//   engine.setOptions()  -> writes the option fields
//   renderer             -> writes primSmooth / primDensity around each frame and bake
//   primitives / props   -> read only
//
// Rewrite rule when moving code out of cafeEngine.js:   styleSurface  ->  rs.styleSurface   (etc.)

export const rs = {
  // per-frame / per-bake (set by the renderer)
  primSmooth: true,      // smooth ellipses/lines (true) vs. hard-pixel loops (false)
  primDensity: 1,        // 1/density grid used by toIso rounding while a dense frame is drawn

  // options (set by engine.setOptions)
  glowOn: true,
  chatLinksOn: false,
  ssaaMode: 'full',      // 'off' | 'bg' | 'full' | 'pixel'
  ssaaScale: 2,
  ssaaSoftness: 1,
  outScale: 1,           // 1 | 2 | 4
  density: 1,            // 1 | 2
  pixelEdge: 1,
  styleOutline: 0,
  styleLight: 0,
  styleGrade: 0,
  styleSurface: 0,
  seasonMode: 'momiji',  // 'momiji' | 'sakura'
};

// Defaults snapshot + reset. rs is module-global, so a new engine must start from defaults instead of
// inheriting whatever the previous engine (or a previous mount) left behind. Called by createCafeEngine().
const RS_DEFAULTS = { ...rs };
export function resetRenderState() { Object.assign(rs, RS_DEFAULTS); }
