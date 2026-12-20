// static/js/routing.js
// Option A routing, split out of app.js so the lifecycle can be tested without
// a DOM. No imports.
//
//   #/  #/cafe  #/cafe?run=<uuid>&tab=models   -> Café shell
//   #/runs/<uuid>                               -> Café shell, that chat selected
//   #/pipelines  #/pipelines/<name|new>  #/lessons
//   #/runs/<uuid>/inspect                       -> utility view (full width)
//   #/runs  #/models  #/settings                -> legacy utility views, kept intact
//   anything else                               -> Café shell

const CAFE_TABS = ['chat', 'previous', 'models', 'settings'];

export function parseHash(hash) {
  const raw = String(hash || '').replace(/^#\/?/, '');
  const qAt = raw.indexOf('?');
  const path = qAt === -1 ? raw : raw.slice(0, qAt);
  const query = new URLSearchParams(qAt === -1 ? '' : raw.slice(qAt + 1));
  const segments = path.split('/').filter(Boolean);
  const top = segments[0] || 'cafe';
  const dec = (s) => { try { return decodeURIComponent(s); } catch { return s; } };

  const cafe = (run = null, tab = null) => ({
    kind: 'cafe', view: null, title: 'Kissaten Café',
    params: { run: run || null, tab: CAFE_TABS.includes(tab) ? tab : null },
  });
  const utility = (view, title, params = {}) => ({ kind: 'utility', view, title, params });

  switch (top) {
    case 'cafe': return cafe(query.get('run'), query.get('tab'));
    case 'runs':
      if (segments[1] && segments[2] === 'inspect') return utility('runDetail', 'Run inspector', { runUuid: dec(segments[1]) });
      if (segments[1]) return cafe(dec(segments[1]));
      return utility('runs', 'Runs');
    case 'models': return utility('models', 'Model management');
    case 'settings': return utility('settings', 'Settings');
    case 'lessons': return utility('lessons', 'Lessons');
    case 'pipelines':
      if (segments[1]) {
        const isNew = segments[1] === 'new';
        return utility('pipelineEditor', isNew ? 'New pipeline' : dec(segments[1]), { name: isNew ? null : dec(segments[1]) });
      }
      return utility('pipelines', 'Pipeline editor');
    default: return cafe();
  }
}

/**
 * @param {Object} deps
 * @param {{pause():void, resume():void, applyRouteParams(p:Object):void}} deps.cafe
 * @param {{showCafe():void, showUtility(title:string):void, getUtilityRoot():any}} deps.ui
 * @param {Object<string,{mount:Function, unmount?:Function}>} deps.views  keyed by parseHash().view
 */
export function createRouteController({ cafe, ui, views }) {
  let mountedView = null;

  function leaveUtility() {
    if (mountedView && typeof mountedView.unmount === 'function') mountedView.unmount();
    mountedView = null;
  }

  function handle(hash) {
    const route = parseHash(hash);
    leaveUtility();                                  // always tear the old utility view down first

    if (route.kind === 'cafe') {
      ui.showCafe();                                 // reveal #cafe-shell, hide #utility-view-root
      cafe.resume();                                 // setPaused(false) + background refresh
      cafe.applyRouteParams(route.params);
      return route;
    }

    cafe.pause();                                    // setPaused(true): canvas + bake stay mounted
    ui.showUtility(route.title);
    const view = views[route.view] || views.runs;
    mountedView = view;
    view.mount(ui.getUtilityRoot(), route.params);
    return route;
  }

  return { handle, parseHash };
}