// static/js/app.js — Option A entry point.
// The Kissaten Café shell is the home route. cafeEngine is mounted ONCE (via the
// coordinator) and merely paused/resumed on navigation; the old views mount into
// #utility-view-root exactly as before.
import { initHealth } from './components/health.js';
import * as runsView from './views/runs.js';
import * as runDetailView from './views/runDetail.js';
import * as modelsView from './views/models.js';
import * as pipelinesView from './views/pipelines.js';
import * as pipelineEditorView from './views/pipelineEditor.js';
import * as lessonsView from './views/lessons.js';
import * as settingsView from './views/settings.js';
import cafeView from './views/cafeView.js';
import { mountCafeShell } from './views/cafeShell.js';
import { createRouteController } from './routing.js';

const VIEWS = {
  runs: runsView,
  runDetail: runDetailView,         // now reached via #/runs/:uuid/inspect
  models: modelsView,
  pipelines: pipelinesView,
  pipelineEditor: pipelineEditorView,
  lessons: lessonsView,
  settings: settingsView,
};

function init() {
  const cafeEl = document.getElementById('cafe-shell');
  const utilityEl = document.getElementById('utility-shell');
  const utilityRoot = document.getElementById('utility-view-root');
  const utilityTitle = document.getElementById('utility-title');

  const shell = mountCafeShell(cafeView);               // top bar, tabs, status strip
  initHealth(document.getElementById('health-mount-top'));
  cafeView.init(shell.canvasHost);                      // the ONLY engine.mount() in the app

  const controller = createRouteController({
    cafe: cafeView,
    views: VIEWS,
    ui: {
      showCafe() {
        utilityEl.hidden = true;
        cafeEl.hidden = false;
        document.body.classList.add('is-cafe');
        document.body.classList.remove('is-utility');
      },
      showUtility(title) {
        cafeEl.hidden = true;
        utilityEl.hidden = false;
        utilityTitle.textContent = title || '';
        document.body.classList.remove('is-cafe');
        document.body.classList.add('is-utility');
        document.getElementById('app').scrollTop = 0;      // #app is the scroll container (base.css: body overflow hidden)
      },
      getUtilityRoot: () => { utilityRoot.scrollTop = 0; return utilityRoot; },
    },
  });

  window.addEventListener('hashchange', () => controller.handle(location.hash));
  controller.handle(location.hash);
}

document.addEventListener('DOMContentLoaded', init);