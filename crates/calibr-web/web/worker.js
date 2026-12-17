// Off-main-thread Web Worker for FP64 FEA solving and 4-view HLR drawing projection.
// Uses standard ES module imports with no SharedArrayBuffer dependency (GitHub Pages safe).
import init, { WebStudioHandle } from "./pkg/calibr_web.js";

let handle = null;
let lastCst = null;
const sampleCstCache = new Map();

const readyPromise = (async () => {
  await init();
  handle = new WebStudioHandle();
})();

function formatError(err) {
  if (err instanceof Error) {
    return err.message || String(err);
  }
  return String(err);
}

function syncCst(cst, sampleId) {
  if (typeof cst !== "string" || cst.length === 0) {
    throw new Error("Missing CST source for worker compute");
  }
  if (cst === lastCst) {
    return false;
  }

  lastCst = null;
  if (sampleId && (!sampleCstCache.has(sampleId) || sampleCstCache.get(sampleId) === cst)) {
    handle.load_sample(sampleId);
    const sampleCst = handle.export_cst();
    sampleCstCache.set(sampleId, sampleCst);
    if (sampleCst === cst) {
      lastCst = cst;
      return true;
    }
  }

  handle.load_cst(cst);
  lastCst = cst;
  return true;
}

async function handleMessage(msg) {
  const { id, type, payload = {} } = msg;
  try {
    await readyPromise;
    let result;

    switch (type) {
      case "run_fea": {
        syncCst(payload.cst, payload.sampleId);
        const plotMode = payload.plotMode || "von_mises";
        const loadN = Number(payload.loadN);
        const feaSummaryJson = handle.run_fea(plotMode, loadN);
        const snapshotJson = handle.export_fea_snapshot_json();
        const summaryJson = handle.summary_json();
        result = { snapshotJson, feaSummaryJson, summaryJson };
        break;
      }

      case "set_fea_plot_mode": {
        syncCst(payload.cst, payload.sampleId);
        const plotMode = payload.plotMode || "von_mises";
        const currentSummary = JSON.parse(handle.summary_json());
        if (!currentSummary.fea) {
          const loadN = Number(payload.loadN || 1000);
          handle.run_fea(plotMode, loadN);
        } else {
          handle.set_fea_plot_mode(plotMode);
        }
        const snapshotJson = handle.export_fea_snapshot_json();
        const summaryJson = handle.summary_json();
        result = { snapshotJson, summaryJson };
        break;
      }

      case "build_drawing": {
        const cstChanged = syncCst(payload.cst, payload.sampleId);
        if (cstChanged || !handle.is_drawing_mode()) {
          handle.set_drawing_mode(true);
        }
        let sheetJson = handle.export_drawing_sheet_json();
        if (!sheetJson || sheetJson === "null") {
          handle.set_drawing_mode(true);
          sheetJson = handle.export_drawing_sheet_json();
        }
        if (!sheetJson || sheetJson === "null") {
          throw new Error("Worker returned an empty drawing sheet");
        }
        result = { sheetJson, summaryJson: handle.summary_json() };
        break;
      }

      default:
        throw new Error(`Unsupported worker request type: ${String(type)}`);
    }

    self.postMessage({ id, ok: true, result });
  } catch (err) {
    self.postMessage({ id, ok: false, error: formatError(err) });
  }
}

let queue = Promise.resolve();

self.onmessage = (event) => {
  const msg = event.data;
  if (!msg || msg.id === undefined || msg.id === null) {
    return;
  }
  queue = queue.then(() => handleMessage(msg));
};
