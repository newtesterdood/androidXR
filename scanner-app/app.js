import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createDualSenseModel } from '../DecompositionVision/dualsense-preview/dualsense-model.js';

const MAX_LABELS = 5;
const HYSTERESIS_UNITS = 0.15;
const DETECT_INTERVAL_MS = 140;
const BARCODE_SCAN_INTERVAL_MS = 320;
const BARCODE_FORMATS = [
  'ean_13',
  'ean_8',
  'upc_a',
  'upc_e',
  'code_128',
  'code_39',
  'qr_code',
  'data_matrix',
];
const GESTURE_INTERVAL_MS = 220;
const OVERLAY_HAND_INTERVAL_MS = 55;
const PINCH_GRAB_RATIO = 0.36;
const PINCH_RELEASE_RATIO = 0.5;
const HAND_CURSOR_ALPHA = 0.42;
const GESTURE_COOLDOWN_MS = 700;
const BOX_TTL_MS = 480;
const BOX_SMOOTH_ALPHA = 0.42;
const MIN_SCORE = 0.3;
const IGNORED_LABELS = new Set(['person', 'bed', 'couch', 'dining table']);
const MAX_BOX_AREA_RATIO = 0.85;
const MIN_VISIBLE_RATIO = 0.3;
const DEFAULT_CAM_POS = [1.35, 1.05, 5.8];
const DUALSENSE_MODEL_ID = 'dualsense';
const REGISTRY_STORAGE_KEY = 'xr_scanner_registry_v1';
const LEGACY_EMBED_CACHE_KEYS = ['xr_scanner_embed_cache_v1', 'xr_scanner_embed_cache_v2', 'xr_scanner_embed_cache_v3'];
const EMBED_IDB_NAME = 'xr_scanner_embed_db';
const EMBED_IDB_STORE = 'prototypes';
const EMBED_CACHE_VERSION = 4;
const PROTO_DEDUPE_COSINE_MAX = 0.965;
const VISUAL_INSTANT_CONFIRM_SCORE = 0.78;
const SETTINGS_STORAGE_KEY = 'xr_scanner_settings_v1';
const PENDING_QUEUE_STORAGE_KEY = 'xr_scanner_pending_queue_v1';
const RECORD_RES_PRESETS = {
  '720p': { width: 1280, height: 720, bitrate: 4_000_000 },
  '1080p': { width: 1920, height: 1080, bitrate: 8_000_000 },
  '4K': { width: 3840, height: 2160, bitrate: 16_000_000 },
};
const VALID_DETECT_RES = new Set([480, 640, 720, 1080]);
const CAPTURE_MODE_CONFIG = {
  orbit: { totalSectors: 12, unit: 'angles' },
  rotate: { totalSectors: 12, unit: 'views' },
  surface: { totalSectors: 6, unit: 'sweeps' },
};
const VISUAL_MATCH_BOX_THRESHOLD = 0.64;
const VISUAL_MATCH_SCAN_THRESHOLD = 0.69;
const VISUAL_FALLBACK_INTERVAL_MS = 380;
const REGISTERED_HINTS = new Set(['remote']);
const CAPTURE_SECTORS = 12;
const CAPTURE_SECTOR_DEG = 360 / CAPTURE_SECTORS;
const CAPTURE_MIN_FRAMES = 2;
const CAPTURE_COMPLETE_PCT = 85;
const CAPTURE_SHARPNESS_MIN = 8.0;
const CAPTURE_CHECK_MS = 140;
const LIVE_SEG_INTERVAL_MS = 280;
const CAPTURE_DRAG_DEG_PER_PX = 0.75;
const ROTATE_NOVELTY_SIM_MAX = 0.88;
const SURFACE_NOVELTY_SIM_MAX = 0.9;
const NOVELTY_PIXEL_DIFF_MIN = 16;
const ROTATE_NOVELTY_COOLDOWN_MS = 420;
const SURFACE_NOVELTY_COOLDOWN_MS = 550;
const GESTURE_META = {
  Open_Palm: { emoji: '✋', name: 'Open Palm' },
  Closed_Fist: { emoji: '✊', name: 'Closed Fist' },
  Victory: { emoji: '✌️', name: 'Victory' },
  Thumb_Up: { emoji: '👍', name: 'Thumb Up' },
  Thumb_Down: { emoji: '👎', name: 'Thumb Down' },
  Pointing_Up: { emoji: '☝️', name: 'Point Up' },
  ILoveYou: { emoji: '🤟', name: 'I Love You' },
};
const DUALSENSE_MANUAL_URL =
  'https://www.playstation.com/en-us/support/hardware/dualsense-controller-support/';

const ui = {
  body: document.body,
  video: document.getElementById('camera-video'),
  fallback: document.getElementById('camera-fallback'),
  bboxLayer: document.getElementById('bbox-layer'),
  canvas: document.getElementById('three-canvas'),
  leaderSvg: document.getElementById('leader-svg'),
  labelsLayer: document.getElementById('labels-layer'),
  statusDot: document.getElementById('status-dot'),
  statusText: document.getElementById('status-text'),
  tierBadge: document.getElementById('tier-badge'),
  btnCamera: document.getElementById('btn-camera'),
  btnScanToggle: document.getElementById('btn-scan-toggle'),
  btnBarcode: document.getElementById('btn-barcode'),
  btnGestures: document.getElementById('btn-gestures'),
  btnOverlayHands: document.getElementById('btn-overlay-hands'),
  btnResetPose: document.getElementById('btn-reset-pose'),
  overlayGuidePill: document.getElementById('overlay-guide-pill'),
  btnHelp: document.getElementById('btn-help'),
  helpDialog: document.getElementById('help-dialog'),
  btnHelpClose: document.getElementById('btn-help-close'),
  handCursor: document.getElementById('hand-cursor'),
  handCursorTag: document.getElementById('hand-cursor-tag'),
  btnCapture3d: document.getElementById('btn-capture-3d'),
  btnDemoBox: document.getElementById('btn-demo-box'),
  btnCloseOverlay: document.getElementById('btn-close-overlay'),
  btnSettings: document.getElementById('btn-settings'),
  btnSettingsClose: document.getElementById('btn-settings-close'),
  settingsPopover: document.getElementById('settings-popover'),
  settingsRecordRes: document.getElementById('settings-record-res'),
  settingsDetectRes: document.getElementById('settings-detect-res'),
  settingsActualRes: document.getElementById('settings-actual-res'),
  settingsQueueStatus: document.getElementById('settings-queue-status'),
  btnExplodeToggle: document.getElementById('btn-explode-toggle'),
  btnResetPart: document.getElementById('btn-reset-part'),
  explodeSlider: document.getElementById('explode-slider'),
  explodeValue: document.getElementById('explode-value'),
  scanDock: document.getElementById('scan-dock'),
  overlayDock: document.getElementById('overlay-dock'),
  overlayDualsenseControls: document.getElementById('overlay-dualsense-controls'),
  overlayScannedControls: document.getElementById('overlay-scanned-controls'),
  scannedStatusBadge: document.getElementById('scanned-status-badge'),
  btnConfirmCapture: document.getElementById('btn-confirm-capture'),
  btnUpgrade3d: document.getElementById('btn-upgrade-3d'),
  btnRetakeCapture: document.getElementById('btn-retake-capture'),
  gesturePill: document.getElementById('gesture-pill'),
  gestureEmoji: document.getElementById('gesture-emoji'),
  gestureLabel: document.getElementById('gesture-label'),
  gestureAction: document.getElementById('gesture-action'),
  registerModal: document.getElementById('register-modal'),
  registerThumb: document.getElementById('register-thumb'),
  registerHint: document.getElementById('register-hint'),
  registerName: document.getElementById('register-name'),
  registerModel: document.getElementById('register-model'),
  btnRegisterCancel: document.getElementById('btn-register-cancel'),
  btnRegisterCapture: document.getElementById('btn-register-capture'),
  btnRegisterSave: document.getElementById('btn-register-save'),
  captureLayer: document.getElementById('capture-layer'),
  segCanvas: document.getElementById('seg-canvas'),
  captureModeBar: document.getElementById('capture-mode-bar'),
  inspectionProfileBar: document.getElementById('inspection-profile-bar'),
  captureProgressStrip: document.getElementById('capture-progress-strip'),
  segTargetDot: document.getElementById('seg-target-dot'),
  capturePct: document.getElementById('capture-pct'),
  captureCount: document.getElementById('capture-count'),
  captureRecBadge: document.getElementById('capture-rec-badge'),
  captureRecTime: document.getElementById('capture-rec-time'),
  capturePrompt: document.getElementById('capture-prompt'),
  segControls: document.getElementById('seg-controls'),
  segHint: document.getElementById('seg-hint'),
  segMetricChip: document.getElementById('seg-metric-chip'),
  btnClearMask: document.getElementById('btn-clear-mask'),
  captureDock: document.getElementById('capture-dock'),
  btnCaptureCancel: document.getElementById('btn-capture-cancel'),
  btnCaptureFinish: document.getElementById('btn-capture-finish'),
  btnCaptureReset: document.getElementById('btn-capture-reset'),
  captureSummaryModal: document.getElementById('capture-summary-modal'),
  btnCaptureSummaryCancel: document.getElementById('btn-capture-summary-cancel'),
  captureSummaryCoverage: document.getElementById('capture-summary-coverage'),
  captureSummaryVideo: document.getElementById('capture-summary-video'),
  captureThumbs: document.getElementById('capture-thumbs'),
  captureName: document.getElementById('capture-name'),
  captureModel: document.getElementById('capture-model'),
  captureSaveStatus: document.getElementById('capture-save-status'),
  btnCaptureSave: document.getElementById('btn-capture-save'),
  partInfo: document.getElementById('part-info'),
  partCategory: document.getElementById('part-category'),
  partName: document.getElementById('part-name'),
  partRole: document.getElementById('part-role'),
  manualLink: document.getElementById('manual-link'),
  barcodeCard: document.getElementById('barcode-card'),
  barcodeSourceBadge: document.getElementById('barcode-source-badge'),
  barcodeCodeText: document.getElementById('barcode-code-text'),
  barcodeBody: document.getElementById('barcode-body'),
  barcodeProductTitle: document.getElementById('barcode-product-title'),
  barcodeProductMeta: document.getElementById('barcode-product-meta'),
  btnBarcodeOpen3d: document.getElementById('btn-barcode-open-3d'),
  btnBarcodeCapture: document.getElementById('btn-barcode-capture'),
  btnBarcodeManual: document.getElementById('btn-barcode-manual'),
  btnBarcodeRescan: document.getElementById('btn-barcode-rescan'),
  btnBarcodeClose: document.getElementById('btn-barcode-close'),
  barcodeManualForm: document.getElementById('barcode-manual-form'),
  barcodeManualInput: document.getElementById('barcode-manual-input'),
};

const state = {
  mode: 'scanning',
  cameraStream: null,
  scanningEnabled: true,
  demoBoxEnabled: false,
  visionModule: null,
  detector: null,
  detectorLoading: false,
  embedder: null,
  embedderLoading: false,
  interactiveSegmenter: null,
  interactiveSegmenterLoading: false,
  interactiveSegmenterError: false,
  humanSegmenter: null,
  humanSegmenterLoading: false,
  lastVisualFallbackTime: 0,
  gestureRecognizer: null,
  gestureLoading: false,
  gesturesEnabled: false,
  lastGestureTime: 0,
  lastGestureTrigger: 0,
  lastGestureName: null,
  gestureHideTimer: null,
  lastDetectTime: 0,
  lastVideoTime: -1,
  barcodeEnabled: false,
  barcodeDetector: null,
  barcodeLoading: false,
  barcodeBusy: false,
  lastBarcodeTime: 0,
  lastBarcodeValue: null,
  activeBarcodeResult: null,
  explodeCurrent: 0,
  explodeTarget: 1,
  overlayKind: null,
  activeOverlayEntry: null,
  activeGlbUrl: null,
  selectedPartName: null,
  visibleLabelNames: new Set(),
  pendingRegister: null,
  registry: loadRegistry(),
  settings: loadSettings(),
  capture: {
    active: false,
    captureMode: 'orbit',
    inspectionProfile: 'general',
    hintLabel: 'scanned-object',
    hintName: '',
    baseAlpha: null,
    headingDeg: 0,
    signedSweepDeg: 0,
    dragOffsetDeg: 0,
    activeSector: 0,
    sectors: new Array(CAPTURE_SECTORS).fill(null),
    lockedVectors: [],
    lockedPixelSigs: [],
    lastNoveltyLockTime: 0,
    blurry: false,
    lastCheckTime: 0,
    dragging: false,
    pointerMoved: false,
    pointerDownX: 0,
    pointerDownY: 0,
    lastDragX: 0,
    orientationBound: false,
    recorder: null,
    videoChunks: [],
    videoBlob: null,
    videoMimeType: '',
    recStartTime: 0,
    maskArr: null,
    maskWidth: 0,
    maskHeight: 0,
    maskSourceData: null,
    maskDataUrl: null,
    maskBlob: null,
    maskEstimate: null,
    segmenting: false,
  },
};

function loadSettings() {
  const defaults = { recordRes: '1080p', detectRes: 720 };
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw);
    const recordRes = RECORD_RES_PRESETS[parsed?.recordRes] ? parsed.recordRes : defaults.recordRes;
    const detectRes = VALID_DETECT_RES.has(Number(parsed?.detectRes))
      ? Number(parsed.detectRes)
      : defaults.detectRes;
    return { recordRes, detectRes };
  } catch {
    return defaults;
  }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(state.settings));
  } catch (err) {
    console.warn('Could not persist settings:', err);
  }
}

function loadPendingQueue() {
  try {
    const raw = localStorage.getItem(PENDING_QUEUE_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function savePendingQueue(queue) {
  try {
    localStorage.setItem(PENDING_QUEUE_STORAGE_KEY, JSON.stringify(queue));
  } catch (err) {
    console.warn('Pending queue storage limit hit:', err);
    if (queue.length > 1) {
      savePendingQueue(queue.slice(-Math.max(1, Math.floor(queue.length / 2))));
    }
  }
  updateQueueStatusDisplay();
}

function updateQueueStatusDisplay() {
  if (!ui.settingsQueueStatus) return;
  const count = loadPendingQueue().length;
  ui.settingsQueueStatus.textContent =
    count > 0 ? `Offline queue: ${count} pending sync` : 'Offline queue: 0 pending';
}

function enqueuePendingCapture(payload) {
  const queue = loadPendingQueue();
  queue.push({ ...payload, queuedAt: Date.now() });
  const trimmed = queue.slice(-20);
  savePendingQueue(trimmed);
}

async function postJsonCapture(payload) {
  try {
    const res = await fetch('/api/captures', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json().catch(() => null);
    return { ok: true, data };
  } catch {
    enqueuePendingCapture(payload);
    return { ok: false, queued: true };
  }
}

function loadRegistry() {
  try {
    const raw = localStorage.getItem(REGISTRY_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveRegistry() {
  try {
    localStorage.setItem(REGISTRY_STORAGE_KEY, JSON.stringify(state.registry));
  } catch (err) {
    console.warn('Could not persist registry:', err);
  }
}

function findRegisteredMatch(rawLabel) {
  const key = (rawLabel || '').toLowerCase();
  if (!key || key === 'scanned-object' || key === 'object') return null;
  return state.registry.find((item) => item.rawLabel === key) || null;
}

// --- On-Device Few-Shot Visual Matching (Works Offline After Catalog Sync) ---
const visualPrototypes = new Map();
const catalogCache = new Map();
const embedScratch = document.createElement('canvas');
embedScratch.width = 160;
embedScratch.height = 160;
const embedScratchCtx = embedScratch.getContext('2d');

function getEntryGlbUrl(entry) {
  if (!entry) return null;
  return entry.modelGlbUrl || entry.previewGlbUrl || null;
}

function upsertCatalogEntry(raw) {
  if (!raw || !raw.id) return raw || null;
  const prev = catalogCache.get(raw.id) || {};
  const merged = { ...prev, ...raw };
  catalogCache.set(merged.id, merged);

  const proto = visualPrototypes.get(merged.id);
  if (proto) {
    proto.entry = merged;
    const cache = loadEmbedCache();
    if (cache[merged.id]) {
      cache[merged.id].entry = merged;
      saveEmbedCache(cache);
    }
  }

  let regChanged = false;
  for (let i = 0; i < state.registry.length; i++) {
    const item = state.registry[i];
    if (
      item.id === merged.id ||
      (merged.rawLabel &&
        merged.rawLabel !== 'scanned-object' &&
        merged.rawLabel !== 'object' &&
        item.rawLabel === merged.rawLabel)
    ) {
      state.registry[i] = { ...item, ...merged };
      regChanged = true;
    }
  }
  if (regChanged) saveRegistry();
  return merged;
}

async function refreshCatalogCache() {
  try {
    const res = await fetch('/api/catalog', { cache: 'no-store' });
    if (!res.ok) return [];
    const data = await res.json();
    const items = Array.isArray(data.items) ? data.items : [];
    for (const item of items) {
      upsertCatalogEntry(item);
    }
    return items;
  } catch {
    return [];
  }
}

function resolveTrackEntry(track) {
  if (!track) return null;
  if (track.entryId && catalogCache.has(track.entryId)) {
    return catalogCache.get(track.entryId);
  }
  if (track.entry?.id && catalogCache.has(track.entry.id)) {
    return catalogCache.get(track.entry.id);
  }
  if (track.rawLabel?.startsWith('visual:')) {
    const id = track.rawLabel.slice('visual:'.length);
    const cached = catalogCache.get(id) || visualPrototypes.get(id)?.entry;
    if (cached) return cached;
  }
  if (track.entry) return track.entry;
  const regMatch = findRegisteredMatch(track.rawLabel);
  if (regMatch?.id && catalogCache.has(regMatch.id)) {
    return catalogCache.get(regMatch.id);
  }
  return regMatch;
}

function getBoxCtaText(track) {
  const entry = resolveTrackEntry(track);
  if (getEntryGlbUrl(entry)) {
    return entry.modelGlbUrl ? 'Tap for 3D Model' : 'Tap for 3D Model';
  }
  if (track.modelId === DUALSENSE_MODEL_ID) return 'Tap to explode';
  return track.registered ? 'Registered' : 'Tap to register';
}

let embedDbPromise = null;

function openEmbedDb() {
  if (embedDbPromise) return embedDbPromise;
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  embedDbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(EMBED_IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(EMBED_IDB_STORE)) {
          db.createObjectStore(EMBED_IDB_STORE, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return embedDbPromise;
}

async function idbLoadAllPrototypes() {
  for (const legacyKey of LEGACY_EMBED_CACHE_KEYS) {
    try {
      localStorage.removeItem(legacyKey);
    } catch {}
  }
  const db = await openEmbedDb();
  if (!db) return [];
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(EMBED_IDB_STORE, 'readonly');
      const req = tx.objectStore(EMBED_IDB_STORE).getAll();
      req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
      req.onerror = () => resolve([]);
    } catch {
      resolve([]);
    }
  });
}

async function idbPutPrototype(record) {
  const db = await openEmbedDb();
  if (!db) return;
  await new Promise((resolve) => {
    try {
      const tx = db.transaction(EMBED_IDB_STORE, 'readwrite');
      tx.objectStore(EMBED_IDB_STORE).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

async function idbDeletePrototype(id) {
  const db = await openEmbedDb();
  if (!db) return;
  await new Promise((resolve) => {
    try {
      const tx = db.transaction(EMBED_IDB_STORE, 'readwrite');
      tx.objectStore(EMBED_IDB_STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

function cosineDot(a, b) {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) sum += a[i] * b[i];
  return sum;
}

function embedImageSource(source, sx, sy, sw, sh) {
  if (!state.embedder) return null;
  embedScratchCtx.clearRect(0, 0, 160, 160);
  if (arguments.length >= 5) {
    embedScratchCtx.drawImage(source, sx, sy, sw, sh, 0, 0, 160, 160);
  } else {
    embedScratchCtx.drawImage(source, 0, 0, 160, 160);
  }
  const res = state.embedder.embed(embedScratch);
  const vec = res.embeddings?.[0]?.floatEmbedding;
  return vec ? new Float32Array(vec) : null;
}

function loadImageElement(src) {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

async function ensureEmbedder() {
  if (state.embedder || state.embedderLoading) return state.embedder;
  state.embedderLoading = true;
  try {
    const { vision, fileset } = await getVisionKit();
    state.embedder = await vision.ImageEmbedder.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite',
        delegate: 'CPU',
      },
      runningMode: 'IMAGE',
      l2Normalize: true,
    });
    await syncVisualPrototypes();
  } catch (err) {
    console.warn('ImageEmbedder unavailable:', err);
  } finally {
    state.embedderLoading = false;
  }
  return state.embedder;
}

async function indexPrototypeFromDataUrls(entry, dataUrls) {
  if (!state.embedder || !dataUrls.length) return;
  const vectors = [];
  for (const url of dataUrls) {
    if (!url) continue;
    const img = await loadImageElement(url);
    if (!img) continue;
    const vec = embedImageSource(img);
    if (!vec) continue;
    if (vectors.some((prev) => cosineDot(vec, prev) > PROTO_DEDUPE_COSINE_MAX)) continue;
    vectors.push(vec);
  }
  if (!vectors.length) return;
  visualPrototypes.set(entry.id, { entry, vectors, urlCount: dataUrls.length });
  pruneOlderSameNamePrototypes();
  await idbPutPrototype({
    id: entry.id,
    version: EMBED_CACHE_VERSION,
    urlCount: dataUrls.length,
    entry,
    vectors,
  });
}

function entryTimestamp(entry) {
  const raw = entry?.createdAt;
  if (typeof raw === 'number') return raw > 1e12 ? raw : raw * 1000;
  if (typeof raw === 'string') {
    const parsed = Date.parse(raw);
    if (!Number.isNaN(parsed)) return parsed;
  }
  return 0;
}

function pruneOlderSameNamePrototypes() {
  const newestByName = new Map();
  for (const [id, proto] of visualPrototypes.entries()) {
    const key = (proto.entry?.name || id).trim().toLowerCase();
    const ts = entryTimestamp(proto.entry);
    const prev = newestByName.get(key);
    if (!prev || ts >= prev.ts) {
      newestByName.set(key, { id, ts });
    }
  }
  const keepIds = new Set([...newestByName.values()].map((v) => v.id));
  for (const id of [...visualPrototypes.keys()]) {
    if (!keepIds.has(id)) visualPrototypes.delete(id);
  }
}

async function syncVisualPrototypes() {
  const cachedRecords = await idbLoadAllPrototypes();
  for (const item of cachedRecords) {
    if (!item?.id || !item?.entry || !Array.isArray(item.vectors)) continue;
    if (item.version !== EMBED_CACHE_VERSION) {
      await idbDeletePrototype(item.id);
      continue;
    }
    if (item.entry.rawLabel === 'test-media') continue;
    if (!catalogCache.has(item.id)) catalogCache.set(item.id, item.entry);
    visualPrototypes.set(item.id, {
      entry: catalogCache.get(item.id) || item.entry,
      vectors: item.vectors.map((v) => (v instanceof Float32Array ? v : new Float32Array(v))),
      urlCount: Number(item.urlCount || item.vectors.length),
    });
  }

  try {
    const res = await fetch('/api/catalog', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    const serverItems = (data.items || []).filter((item) => item.rawLabel !== 'test-media');
    const serverIds = new Set(serverItems.map((i) => i.id));

    for (const id of [...visualPrototypes.keys()]) {
      if (!id.startsWith('reg_') && !serverIds.has(id)) {
        visualPrototypes.delete(id);
        await idbDeletePrototype(id);
      }
    }

    const newestServerByName = new Map();
    for (const item of serverItems) {
      const merged = upsertCatalogEntry(item);
      const key = (merged.name || merged.id).trim().toLowerCase();
      const ts = entryTimestamp(merged);
      const prev = newestServerByName.get(key);
      if (!prev || ts >= prev.ts) {
        newestServerByName.set(key, { entry: merged, ts });
      }
    }

    let added = 0;
    for (const { entry: merged } of newestServerByName.values()) {
      const urls = merged.cropUrls?.length ? merged.cropUrls : merged.frameUrls || [];
      if (!urls.length) continue;
      const existing = visualPrototypes.get(merged.id);
      if (existing && (existing.urlCount || existing.vectors.length) >= urls.length) {
        existing.entry = merged;
        continue;
      }
      await indexPrototypeFromDataUrls(merged, urls);
      if (visualPrototypes.has(merged.id)) added++;
    }
    pruneOlderSameNamePrototypes();
    if (added > 0 && state.mode === 'scanning') {
      setStatus(`Synced ${visualPrototypes.size} object${visualPrototypes.size === 1 ? '' : 's'} (offline ready)`, 'live');
    }
  } catch {
    pruneOlderSameNamePrototypes();
  }
}

const visualHitWindow = [];

function recordVisualTickHits(hitIds) {
  visualHitWindow.push(new Set(hitIds));
  if (visualHitWindow.length > 3) visualHitWindow.shift();
}

function isConfirmedVisualHit(entryId, sim) {
  if (sim >= VISUAL_INSTANT_CONFIRM_SCORE) return true;
  let count = 0;
  for (const tickSet of visualHitWindow) {
    if (tickSet.has(entryId)) count++;
  }
  return count >= 2;
}

function matchVectorToCatalog(vec, minScore) {
  if (!vec || visualPrototypes.size === 0) return null;
  const ordered = [...visualPrototypes.values()].sort(
    (a, b) => entryTimestamp(b.entry) - entryTimestamp(a.entry)
  );
  const newestTs = entryTimestamp(ordered[0]?.entry);
  let best = null;
  for (const proto of ordered) {
    let maxSim = -1;
    for (const ref of proto.vectors) {
      const sim = cosineDot(vec, ref);
      if (sim > maxSim) maxSim = sim;
    }
    if (maxSim < minScore) continue;
    // Give newer registrations precedence over older ones on close matches
    const ts = entryTimestamp(proto.entry);
    const isNewest = newestTs > 0 && ts === newestTs;
    const rankScore = maxSim + (isNewest ? 0.035 : 0);
    if (!best || rankScore > best.rankScore) {
      best = { entry: proto.entry, sim: maxSim, rankScore };
    }
  }
  return best ? { entry: best.entry, sim: best.sim } : null;
}

function scanFallbackRegions(frame) {
  if (!state.embedder || visualPrototypes.size === 0) return [];
  const dw = frame.dw;
  const dh = frame.dh;
  const minSide = Math.min(dw, dh);
  const small = Math.round(minSide * 0.34);
  const mid = Math.round(minSide * 0.52);
  const regions = [
    { x: (dw - small) * 0.5, y: (dh - small) * 0.5, w: small, h: small },
    { x: (dw - mid) * 0.5, y: (dh - mid) * 0.5, w: mid, h: mid },
  ];
  let bestHit = null;
  for (const r of regions) {
    const vec = embedImageSource(detectCanvas, r.x, r.y, r.w, r.h);
    const hit = matchVectorToCatalog(vec, VISUAL_MATCH_SCAN_THRESHOLD);
    if (hit && (!bestHit || hit.sim > bestHit.sim)) {
      bestHit = { hit, region: r };
    }
  }
  if (!bestHit) return [];
  const mapped = mapCropBoxToViewport(
    {
      originX: bestHit.region.x,
      originY: bestHit.region.y,
      width: bestHit.region.w,
      height: bestHit.region.h,
    },
    frame
  );
  const pct = Math.round(bestHit.hit.sim * 100);
  const resolvedEntry = catalogCache.get(bestHit.hit.entry.id) || bestHit.hit.entry;
  return [
    {
      ...mapped,
      rawLabel: `visual:${resolvedEntry.id}`,
      score: pct,
      label: `${resolvedEntry.name} (${pct}%)`,
      registered: true,
      modelId: resolvedEntry.modelId || null,
      entryId: resolvedEntry.id,
      entry: resolvedEntry,
    },
  ];
}

function captureBoxThumbnail(box) {
  const vw = ui.video.videoWidth;
  const vh = ui.video.videoHeight;
  if (!vw || !vh || ui.video.readyState < 2) return '';
  const rect = ui.video.getBoundingClientRect();
  const cw = rect.width || window.innerWidth;
  const ch = rect.height || window.innerHeight;
  const scale = Math.max(cw / vw, ch / vh);
  const offsetX = rect.left + (cw - vw * scale) * 0.5;
  const offsetY = rect.top + (ch - vh * scale) * 0.5;
  const sx = Math.max(0, (box.left - offsetX) / scale);
  const sy = Math.max(0, (box.top - offsetY) / scale);
  const sw = Math.max(16, Math.min(vw - sx, box.width / scale));
  const sh = Math.max(16, Math.min(vh - sy, box.height / scale));
  const snap = document.createElement('canvas');
  snap.width = 160;
  snap.height = 160;
  snap.getContext('2d').drawImage(ui.video, sx, sy, sw, sh, 0, 0, 160, 160);
  return snap.toDataURL('image/jpeg', 0.8);
}

function openRegisterModal(track) {
  const thumb = captureBoxThumbnail(track);
  state.pendingRegister = {
    trackId: track.id,
    rawLabel: (track.rawLabel || 'object').toLowerCase(),
    score: track.score || 0,
    thumb,
  };
  ui.registerThumb.src = thumb || '';
  ui.registerHint.textContent = `${state.pendingRegister.rawLabel} (${state.pendingRegister.score}%)`;
  ui.registerName.value = '';
  ui.registerModel.value = '';
  ui.registerModal.classList.remove('hidden');
  setTimeout(() => ui.registerName.focus(), 60);
}

function closeRegisterModal() {
  state.pendingRegister = null;
  ui.registerModal.classList.add('hidden');
}

function commitRegistration() {
  const pending = state.pendingRegister;
  if (!pending) return;
  const name = ui.registerName.value.trim();
  if (!name) {
    ui.registerName.focus();
    return;
  }
  const modelId = ui.registerModel.value || null;
  const entry = {
    id: `reg_${Date.now()}`,
    name,
    rawLabel: pending.rawLabel,
    modelId,
    createdAt: new Date().toISOString(),
  };
  state.registry = state.registry.filter((item) => item.rawLabel !== entry.rawLabel);
  state.registry.push(entry);
  saveRegistry();

  if (pending.thumb) {
    ensureEmbedder().then(() => indexPrototypeFromDataUrls(entry, [pending.thumb]));
    postJsonCapture({
      name: entry.name,
      rawLabel: entry.rawLabel,
      modelId: entry.modelId,
      capturePercent: 10,
      frames: [pending.thumb],
    });
  }

  for (const t of trackedBoxes.values()) {
    if (t.isDemo) continue;
    if ((t.rawLabel || '').toLowerCase() === entry.rawLabel) {
      t.registered = true;
      t.registeredName = entry.name;
      t.modelId = entry.modelId;
      t.entryId = entry.id;
      t.entry = entry;
      t.label = entry.name;
      t.el.className = 'bbox registered';
      t.tag.textContent = entry.name;
      t.cta.textContent = getBoxCtaText(t);
    }
  }
  closeRegisterModal();
  setStatus(`Registered: ${entry.name}`, 'live');
}

function setStatus(text, dotClass = '') {
  ui.statusText.textContent = text;
  ui.statusDot.className = 'status-dot' + (dotClass ? ` ${dotClass}` : '');
}

// --- Three.js Transparent Exploded Overlay ---
const renderer = new THREE.WebGLRenderer({
  canvas: ui.canvas,
  antialias: true,
  alpha: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 0);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 50);
camera.position.set(...DEFAULT_CAM_POS);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.enablePan = false;
controls.minDistance = 1.6;
controls.maxDistance = 11.0;
controls.target.set(0, 0, 0);

scene.add(new THREE.HemisphereLight(0xdff4ff, 0x1a2636, 0.9));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(3.2, 4.0, 4.5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38e8ff, 0.85);
rimLight.position.set(-3.0, 1.5, -3.5);
scene.add(rimLight);

const built = createDualSenseModel();
const root = built.root;
scene.add(root);

const scannedGroup = new THREE.Group();
scannedGroup.visible = false;
scene.add(scannedGroup);

const gltfLoader = new GLTFLoader();
let scannedLoadSeq = 0;

function disposeObject3D(obj) {
  obj.traverse((child) => {
    if (!child.isMesh) return;
    child.geometry?.dispose?.();
    const mats = Array.isArray(child.material) ? child.material : [child.material];
    for (const m of mats) {
      if (!m) continue;
      for (const val of Object.values(m)) {
        if (val && typeof val === 'object' && val.isTexture) val.dispose?.();
      }
      m.dispose?.();
    }
  });
}

function clearScannedGroup() {
  while (scannedGroup.children.length > 0) {
    const child = scannedGroup.children[0];
    scannedGroup.remove(child);
    disposeObject3D(child);
  }
}

function loadGlbIntoScannedGroup(url, { preserveCamera = false } = {}) {
  if (!url) return Promise.resolve(false);
  const seq = ++scannedLoadSeq;
  return new Promise((resolve, reject) => {
    gltfLoader.load(
      url,
      (gltf) => {
        if (seq !== scannedLoadSeq || state.mode !== 'overlay' || state.overlayKind !== 'scanned') {
          disposeObject3D(gltf.scene);
          resolve(false);
          return;
        }
        clearScannedGroup();
        const model = gltf.scene;
        model.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(model);
        const size = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(size);
        box.getCenter(center);
        const maxDim = Math.max(size.x, size.y, size.z);
        const scale = maxDim > 0 && Number.isFinite(maxDim) ? 2.6 / maxDim : 1;
        model.position.sub(center);
        model.traverse((child) => {
          if (child.isMesh && child.material) {
            const mats = Array.isArray(child.material) ? child.material : [child.material];
            for (const m of mats) {
              if (m) m.side = THREE.DoubleSide;
            }
          }
        });
        const wrapper = new THREE.Group();
        wrapper.add(model);
        wrapper.scale.setScalar(scale);
        scannedGroup.add(wrapper);
        scannedGroup.visible = true;
        state.activeGlbUrl = url;
        if (!preserveCamera) resetOverlayCamera();
        resolve(true);
      },
      undefined,
      (err) => {
        if (seq === scannedLoadSeq) {
          console.warn('Failed to load scanned GLB:', url, err);
          if (state.mode === 'overlay' && state.overlayKind === 'scanned') {
            setStatus('3D preview failed to load', 'overlay');
          }
        }
        reject(err);
      }
    );
  });
}

const parts = built.parts.map((obj) => {
  const restPos = new THREE.Vector3(...(obj.userData.restPos ?? [0, 0, 0]));
  const explodeVec = new THREE.Vector3(...(obj.userData.explodeVec ?? [0, 0, 0]));
  const anchorOffset = new THREE.Vector3(...(obj.userData.anchorOffset ?? [0, 0, 0]));
  const materials = [];
  obj.traverse((child) => {
    if (child.isMesh && child.material) {
      const cloned = Array.isArray(child.material)
        ? child.material.map((m) => m.clone())
        : child.material.clone();
      child.material = cloned;
      const list = Array.isArray(cloned) ? cloned : [cloned];
      for (const m of list) {
        materials.push({
          mat: m,
          baseOpacity: m.opacity ?? 1,
          baseTransparent: m.transparent ?? false,
          baseEmissive: m.emissive ? m.emissive.clone() : null,
          baseEmissiveIntensity: m.emissiveIntensity ?? 0,
        });
      }
      child.userData.partName = obj.name;
    }
  });
  return {
    name: obj.name,
    label: obj.userData.label || obj.name,
    role: obj.userData.role || '',
    category: obj.userData.category || 'Component',
    object: obj,
    restPos,
    explodeVec,
    anchorOffset,
    manualOffset: new THREE.Vector3(),
    materials,
  };
});

const labelEls = new Map();
for (const part of parts) {
  const el = document.createElement('button');
  el.type = 'button';
  el.className = 'part-label hidden';
  el.textContent = part.label;
  el.addEventListener('click', () => selectPart(part.name));
  ui.labelsLayer.appendChild(el);
  labelEls.set(part.name, el);
}

function selectPart(partName) {
  state.selectedPartName = state.selectedPartName === partName ? null : partName;
  const active = parts.find((p) => p.name === state.selectedPartName) || null;

  for (const part of parts) {
    const isSelected = active?.name === part.name;
    const dim = active !== null && !isSelected;
    for (const entry of part.materials) {
      entry.mat.transparent = dim ? true : entry.baseTransparent;
      entry.mat.opacity = dim ? Math.min(entry.baseOpacity, 0.22) : entry.baseOpacity;
      if (entry.baseEmissive && entry.mat.emissive) {
        if (isSelected) {
          entry.mat.emissive.setHex(0x1f8fb0);
          entry.mat.emissiveIntensity = Math.max(entry.baseEmissiveIntensity, 0.35);
        } else {
          entry.mat.emissive.copy(entry.baseEmissive);
          entry.mat.emissiveIntensity = entry.baseEmissiveIntensity;
        }
      }
    }
    labelEls.get(part.name)?.classList.toggle('active', isSelected);
  }

  if (active) {
    ui.partCategory.textContent = active.category;
    ui.partName.textContent = active.label;
    ui.partRole.textContent = active.role;
    ui.manualLink.href = DUALSENSE_MANUAL_URL;
    ui.partInfo.classList.remove('hidden');
  } else {
    ui.partInfo.classList.add('hidden');
  }
}

function applyExplodeFactor(t) {
  for (const part of parts) {
    part.object.position
      .copy(part.restPos)
      .addScaledVector(part.explodeVec, t)
      .add(part.manualOffset);
  }
}

function resetOverlayPose() {
  for (const part of parts) {
    part.manualOffset.set(0, 0, 0);
  }
  root.position.set(0, 0, 0);
  root.rotation.set(0, 0, 0);
  root.scale.set(1, 1, 1);
  scannedGroup.position.set(0, 0, 0);
  scannedGroup.rotation.set(0, 0, 0);
  scannedGroup.scale.set(1, 1, 1);
  releaseHandGrab();
  applyExplodeFactor(state.explodeCurrent);
  resetOverlayCamera();
}

function resetOverlayCamera() {
  const aspect = window.innerWidth / Math.max(1, window.innerHeight);
  const z = aspect < 0.75 ? 7.6 : DEFAULT_CAM_POS[2];
  camera.position.set(DEFAULT_CAM_POS[0], DEFAULT_CAM_POS[1], z);
  controls.target.set(0, 0, 0);
  controls.update();
}

function setExplodeTarget(v) {
  state.explodeTarget = v;
  ui.explodeSlider.value = String(Math.round(v * 100));
  ui.explodeValue.textContent = `${Math.round(v * 100)}%`;
  ui.btnExplodeToggle.textContent = v > 0.5 ? 'Assemble' : 'Explode';
}

function syncScannedOverlayControls() {
  const entry = state.activeOverlayEntry;
  const rawStatus = String(entry?.modelStatus || '').toLowerCase();
  const isBuilding = rawStatus === 'building' || rawStatus === 'queued' || rawStatus === 'processing';
  const isFailed = rawStatus === 'failed' || rawStatus === 'error';
  const hasHighRes = Boolean(entry?.modelGlbUrl) || rawStatus === 'ready';
  const isConfirmed = Boolean(entry?.confirmed);

  if (isBuilding) {
    ui.scannedStatusBadge.textContent = 'Building High-Res 3D…';
    ui.scannedStatusBadge.className = 'model-status-badge status-building';
  } else if (isFailed) {
    ui.scannedStatusBadge.textContent = '3D Build Failed';
    ui.scannedStatusBadge.className = 'model-status-badge status-error';
  } else if (hasHighRes) {
    ui.scannedStatusBadge.textContent = 'High-Res 3D Ready';
    ui.scannedStatusBadge.className = 'model-status-badge status-ready';
  } else if (isConfirmed) {
    ui.scannedStatusBadge.textContent = 'Confirmed ✓';
    ui.scannedStatusBadge.className = 'model-status-badge status-confirmed';
  } else {
    ui.scannedStatusBadge.textContent = 'Preview 3D';
    ui.scannedStatusBadge.className = 'model-status-badge status-preview';
  }

  if (isConfirmed) {
    ui.btnConfirmCapture.textContent = 'Confirmed ✓';
    ui.btnConfirmCapture.disabled = true;
    ui.btnConfirmCapture.className = 'glass-btn btn-confirmed';
  } else {
    ui.btnConfirmCapture.textContent = 'Confirm Capture ✓';
    ui.btnConfirmCapture.disabled = !entry?.id;
    ui.btnConfirmCapture.className = 'glass-btn btn-primary';
  }

  if (isBuilding) {
    ui.btnUpgrade3d.textContent = 'Building…';
    ui.btnUpgrade3d.disabled = true;
    ui.btnUpgrade3d.className = 'glass-btn';
  } else if (hasHighRes) {
    ui.btnUpgrade3d.textContent = 'High-Res Ready';
    ui.btnUpgrade3d.disabled = true;
    ui.btnUpgrade3d.className = 'glass-btn btn-confirmed';
  } else if (isFailed) {
    ui.btnUpgrade3d.textContent = 'Retry 3D Build';
    ui.btnUpgrade3d.disabled = !entry?.id;
    ui.btnUpgrade3d.className = 'glass-btn btn-accent';
  } else {
    ui.btnUpgrade3d.textContent = 'Upgrade 3D (Async)';
    ui.btnUpgrade3d.disabled = !entry?.id;
    ui.btnUpgrade3d.className = 'glass-btn btn-accent';
  }
}

function openOverlay(labelTitle) {
  scannedLoadSeq++;
  state.mode = 'overlay';
  state.overlayKind = 'dualsense';
  state.activeOverlayEntry = null;
  state.activeGlbUrl = null;
  root.visible = true;
  scannedGroup.visible = false;

  ui.body.classList.remove('mode-scanning', 'mode-capture');
  ui.body.classList.add('mode-overlay');
  ui.scanDock.classList.add('hidden');
  ui.captureDock.classList.add('hidden');
  ui.overlayDock.classList.remove('hidden', 'scanned-overlay');
  ui.overlayDualsenseControls.classList.remove('hidden');
  ui.overlayScannedControls.classList.add('hidden');
  ui.btnCloseOverlay.classList.remove('hidden');
  ui.btnDemoBox.classList.add('hidden');
  ui.btnCapture3d.classList.add('hidden');

  state.explodeCurrent = 0;
  resetOverlayPose();
  setExplodeTarget(1);
  selectPart(null);
  updateOverlayGuidePill();
  setStatus(labelTitle || 'DualSense CFI-ZCT1W', 'overlay');
}

function openScannedOverlay(entry) {
  const resolved = entry?.id ? upsertCatalogEntry(entry) : entry;
  const glbUrl = getEntryGlbUrl(resolved);
  if (!glbUrl) {
    setStatus('No 3D preview available yet', 'live');
    return;
  }

  state.mode = 'overlay';
  state.overlayKind = 'scanned';
  state.activeOverlayEntry = resolved;
  state.activeGlbUrl = null;
  root.visible = false;
  scannedGroup.visible = true;

  ui.body.classList.remove('mode-scanning', 'mode-capture');
  ui.body.classList.add('mode-overlay');
  ui.scanDock.classList.add('hidden');
  ui.captureDock.classList.add('hidden');
  ui.captureLayer.classList.add('hidden');
  ui.captureSummaryModal.classList.add('hidden');
  ui.overlayDock.classList.remove('hidden');
  ui.overlayDock.classList.add('scanned-overlay');
  ui.overlayDualsenseControls.classList.add('hidden');
  ui.overlayScannedControls.classList.remove('hidden');
  ui.btnCloseOverlay.classList.remove('hidden');
  ui.btnDemoBox.classList.add('hidden');
  ui.btnCapture3d.classList.add('hidden');

  selectPart(null);
  releaseHandGrab();
  hideHandCursor();
  ui.leaderSvg.innerHTML = '';
  for (const el of labelEls.values()) el.classList.add('hidden');

  syncScannedOverlayControls();
  resetOverlayPose();
  updateOverlayGuidePill();
  clearScannedGroup();
  const title = resolved.name || 'Scanned 3D';
  setStatus(`Loading 3D: ${title}…`, 'overlay');
  loadGlbIntoScannedGroup(glbUrl)
    .then((loaded) => {
      if (loaded && state.mode === 'overlay' && state.overlayKind === 'scanned') {
        setStatus(title, 'overlay');
      }
    })
    .catch(() => {});
}

async function confirmActiveCapture() {
  const entry = state.activeOverlayEntry;
  if (!entry?.id || entry.confirmed) return;
  ui.btnConfirmCapture.disabled = true;
  ui.btnConfirmCapture.textContent = 'Confirming…';
  try {
    const res = await fetch(`/api/captures/${encodeURIComponent(entry.id)}/confirm`, {
      method: 'POST',
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json().catch(() => null);
    const updated = upsertCatalogEntry({
      ...entry,
      ...(data?.entry || {}),
      confirmed: true,
    });
    if (state.activeOverlayEntry?.id === entry.id) {
      state.activeOverlayEntry = updated;
      syncScannedOverlayControls();
    }
    setStatus(`Confirmed: ${updated.name || entry.name}`, 'overlay');
  } catch (err) {
    console.warn('Confirm capture failed:', err);
    setStatus('Confirm failed — retry', 'overlay');
    syncScannedOverlayControls();
  }
}

async function upgradeActiveCapture3d() {
  const entry = state.activeOverlayEntry;
  if (!entry?.id) return;
  const curStatus = String(entry.modelStatus || '').toLowerCase();
  if (curStatus === 'building' || curStatus === 'queued' || curStatus === 'processing') return;

  const optimistic = upsertCatalogEntry({ ...entry, modelStatus: 'building' });
  if (state.activeOverlayEntry?.id === entry.id) {
    state.activeOverlayEntry = optimistic;
    syncScannedOverlayControls();
  }
  setStatus(`Building High-Res 3D: ${entry.name || 'Object'}…`, 'overlay');

  try {
    const res = await fetch(`/api/captures/${encodeURIComponent(entry.id)}/build-3d`, {
      method: 'POST',
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json().catch(() => null);
    const nextStatus = data?.entry?.modelStatus || data?.status || 'building';
    const updated = upsertCatalogEntry({
      ...optimistic,
      ...(data?.entry || {}),
      modelStatus: nextStatus,
    });
    if (state.activeOverlayEntry?.id === entry.id) {
      state.activeOverlayEntry = updated;
      syncScannedOverlayControls();
      if (updated.modelGlbUrl && updated.modelGlbUrl !== state.activeGlbUrl) {
        loadGlbIntoScannedGroup(updated.modelGlbUrl, { preserveCamera: true })
          .then((ok) => {
            if (ok && state.activeOverlayEntry?.id === updated.id) {
              setStatus(`High-Res 3D Ready: ${updated.name || 'Object'}`, 'overlay');
            }
          })
          .catch(() => {});
      }
    }
  } catch (err) {
    console.warn('Async 3D build request failed:', err);
    const failed = upsertCatalogEntry({ ...entry, modelStatus: 'failed' });
    if (state.activeOverlayEntry?.id === entry.id) {
      state.activeOverlayEntry = failed;
      syncScannedOverlayControls();
    }
    setStatus('3D build failed to start', 'overlay');
  }
}

function retakeActiveCapture() {
  const entry = state.activeOverlayEntry;
  const hintLabel = entry?.rawLabel || 'scanned-object';
  const hintName = entry?.name || '';
  if (entry?.captureMode && CAPTURE_MODE_CONFIG[entry.captureMode]) {
    state.capture.captureMode = entry.captureMode;
  }
  if (
    entry?.inspectionProfile &&
    ['general', 'corrosion', 'road_damage'].includes(entry.inspectionProfile)
  ) {
    state.capture.inspectionProfile = entry.inspectionProfile;
  }
  closeOverlay();
  startCaptureMode({ hintLabel, hintName });
}

function closeOverlay() {
  scannedLoadSeq++;
  state.mode = 'scanning';
  state.overlayKind = null;
  state.activeOverlayEntry = null;
  state.activeGlbUrl = null;
  scannedGroup.visible = false;
  root.visible = true;

  ui.body.classList.remove('mode-overlay');
  ui.body.classList.add('mode-scanning');
  ui.overlayDock.classList.add('hidden');
  ui.overlayDock.classList.remove('scanned-overlay');
  ui.overlayDualsenseControls.classList.remove('hidden');
  ui.overlayScannedControls.classList.add('hidden');
  ui.scanDock.classList.remove('hidden');
  ui.btnCloseOverlay.classList.add('hidden');
  ui.btnDemoBox.classList.remove('hidden');
  ui.btnCapture3d.classList.remove('hidden');
  selectPart(null);
  releaseHandGrab();
  hideHandCursor();
  ui.leaderSvg.innerHTML = '';
  for (const el of labelEls.values()) el.classList.add('hidden');

  if (state.cameraStream) {
    setStatus(state.scanningEnabled ? 'Scanning' : 'Paused', state.scanningEnabled ? 'live' : '');
  } else {
    setStatus(state.demoBoxEnabled ? 'Demo ready' : 'Idle');
  }
}

const raycaster = new THREE.Raycaster();
const pointerDownPos = new THREE.Vector2();
ui.canvas.addEventListener('pointerdown', (e) => {
  pointerDownPos.set(e.clientX, e.clientY);
});
ui.canvas.addEventListener('pointerup', (e) => {
  if (state.mode !== 'overlay' || state.overlayKind !== 'dualsense') return;
  if (Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y) > 6) return;
  const ndc = new THREE.Vector2(
    (e.clientX / window.innerWidth) * 2 - 1,
    -(e.clientY / window.innerHeight) * 2 + 1
  );
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects(root.children, true);
  const hitName = hits[0]?.object?.userData?.partName || null;
  selectPart(hitName);
});

const tmpWorld = new THREE.Vector3();
const tmpProj = new THREE.Vector3();

function updateClosestLabels() {
  if (state.mode !== 'overlay' || state.overlayKind !== 'dualsense') return;

  const w = window.innerWidth;
  const h = window.innerHeight;
  const ranked = parts.map((part) => {
    tmpWorld.copy(part.anchorOffset);
    part.object.localToWorld(tmpWorld);
    const dist = camera.position.distanceTo(tmpWorld);
    const effective = state.visibleLabelNames.has(part.name) ? dist - HYSTERESIS_UNITS : dist;
    tmpProj.copy(tmpWorld).project(camera);
    return {
      part,
      effective,
      inFront: tmpProj.z >= -1 && tmpProj.z <= 1,
      sx: (tmpProj.x * 0.5 + 0.5) * w,
      sy: (-tmpProj.y * 0.5 + 0.5) * h,
    };
  });

  const chosen = ranked
    .filter((r) => r.inFront)
    .sort((a, b) => a.effective - b.effective)
    .slice(0, MAX_LABELS);

  state.visibleLabelNames = new Set(chosen.map((c) => c.part.name));

  const leftRail = [];
  const rightRail = [];
  for (const item of chosen) {
    if (item.sx < w * 0.5) leftRail.push(item);
    else rightRail.push(item);
  }

  const minY = 66;
  const maxY = h - 140;
  const gap = 36;
  const layoutRail = (rail) => {
    rail.sort((a, b) => a.sy - b.sy);
    for (let i = 0; i < rail.length; i++) {
      rail[i].ly = Math.max(minY, Math.min(maxY, rail[i].sy));
      if (i > 0 && rail[i].ly - rail[i - 1].ly < gap) {
        rail[i].ly = rail[i - 1].ly + gap;
      }
    }
    for (let i = rail.length - 1; i >= 0; i--) {
      if (rail[i].ly > maxY) rail[i].ly = maxY;
      if (i < rail.length - 1 && rail[i + 1].ly - rail[i].ly < gap) {
        rail[i].ly = rail[i + 1].ly - gap;
      }
    }
  };
  layoutRail(leftRail);
  layoutRail(rightRail);

  for (const [name, el] of labelEls.entries()) {
    el.classList.toggle('hidden', !state.visibleLabelNames.has(name));
  }

  let svg = '';
  const renderRail = (rail, isLeft) => {
    const padX = w < 560 ? 10 : 20;
    for (const item of rail) {
      const el = labelEls.get(item.part.name);
      const labelW = Math.min(w < 560 ? 126 : 158, el.offsetWidth || 120);
      const lx = isLeft ? padX : w - padX - labelW;
      const anchorX = isLeft ? lx + labelW : lx;
      const elbowX = isLeft ? Math.min(item.sx, anchorX + 26) : Math.max(item.sx, anchorX - 26);

      el.style.left = `${Math.round(lx)}px`;
      el.style.top = `${Math.round(item.ly - 13)}px`;

      const stroke = item.part.name === state.selectedPartName ? '#38e8ff' : 'rgba(200, 240, 255, 0.72)';
      svg += `<polyline points="${anchorX},${item.ly} ${elbowX},${item.ly} ${item.sx},${item.sy}" fill="none" stroke="${stroke}" stroke-width="1.4" />`;
      svg += `<circle cx="${item.sx}" cy="${item.sy}" r="3.6" fill="${stroke}" />`;
    }
  };
  renderRail(leftRail, true);
  renderRail(rightRail, false);
  ui.leaderSvg.innerHTML = svg;
}

// --- Live Camera, Object Detection & Hand Gestures ---
let visionFilesetPromise = null;

async function getVisionKit() {
  if (!state.visionModule) {
    state.visionModule = await import(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs'
    );
  }
  if (!visionFilesetPromise) {
    visionFilesetPromise = state.visionModule.FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
    );
  }
  return { vision: state.visionModule, fileset: await visionFilesetPromise };
}

async function ensureDetector() {
  if (state.detector || state.detectorLoading) return state.detector;
  state.detectorLoading = true;
  setStatus('Loading detector…', 'live');
  try {
    const { vision, fileset } = await getVisionKit();
    state.detector = await vision.ObjectDetector.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite',
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      scoreThreshold: MIN_SCORE,
      maxResults: 6,
    });
    setStatus('Scanning', 'live');
    ensureEmbedder();
  } catch (err) {
    console.warn('Object detector failed to load; Demo Box remains available.', err);
    setStatus('Camera live (Demo Box ready)', 'live');
  } finally {
    state.detectorLoading = false;
  }
  return state.detector;
}

async function ensureGestureRecognizer() {
  if (state.gestureRecognizer || state.gestureLoading) return state.gestureRecognizer;
  state.gestureLoading = true;
  ui.btnGestures.textContent = 'Hands: …';
  try {
    const { vision, fileset } = await getVisionKit();
    state.gestureRecognizer = await vision.GestureRecognizer.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task',
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  } catch (err) {
    console.warn('Gesture recognizer failed to load:', err);
    state.gesturesEnabled = false;
    syncGestureButtons('Hands: Err');
  } finally {
    state.gestureLoading = false;
  }
  if (state.gestureRecognizer) {
    syncGestureButtons();
  }
  return state.gestureRecognizer;
}

function syncGestureButtons(overrideText = null) {
  const txt = overrideText || (state.gesturesEnabled ? 'Hands: On' : 'Hands: Off');
  for (const btn of [ui.btnGestures, ui.btnOverlayHands]) {
    if (!btn) continue;
    btn.textContent = txt;
    btn.classList.toggle('btn-accent', state.gesturesEnabled && !overrideText);
  }
  updateOverlayGuidePill();
}

function updateOverlayGuidePill() {
  if (!ui.overlayGuidePill) return;
  const handsOn = state.gesturesEnabled && !state.gestureLoading;
  ui.overlayGuidePill.classList.toggle('hands-active', handsOn);
  if (handsOn) {
    ui.overlayGuidePill.textContent =
      state.overlayKind === 'dualsense'
        ? 'Pinch part to hold & move · Fist + drag to rotate · 2-hand pinch to scale'
        : 'Pinch model to move · Fist + drag to rotate · 2-hand pinch to scale';
  } else {
    ui.overlayGuidePill.textContent =
      state.overlayKind === 'dualsense'
        ? 'Drag to orbit · Pinch to zoom · Tap part to inspect · Tap Hands to grab'
        : 'Drag to orbit · Pinch to zoom · Tap Upgrade HD for full 360° mesh';
  }
}

function showGestureFeedback(gestureName, actionText) {
  const meta = GESTURE_META[gestureName] || { emoji: '🖐️', name: gestureName };
  ui.gestureEmoji.textContent = meta.emoji;
  ui.gestureLabel.textContent = meta.name;
  ui.gestureAction.textContent = actionText || '';
  ui.gesturePill.classList.remove('hidden');
  clearTimeout(state.gestureHideTimer);
  state.gestureHideTimer = setTimeout(() => {
    ui.gesturePill.classList.add('hidden');
  }, 1100);
}

function handleGesture(gestureName, now) {
  if (!gestureName || gestureName === 'None') {
    state.lastGestureName = null;
    return;
  }

  let actionText = '';
  const canTrigger =
    gestureName !== state.lastGestureName ||
    now - state.lastGestureTrigger >= GESTURE_COOLDOWN_MS;

  if (canTrigger) {
    if (state.mode === 'overlay') {
      if (handGrab.active) return;
      if (gestureName === 'Open_Palm' && state.overlayKind === 'dualsense') {
        setExplodeTarget(1);
        actionText = 'Explode';
      } else if (gestureName === 'Victory') {
        resetOverlayPose();
        actionText = 'Reset Pose';
      } else if (gestureName === 'Thumb_Down') {
        closeOverlay();
        actionText = 'Close 3D';
      }
    } else if (gestureName === 'Thumb_Up' || gestureName === 'Pointing_Up') {
      const target = [...trackedBoxes.values()].find(
        (t) => t.modelId === DUALSENSE_MODEL_ID || Boolean(getEntryGlbUrl(resolveTrackEntry(t)))
      );
      if (target) {
        if (target.modelId === DUALSENSE_MODEL_ID) {
          openOverlay(target.label || 'DualSense CFI-ZCT1W');
        } else {
          openScannedOverlay(resolveTrackEntry(target));
        }
        actionText = 'Open 3D';
      } else {
        actionText = 'No 3D object detected';
      }
    }
    if (actionText) {
      state.lastGestureTrigger = now;
      state.lastGestureName = gestureName;
    }
  }

  showGestureFeedback(gestureName, actionText);
}

async function toggleGestures() {
  state.gesturesEnabled = !state.gesturesEnabled;
  syncGestureButtons();
  if (state.gesturesEnabled) {
    await ensureGestureRecognizer();
  } else {
    ui.gesturePill.classList.add('hidden');
    releaseHandGrab();
    hideHandCursor();
  }
}

const handCursorState = {
  visible: false,
  x: 0,
  y: 0,
  pinching: false,
  fist: false,
  lastSeen: 0,
};

const handGrab = {
  active: false,
  mode: null,
  part: null,
  targetGroup: null,
  plane: new THREE.Plane(),
  grabStartWorld: new THREE.Vector3(),
  startManualOffset: new THREE.Vector3(),
  startGroupPos: new THREE.Vector3(),
  startGroupRot: new THREE.Euler(),
  startGroupScale: 1,
  startPalmScale: 0.15,
  startScreenX: 0,
  startScreenY: 0,
  startTwoHandDist: 1,
  startTwoHandAngle: 0,
};

const _handRaycaster = new THREE.Raycaster();
const _handNdc = new THREE.Vector2();
const _handHitWorld = new THREE.Vector3();
const _camForward = new THREE.Vector3();
const _partWorldPos = new THREE.Vector3();
const _worldDelta = new THREE.Vector3();
const _localDelta = new THREE.Vector3();
const _invRootQuat = new THREE.Quaternion();

function getActiveOverlayGroup() {
  return state.overlayKind === 'scanned' ? scannedGroup : root;
}

function hideHandCursor() {
  handCursorState.visible = false;
  handCursorState.pinching = false;
  handCursorState.fist = false;
  ui.handCursor?.classList.add('hidden');
  ui.handCursor?.classList.remove('is-hover', 'is-grabbing');
}

function updateHandCursorUi(x, y, modeClass, tagText) {
  if (!ui.handCursor) return;
  ui.handCursor.classList.remove('hidden');
  ui.handCursor.classList.toggle('is-hover', modeClass === 'hover');
  ui.handCursor.classList.toggle('is-grabbing', modeClass === 'grabbing');
  ui.handCursor.style.left = `${x}px`;
  ui.handCursor.style.top = `${y}px`;
  if (ui.handCursorTag) ui.handCursorTag.textContent = tagText;
}

function releaseHandGrab() {
  handGrab.active = false;
  handGrab.mode = null;
  handGrab.part = null;
  handGrab.targetGroup = null;
  controls.enabled = true;
}

function mapNormalizedLandmarkToViewport(nx, ny, crop) {
  if (crop) {
    const mapped = mapCropBoxToViewport(
      { originX: nx * crop.dw, originY: ny * crop.dh, width: 1, height: 1 },
      crop
    );
    return { x: mapped.left, y: mapped.top };
  }
  return { x: nx * window.innerWidth, y: ny * window.innerHeight };
}

function raycastDualSensePartAtScreen(sx, sy) {
  if (state.overlayKind !== 'dualsense') return null;
  _handNdc.set((sx / window.innerWidth) * 2 - 1, -(sy / window.innerHeight) * 2 + 1);
  _handRaycaster.setFromCamera(_handNdc, camera);
  const hits = _handRaycaster.intersectObjects(root.children, true);
  const hitName = hits[0]?.object?.userData?.partName;
  if (hitName) {
    return parts.find((p) => p.name === hitName) || null;
  }
  let closest = null;
  let bestDist = 48;
  for (const part of parts) {
    part.object.getWorldPosition(_partWorldPos);
    const proj = _partWorldPos.clone().project(camera);
    if (proj.z > 1) continue;
    const px = (proj.x * 0.5 + 0.5) * window.innerWidth;
    const py = (-proj.y * 0.5 + 0.5) * window.innerHeight;
    const d = Math.hypot(px - sx, py - sy);
    if (d < bestDist) {
      bestDist = d;
      closest = part;
    }
  }
  return closest;
}

function extractHandState(landmarks, gestureObj, crop, prevPinching) {
  const wrist = landmarks[0];
  const thumbTip = landmarks[4];
  const indexTip = landmarks[8];
  const midMcp = landmarks[9];
  const palmScale = Math.max(0.05, Math.hypot(wrist.x - midMcp.x, wrist.y - midMcp.y));
  const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);
  const pinchRatio = pinchDist / palmScale;
  const pinching = prevPinching ? pinchRatio < PINCH_RELEASE_RATIO : pinchRatio < PINCH_GRAB_RATIO;
  const gestureName = gestureObj?.score >= 0.55 ? gestureObj.categoryName : null;
  const fist = !pinching && gestureName === 'Closed_Fist';
  const midNx = (thumbTip.x + indexTip.x) * 0.5;
  const midNy = (thumbTip.y + indexTip.y) * 0.5;
  const pt = mapNormalizedLandmarkToViewport(midNx, midNy, crop);
  return { sx: pt.x, sy: pt.y, palmScale, pinchRatio, pinching, fist, gestureName };
}

function intersectHandPlane(sx, sy, plane, outVec) {
  _handNdc.set((sx / window.innerWidth) * 2 - 1, -(sy / window.innerHeight) * 2 + 1);
  _handRaycaster.setFromCamera(_handNdc, camera);
  return _handRaycaster.ray.intersectPlane(plane, outVec) !== null;
}

function processOverlayHandPose(res, crop, now) {
  const allLandmarks = res?.landmarks || [];
  if (!allLandmarks.length) {
    if (now - handCursorState.lastSeen > 350) {
      releaseHandGrab();
      hideHandCursor();
    }
    return false;
  }
  handCursorState.lastSeen = now;

  const h0 = extractHandState(allLandmarks[0], res.gestures?.[0]?.[0], crop, handCursorState.pinching);
  if (!handCursorState.visible) {
    handCursorState.x = h0.sx;
    handCursorState.y = h0.sy;
    handCursorState.visible = true;
  } else {
    handCursorState.x += (h0.sx - handCursorState.x) * HAND_CURSOR_ALPHA;
    handCursorState.y += (h0.sy - handCursorState.y) * HAND_CURSOR_ALPHA;
  }
  handCursorState.pinching = h0.pinching;
  handCursorState.fist = h0.fist;

  const targetGroup = getActiveOverlayGroup();
  camera.getWorldDirection(_camForward);

  if (allLandmarks.length >= 2) {
    const h1 = extractHandState(allLandmarks[1], res.gestures?.[1]?.[0], crop, handGrab.mode === 'two-hand');
    if (h0.pinching && h1.pinching) {
      const dist = Math.max(24, Math.hypot(h0.sx - h1.sx, h0.sy - h1.sy));
      const midX = (h0.sx + h1.sx) * 0.5;
      const midY = (h0.sy + h1.sy) * 0.5;
      const angle = Math.atan2(h1.sy - h0.sy, h1.sx - h0.sx);
      if (!handGrab.active || handGrab.mode !== 'two-hand') {
        handGrab.active = true;
        handGrab.mode = 'two-hand';
        handGrab.targetGroup = targetGroup;
        handGrab.startTwoHandDist = dist;
        handGrab.startTwoHandAngle = angle;
        handGrab.startGroupScale = targetGroup.scale.x;
        handGrab.startGroupRot.copy(targetGroup.rotation);
        handGrab.startGroupPos.copy(targetGroup.position);
        handGrab.plane.setFromNormalAndCoplanarPoint(_camForward, targetGroup.position);
        intersectHandPlane(midX, midY, handGrab.plane, handGrab.grabStartWorld);
        controls.enabled = false;
      } else {
        const nextScale = Math.max(0.35, Math.min(2.8, handGrab.startGroupScale * (dist / handGrab.startTwoHandDist)));
        targetGroup.scale.setScalar(nextScale);
        targetGroup.rotation.z = handGrab.startGroupRot.z - (angle - handGrab.startTwoHandAngle);
        if (intersectHandPlane(midX, midY, handGrab.plane, _handHitWorld)) {
          _worldDelta.subVectors(_handHitWorld, handGrab.grabStartWorld);
          targetGroup.position.copy(handGrab.startGroupPos).add(_worldDelta);
          targetGroup.position.clampScalar(-3.2, 3.2);
        }
      }
      updateHandCursorUi(midX, midY, 'grabbing', `2-Hand Scale ${(targetGroup.scale.x * 100).toFixed(0)}%`);
      return true;
    }
  }

  if (h0.pinching) {
    if (!handGrab.active || (handGrab.mode !== 'part' && handGrab.mode !== 'model-move')) {
      const hitPart = raycastDualSensePartAtScreen(handCursorState.x, handCursorState.y);
      if (hitPart) {
        handGrab.active = true;
        handGrab.mode = 'part';
        handGrab.part = hitPart;
        handGrab.targetGroup = root;
        handGrab.startManualOffset.copy(hitPart.manualOffset);
        handGrab.startPalmScale = h0.palmScale;
        hitPart.object.getWorldPosition(_partWorldPos);
        handGrab.plane.setFromNormalAndCoplanarPoint(_camForward, _partWorldPos);
        intersectHandPlane(handCursorState.x, handCursorState.y, handGrab.plane, handGrab.grabStartWorld);
        if (state.selectedPartName !== hitPart.name) selectPart(hitPart.name);
        controls.enabled = false;
      } else {
        handGrab.active = true;
        handGrab.mode = 'model-move';
        handGrab.part = null;
        handGrab.targetGroup = targetGroup;
        handGrab.startGroupPos.copy(targetGroup.position);
        handGrab.startPalmScale = h0.palmScale;
        handGrab.plane.setFromNormalAndCoplanarPoint(_camForward, targetGroup.position);
        intersectHandPlane(handCursorState.x, handCursorState.y, handGrab.plane, handGrab.grabStartWorld);
        controls.enabled = false;
      }
    }

    const depthDelta = (h0.palmScale - handGrab.startPalmScale) * 5.2;
    if (intersectHandPlane(handCursorState.x, handCursorState.y, handGrab.plane, _handHitWorld)) {
      _worldDelta.subVectors(_handHitWorld, handGrab.grabStartWorld);
      _worldDelta.addScaledVector(_camForward, -depthDelta);
      if (handGrab.mode === 'part' && handGrab.part) {
        _invRootQuat.copy(root.quaternion).invert();
        _localDelta.copy(_worldDelta).applyQuaternion(_invRootQuat).divideScalar(Math.max(0.25, root.scale.x));
        handGrab.part.manualOffset.copy(handGrab.startManualOffset).add(_localDelta);
        handGrab.part.manualOffset.clampScalar(-3.5, 3.5);
        applyExplodeFactor(state.explodeCurrent);
        updateHandCursorUi(handCursorState.x, handCursorState.y, 'grabbing', `Holding: ${handGrab.part.label}`);
      } else if (handGrab.targetGroup) {
        handGrab.targetGroup.position.copy(handGrab.startGroupPos).add(_worldDelta);
        handGrab.targetGroup.position.clampScalar(-3.2, 3.2);
        updateHandCursorUi(handCursorState.x, handCursorState.y, 'grabbing', 'Moving 3D Model');
      }
    }
    return true;
  }

  if (h0.fist) {
    if (!handGrab.active || handGrab.mode !== 'model-rotate') {
      handGrab.active = true;
      handGrab.mode = 'model-rotate';
      handGrab.targetGroup = targetGroup;
      handGrab.startScreenX = handCursorState.x;
      handGrab.startScreenY = handCursorState.y;
      handGrab.startGroupRot.copy(targetGroup.rotation);
      controls.enabled = false;
    } else {
      const dx = (handCursorState.x - handGrab.startScreenX) / Math.max(120, window.innerWidth * 0.35);
      const dy = (handCursorState.y - handGrab.startScreenY) / Math.max(120, window.innerHeight * 0.35);
      targetGroup.rotation.y = handGrab.startGroupRot.y + dx * Math.PI * 1.15;
      targetGroup.rotation.x = Math.max(-1.4, Math.min(1.4, handGrab.startGroupRot.x + dy * Math.PI * 0.9));
    }
    updateHandCursorUi(handCursorState.x, handCursorState.y, 'grabbing', 'Rotating 3D Model');
    return true;
  }

  if (handGrab.active) {
    releaseHandGrab();
  }
  const hoverPart = raycastDualSensePartAtScreen(handCursorState.x, handCursorState.y);
  if (hoverPart) {
    updateHandCursorUi(handCursorState.x, handCursorState.y, 'hover', `Pinch: ${hoverPart.label}`);
  } else {
    updateHandCursorUi(handCursorState.x, handCursorState.y, 'idle', 'Pinch to move · Fist to rotate');
  }
  return false;
}

window.__xrHandSim = {
  feed(landmarks, gestureName = 'None', score = 0.95) {
    const isMulti = Array.isArray(landmarks?.[0]) && landmarks[0][0]?.x !== undefined;
    const res = {
      landmarks: isMulti ? landmarks : [landmarks],
      gestures: isMulti
        ? landmarks.map(() => [{ categoryName: gestureName, score }])
        : [[{ categoryName: gestureName, score }]],
    };
    return processOverlayHandPose(res, null, performance.now());
  },
  getState() {
    return {
      grabActive: handGrab.active,
      grabMode: handGrab.mode,
      heldPart: handGrab.part?.name || null,
      heldPartOffset: handGrab.part ? handGrab.part.manualOffset.toArray() : null,
      rootPos: root.position.toArray(),
      rootRot: [root.rotation.x, root.rotation.y, root.rotation.z],
      rootScale: root.scale.x,
      scannedPos: scannedGroup.position.toArray(),
    };
  },
  reset: resetOverlayPose,
};

function getCameraConstraints() {
  const preset = RECORD_RES_PRESETS[state.settings.recordRes] || RECORD_RES_PRESETS['1080p'];
  return {
    video: {
      facingMode: { ideal: 'environment' },
      width: { ideal: preset.width },
      height: { ideal: preset.height },
    },
    audio: false,
  };
}

function updateActualResDisplay() {
  if (!ui.settingsActualRes) return;
  if (state.cameraStream && ui.video.videoWidth && ui.video.videoHeight) {
    ui.settingsActualRes.textContent = `Negotiated: ${ui.video.videoWidth} × ${ui.video.videoHeight}`;
  } else {
    ui.settingsActualRes.textContent = 'Negotiated: Camera off';
  }
}

async function restartCameraTrack() {
  if (!state.cameraStream) return;
  const wasCapturing = state.mode === 'capture' && state.capture.active;
  if (wasCapturing) {
    await stopVideoRecording();
  }
  for (const track of state.cameraStream.getTracks()) track.stop();
  state.cameraStream = null;
  try {
    const stream = await navigator.mediaDevices.getUserMedia(getCameraConstraints());
    state.cameraStream = stream;
    ui.video.srcObject = stream;
    await ui.video.play();
    updateActualResDisplay();
    if (wasCapturing) {
      startVideoRecording();
    }
  } catch (err) {
    console.warn('Could not restart camera with new resolution:', err);
    updateActualResDisplay();
  }
}

async function toggleCamera() {
  if (state.cameraStream) {
    if (state.mode === 'capture') await stopVideoRecording();
    for (const track of state.cameraStream.getTracks()) track.stop();
    state.cameraStream = null;
    ui.video.srcObject = null;
    ui.fallback.classList.remove('hidden');
    ui.btnCamera.textContent = 'Start Camera';
    ui.btnScanToggle.disabled = true;
    ui.btnGestures.disabled = true;
    if (ui.btnOverlayHands) ui.btnOverlayHands.disabled = true;
    state.gesturesEnabled = false;
    syncGestureButtons();
    releaseHandGrab();
    hideHandCursor();
    ui.gesturePill.classList.add('hidden');
    renderBoxes([]);
    updateActualResDisplay();
    setStatus(state.demoBoxEnabled ? 'Demo ready' : 'Idle');
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia(getCameraConstraints());
    state.cameraStream = stream;
    ui.video.srcObject = stream;
    await ui.video.play();
    ui.fallback.classList.add('hidden');
    ui.btnCamera.textContent = 'Stop Camera';
    ui.btnScanToggle.disabled = false;
    ui.btnGestures.disabled = false;
    if (ui.btnOverlayHands) ui.btnOverlayHands.disabled = false;
    state.scanningEnabled = true;
    ui.btnScanToggle.textContent = 'Pause Scan';
    updateActualResDisplay();
    setStatus('Scanning', 'live');
    ensureDetector();
  } catch (err) {
    console.error('Camera access failed:', err);
    setStatus('Camera denied — use Demo Box');
  }
}

ui.video.addEventListener('loadedmetadata', updateActualResDisplay);
ui.video.addEventListener('resize', updateActualResDisplay);

const detectCanvas = document.createElement('canvas');
const detectCtx = detectCanvas.getContext('2d');

function captureViewportCrop() {
  const vw = ui.video.videoWidth;
  const vh = ui.video.videoHeight;
  const rect = ui.video.getBoundingClientRect();
  const cw = rect.width || window.innerWidth;
  const ch = rect.height || window.innerHeight;
  if (!vw || !vh || !cw || !ch) return null;

  // Match the exact visible object-fit: cover crop in upright screen orientation
  // so Android Chrome portrait streams never feed padded/rotated edge bands.
  const viewAspect = cw / ch;
  const videoAspect = vw / vh;
  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (videoAspect > viewAspect) {
    sw = vh * viewAspect;
    sx = (vw - sw) * 0.5;
  } else {
    sh = vw / viewAspect;
    sy = (vh - sh) * 0.5;
  }

  const maxDim = state.settings.detectRes || 720;
  const scale = maxDim / Math.max(sw, sh);
  detectCanvas.width = Math.max(64, Math.round(sw * scale));
  detectCanvas.height = Math.max(64, Math.round(sh * scale));
  detectCtx.drawImage(ui.video, sx, sy, sw, sh, 0, 0, detectCanvas.width, detectCanvas.height);

  return { rect, dw: detectCanvas.width, dh: detectCanvas.height };
}

function mapCropBoxToViewport(bbox, frame) {
  const sx = frame.rect.width / frame.dw;
  const sy = frame.rect.height / frame.dh;
  return {
    left: frame.rect.left + bbox.originX * sx,
    top: frame.rect.top + bbox.originY * sy,
    width: bbox.width * sx,
    height: bbox.height * sy,
  };
}

function isReasonableBox(box, rect) {
  const vw = rect.width || window.innerWidth;
  const vh = rect.height || window.innerHeight;
  const area = box.width * box.height;
  if (area <= 0 || area / (vw * vh) > MAX_BOX_AREA_RATIO) return false;
  if (box.width < 32 || box.height < 32) return false;

  const x1 = Math.max(rect.left, box.left);
  const y1 = Math.max(rect.top, box.top);
  const x2 = Math.min(rect.left + vw, box.left + box.width);
  const y2 = Math.min(rect.top + vh, box.top + box.height);
  const visible = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return visible / area >= MIN_VISIBLE_RATIO;
}

const trackedBoxes = new Map();
let nextTrackId = 1;

function boxIoU(a, b) {
  const x1 = Math.max(a.left, b.left);
  const y1 = Math.max(a.top, b.top);
  const x2 = Math.min(a.left + a.width, b.left + b.width);
  const y2 = Math.min(a.top + a.height, b.top + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

function createBoxEl(track) {
  const el = document.createElement('button');
  el.type = 'button';
  el.className = 'bbox' + (track.registered ? ' registered' : '');
  const tag = document.createElement('span');
  tag.className = 'bbox-tag';
  const cta = document.createElement('span');
  cta.className = 'bbox-cta';
  el.append(tag, cta);
  el.addEventListener('click', () => {
    const entry = resolveTrackEntry(track);
    if (getEntryGlbUrl(entry)) {
      openScannedOverlay(entry);
    } else if (track.modelId === DUALSENSE_MODEL_ID) {
      openOverlay(track.label || 'DualSense CFI-ZCT1W');
    } else if (track.registered) {
      setStatus(`${track.label} — no 3D model attached yet`, 'live');
    } else {
      openRegisterModal(track);
    }
  });
  return { el, tag, cta };
}

function clearTrackedBoxes() {
  for (const track of trackedBoxes.values()) track.el.remove();
  trackedBoxes.clear();
}

function dedupeDetections(detections) {
  const sorted = [...detections].sort((a, b) => (b.score || 0) - (a.score || 0));
  const kept = [];
  for (const det of sorted) {
    const overlaps = kept.some((k) => {
      const iou = boxIoU(k, det);
      return det.registered && k.registered ? iou >= 0.15 : iou >= 0.3;
    });
    if (!overlaps) kept.push(det);
  }
  return kept;
}

function updateTrackedBoxes(detections, now) {
  const cleaned = dedupeDetections(detections);
  const unmatched = new Set(trackedBoxes.keys());

  for (const det of cleaned) {
    let bestId = null;
    let bestScore = 0.18;
    for (const id of unmatched) {
      const t = trackedBoxes.get(id);
      if (t.isDemo) continue;
      const sameGroup =
        t.rawLabel === det.rawLabel || (t.registered && det.registered);
      if (!sameGroup) continue;
      const iou = boxIoU(t, det);
      if (iou > bestScore) {
        bestScore = iou;
        bestId = id;
      }
    }

    if (bestId !== null) {
      const t = trackedBoxes.get(bestId);
      unmatched.delete(bestId);
      t.left += (det.left - t.left) * BOX_SMOOTH_ALPHA;
      t.top += (det.top - t.top) * BOX_SMOOTH_ALPHA;
      t.width += (det.width - t.width) * BOX_SMOOTH_ALPHA;
      t.height += (det.height - t.height) * BOX_SMOOTH_ALPHA;
      t.rawLabel = det.rawLabel;
      t.score = det.score;
      t.label = det.label;
      t.registered = det.registered;
      t.modelId = det.modelId;
      t.entryId = det.entryId || null;
      t.entry = det.entry || null;
      t.lastSeen = now;
    } else {
      const id = nextTrackId++;
      const track = { id, ...det, lastSeen: now, isDemo: false };
      const nodes = createBoxEl(track);
      track.el = nodes.el;
      track.tag = nodes.tag;
      track.cta = nodes.cta;
      ui.bboxLayer.appendChild(track.el);
      trackedBoxes.set(id, track);
    }
  }

  for (const [id, t] of trackedBoxes.entries()) {
    if (t.isDemo) continue;
    const age = now - t.lastSeen;
    if (age > BOX_TTL_MS) {
      t.el.remove();
      trackedBoxes.delete(id);
      continue;
    }
    const opacity = age <= 160 ? 1 : Math.max(0, 1 - (age - 160) / (BOX_TTL_MS - 160));
    t.el.style.opacity = opacity.toFixed(2);
    t.el.className = 'bbox' + (t.registered ? ' registered' : '');
    t.el.style.left = `${Math.round(t.left)}px`;
    t.el.style.top = `${Math.round(t.top)}px`;
    t.el.style.width = `${Math.max(56, Math.round(t.width))}px`;
    t.el.style.height = `${Math.max(56, Math.round(t.height))}px`;
    t.tag.textContent = t.label;
    t.cta.textContent = getBoxCtaText(t);
  }
}

function renderBoxes(boxes) {
  const now = performance.now();
  clearTrackedBoxes();
  for (const box of boxes) {
    const id = nextTrackId++;
    const track = { id, ...box, rawLabel: box.rawLabel || box.label, lastSeen: now, isDemo: true };
    const nodes = createBoxEl(track);
    track.el = nodes.el;
    track.tag = nodes.tag;
    track.cta = nodes.cta;
    track.el.style.left = `${Math.round(track.left)}px`;
    track.el.style.top = `${Math.round(track.top)}px`;
    track.el.style.width = `${Math.max(56, Math.round(track.width))}px`;
    track.el.style.height = `${Math.max(56, Math.round(track.height))}px`;
    track.tag.textContent = track.label;
    track.cta.textContent = getBoxCtaText(track);
    ui.bboxLayer.appendChild(track.el);
    trackedBoxes.set(id, track);
  }
}

function getDemoBox() {
  const w = Math.min(300, window.innerWidth * 0.62);
  const h = w * 0.68;
  return {
    left: (window.innerWidth - w) * 0.5,
    top: (window.innerHeight - h) * 0.5,
    width: w,
    height: h,
    rawLabel: 'dualsense',
    label: 'DualSense CFI-ZCT1W • Registered',
    registered: true,
    modelId: DUALSENSE_MODEL_ID,
  };
}

// --- Events & Settings Popover ---
ui.btnCamera.addEventListener('click', toggleCamera);

function syncSettingsUi() {
  for (const btn of ui.settingsRecordRes.querySelectorAll('[data-record-res]')) {
    btn.classList.toggle('active', btn.dataset.recordRes === state.settings.recordRes);
  }
  for (const btn of ui.settingsDetectRes.querySelectorAll('[data-detect-res]')) {
    btn.classList.toggle('active', Number(btn.dataset.detectRes) === state.settings.detectRes);
  }
  updateActualResDisplay();
  updateQueueStatusDisplay();
}

function initSettingsPopover() {
  if (!Object.hasOwn(HTMLElement.prototype, 'popover')) {
    import('https://unpkg.com/@oddbird/popover-polyfill@latest/dist/popover.min.js').catch(() => {});
  }
  if (!('commandForElement' in HTMLButtonElement.prototype)) {
    import('https://esm.run/invokers-polyfill').catch(() => {
      ui.btnSettings.addEventListener('click', () => {
        if (typeof ui.settingsPopover.togglePopover === 'function') {
          ui.settingsPopover.togglePopover();
        } else {
          ui.settingsPopover.classList.toggle('is-open');
        }
        syncSettingsUi();
      });
      ui.btnSettingsClose.addEventListener('click', () => {
        if (typeof ui.settingsPopover.hidePopover === 'function') {
          ui.settingsPopover.hidePopover();
        } else {
          ui.settingsPopover.classList.remove('is-open');
        }
        ui.btnSettings.focus();
      });
    });
  }

  ui.settingsPopover.addEventListener('toggle', () => {
    syncSettingsUi();
  });
  ui.btnSettingsClose.addEventListener('click', () => {
    ui.btnSettings.focus();
  });

  ui.settingsRecordRes.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-record-res]');
    if (!btn) return;
    const nextRes = btn.dataset.recordRes;
    if (!RECORD_RES_PRESETS[nextRes] || nextRes === state.settings.recordRes) return;
    state.settings.recordRes = nextRes;
    saveSettings();
    syncSettingsUi();
    if (state.cameraStream) {
      restartCameraTrack();
    }
  });

  ui.settingsDetectRes.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-detect-res]');
    if (!btn) return;
    const nextDim = Number(btn.dataset.detectRes);
    if (!VALID_DETECT_RES.has(nextDim) || nextDim === state.settings.detectRes) return;
    state.settings.detectRes = nextDim;
    saveSettings();
    syncSettingsUi();
  });

  syncSettingsUi();
}

initSettingsPopover();

// --- Guided 3D Capture Mode (Orbit 360°, Rotate Object, Fixed / Surface) ---
const sharpCanvas = document.createElement('canvas');
sharpCanvas.width = 96;
sharpCanvas.height = 96;
const sharpCtx = sharpCanvas.getContext('2d', { willReadFrequently: true });

const noveltyCanvas = document.createElement('canvas');
noveltyCanvas.width = 32;
noveltyCanvas.height = 32;
const noveltyCtx = noveltyCanvas.getContext('2d', { willReadFrequently: true });

const segSourceCanvas = document.createElement('canvas');
const segSourceCtx = segSourceCanvas.getContext('2d', { willReadFrequently: true });
const segFillCanvas = document.createElement('canvas');
const segFillCtx = segFillCanvas.getContext('2d');
const segEdgeCanvas = document.createElement('canvas');
const segEdgeCtx = segEdgeCanvas.getContext('2d');
const maskExportCanvas = document.createElement('canvas');
const maskExportCtx = maskExportCanvas.getContext('2d');
const segCanvasCtx = ui.segCanvas.getContext('2d');

const ringSegmentEls = [];

function normalizeDeg(deg) {
  return ((deg % 360) + 360) % 360;
}

function signedAngleDelta(fromDeg, toDeg) {
  return ((fromDeg - toDeg + 540) % 360) - 180;
}

function getCaptureConfig(mode = state.capture.captureMode) {
  return CAPTURE_MODE_CONFIG[mode] || CAPTURE_MODE_CONFIG.orbit;
}

function getTotalSectors() {
  return getCaptureConfig().totalSectors;
}

function buildCaptureRing(mode = state.capture.captureMode) {
  if (!ui.captureProgressStrip) return;
  ui.captureProgressStrip.innerHTML = '';
  ringSegmentEls.length = 0;

  const isSurface = mode === 'surface';
  const total = isSurface ? 6 : CAPTURE_SECTORS;

  for (let i = 0; i < total; i++) {
    const seg = document.createElement('span');
    seg.className = 'progress-seg';
    ui.captureProgressStrip.appendChild(seg);
    ringSegmentEls.push(seg);
  }
}

buildCaptureRing();

function computeFrameSharpness() {
  const vw = ui.video.videoWidth;
  const vh = ui.video.videoHeight;
  if (!vw || !vh || ui.video.readyState < 2) return null;
  const side = Math.min(vw, vh) * 0.5;
  const sx = (vw - side) * 0.5;
  const sy = (vh - side) * 0.5;
  const size = 96;
  sharpCtx.drawImage(ui.video, sx, sy, side, side, 0, 0, size, size);
  const { data } = sharpCtx.getImageData(0, 0, size, size);
  const luma = new Float32Array(size * size);
  for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
    luma[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  let sum = 0;
  let count = 0;
  for (let y = 1; y < size - 1; y++) {
    const row = y * size;
    for (let x = 1; x < size - 1; x++) {
      const idx = row + x;
      const lap = 4 * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - size] - luma[idx + size];
      sum += Math.abs(lap);
      count++;
    }
  }
  return count ? sum / count : 0;
}

function getCenterVideoRoi() {
  const vw = ui.video.videoWidth;
  const vh = ui.video.videoHeight;
  if (!vw || !vh || ui.video.readyState < 2) return null;
  const side = Math.min(vw, vh) * 0.62;
  return {
    sx: (vw - side) * 0.5,
    sy: (vh - side) * 0.5,
    side,
  };
}

function computeCenterPixelSig() {
  const roi = getCenterVideoRoi();
  if (!roi) return null;
  noveltyCtx.drawImage(ui.video, roi.sx, roi.sy, roi.side, roi.side, 0, 0, 32, 32);
  const { data } = noveltyCtx.getImageData(0, 0, 32, 32);
  const sig = new Uint8Array(32 * 32);
  for (let i = 0, p = 0; i < sig.length; i++, p += 4) {
    sig[i] = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
  }
  return sig;
}

function pixelSigDiff(a, b) {
  let total = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) total += Math.abs(a[i] - b[i]);
  return len ? total / len : 0;
}

function checkVisualNovelty(simThreshold) {
  const cap = state.capture;
  const roi = getCenterVideoRoi();
  if (!roi) return { isNovel: false, vec: null, pixelSig: null };

  if (state.embedder) {
    const vec = embedImageSource(ui.video, roi.sx, roi.sy, roi.side, roi.side);
    if (vec) {
      let maxSim = -1;
      for (const prev of cap.lockedVectors) {
        const sim = cosineDot(vec, prev);
        if (sim > maxSim) maxSim = sim;
      }
      return {
        isNovel: cap.lockedVectors.length === 0 || maxSim < simThreshold,
        vec,
        pixelSig: null,
      };
    }
  }

  const pixelSig = computeCenterPixelSig();
  if (!pixelSig) return { isNovel: false, vec: null, pixelSig: null };
  let minDiff = Infinity;
  for (const prev of cap.lockedPixelSigs) {
    const diff = pixelSigDiff(pixelSig, prev);
    if (diff < minDiff) minDiff = diff;
  }
  return {
    isNovel: cap.lockedPixelSigs.length === 0 || minDiff >= NOVELTY_PIXEL_DIFF_MIN,
    vec: null,
    pixelSig,
  };
}

function formatSectorTag(sectorIndex, mode = state.capture.captureMode) {
  if (mode === 'surface') {
    const deg = -50 + sectorIndex * 20;
    return `${deg > 0 ? '+' : ''}${deg}°`;
  }
  if (mode === 'rotate') {
    return `#${sectorIndex + 1}`;
  }
  return `${sectorIndex * CAPTURE_SECTOR_DEG}°`;
}

function captureCenterThumbnail(sectorIndex) {
  const snap = document.createElement('canvas');
  snap.width = 160;
  snap.height = 160;
  const ctx = snap.getContext('2d');
  const roi = getCenterVideoRoi();

  if (state.cameraStream && roi) {
    ctx.drawImage(ui.video, roi.sx, roi.sy, roi.side, roi.side, 0, 0, 160, 160);
  } else {
    ctx.fillStyle = '#0d1a28';
    ctx.fillRect(0, 0, 160, 160);
    ctx.strokeStyle = 'rgba(56, 232, 255, 0.55)';
    ctx.lineWidth = 3;
    ctx.strokeRect(18, 18, 124, 124);
    ctx.fillStyle = '#38e8ff';
    ctx.font = '700 26px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(formatSectorTag(sectorIndex), 80, 74);
    ctx.fillStyle = '#9eb6c7';
    ctx.font = '500 13px system-ui, sans-serif';
    ctx.fillText('preview frame', 80, 102);
  }
  return snap.toDataURL('image/jpeg', 0.78);
}

// --- Tap-to-Segment (MediaPipe InteractiveSegmenter) & Live Condition Heatmap ---
async function ensureInteractiveSegmenter() {
  if (state.interactiveSegmenter || state.interactiveSegmenterLoading) {
    return state.interactiveSegmenter;
  }
  state.interactiveSegmenterLoading = true;
  try {
    const { vision, fileset } = await getVisionKit();
    if (!vision.InteractiveSegmenter) {
      throw new Error('InteractiveSegmenter unavailable in vision bundle');
    }
    state.interactiveSegmenter = await vision.InteractiveSegmenter.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite',
        delegate: 'CPU',
      },
      outputCategoryMask: true,
      outputConfidenceMasks: false,
    });
    state.interactiveSegmenterError = false;
  } catch (err) {
    console.warn('InteractiveSegmenter unavailable:', err);
    state.interactiveSegmenterError = true;
  } finally {
    state.interactiveSegmenterLoading = false;
  }
  return state.interactiveSegmenter;
}

async function ensureHumanSegmenter() {
  if (state.humanSegmenter || state.humanSegmenterLoading) {
    return state.humanSegmenter;
  }
  state.humanSegmenterLoading = true;
  try {
    const { vision, fileset } = await getVisionKit();
    if (!vision.ImageSegmenter) return null;
    state.humanSegmenter = await vision.ImageSegmenter.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
        delegate: 'CPU',
      },
      runningMode: 'IMAGE',
      outputCategoryMask: true,
      outputConfidenceMasks: false,
    });
  } catch (err) {
    console.warn('Live human segmenter unavailable:', err);
  } finally {
    state.humanSegmenterLoading = false;
  }
  return state.humanSegmenter;
}

function positionTargetDot(nx = 0.5, ny = 0.5) {
  if (!ui.segTargetDot) return;
  ui.segTargetDot.style.left = `${(nx * 100).toFixed(1)}%`;
  ui.segTargetDot.style.top = `${(ny * 100).toFixed(1)}%`;
}

function clearSegmentationMask() {
  const cap = state.capture;
  cap.maskArr = null;
  cap.handMaskArr = null;
  cap.maskWidth = 0;
  cap.maskHeight = 0;
  cap.maskSourceData = null;
  cap.maskDataUrl = null;
  cap.segPoint = { x: 0.5, y: 0.5 };
  cap.segManualPin = false;
  positionTargetDot(0.5, 0.5);
  ui.captureLayer.classList.remove('is-locked');
  cap.maskBlob = null;
  cap.maskEstimate = null;
  segCanvasCtx.clearRect(0, 0, ui.segCanvas.width, ui.segCanvas.height);
  ui.segMetricChip.classList.add('hidden');
  ui.segMetricChip.textContent = '';
  ui.btnClearMask.classList.add('hidden');
  ui.segHint.textContent = 'Tap object to lock target';
  ui.segControls.classList.remove('hidden');
}

function rgbToHsv(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  const s = max === 0 ? 0 : d / max;
  let h = 0;
  if (d !== 0) {
    if (max === rn) h = ((gn - bn) / d) % 6;
    else if (max === gn) h = (bn - rn) / d + 2;
    else h = (rn - gn) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return { h, s, v: max };
}

function exportBinaryMask(maskArr, mw, mh) {
  maskExportCanvas.width = mw;
  maskExportCanvas.height = mh;
  const imgData = maskExportCtx.createImageData(mw, mh);
  const out = imgData.data;
  for (let i = 0, p = 0; i < maskArr.length; i++, p += 4) {
    const v = maskArr[i] ? 255 : 0;
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }
  maskExportCtx.putImageData(imgData, 0, 0);
  state.capture.maskDataUrl = maskExportCanvas.toDataURL('image/png');
  state.capture.maskBlob = null;
  maskExportCanvas.toBlob((blob) => {
    if (state.capture.maskArr === maskArr) {
      state.capture.maskBlob = blob;
    }
  }, 'image/png');
}

function ensureMaskBlob() {
  const cap = state.capture;
  if (cap.maskBlob) return Promise.resolve(cap.maskBlob);
  if (!cap.maskArr || !maskExportCanvas.width || !maskExportCanvas.height) {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    maskExportCanvas.toBlob((blob) => {
      cap.maskBlob = blob;
      resolve(blob);
    }, 'image/png');
  });
}

function renderSegmentationOverlay() {
  const cap = state.capture;
  const mask = cap.maskArr;
  const mw = cap.maskWidth;
  const mh = cap.maskHeight;
  const src = cap.maskSourceData;

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  if (ui.segCanvas.width !== vw || ui.segCanvas.height !== vh) {
    ui.segCanvas.width = vw;
    ui.segCanvas.height = vh;
  }
  segCanvasCtx.clearRect(0, 0, vw, vh);
  if (!mask || !mw || !mh) return;

  segFillCanvas.width = mw;
  segFillCanvas.height = mh;
  segEdgeCanvas.width = mw;
  segEdgeCanvas.height = mh;

  const fillImg = segFillCtx.createImageData(mw, mh);
  const edgeImg = segEdgeCtx.createImageData(mw, mh);
  const fillOut = fillImg.data;
  const edgeOut = edgeImg.data;

  const profile = cap.inspectionProfile;
  let fgCount = 0;
  let defectCount = 0;

  let lumaBuf = null;
  let meanLuma = 128;
  if (profile === 'road_damage' && src) {
    lumaBuf = new Float32Array(mw * mh);
    let lumaSum = 0;
    for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
      const l = 0.299 * src[p] + 0.587 * src[p + 1] + 0.114 * src[p + 2];
      lumaBuf[i] = l;
      if (mask[i]) {
        lumaSum += l;
        fgCount++;
      }
    }
    meanLuma = fgCount > 0 ? lumaSum / fgCount : 128;
    fgCount = 0;
  }

  const nowTs = performance.now();
  const isFlash = nowTs - (cap.lastLockFlashTime || 0) < 380;
  const { isComplete } = getCaptureStats();
  const edgeR = cap.blurry ? 251 : isFlash || isComplete ? 52 : 56;
  const edgeG = cap.blurry ? 191 : isFlash || isComplete ? 211 : 232;
  const edgeB = cap.blurry ? 36 : isFlash || isComplete ? 153 : 255;
  const edgeHex = cap.blurry ? '#fbbf24' : isFlash || isComplete ? '#34d399' : '#38e8ff';
  const handMask = cap.handMaskArr && cap.handMaskArr.length === mask.length ? cap.handMaskArr : null;
  const sweepY = Math.floor((nowTs * 0.08) % mh);

  for (let y = 0; y < mh; y++) {
    const row = y * mw;
    for (let x = 0; x < mw; x++) {
      const idx = row + x;
      const p = idx * 4;
      if (!mask[idx]) {
        if (handMask && handMask[idx] && (x + y) % 5 === 0) {
          fillOut[p] = 148;
          fillOut[p + 1] = 163;
          fillOut[p + 2] = 184;
          fillOut[p + 3] = 44;
        }
        continue;
      }
      fgCount++;

      const isEdge =
        x <= 1 ||
        y <= 1 ||
        x >= mw - 2 ||
        y >= mh - 2 ||
        !mask[idx - 1] ||
        !mask[idx + 1] ||
        !mask[idx - mw] ||
        !mask[idx + mw] ||
        !mask[idx - 2] ||
        !mask[idx + 2] ||
        !mask[idx - mw * 2] ||
        !mask[idx + mw * 2];

      if (isEdge) {
        edgeOut[p] = edgeR;
        edgeOut[p + 1] = edgeG;
        edgeOut[p + 2] = edgeB;
        edgeOut[p + 3] = 255;
      }

      let paintedDefect = false;
      if (profile === 'corrosion' && src) {
        const r = src[p];
        const g = src[p + 1];
        const b = src[p + 2];
        const { h, s, v } = rgbToHsv(r, g, b);
        const isRust =
          r > 70 &&
          r > g * 1.15 &&
          r > b * 1.35 &&
          s >= 0.22 &&
          v >= 0.16 &&
          v <= 0.94 &&
          (h <= 48 || h >= 344);
        const isVerdigris =
          g > 72 &&
          g > r * 1.12 &&
          b >= r * 0.92 &&
          s >= 0.18 &&
          v >= 0.18 &&
          h >= 132 &&
          h <= 198;
        if (isRust) {
          defectCount++;
          paintedDefect = true;
          fillOut[p] = 255;
          fillOut[p + 1] = 84;
          fillOut[p + 2] = 36;
          fillOut[p + 3] = 185;
        } else if (isVerdigris) {
          defectCount++;
          paintedDefect = true;
          fillOut[p] = 245;
          fillOut[p + 1] = 158;
          fillOut[p + 2] = 11;
          fillOut[p + 3] = 175;
        }
      } else if (profile === 'road_damage' && lumaBuf) {
        const l = lumaBuf[idx];
        const gx =
          x > 0 && x < mw - 1 ? Math.abs(lumaBuf[idx + 1] - lumaBuf[idx - 1]) : 0;
        const gy =
          y > 0 && y < mh - 1 ? Math.abs(lumaBuf[idx + mw] - lumaBuf[idx - mw]) : 0;
        const grad = gx + gy;
        const isDepression = l < Math.min(95, meanLuma * 0.62);
        const isCrackEdge = l < meanLuma * 0.85 && grad > 26;
        if (isDepression) {
          defectCount++;
          paintedDefect = true;
          fillOut[p] = 255;
          fillOut[p + 1] = 64;
          fillOut[p + 2] = 96;
          fillOut[p + 3] = 185;
        } else if (isCrackEdge) {
          defectCount++;
          paintedDefect = true;
          fillOut[p] = 251;
          fillOut[p + 1] = 191;
          fillOut[p + 2] = 36;
          fillOut[p + 3] = 195;
        }
      }

      if (!paintedDefect) {
        const nearSweep = Math.abs(y - sweepY) <= 2;
        const scanGrid = y % 6 === 0 && x % 6 === 0;
        fillOut[p] = edgeR;
        fillOut[p + 1] = edgeG;
        fillOut[p + 2] = edgeB;
        fillOut[p + 3] = nearSweep ? 115 : scanGrid ? 78 : isFlash ? 72 : 34;
      }
    }
  }

  segFillCtx.putImageData(fillImg, 0, 0);
  segEdgeCtx.putImageData(edgeImg, 0, 0);

  segCanvasCtx.save();
  segCanvasCtx.imageSmoothingEnabled = true;
  segCanvasCtx.drawImage(segFillCanvas, 0, 0, vw, vh);
  segCanvasCtx.shadowColor = edgeHex;
  segCanvasCtx.shadowBlur = isFlash ? 20 : 14;
  segCanvasCtx.drawImage(segEdgeCanvas, 0, 0, vw, vh);
  segCanvasCtx.restore();

  ui.captureLayer.classList.add('is-locked');
  ui.segControls.classList.remove('hidden');
  ui.btnClearMask.classList.remove('hidden');

  if (profile === 'corrosion' && fgCount > 0) {
    const pct = (defectCount / fgCount) * 100;
    cap.maskEstimate = { type: 'corrosion', pct };
    ui.segMetricChip.textContent = `Est. Corrosion: ${pct.toFixed(1)}%`;
    ui.segMetricChip.classList.remove('hidden');
  } else if (profile === 'road_damage' && fgCount > 0) {
    const pct = (defectCount / fgCount) * 100;
    cap.maskEstimate = { type: 'road_damage', pct };
    ui.segMetricChip.textContent = `Est. Defect: ${pct.toFixed(1)}%`;
    ui.segMetricChip.classList.remove('hidden');
  } else {
    cap.maskEstimate = null;
    ui.segMetricChip.classList.add('hidden');
  }
}

function runMaskExtractionAtPoint(segmenter, nx, ny) {
  let extracted = null;
  segmenter.segment(detectCanvas, { keypoint: { x: nx, y: ny } }, (result) => {
    let raw = null;
    let mw = 0;
    let mh = 0;
    let isConfidence = false;

    if (result?.categoryMask) {
      mw = result.categoryMask.width;
      mh = result.categoryMask.height;
      raw = result.categoryMask.getAsUint8Array();
    } else if (result?.confidenceMasks?.length) {
      const cm = result.confidenceMasks[result.confidenceMasks.length - 1];
      mw = cm.width;
      mh = cm.height;
      raw = cm.getAsFloat32Array();
      isConfidence = true;
    }

    if (!raw || !mw || !mh) return;
    const maskArr = new Uint8Array(mw * mh);
    if (isConfidence) {
      for (let i = 0; i < maskArr.length; i++) maskArr[i] = raw[i] >= 0.5 ? 1 : 0;
    } else {
      const tx = Math.min(mw - 1, Math.max(0, Math.round(nx * (mw - 1))));
      const ty = Math.min(mh - 1, Math.max(0, Math.round(ny * (mh - 1))));
      const tapClass = raw[ty * mw + tx];
      let tapClassCount = 0;
      for (let i = 0; i < raw.length; i++) {
        if (raw[i] === tapClass) tapClassCount++;
      }
      const invert = tapClassCount > raw.length * 0.85 && tapClassCount < raw.length;
      for (let i = 0; i < maskArr.length; i++) {
        maskArr[i] = invert ? (raw[i] !== tapClass ? 1 : 0) : raw[i] === tapClass ? 1 : 0;
      }
    }
    extracted = { maskArr, mw, mh };
  });
  return extracted;
}

function subtractLiveHandFromMask(maskArr, mw, mh) {
  if (!state.humanSegmenter || state.capture.captureMode === 'surface') {
    return { cleaned: maskArr, handMask: null, handFiltered: false };
  }
  let handMask = null;
  let handFiltered = false;
  try {
    const res = state.humanSegmenter.segment(detectCanvas);
    const catMask = res?.categoryMask;
    if (catMask) {
      const hw = catMask.width;
      const hh = catMask.height;
      const cats = catMask.getAsUint8Array();
      handMask = new Uint8Array(mw * mh);
      const cleaned = new Uint8Array(mw * mh);
      let remCount = 0;
      let handCount = 0;
      for (let y = 0; y < mh; y++) {
        const hy = Math.min(hh - 1, Math.floor((y * hh) / mh));
        for (let x = 0; x < mw; x++) {
          const hx = Math.min(hw - 1, Math.floor((x * hw) / mw));
          const c = cats[hy * hw + hx];
          const isHuman = c === 2 || c === 3 || c === 4;
          const idx = y * mw + x;
          if (isHuman) {
            handMask[idx] = 1;
            handCount++;
          } else if (maskArr[idx]) {
            cleaned[idx] = 1;
            remCount++;
          }
        }
      }
      if (handCount > 24 && remCount >= mw * mh * 0.012) {
        handFiltered = true;
        return { cleaned, handMask, handFiltered };
      }
    }
  } catch {}
  return { cleaned: maskArr, handMask, handFiltered };
}

function applyExtractedLiveMask(extracted, { isManualTap = false } = {}) {
  const cap = state.capture;
  const { cleaned, handMask, handFiltered } = subtractLiveHandFromMask(
    extracted.maskArr,
    extracted.mw,
    extracted.mh
  );

  let sumX = 0;
  let sumY = 0;
  let count = 0;
  for (let y = 0; y < extracted.mh; y++) {
    for (let x = 0; x < extracted.mw; x++) {
      if (cleaned[y * extracted.mw + x]) {
        sumX += x;
        sumY += y;
        count++;
      }
    }
  }
  const coverage = count / Math.max(1, extracted.mw * extracted.mh);
  if (coverage < 0.01 || coverage > 0.9) return false;

  if (!isManualTap && count > 0) {
    const cx = sumX / count / extracted.mw;
    const cy = sumY / count / extracted.mh;
    const prev = cap.segPoint || { x: 0.5, y: 0.5 };
    cap.segPoint = {
      x: Math.max(0.12, Math.min(0.88, prev.x + (cx - prev.x) * 0.25)),
      y: Math.max(0.12, Math.min(0.88, prev.y + (cy - prev.y) * 0.25)),
    };
    positionTargetDot(cap.segPoint.x, cap.segPoint.y);
  }

  segSourceCanvas.width = extracted.mw;
  segSourceCanvas.height = extracted.mh;
  segSourceCtx.drawImage(detectCanvas, 0, 0, extracted.mw, extracted.mh);
  const srcImg = segSourceCtx.getImageData(0, 0, extracted.mw, extracted.mh);

  cap.maskArr = cleaned;
  cap.handMaskArr = handMask;
  cap.maskWidth = extracted.mw;
  cap.maskHeight = extracted.mh;
  cap.maskSourceData = srcImg.data;
  exportBinaryMask(cleaned, extracted.mw, extracted.mh);
  renderSegmentationOverlay();
  ui.segHint.textContent = handFiltered
    ? 'Target locked (hand filtered) • Tap to re-aim'
    : 'Target locked • Tap object to re-aim';
  return true;
}

async function runLiveCaptureSegmentation(now) {
  const cap = state.capture;
  if (!cap.active || cap.segmenting || now - (cap.lastSegTime || 0) < LIVE_SEG_INTERVAL_MS) {
    return;
  }
  if (!state.cameraStream || ui.video.readyState < 2) return;
  cap.lastSegTime = now;

  if (!state.interactiveSegmenter) {
    if (!state.interactiveSegmenterLoading && !state.interactiveSegmenterError) {
      ui.segHint.textContent = 'Loading live object segmenter…';
      ensureInteractiveSegmenter();
      ensureHumanSegmenter();
    }
    return;
  }

  const frame = captureViewportCrop();
  if (!frame) return;
  const pt = cap.segPoint || { x: 0.5, y: 0.5 };
  cap.segmenting = true;
  try {
    const extracted = runMaskExtractionAtPoint(state.interactiveSegmenter, pt.x, pt.y);
    if (extracted) {
      applyExtractedLiveMask(extracted, { isManualTap: false });
    }
  } catch {} finally {
    cap.segmenting = false;
  }
}

async function handleSegmentTap(clientX, clientY) {
  const cap = state.capture;
  if (!cap.active || cap.segmenting) return;

  const frame = captureViewportCrop();
  if (!frame) {
    ui.segControls.classList.remove('hidden');
    ui.segHint.textContent = 'Start camera to segment';
    return;
  }

  const nx = Math.max(0.04, Math.min(0.96, (clientX - frame.rect.left) / frame.rect.width));
  const ny = Math.max(0.04, Math.min(0.96, (clientY - frame.rect.top) / frame.rect.height));
  cap.segPoint = { x: nx, y: ny };
  cap.segManualPin = true;
  positionTargetDot(nx, ny);

  cap.segmenting = true;
  ui.segControls.classList.remove('hidden');
  ui.segHint.textContent = state.interactiveSegmenter ? 'Locking target…' : 'Loading segmenter…';

  try {
    const [segmenter] = await Promise.all([ensureInteractiveSegmenter(), ensureHumanSegmenter()]);
    if (!segmenter) {
      ui.segHint.textContent = 'Segmenter unavailable offline';
      return;
    }

    const extracted = runMaskExtractionAtPoint(segmenter, nx, ny);
    if (!extracted || !applyExtractedLiveMask(extracted, { isManualTap: true })) {
      ui.segHint.textContent = 'Tap directly on the target object';
      return;
    }
    navigator.vibrate?.(15);
  } catch (err) {
    console.warn('Segmentation failed:', err);
    ui.segHint.textContent = 'Segmentation failed — try again';
  } finally {
    cap.segmenting = false;
  }
}

window.__xrSegPreview = {
  renderMask(maskArr, handMaskArr, mw, mh, cx = 0.5, cy = 0.5) {
    const cap = state.capture;
    cap.maskArr = new Uint8Array(maskArr);
    cap.handMaskArr = handMaskArr ? new Uint8Array(handMaskArr) : null;
    cap.maskWidth = mw;
    cap.maskHeight = mh;
    cap.maskSourceData = null;
    cap.segPoint = { x: cx, y: cy };
    positionTargetDot(cx, cy);
    renderSegmentationOverlay();
    ui.segHint.textContent = handMaskArr
      ? 'Target locked (hand filtered) • Tap to re-aim'
      : 'Target locked • Tap object to re-aim';
  },
};

// --- Full-Resolution Video Recording (MediaRecorder) ---
function pickRecorderMimeType() {
  if (typeof MediaRecorder === 'undefined') return '';
  const candidates = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) return mime;
  }
  return '';
}

function formatRecDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const min = String(Math.floor(totalSec / 60)).padStart(2, '0');
  const sec = String(totalSec % 60).padStart(2, '0');
  return `${min}:${sec}`;
}

function updateRecBadge(now = performance.now()) {
  const cap = state.capture;
  const recording = Boolean(cap.recorder && cap.recorder.state === 'recording');
  ui.captureRecBadge.classList.toggle('hidden', !recording);
  if (recording) {
    ui.captureRecTime.textContent = formatRecDuration(now - cap.recStartTime);
  }
}

function startVideoRecording() {
  const cap = state.capture;
  cap.videoChunks = [];
  cap.videoBlob = null;
  cap.videoMimeType = '';
  cap.recStartTime = 0;

  if (!state.cameraStream || typeof MediaRecorder === 'undefined') {
    updateRecBadge();
    return;
  }

  const mimeType = pickRecorderMimeType();
  const preset = RECORD_RES_PRESETS[state.settings.recordRes] || RECORD_RES_PRESETS['1080p'];
  let recorder = null;
  try {
    const opts = { videoBitsPerSecond: preset.bitrate };
    if (mimeType) opts.mimeType = mimeType;
    recorder = new MediaRecorder(state.cameraStream, opts);
  } catch {
    try {
      recorder = new MediaRecorder(state.cameraStream);
    } catch (err) {
      console.warn('MediaRecorder unavailable:', err);
      updateRecBadge();
      return;
    }
  }

  cap.recorder = recorder;
  cap.videoMimeType = recorder.mimeType || mimeType || 'video/webm';
  cap.recStartTime = performance.now();

  recorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) {
      cap.videoChunks.push(event.data);
    }
  };
  recorder.onerror = (err) => {
    console.warn('MediaRecorder error:', err);
  };

  try {
    recorder.start(500);
  } catch (err) {
    console.warn('Could not start MediaRecorder:', err);
    cap.recorder = null;
  }
  updateRecBadge();
}

function stopVideoRecording() {
  const cap = state.capture;
  const recorder = cap.recorder;
  if (!recorder) {
    updateRecBadge();
    return Promise.resolve(cap.videoBlob);
  }
  if (recorder.state === 'inactive') {
    cap.recorder = null;
    if (!cap.videoBlob && cap.videoChunks.length) {
      cap.videoBlob = new Blob(cap.videoChunks, { type: cap.videoMimeType || 'video/webm' });
    }
    updateRecBadge();
    return Promise.resolve(cap.videoBlob);
  }

  return new Promise((resolve) => {
    let settled = false;
    const finalize = () => {
      if (settled) return;
      settled = true;
      cap.recorder = null;
      cap.videoBlob = cap.videoChunks.length
        ? new Blob(cap.videoChunks, { type: cap.videoMimeType || 'video/webm' })
        : null;
      updateRecBadge();
      resolve(cap.videoBlob);
    };
    const timer = setTimeout(finalize, 1200);
    recorder.addEventListener(
      'stop',
      () => {
        clearTimeout(timer);
        finalize();
      },
      { once: true }
    );
    try {
      recorder.stop();
    } catch {
      clearTimeout(timer);
      finalize();
    }
  });
}

function getCaptureStats() {
  const total = getTotalSectors();
  const count = state.capture.sectors.filter(Boolean).length;
  const pct = Math.round((count / total) * 100);
  return { count, total, pct, isComplete: pct >= CAPTURE_COMPLETE_PCT };
}

function getCapturePrompt(count, total, isComplete) {
  const cap = state.capture;
  if (count >= total) {
    return cap.captureMode === 'surface'
      ? 'Step 3: Surface scan complete — tap Finish & Build below'
      : 'Step 3: Full 3D capture complete — tap Finish & Build below';
  }
  if (cap.blurry) return 'Hold still 1 sec — amber outline means motion blur';

  if (!cap.maskArr && count < CAPTURE_MIN_FRAMES) {
    if (cap.captureMode === 'surface') {
      return 'Step 1: Aim at pipe/wall/road & tap it to lock outline';
    }
    if (cap.captureMode === 'rotate') {
      return 'Step 1: Hold object up & tap it to lock glowing outline';
    }
    return 'Step 1: Center object & tap it to lock glowing outline';
  }

  if (cap.captureMode === 'rotate') {
    if (isComplete) return 'Step 3: Almost done — show last side or tap Finish & Build';
    return 'Step 2: Slowly turn object to show front, sides & back';
  }

  if (cap.captureMode === 'surface') {
    if (isComplete) return 'Step 3: Almost done — finish sweep or tap Finish & Build';
    return 'Step 2: Pan slowly left ↔ right across the surface';
  }

  if (isComplete) return 'Step 3: Almost done — capture last angle or tap Finish & Build';
  const cur = cap.activeSector;
  let bestDiff = null;
  for (let step = 1; step < total; step++) {
    const cw = (cur + step) % total;
    if (!cap.sectors[cw]) {
      bestDiff = step;
      break;
    }
    const ccw = (cur - step + total) % total;
    if (!cap.sectors[ccw]) {
      bestDiff = -step;
      break;
    }
  }
  return bestDiff !== null && bestDiff < 0
    ? 'Step 2: Walk slowly left ← keeping object outlined'
    : 'Step 2: Walk slowly right → keeping object outlined';
}

function syncCaptureModeUi() {
  const cap = state.capture;
  const isSurface = cap.captureMode === 'surface';
  ui.captureLayer.classList.toggle('mode-surface', isSurface);
  ui.inspectionProfileBar.classList.toggle('hidden', !isSurface);
  ui.segControls.classList.remove('hidden');

  for (const btn of ui.captureModeBar.querySelectorAll('[data-capture-mode]')) {
    btn.classList.toggle('active', btn.dataset.captureMode === cap.captureMode);
  }
  for (const btn of ui.inspectionProfileBar.querySelectorAll('[data-inspection-profile]')) {
    btn.classList.toggle('active', btn.dataset.inspectionProfile === cap.inspectionProfile);
  }
}

function renderCaptureHud() {
  const cap = state.capture;
  const { count, total, pct, isComplete } = getCaptureStats();
  const unit = getCaptureConfig().unit;

  ui.capturePct.textContent = `${pct}%`;
  ui.captureCount.textContent = `${count} / ${total} ${unit}`;
  ui.capturePrompt.textContent = getCapturePrompt(count, total, isComplete);
  ui.captureLayer.classList.toggle('is-blurry', cap.blurry && count < total);
  ui.captureLayer.classList.toggle('is-complete', isComplete);
  updateRecBadge();

  for (let i = 0; i < ringSegmentEls.length; i++) {
    const seg = ringSegmentEls[i];
    seg.classList.toggle('captured', Boolean(cap.sectors[i]));
    seg.classList.toggle('active', i === cap.activeSector);
  }

  ui.btnCaptureFinish.disabled = count < CAPTURE_MIN_FRAMES;
  ui.btnCaptureFinish.textContent =
    count >= CAPTURE_MIN_FRAMES ? `Finish & Build (${pct}%)` : 'Finish & Build';

  if (state.mode === 'capture') {
    setStatus(
      isComplete ? `Capture ${pct}% — ready` : `Capturing ${pct}%`,
      isComplete ? 'capture-ok' : 'capture'
    );
  }
}

function lockCaptureSector(sector, sharpScore, novelty = null) {
  const cap = state.capture;
  cap.sectors[sector] = {
    deg: cap.captureMode === 'surface' ? -50 + sector * 20 : sector * CAPTURE_SECTOR_DEG,
    tag: formatSectorTag(sector),
    thumb: captureCenterThumbnail(sector),
    sharpScore,
  };
  cap.lastLockFlashTime = performance.now();
  if (novelty?.vec) cap.lockedVectors.push(novelty.vec);
  if (novelty?.pixelSig) cap.lockedPixelSigs.push(novelty.pixelSig);
  if (cap.maskArr) renderSegmentationOverlay();
  navigator.vibrate?.(18);
}

function stepCapture(now) {
  const cap = state.capture;
  if (!cap.active || !ui.captureSummaryModal.classList.contains('hidden')) return;

  const total = getTotalSectors();
  const hasLiveVideo = Boolean(state.cameraStream) && ui.video.readyState >= 2;
  if (hasLiveVideo) {
    runLiveCaptureSegmentation(now);
    if (cap.maskArr) renderSegmentationOverlay();
  }
  let sharpScore = null;
  if (hasLiveVideo) {
    sharpScore = computeFrameSharpness();
    cap.blurry = sharpScore !== null && sharpScore < CAPTURE_SHARPNESS_MIN;
  } else {
    cap.blurry = false;
  }

  if (cap.captureMode === 'orbit') {
    const sector = Math.floor(normalizeDeg(cap.headingDeg) / CAPTURE_SECTOR_DEG) % total;
    cap.activeSector = sector;
    if (!cap.blurry && !cap.sectors[sector]) {
      lockCaptureSector(sector, sharpScore);
    }
  } else if (cap.captureMode === 'rotate') {
    if (hasLiveVideo) {
      ensureEmbedder();
      const nextIdx = cap.sectors.findIndex((s) => !s);
      if (nextIdx !== -1) {
        cap.activeSector = nextIdx;
        const canCheck =
          (cap.lockedVectors.length === 0 && cap.lockedPixelSigs.length === 0) ||
          now - cap.lastNoveltyLockTime >= ROTATE_NOVELTY_COOLDOWN_MS;
        if (!cap.blurry && canCheck) {
          const novelty = checkVisualNovelty(ROTATE_NOVELTY_SIM_MAX);
          if (novelty.isNovel) {
            lockCaptureSector(nextIdx, sharpScore, novelty);
            cap.lastNoveltyLockTime = now;
          }
        }
      } else {
        cap.activeSector = total - 1;
      }
    } else {
      const sector = Math.floor(normalizeDeg(cap.headingDeg) / CAPTURE_SECTOR_DEG) % total;
      cap.activeSector = sector;
      if (!cap.sectors[sector]) {
        lockCaptureSector(sector, sharpScore);
      }
    }
  } else if (cap.captureMode === 'surface') {
    const clamped = Math.max(-60, Math.min(60, cap.signedSweepDeg));
    const sector = Math.max(0, Math.min(total - 1, Math.floor(((clamped + 60) / 120) * total)));
    cap.activeSector = sector;

    if (!cap.blurry) {
      if (!cap.sectors[sector]) {
        const novelty = hasLiveVideo ? checkVisualNovelty(SURFACE_NOVELTY_SIM_MAX) : null;
        lockCaptureSector(sector, sharpScore, novelty);
        cap.lastNoveltyLockTime = now;
      } else if (hasLiveVideo && now - cap.lastNoveltyLockTime >= SURFACE_NOVELTY_COOLDOWN_MS) {
        ensureEmbedder();
        const emptyIdx = cap.sectors.findIndex((s) => !s);
        if (emptyIdx !== -1) {
          const novelty = checkVisualNovelty(SURFACE_NOVELTY_SIM_MAX);
          if (novelty.isNovel) {
            cap.activeSector = emptyIdx;
            lockCaptureSector(emptyIdx, sharpScore, novelty);
            cap.lastNoveltyLockTime = now;
          }
        }
      }
    }
  }

  cap.lastCheckTime = now;
  renderCaptureHud();
}

function onDeviceOrientation(e) {
  if (!state.capture.active || typeof e.alpha !== 'number') return;
  if (state.capture.baseAlpha === null) state.capture.baseAlpha = e.alpha;
  const delta = signedAngleDelta(state.capture.baseAlpha, e.alpha);
  state.capture.headingDeg = normalizeDeg(delta + state.capture.dragOffsetDeg);
  state.capture.signedSweepDeg = Math.max(-60, Math.min(60, delta + state.capture.dragOffsetDeg));
}

async function enableOrientationIfAvailable() {
  if (state.capture.orientationBound || typeof DeviceOrientationEvent === 'undefined') return;
  try {
    if (typeof DeviceOrientationEvent.requestPermission === 'function') {
      const res = await DeviceOrientationEvent.requestPermission();
      if (res !== 'granted') return;
    }
    window.addEventListener('deviceorientation', onDeviceOrientation);
    state.capture.orientationBound = true;
  } catch {
    // Pointer drag fallback remains active.
  }
}

function setCaptureMode(mode) {
  if (!CAPTURE_MODE_CONFIG[mode]) return;
  const cap = state.capture;
  if (cap.captureMode === mode) return;
  cap.captureMode = mode;
  cap.baseAlpha = null;
  cap.headingDeg = 0;
  cap.signedSweepDeg = 0;
  cap.dragOffsetDeg = 0;
  cap.activeSector = 0;
  cap.sectors = new Array(getTotalSectors()).fill(null);
  cap.lockedVectors = [];
  cap.lockedPixelSigs = [];
  cap.lastNoveltyLockTime = 0;
  cap.blurry = false;
  buildCaptureRing(mode);
  syncCaptureModeUi();
  if (mode === 'rotate' || mode === 'surface') ensureEmbedder();
  stepCapture(performance.now());
}

function setInspectionProfile(profile) {
  if (!['general', 'corrosion', 'road_damage'].includes(profile)) return;
  state.capture.inspectionProfile = profile;
  syncCaptureModeUi();
  if (state.capture.maskArr) {
    renderSegmentationOverlay();
  }
}

async function resetCaptureRing() {
  const cap = state.capture;
  cap.baseAlpha = null;
  cap.headingDeg = 0;
  cap.signedSweepDeg = 0;
  cap.dragOffsetDeg = 0;
  cap.activeSector = 0;
  cap.sectors = new Array(getTotalSectors()).fill(null);
  cap.lockedVectors = [];
  cap.lockedPixelSigs = [];
  cap.lastNoveltyLockTime = 0;
  cap.blurry = false;
  clearSegmentationMask();
  await stopVideoRecording();
  startVideoRecording();
  stepCapture(performance.now());
}

function startCaptureMode({
  hintLabel = 'scanned-object',
  hintName = '',
  barcode = null,
  barcodeFormat = null,
  productInfo = null,
  modelId = null,
} = {}) {
  if (state.mode === 'overlay') closeOverlay();
  closeRegisterModal();
  ui.barcodeCard.classList.add('hidden');
  const cap = state.capture;
  cap.active = true;
  cap.hintLabel = (hintLabel || 'scanned-object').toLowerCase();
  cap.hintName = hintName || '';
  cap.barcode = barcode || null;
  cap.barcodeFormat = barcodeFormat || null;
  cap.productInfo = productInfo || null;
  cap.hintModelId = modelId || '';
  cap.baseAlpha = null;
  cap.headingDeg = 0;
  cap.signedSweepDeg = 0;
  cap.dragOffsetDeg = 0;
  cap.activeSector = 0;
  cap.sectors = new Array(getTotalSectors()).fill(null);
  cap.lockedVectors = [];
  cap.lockedPixelSigs = [];
  cap.lastNoveltyLockTime = 0;
  cap.blurry = false;
  cap.lastCheckTime = 0;
  clearSegmentationMask();
  buildCaptureRing(cap.captureMode);
  syncCaptureModeUi();

  state.mode = 'capture';
  ui.body.classList.remove('mode-scanning', 'mode-overlay');
  ui.body.classList.add('mode-capture');
  ui.scanDock.classList.add('hidden');
  ui.overlayDock.classList.add('hidden');
  ui.captureLayer.classList.remove('hidden');
  ui.captureDock.classList.remove('hidden');
  ui.captureSummaryModal.classList.add('hidden');
  ui.btnCapture3d.classList.add('hidden');
  ui.btnDemoBox.classList.add('hidden');

  enableOrientationIfAvailable();
  startVideoRecording();
  ensureInteractiveSegmenter();
  ensureHumanSegmenter();
  stepCapture(performance.now());
}

function stopCaptureMode() {
  stopVideoRecording().then(() => {
    state.capture.videoChunks = [];
    state.capture.videoBlob = null;
  });
  state.capture.active = false;
  state.capture.dragging = false;
  clearSegmentationMask();
  state.mode = 'scanning';
  ui.body.classList.remove('mode-capture', 'mode-overlay');
  ui.body.classList.add('mode-scanning');
  ui.captureLayer.classList.add('hidden');
  ui.captureDock.classList.add('hidden');
  ui.captureSummaryModal.classList.add('hidden');
  ui.scanDock.classList.remove('hidden');
  ui.btnCapture3d.classList.remove('hidden');
  ui.btnDemoBox.classList.remove('hidden');

  if (state.cameraStream) {
    setStatus(state.scanningEnabled ? 'Scanning' : 'Paused', state.scanningEnabled ? 'live' : '');
  } else {
    setStatus(state.demoBoxEnabled ? 'Demo ready' : 'Idle');
  }
}

async function openCaptureSummary() {
  const { count, total, pct } = getCaptureStats();
  if (count < CAPTURE_MIN_FRAMES) return;

  const blob = await stopVideoRecording();
  const unit = getCaptureConfig().unit;
  ui.captureSummaryCoverage.textContent = `${pct}% • ${count} / ${total} ${unit}`;

  const metaParts = [];
  if (blob && blob.size > 0) {
    const mb = (blob.size / (1024 * 1024)).toFixed(1);
    metaParts.push(`${state.settings.recordRes} • ${mb} MB`);
  }
  if (state.capture.maskArr) {
    metaParts.push('Mask attached');
  }
  if (state.capture.maskEstimate) {
    const label = state.capture.maskEstimate.type === 'corrosion' ? 'Est. Corrosion' : 'Est. Defect';
    metaParts.push(`${label}: ${state.capture.maskEstimate.pct.toFixed(1)}%`);
  }
  if (metaParts.length) {
    ui.captureSummaryVideo.textContent = metaParts.join(' • ');
    ui.captureSummaryVideo.classList.remove('hidden');
  } else {
    ui.captureSummaryVideo.classList.add('hidden');
  }

  ui.captureThumbs.innerHTML = '';
  for (const frame of state.capture.sectors) {
    if (!frame) continue;
    const item = document.createElement('div');
    item.className = 'capture-thumb-item';
    const img = document.createElement('img');
    img.src = frame.thumb;
    img.alt = `Captured frame ${frame.tag || `${frame.deg}°`}`;
    const deg = document.createElement('span');
    deg.className = 'capture-thumb-deg';
    deg.textContent = frame.tag || `${frame.deg}°`;
    item.append(img, deg);
    ui.captureThumbs.appendChild(item);
  }
  ui.captureName.value = state.capture.hintName || '';
  ui.captureModel.value = state.capture.hintModelId || '';
  ui.captureSaveStatus.classList.add('hidden');
  ui.captureSaveStatus.textContent = '';
  ui.btnCaptureSave.disabled = false;
  ui.btnCaptureSave.textContent = 'Save to Registry';
  ui.captureSummaryModal.classList.remove('hidden');
  setTimeout(() => ui.captureName.focus(), 60);
}

function getOptionalGeoPosition() {
  if (!navigator.geolocation) return Promise.resolve(null);
  return new Promise((resolve) => {
    navigator.geolocation.getCurrentPosition(
      (pos) => resolve({ lat: pos.coords.latitude, lng: pos.coords.longitude }),
      () => resolve(null),
      { enableHighAccuracy: false, timeout: 2500, maximumAge: 60000 }
    );
  });
}

function formatServerCaptureStatus(serverEntry, data, fallbackName, fallbackFrames) {
  const name = serverEntry?.name || fallbackName;
  const kfCount =
    serverEntry?.keyframeCount ??
    serverEntry?.frameCount ??
    serverEntry?.frameUrls?.length ??
    serverEntry?.cropUrls?.length ??
    fallbackFrames;

  const parts = [`Saved ${name}`, `${kfCount} keyframes`];
  const insp = serverEntry?.inspection || data?.inspection || serverEntry?.condition || data?.condition;
  if (insp && typeof insp === 'object') {
    const pct =
      insp.corrosionPct ??
      insp.corrosion_pct ??
      insp.defectPct ??
      insp.defect_pct ??
      insp.percent ??
      insp.coveragePct;
    const grade = insp.grade || insp.severity || insp.condition || insp.label || '';
    const metricLabel =
      state.capture.inspectionProfile === 'corrosion' ||
      insp.corrosionPct != null ||
      insp.corrosion_pct != null
        ? 'Corrosion'
        : 'Defect';
    if (typeof pct === 'number') {
      parts.push(
        grade ? `${metricLabel}: ${pct.toFixed(1)}% (${grade})` : `${metricLabel}: ${pct.toFixed(1)}%`
      );
    } else if (insp.summary) {
      parts.push(String(insp.summary));
    } else if (grade) {
      parts.push(String(grade));
    }
  }
  return parts.join(' • ');
}

async function saveCapturedObject() {
  const name = ui.captureName.value.trim();
  if (!name) {
    ui.captureName.focus();
    return;
  }

  const cap = state.capture;
  const { count, pct } = getCaptureStats();
  const modelId = ui.captureModel.value || null;
  const rawLabel = cap.hintLabel || name.toLowerCase();
  const captureMode = cap.captureMode;
  const inspectionProfile = cap.inspectionProfile;

  const entry = {
    id: `reg_${Date.now()}`,
    name,
    rawLabel,
    modelId,
    captureMode,
    inspectionProfile,
    capturePercent: pct,
    barcode: cap.barcode || null,
    barcodeFormat: cap.barcodeFormat || null,
    productInfo: cap.productInfo || null,
    frameCount: count,
    createdAt: new Date().toISOString(),
  };
  state.registry = state.registry.filter((item) => item.rawLabel !== entry.rawLabel);
  state.registry.push(entry);
  saveRegistry();

  for (const t of trackedBoxes.values()) {
    if (t.isDemo) continue;
    if ((t.rawLabel || '').toLowerCase() === entry.rawLabel) {
      t.registered = true;
      t.registeredName = entry.name;
      t.modelId = entry.modelId;
      t.entryId = entry.id;
      t.entry = entry;
      t.label = entry.name;
      t.el.className = 'bbox registered';
      t.tag.textContent = entry.name;
      t.cta.textContent = getBoxCtaText(t);
    }
  }

  const frames = cap.sectors.filter(Boolean).map((f) => f.thumb);
  const videoBlob = cap.videoBlob;
  const videoMimeType = cap.videoMimeType || 'video/webm';
  const maskBlob = await ensureMaskBlob();

  ui.btnCaptureSave.disabled = true;

  if (videoBlob && videoBlob.size > 0 && navigator.onLine !== false) {
    ui.btnCaptureSave.textContent = 'Uploading…';
    ui.captureSaveStatus.textContent = 'Processing video keyframes on server…';
    ui.captureSaveStatus.classList.remove('hidden');
    setStatus('Processing video keyframes on server…', 'capture');

    try {
      const fd = new FormData();
      const ext = videoMimeType.includes('mp4') ? 'mp4' : 'webm';
      fd.append('video', videoBlob, `capture.${ext}`);
      fd.append('name', entry.name);
      fd.append('rawLabel', entry.rawLabel);
      fd.append('modelId', entry.modelId || '');
      fd.append('captureMode', captureMode);
      fd.append('inspectionProfile', inspectionProfile);
      fd.append('capturePercent', String(entry.capturePercent));
      if (entry.barcode) fd.append('barcode', entry.barcode);
      if (entry.barcodeFormat) fd.append('barcodeFormat', entry.barcodeFormat);
      if (entry.productInfo) fd.append('productInfo', JSON.stringify(entry.productInfo));
      if (maskBlob) {
        fd.append('mask', maskBlob, 'mask.png');
      }
      if (inspectionProfile === 'road_damage') {
        const coords = await getOptionalGeoPosition();
        if (coords) {
          fd.append('lat', String(coords.lat));
          fd.append('lng', String(coords.lng));
        }
      }

      const res = await fetch('/api/captures/video', {
        method: 'POST',
        body: fd,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const serverEntry = data?.entry || entry;
      const mergedEntry = upsertCatalogEntry({
        ...entry,
        ...serverEntry,
        id: serverEntry.id || entry.id,
        name: serverEntry.name || entry.name,
        modelId: serverEntry.modelId ?? entry.modelId,
      });
      state.registry = state.registry.filter(
        (item) => item.id !== entry.id && item.id !== mergedEntry.id && item.rawLabel !== mergedEntry.rawLabel
      );
      state.registry.push(mergedEntry);
      saveRegistry();

      const indexUrls = mergedEntry.cropUrls?.length
        ? mergedEntry.cropUrls
        : mergedEntry.frameUrls?.length
          ? mergedEntry.frameUrls
          : frames;

      if (indexUrls.length) {
        ensureEmbedder().then(() => indexPrototypeFromDataUrls(mergedEntry, indexUrls));
      }

      const statusMsg = formatServerCaptureStatus(mergedEntry, data, entry.name, count);
      stopCaptureMode();
      if (mergedEntry.modelId !== DUALSENSE_MODEL_ID && getEntryGlbUrl(mergedEntry)) {
        openScannedOverlay(mergedEntry);
      } else {
        setStatus(statusMsg, 'live');
      }
      return;
    } catch (err) {
      console.warn('Video capture upload failed, falling back to JSON/offline queue:', err);
    } finally {
      ui.btnCaptureSave.disabled = false;
      ui.btnCaptureSave.textContent = 'Save to Registry';
    }
  } else {
    ui.btnCaptureSave.disabled = false;
  }

  const result = await postJsonCapture({
    name: entry.name,
    rawLabel: entry.rawLabel,
    modelId: entry.modelId,
    captureMode,
    inspectionProfile,
    capturePercent: entry.capturePercent,
    barcode: entry.barcode || null,
    barcodeFormat: entry.barcodeFormat || null,
    productInfo: entry.productInfo || null,
    frames,
  });

  const serverEntry = result.ok && result.data?.entry ? result.data.entry : null;
  const mergedEntry = serverEntry
    ? upsertCatalogEntry({
        ...entry,
        ...serverEntry,
        id: serverEntry.id || entry.id,
        name: serverEntry.name || entry.name,
        modelId: serverEntry.modelId ?? entry.modelId,
      })
    : entry;

  if (serverEntry) {
    state.registry = state.registry.filter(
      (item) => item.id !== entry.id && item.id !== mergedEntry.id && item.rawLabel !== mergedEntry.rawLabel
    );
    state.registry.push(mergedEntry);
    saveRegistry();
  }

  if (frames.length) {
    ensureEmbedder().then(() => indexPrototypeFromDataUrls(mergedEntry, frames));
  }

  stopCaptureMode();
  if (mergedEntry.modelId !== DUALSENSE_MODEL_ID && getEntryGlbUrl(mergedEntry)) {
    openScannedOverlay(mergedEntry);
  } else {
    setStatus(
      result.queued
        ? `Saved offline (queued): ${entry.name} (${pct}%)`
        : `Saved 3D capture: ${entry.name} (${pct}%)`,
      'live'
    );
  }
}

ui.captureModeBar.addEventListener('click', (e) => {
  const btn = e.target.closest('[data-capture-mode]');
  if (!btn) return;
  setCaptureMode(btn.dataset.captureMode);
});
ui.inspectionProfileBar.addEventListener('click', (e) => {
  const btn = e.target.closest('[data-inspection-profile]');
  if (!btn) return;
  setInspectionProfile(btn.dataset.inspectionProfile);
});
ui.btnClearMask.addEventListener('click', clearSegmentationMask);

ui.btnCapture3d.addEventListener('click', () => startCaptureMode());
ui.btnRegisterCapture.addEventListener('click', () => {
  const pending = state.pendingRegister;
  startCaptureMode({
    hintLabel: pending?.rawLabel || 'scanned-object',
    hintName: ui.registerName.value.trim() || pending?.rawLabel || '',
  });
});
ui.btnCaptureCancel.addEventListener('click', stopCaptureMode);
ui.btnCaptureReset.addEventListener('click', resetCaptureRing);
ui.btnCaptureFinish.addEventListener('click', openCaptureSummary);
ui.btnCaptureSummaryCancel.addEventListener('click', () => {
  ui.captureSummaryModal.classList.add('hidden');
});
ui.btnCaptureSave.addEventListener('click', saveCapturedObject);
ui.captureName.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') saveCapturedObject();
});
ui.captureSummaryModal.addEventListener('click', (e) => {
  if (e.target === ui.captureSummaryModal) ui.captureSummaryModal.classList.add('hidden');
});

ui.captureLayer.addEventListener('pointerdown', (e) => {
  if (e.target.closest('.capture-pill-bar, .seg-controls, button')) return;
  const cap = state.capture;
  cap.dragging = true;
  cap.pointerMoved = false;
  cap.pointerDownX = e.clientX;
  cap.pointerDownY = e.clientY;
  cap.lastDragX = e.clientX;
  ui.captureLayer.setPointerCapture?.(e.pointerId);
});
ui.captureLayer.addEventListener('pointermove', (e) => {
  const cap = state.capture;
  if (!cap.dragging || !cap.active) return;
  const dx = e.clientX - cap.lastDragX;
  cap.lastDragX = e.clientX;
  if (Math.hypot(e.clientX - cap.pointerDownX, e.clientY - cap.pointerDownY) > 8) {
    cap.pointerMoved = true;
  }
  if (!cap.pointerMoved) return;
  if (cap.captureMode === 'surface') {
    cap.signedSweepDeg = Math.max(-60, Math.min(60, cap.signedSweepDeg + dx * 0.45));
    cap.dragOffsetDeg = cap.signedSweepDeg;
  } else {
    cap.dragOffsetDeg = normalizeDeg(cap.dragOffsetDeg + dx * CAPTURE_DRAG_DEG_PER_PX);
    cap.headingDeg = cap.dragOffsetDeg;
  }
  stepCapture(performance.now());
});
const endCaptureDrag = (e) => {
  const cap = state.capture;
  const wasDragging = cap.dragging;
  const wasTap = wasDragging && !cap.pointerMoved && cap.active && e.type === 'pointerup';
  cap.dragging = false;
  if (wasTap) {
    const guideRect = ui.captureGuideBox.getBoundingClientRect();
    const inGuide =
      e.clientX >= guideRect.left &&
      e.clientX <= guideRect.right &&
      e.clientY >= guideRect.top &&
      e.clientY <= guideRect.bottom;
    if (cap.captureMode === 'surface' || inGuide) {
      handleSegmentTap(e.clientX, e.clientY);
    }
  }
};
ui.captureLayer.addEventListener('pointerup', endCaptureDrag);
ui.captureLayer.addEventListener('pointercancel', endCaptureDrag);

ui.btnScanToggle.addEventListener('click', () => {
  state.scanningEnabled = !state.scanningEnabled;
  ui.btnScanToggle.textContent = state.scanningEnabled ? 'Pause Scan' : 'Resume Scan';
  setStatus(state.scanningEnabled ? 'Scanning' : 'Paused', state.scanningEnabled ? 'live' : '');
  if (!state.scanningEnabled) renderBoxes(state.demoBoxEnabled ? [getDemoBox()] : []);
});

ui.btnDemoBox.addEventListener('click', () => {
  state.demoBoxEnabled = !state.demoBoxEnabled;
  ui.btnDemoBox.classList.toggle('btn-accent', state.demoBoxEnabled);
  if (state.demoBoxEnabled) {
    renderBoxes([getDemoBox()]);
    if (!state.cameraStream) setStatus('Demo ready');
  } else {
    renderBoxes([]);
    if (!state.cameraStream) setStatus('Idle');
  }
});

ui.btnGestures.addEventListener('click', toggleGestures);
ui.btnOverlayHands?.addEventListener('click', toggleGestures);
ui.btnResetPose?.addEventListener('click', () => {
  resetOverlayPose();
  setStatus('3D pose reset', 'overlay');
});

function openHelpDialog() {
  if (!ui.helpDialog) return;
  for (const sec of ui.helpDialog.querySelectorAll('[data-help-mode]')) {
    sec.classList.toggle('is-current', sec.dataset.helpMode === state.mode);
  }
  if (!ui.helpDialog.open) ui.helpDialog.showModal();
}

ui.btnHelp?.addEventListener('click', openHelpDialog);
ui.btnHelpClose?.addEventListener('click', () => ui.helpDialog?.close());
if (ui.helpDialog && !('closedBy' in HTMLDialogElement.prototype)) {
  ui.helpDialog.addEventListener('click', (event) => {
    if (event.target !== ui.helpDialog) return;
    const rect = ui.helpDialog.getBoundingClientRect();
    const inside =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!inside) ui.helpDialog.close();
  });
}

const barcodeLookupCache = new Map();
let barcodeBoxEl = null;
let barcodeBoxTimer = null;

async function ensureBarcodeDetector() {
  if (state.barcodeDetector || state.barcodeLoading) return state.barcodeDetector;
  state.barcodeLoading = true;
  try {
    if ('BarcodeDetector' in window) {
      const supported =
        typeof window.BarcodeDetector.getSupportedFormats === 'function'
          ? await window.BarcodeDetector.getSupportedFormats()
          : BARCODE_FORMATS;
      const formats = BARCODE_FORMATS.filter((f) => supported.includes(f));
      state.barcodeDetector = new window.BarcodeDetector({
        formats: formats.length ? formats : undefined,
      });
    } else {
      const mod = await import(
        'https://cdn.jsdelivr.net/npm/barcode-detector@3/dist/es/ponyfill.min.js'
      );
      const Ctor = mod.BarcodeDetector || mod.default;
      state.barcodeDetector = new Ctor({ formats: BARCODE_FORMATS });
    }
  } catch (err) {
    console.warn('BarcodeDetector unavailable:', err);
    state.barcodeDetector = null;
  } finally {
    state.barcodeLoading = false;
  }
  return state.barcodeDetector;
}

function clearBarcodeBox() {
  if (barcodeBoxEl) {
    barcodeBoxEl.remove();
    barcodeBoxEl = null;
  }
  if (barcodeBoxTimer) {
    clearTimeout(barcodeBoxTimer);
    barcodeBoxTimer = null;
  }
}

function drawBarcodeBox(mapped, labelText) {
  if (!barcodeBoxEl) {
    barcodeBoxEl = document.createElement('div');
    barcodeBoxEl.className = 'bbox barcode-box';
    const tag = document.createElement('span');
    tag.className = 'bbox-tag';
    barcodeBoxEl.appendChild(tag);
    ui.bboxLayer.appendChild(barcodeBoxEl);
  }
  barcodeBoxEl.style.left = `${mapped.left}px`;
  barcodeBoxEl.style.top = `${mapped.top}px`;
  barcodeBoxEl.style.width = `${mapped.width}px`;
  barcodeBoxEl.style.height = `${mapped.height}px`;
  barcodeBoxEl.firstChild.textContent = labelText;
  if (barcodeBoxTimer) clearTimeout(barcodeBoxTimer);
  barcodeBoxTimer = setTimeout(clearBarcodeBox, 900);
}

function renderBarcodeResult(res) {
  state.activeBarcodeResult = res;
  ui.barcodeCard.classList.remove('hidden');
  ui.barcodeBody.classList.remove('hidden');

  const sourceLabels = {
    upcitemdb: 'UPCitemdb Verified',
    openlibrary: 'OpenLibrary ISBN',
    openproductsfacts: 'Open Products Facts',
    openfoodfacts: 'Open Food Facts',
    known_oem_registry: 'OEM Registry',
    qr_url: 'QR Link',
    invalid_checksum: 'Checksum Mismatch',
    offline: 'Decoded Offline',
    none: 'Code Decoded',
  };
  const badgeText = res.catalogMatch
    ? 'In Local Catalog'
    : sourceLabels[res.source] || 'Barcode';
  ui.barcodeSourceBadge.textContent = badgeText;
  const fmt = (res.format || 'code').toUpperCase().replace(/_/g, '-');
  ui.barcodeCodeText.textContent = `${fmt} · ${res.code}`;

  const title =
    res.title ||
    res.catalogMatch?.name ||
    (res.source === 'invalid_checksum' ? 'Invalid barcode checksum — hold steady' : `Unlisted code (${res.code})`);
  ui.barcodeProductTitle.textContent = title;

  const metaParts = [];
  if (res.brand) metaParts.push(res.brand);
  if (res.model) metaParts.push(`Model: ${res.model}`);
  if (res.category) metaParts.push(res.category.split('>')[0].trim());
  if (res.error) metaParts.push(res.error);
  ui.barcodeProductMeta.textContent = metaParts.join(' • ') || 'Ready to register or capture 3D';

  const matchedEntry = res.catalogMatch?.id ? catalogCache.get(res.catalogMatch.id) : null;
  const canOpenDualSense = res.modelId === DUALSENSE_MODEL_ID;
  const canOpenGlb = Boolean(matchedEntry && getEntryGlbUrl(matchedEntry));
  if (canOpenGlb || canOpenDualSense) {
    ui.btnBarcodeOpen3d.classList.remove('hidden');
    ui.btnBarcodeOpen3d.textContent = canOpenGlb ? 'Open 3D Model' : 'Explode DualSense 3D';
  } else {
    ui.btnBarcodeOpen3d.classList.add('hidden');
  }

  if (res.manualUrl) {
    ui.btnBarcodeManual.href = res.manualUrl;
    ui.btnBarcodeManual.classList.remove('hidden');
  } else {
    ui.btnBarcodeManual.classList.add('hidden');
  }
}

async function lookupBarcodeCode(rawValue, format = 'unknown') {
  const code = String(rawValue || '').trim();
  if (!code) return;
  state.lastBarcodeValue = code;
  ui.barcodeCard.classList.remove('hidden');
  ui.barcodeSourceBadge.textContent = 'Looking up…';
  ui.barcodeCodeText.textContent = `${format.toUpperCase()} · ${code}`;

  if (barcodeLookupCache.has(code)) {
    renderBarcodeResult(barcodeLookupCache.get(code));
    return;
  }

  try {
    const res = await fetch(
      `/api/barcode/lookup?code=${encodeURIComponent(code)}&format=${encodeURIComponent(format)}`,
      { cache: 'no-store' }
    );
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.found || data.catalogMatch) {
      barcodeLookupCache.set(code, data);
    }
    renderBarcodeResult(data);
  } catch {
    renderBarcodeResult({
      found: false,
      source: 'offline',
      code,
      format,
      title: `Barcode ${code}`,
      manualUrl: `https://www.google.com/search?q=${encodeURIComponent(code + ' official manual filetype:pdf')}`,
    });
  }
}

async function toggleBarcodeScanner() {
  state.barcodeEnabled = !state.barcodeEnabled;
  ui.btnBarcode.classList.toggle('btn-accent', state.barcodeEnabled);
  ui.btnBarcode.textContent = state.barcodeEnabled ? 'Barcode ✓' : 'Barcode';
  if (state.barcodeEnabled) {
    ui.barcodeCard.classList.remove('hidden');
    if (!state.activeBarcodeResult) {
      ui.barcodeSourceBadge.textContent = 'Ready';
      ui.barcodeCodeText.textContent = 'Aim at UPC / EAN / QR or type below';
      ui.barcodeBody.classList.add('hidden');
    }
    await ensureBarcodeDetector();
  } else {
    clearBarcodeBox();
    ui.barcodeCard.classList.add('hidden');
  }
}

function maybeScanBarcodes(now, frame) {
  if (
    !state.barcodeEnabled ||
    state.mode !== 'scanning' ||
    !state.barcodeDetector ||
    state.barcodeBusy ||
    !frame ||
    now - state.lastBarcodeTime < BARCODE_SCAN_INTERVAL_MS
  ) {
    return;
  }
  state.lastBarcodeTime = now;
  state.barcodeBusy = true;
  state.barcodeDetector
    .detect(detectCanvas)
    .then((hits) => {
      if (!state.barcodeEnabled || state.mode !== 'scanning' || !hits?.length) return;
      const hit = hits[0];
      const raw = (hit.rawValue || '').trim();
      if (!raw) return;
      if (hit.boundingBox) {
        const b = hit.boundingBox;
        const mapped = mapCropBoxToViewport(
          { originX: b.x, originY: b.y, width: b.width, height: b.height },
          frame
        );
        drawBarcodeBox(mapped, `${(hit.format || 'code').toUpperCase()} ${raw.slice(0, 18)}`);
      }
      if (raw !== state.lastBarcodeValue) {
        lookupBarcodeCode(raw, hit.format || 'unknown');
      }
    })
    .catch(() => {})
    .finally(() => {
      state.barcodeBusy = false;
    });
}

ui.btnBarcode.addEventListener('click', toggleBarcodeScanner);
ui.btnBarcodeClose.addEventListener('click', () => {
  state.barcodeEnabled = false;
  ui.btnBarcode.classList.remove('btn-accent');
  ui.btnBarcode.textContent = 'Barcode';
  clearBarcodeBox();
  ui.barcodeCard.classList.add('hidden');
});
ui.btnBarcodeRescan.addEventListener('click', () => {
  state.lastBarcodeValue = null;
  state.activeBarcodeResult = null;
  ui.barcodeBody.classList.add('hidden');
  ui.barcodeSourceBadge.textContent = 'Scanning';
  ui.barcodeCodeText.textContent = 'Aim at barcode / QR…';
  clearBarcodeBox();
});
ui.barcodeManualForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const code = ui.barcodeManualInput.value.trim();
  if (!code) return;
  state.lastBarcodeValue = null;
  lookupBarcodeCode(code, 'manual');
});
ui.btnBarcodeOpen3d.addEventListener('click', () => {
  const res = state.activeBarcodeResult;
  if (!res) return;
  const matchedEntry = res.catalogMatch?.id ? catalogCache.get(res.catalogMatch.id) : null;
  if (matchedEntry && getEntryGlbUrl(matchedEntry)) {
    ui.barcodeCard.classList.add('hidden');
    openScannedOverlay(matchedEntry);
  } else if (res.modelId === DUALSENSE_MODEL_ID) {
    ui.barcodeCard.classList.add('hidden');
    openOverlay(res.title || 'PS5 DualSense');
  }
});
ui.btnBarcodeCapture.addEventListener('click', () => {
  const res = state.activeBarcodeResult;
  if (!res) return;
  const cleanTitle = (res.title || res.code || 'Scanned Product').slice(0, 60);
  startCaptureMode({
    hintLabel: (res.brand || res.category || cleanTitle).toLowerCase(),
    hintName: cleanTitle,
    barcode: res.code,
    barcodeFormat: res.format,
    modelId: res.modelId || '',
    productInfo: {
      title: res.title || null,
      brand: res.brand || null,
      model: res.model || null,
      category: res.category || null,
      manualUrl: res.manualUrl || null,
      source: res.source || null,
    },
  });
});
ui.btnCloseOverlay.addEventListener('click', closeOverlay);
ui.btnResetPart.addEventListener('click', () => selectPart(null));
ui.btnRegisterCancel.addEventListener('click', closeRegisterModal);
ui.btnRegisterSave.addEventListener('click', commitRegistration);
ui.registerName.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') commitRegistration();
});
ui.registerModal.addEventListener('click', (e) => {
  if (e.target === ui.registerModal) closeRegisterModal();
});

ui.explodeSlider.addEventListener('input', (e) => {
  setExplodeTarget(Number(e.target.value) / 100);
});

ui.btnExplodeToggle.addEventListener('click', () => {
  setExplodeTarget(state.explodeTarget > 0.5 ? 0 : 1);
});

ui.btnConfirmCapture.addEventListener('click', confirmActiveCapture);
ui.btnUpgrade3d.addEventListener('click', upgradeActiveCapture3d);
ui.btnRetakeCapture.addEventListener('click', retakeActiveCapture);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (state.mode === 'scanning' && state.demoBoxEnabled) renderBoxes([getDemoBox()]);
  if (state.mode === 'capture' && state.capture.maskArr) renderSegmentationOverlay();
});

function maybeRunGestures(now, frame) {
  if (!state.gesturesEnabled || !state.gestureRecognizer || !state.cameraStream) return;
  const interval = state.mode === 'overlay' ? OVERLAY_HAND_INTERVAL_MS : GESTURE_INTERVAL_MS;
  if (ui.video.readyState < 2 || now - state.lastGestureTime < interval) return;
  state.lastGestureTime = now;
  const crop = frame || captureViewportCrop();
  if (!crop) return;
  const res = state.gestureRecognizer.recognizeForVideo(detectCanvas, now);

  if (state.mode === 'overlay') {
    const handledSpatial = processOverlayHandPose(res, crop, now);
    if (handledSpatial) return;
  }

  const top = res.gestures?.[0]?.[0];
  if (top && top.score >= 0.55) {
    handleGesture(top.categoryName, now);
  }
}

// --- Main Loop ---
function animate(now) {
  requestAnimationFrame(animate);

  let frame = null;

  if (state.mode === 'capture') {
    if (now - state.capture.lastCheckTime >= CAPTURE_CHECK_MS) {
      stepCapture(now);
    }
    return;
  }

  if (state.mode === 'scanning') {
    if (
      state.cameraStream &&
      state.scanningEnabled &&
      state.detector &&
      ui.video.readyState >= 2 &&
      now - state.lastDetectTime >= DETECT_INTERVAL_MS &&
      ui.video.currentTime !== state.lastVideoTime
    ) {
      state.lastDetectTime = now;
      state.lastVideoTime = ui.video.currentTime;
      frame = captureViewportCrop();
      if (frame) {
        const result = state.detector.detectForVideo(detectCanvas, now);
        const boxes = [];
        const tickVisualIds = [];
        const pendingVisualBoxes = [];
        let matchedVisual = false;
        for (const d of result.detections || []) {
          const cat = d.categories?.[0];
          const rawLabel = (cat?.categoryName || 'Object').toLowerCase();
          if (IGNORED_LABELS.has(rawLabel)) continue;
          const score = Math.round((cat?.score || 0) * 100);
          const mapped = mapCropBoxToViewport(d.boundingBox, frame);
          if (!isReasonableBox(mapped, frame.rect)) continue;

          let visualHit = null;
          if (state.embedder && visualPrototypes.size > 0) {
            const b = d.boundingBox;
            const vec = embedImageSource(detectCanvas, b.originX, b.originY, b.width, b.height);
            visualHit = matchVectorToCatalog(vec, VISUAL_MATCH_BOX_THRESHOLD);
          }

          if (visualHit) {
            matchedVisual = true;
            const resolvedEntry = catalogCache.get(visualHit.entry.id) || visualHit.entry;
            tickVisualIds.push(resolvedEntry.id);
            pendingVisualBoxes.push({ mapped, resolvedEntry, sim: visualHit.sim });
            continue;
          }

          const match = findRegisteredMatch(rawLabel);
          const resolvedMatch = match?.id ? (catalogCache.get(match.id) || match) : match;
          const isHint = !resolvedMatch && REGISTERED_HINTS.has(rawLabel);
          const registered = Boolean(resolvedMatch) || isHint;
          const modelId = resolvedMatch ? resolvedMatch.modelId : isHint ? DUALSENSE_MODEL_ID : null;
          const label = resolvedMatch
            ? resolvedMatch.name
            : isHint
              ? `DualSense match? (${rawLabel} ${score}%)`
              : `${rawLabel} ${score}%`;
          boxes.push({
            ...mapped,
            rawLabel,
            score,
            label,
            registered,
            modelId,
            entryId: resolvedMatch?.id || null,
            entry: resolvedMatch || null,
          });
        }

        const fallbackBoxes =
          !matchedVisual &&
          state.embedder &&
          visualPrototypes.size > 0 &&
          now - state.lastVisualFallbackTime >= VISUAL_FALLBACK_INTERVAL_MS
            ? ((state.lastVisualFallbackTime = now), scanFallbackRegions(frame))
            : [];
        for (const fb of fallbackBoxes) {
          if (fb.entryId) tickVisualIds.push(fb.entryId);
        }

        recordVisualTickHits(tickVisualIds);

        for (const item of pendingVisualBoxes) {
          if (!isConfirmedVisualHit(item.resolvedEntry.id, item.sim)) continue;
          const vPct = Math.round(item.sim * 100);
          boxes.push({
            ...item.mapped,
            rawLabel: `visual:${item.resolvedEntry.id}`,
            score: vPct,
            label: `${item.resolvedEntry.name} (${vPct}%)`,
            registered: true,
            modelId: item.resolvedEntry.modelId || null,
            entryId: item.resolvedEntry.id,
            entry: item.resolvedEntry,
          });
        }
        for (const fb of fallbackBoxes) {
          if (isConfirmedVisualHit(fb.entryId, (fb.score || 0) / 100)) {
            boxes.push(fb);
          }
        }

        updateTrackedBoxes(boxes, now);
      }
    }
    maybeRunGestures(now, frame);
    maybeScanBarcodes(now, frame);
    return;
  }

  maybeRunGestures(now, null);
  if (state.overlayKind === 'dualsense') {
    state.explodeCurrent += (state.explodeTarget - state.explodeCurrent) * 0.14;
    if (Math.abs(state.explodeTarget - state.explodeCurrent) < 0.001) {
      state.explodeCurrent = state.explodeTarget;
    }
    applyExplodeFactor(state.explodeCurrent);
  }
  controls.update();
  renderer.render(scene, camera);
  if (state.overlayKind === 'dualsense') {
    updateClosestLabels();
  }
}

requestAnimationFrame(animate);

// --- 3-Node WebSocket Sync (Phone Scanner -> Laptop Hub -> Aura Viewer) ---
const sync = {
  ws: null,
  viewers: 0,
  flushingQueue: false,
  canvas: document.createElement('canvas'),
  ctx: null,
  lastFrameSent: 0,
  lastStateSent: 0,
};
sync.ctx = sync.canvas.getContext('2d');

function updateTierBadge() {
  if (!ui.tierBadge) return;
  const isOpen = Boolean(sync.ws && sync.ws.readyState === WebSocket.OPEN);
  if (!isOpen) {
    ui.tierBadge.textContent = 'Phone Only';
    ui.tierBadge.className = 'tier-badge tier-offline';
  } else if (sync.viewers >= 1) {
    ui.tierBadge.textContent = 'Phone + Glasses + Server';
    ui.tierBadge.className = 'tier-badge tier-full';
  } else {
    ui.tierBadge.textContent = 'Phone + Server';
    ui.tierBadge.className = 'tier-badge tier-server';
  }
}

async function flushPendingQueue() {
  if (sync.flushingQueue) return;
  const queue = loadPendingQueue();
  if (!queue.length) return;
  sync.flushingQueue = true;
  let flushed = 0;
  try {
    const remaining = [...queue];
    while (remaining.length > 0) {
      const next = remaining[0];
      const { queuedAt: _ignored, ...payload } = next;
      const res = await fetch('/api/captures', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) break;
      remaining.shift();
      flushed++;
      savePendingQueue(remaining);
    }
    if (flushed > 0) {
      if (state.mode === 'scanning') {
        setStatus(`Synced ${flushed} queued capture${flushed === 1 ? '' : 's'}`, 'live');
      }
      if (state.embedder) syncVisualPrototypes();
    }
  } catch {
    // Still offline — keep remaining items queued.
  } finally {
    sync.flushingQueue = false;
  }
}

window.addEventListener('online', () => {
  flushPendingQueue();
});

function sendSync(payload) {
  if (!sync.ws || sync.ws.readyState !== WebSocket.OPEN) return;
  try {
    sync.ws.send(JSON.stringify(payload));
  } catch {
    // ignore transient send errors
  }
}

function handleModelStatusMessage(msg) {
  const id = msg.entry?.id || msg.id || msg.captureId;
  if (!id) return;
  const status = msg.status || msg.modelStatus || msg.entry?.modelStatus || null;
  const patch = {
    ...(msg.entry || {}),
    id,
  };
  if (status) patch.modelStatus = status;
  if (msg.modelGlbUrl) patch.modelGlbUrl = msg.modelGlbUrl;
  if (msg.previewGlbUrl) patch.previewGlbUrl = msg.previewGlbUrl;
  if (typeof msg.confirmed === 'boolean') patch.confirmed = msg.confirmed;
  if (msg.error) patch.modelError = msg.error;

  const updated = upsertCatalogEntry(patch);
  if (!updated) return;

  for (const t of trackedBoxes.values()) {
    const matched = resolveTrackEntry(t);
    if (matched?.id === id) {
      t.entry = updated;
      t.cta.textContent = getBoxCtaText(t);
    }
  }

  const isViewingThis =
    state.mode === 'overlay' &&
    state.overlayKind === 'scanned' &&
    state.activeOverlayEntry?.id === id;

  if (isViewingThis) {
    state.activeOverlayEntry = updated;
    syncScannedOverlayControls();
    const highResUrl = updated.modelGlbUrl || null;
    if (
      (status === 'ready' || highResUrl) &&
      highResUrl &&
      highResUrl !== state.activeGlbUrl
    ) {
      setStatus(`Upgrading to High-Res 3D: ${updated.name || 'Object'}…`, 'overlay');
      loadGlbIntoScannedGroup(highResUrl, { preserveCamera: true })
        .then((ok) => {
          if (ok && state.activeOverlayEntry?.id === id) {
            setStatus(`High-Res 3D Ready: ${updated.name || 'Object'}`, 'overlay');
          }
        })
        .catch(() => {});
    } else if (status === 'failed' || status === 'error') {
      setStatus(`3D build failed: ${updated.name || 'Object'}`, 'overlay');
    }
  } else if (status === 'ready' && updated.modelGlbUrl && state.mode === 'scanning') {
    setStatus(`High-Res 3D Ready: ${updated.name || id}`, 'live');
  }
}

function connectSync() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${location.host}/ws?role=scanner`;
  let ws;
  try {
    ws = new WebSocket(url);
  } catch {
    updateTierBadge();
    return;
  }
  sync.ws = ws;
  ws.addEventListener('open', () => {
    updateTierBadge();
    flushPendingQueue();
    refreshCatalogCache();
  });
  ws.addEventListener('message', (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    if (msg.type === 'peers') {
      sync.viewers = msg.viewers || 0;
      updateTierBadge();
    } else if (msg.type === 'model_status') {
      handleModelStatusMessage(msg);
    } else if (msg.type === 'capture_saved' && msg.entry) {
      upsertCatalogEntry(msg.entry);
    } else if (msg.type === 'command') {
      if (msg.action === 'start_capture') startCaptureMode();
      else if (msg.action === 'finish_capture') openCaptureSummary();
      else if (msg.action === 'reset_capture') resetCaptureRing();
      else if (msg.action === 'cancel_capture') stopCaptureMode();
      else if (msg.action === 'open_overlay') {
        if (msg.glbUrl) {
          const cached = msg.entryId ? catalogCache.get(msg.entryId) : null;
          openScannedOverlay(
            cached || {
              id: msg.entryId || null,
              name: msg.entryName || 'Scanned 3D',
              previewGlbUrl: msg.glbUrl,
            }
          );
        } else {
          openOverlay('DualSense CFI-ZCT1W');
        }
      } else if (msg.action === 'close_overlay') closeOverlay();
      else if (msg.action === 'set_explode' && typeof msg.value === 'number') {
        setExplodeTarget(Math.max(0, Math.min(1, msg.value)));
      }
    }
  });
  ws.addEventListener('close', () => {
    sync.ws = null;
    sync.viewers = 0;
    updateTierBadge();
    setTimeout(connectSync, 2500);
  });
}

function tickSync() {
  const now = performance.now();
  if (sync.ws && sync.ws.readyState === WebSocket.OPEN && sync.viewers > 0) {
    if (state.cameraStream && ui.video.readyState >= 2 && now - sync.lastFrameSent >= 140) {
      sync.lastFrameSent = now;
      const vw = ui.video.videoWidth || 640;
      const vh = ui.video.videoHeight || 480;
      const targetW = 360;
      const targetH = Math.max(200, Math.round((vh / vw) * targetW));
      sync.canvas.width = targetW;
      sync.canvas.height = targetH;
      sync.ctx.drawImage(ui.video, 0, 0, targetW, targetH);
      sendSync({ type: 'frame', data: sync.canvas.toDataURL('image/jpeg', 0.56) });
    }
    if (now - sync.lastStateSent >= 110) {
      sync.lastStateSent = now;
      const capturedIndices = state.capture.sectors
        .map((s, i) => (s ? i : -1))
        .filter((i) => i >= 0);
      const { pct, total } = getCaptureStats();
      sendSync({
        type: 'capture_state',
        active: state.mode === 'capture',
        mode: state.mode,
        captureMode: state.capture.captureMode,
        inspectionProfile: state.capture.inspectionProfile,
        totalSectors: total,
        headingDeg: Math.round(state.capture.headingDeg || 0),
        activeSector: state.capture.activeSector,
        capturedIndices,
        capturePercent: pct,
        isBlurry: Boolean(state.capture.blurry),
        prompt: ui.capturePrompt?.textContent || '',
      });
      if (state.mode === 'overlay') {
        const isScanned = state.overlayKind === 'scanned';
        const glbUrl = isScanned
          ? state.activeGlbUrl || getEntryGlbUrl(state.activeOverlayEntry)
          : null;
        sendSync({
          type: 'overlay_state',
          active: true,
          overlayKind: state.overlayKind || 'dualsense',
          glbUrl: glbUrl || null,
          entryId: isScanned ? state.activeOverlayEntry?.id || null : null,
          entryName: isScanned
            ? state.activeOverlayEntry?.name || 'Scanned 3D'
            : 'DualSense CFI-ZCT1W',
          explodeTarget: state.explodeTarget,
          selectedPartName: state.selectedPartName,
          camPos: [camera.position.x, camera.position.y, camera.position.z],
        });
      } else {
        sendSync({ type: 'overlay_state', active: false, glbUrl: null, entryName: null });
      }
    }
  }
  requestAnimationFrame(tickSync);
}

updateTierBadge();
connectSync();
requestAnimationFrame(tickSync);
