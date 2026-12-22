import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { createDualSenseModel, applyExplodeFactor } from "./dualsense-model.js";

const MAX_LABELS = 5;
const HYSTERESIS_UNITS = 0.15;
const LABEL_HEIGHT_PX = 46;
const LABEL_GAP_PX = 10;
const RAIL_MARGIN_X = 24;
const RAIL_TOP_PAD = 88;
const RAIL_BOTTOM_PAD = 148;
const DEFAULT_CAM_POS = new THREE.Vector3(1.15, 0.72, 3.05);
const DEFAULT_TARGET = new THREE.Vector3(0, 0.02, 0.0);

const sceneRoot = document.getElementById("scene-root");
const leaderSvg = document.getElementById("leader-svg");
const labelLayer = document.getElementById("label-layer");
const explodeSlider = document.getElementById("explode-slider");
const explodeValue = document.getElementById("explode-value");
const toggleExplodeBtn = document.getElementById("toggle-explode-btn");
const bgModeBtn = document.getElementById("bg-mode-btn");
const exportBtn = document.getElementById("export-glb-btn");
const exportRestCheckbox = document.getElementById("export-rest-checkbox");
const infoStrip = document.getElementById("info-strip");
const infoKicker = document.getElementById("info-kicker");
const infoTitle = document.getElementById("info-title");
const infoDesc = document.getElementById("info-desc");
const resetViewBtn = document.getElementById("reset-view-btn");
const toastEl = document.getElementById("toast");

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
sceneRoot.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environment = envTex;
scene.environmentIntensity = 0.72;

const camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.05, 50);
camera.position.copy(DEFAULT_CAM_POS);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.target.copy(DEFAULT_TARGET);
controls.minDistance = 1.2;
controls.maxDistance = 8.5;
controls.update();

// Lighting rig tuned for both dark studio and bright optical see-through backgrounds
const hemiLight = new THREE.HemisphereLight(0xdff4ff, 0x263240, 0.9);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
keyLight.position.set(3.2, 4.4, 4.5);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x66e8ff, 1.15);
rimLight.position.set(-3.6, 1.8, -3.2);
scene.add(rimLight);

const fillLight = new THREE.DirectionalLight(0xd9e7ff, 0.75);
fillLight.position.set(2.8, -1.6, -2.5);
scene.add(fillLight);

// Build DualSense model
const { root: dualSenseRoot, parts } = createDualSenseModel();
scene.add(dualSenseRoot);

const partByName = new Map(parts.map((p) => [p.name, p]));

// Clone materials per part so selection highlighting/dimming never bleeds across parts
const partMaterialRecords = new Map();
for (const part of parts) {
  const records = [];
  part.traverse((obj) => {
    if (!obj.isMesh) return;
    const cloned = obj.material.clone();
    obj.material = cloned;
    records.push({
      mesh: obj,
      material: cloned,
      baseOpacity: cloned.opacity,
      baseTransparent: cloned.transparent,
      baseEmissive: cloned.emissive ? cloned.emissive.clone() : null,
      baseEmissiveIntensity: cloned.emissiveIntensity ?? 0,
    });
  });
  partMaterialRecords.set(part.name, records);
}

// Subtle floating wireframe guide ring (non-exported helper outside DualSense_CFI_ZCT1W)
const guideRing = new THREE.Mesh(
  new THREE.RingGeometry(1.18, 1.192, 96),
  new THREE.MeshBasicMaterial({
    color: 0x52e5ff,
    transparent: true,
    opacity: 0.16,
    side: THREE.DoubleSide,
  }),
);
guideRing.rotation.x = Math.PI / 2;
guideRing.position.y = -0.82;
scene.add(guideRing);

// State
let explodeCurrent = 0;
let explodeTarget = 0;
let isSliderDragging = false;
let selectedPartName = null;
let currentlyShownNames = new Set();
let isRoomMode = false;
let toastTimer = null;

// Camera smooth reset state
let camResetActive = false;

// Reusable scratch objects
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const worldAnchor = new THREE.Vector3();
const projected = new THREE.Vector3();
const svgNS = "http://www.w3.org/2000/svg";

// Pooled DOM elements for Closest-5 labels & SVG leaders
const labelPool = [];
for (let i = 0; i < MAX_LABELS; i++) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "part-label";
  chip.style.opacity = "0";
  chip.innerHTML = `
    <span class="label-index">0${i + 1}</span>
    <span class="label-text">
      <span class="label-name"></span>
      <span class="label-dist"></span>
    </span>
  `;
  chip.addEventListener("click", (e) => {
    e.stopPropagation();
    const partName = chip.dataset.partName;
    if (partName) {
      selectPart(partName === selectedPartName ? null : partName);
    }
  });
  labelLayer.appendChild(chip);

  const line = document.createElementNS(svgNS, "polyline");
  line.setAttribute("class", "leader-line");
  leaderSvg.appendChild(line);

  const ring = document.createElementNS(svgNS, "circle");
  ring.setAttribute("class", "leader-ring");
  ring.setAttribute("r", "6");
  leaderSvg.appendChild(ring);

  const dot = document.createElementNS(svgNS, "circle");
  dot.setAttribute("class", "leader-dot");
  dot.setAttribute("r", "3.2");
  leaderSvg.appendChild(dot);

  labelPool.push({
    chip,
    nameEl: chip.querySelector(".label-name"),
    distEl: chip.querySelector(".label-dist"),
    idxEl: chip.querySelector(".label-index"),
    line,
    ring,
    dot,
  });
}

function showToast(message) {
  toastEl.textContent = message;
  toastEl.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2600);
}

function easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
}

function syncExplodeUI(factor) {
  const pct = Math.round(factor * 100);
  if (!isSliderDragging) {
    explodeSlider.value = String(pct);
  }
  explodeValue.textContent = `${pct}%`;
  toggleExplodeBtn.textContent = explodeTarget >= 0.5 ? "Assemble" : "Explode";
  toggleExplodeBtn.classList.toggle("active", explodeTarget >= 0.5);
}

function applySelectionVisuals() {
  for (const [name, records] of partMaterialRecords.entries()) {
    const isSelected = name === selectedPartName;
    const isDimmed = selectedPartName !== null && !isSelected;

    for (const rec of records) {
      const m = rec.material;
      if (isDimmed) {
        m.transparent = true;
        m.opacity = Math.min(rec.baseOpacity, 0.22);
        if (m.emissive && rec.baseEmissive) {
          m.emissive.copy(rec.baseEmissive);
          m.emissiveIntensity = rec.baseEmissiveIntensity * 0.4;
        }
      } else if (isSelected) {
        m.transparent = rec.baseTransparent;
        m.opacity = rec.baseOpacity;
        if (m.emissive && rec.baseEmissive) {
          m.emissive.setHex(0x28c8ff);
          m.emissiveIntensity = Math.max(rec.baseEmissiveIntensity, 0.34);
        }
      } else {
        m.transparent = rec.baseTransparent;
        m.opacity = rec.baseOpacity;
        if (m.emissive && rec.baseEmissive) {
          m.emissive.copy(rec.baseEmissive);
          m.emissiveIntensity = rec.baseEmissiveIntensity;
        }
      }
      m.needsUpdate = true;
    }
  }
}

function selectPart(partName) {
  selectedPartName = partName;
  applySelectionVisuals();

  if (!partName) {
    infoStrip.classList.add("hidden");
    return;
  }

  const part = partByName.get(partName);
  if (!part) return;

  infoKicker.textContent = `${part.userData.category} • ${part.name}`;
  infoTitle.textContent = part.userData.label;
  infoDesc.textContent = part.userData.role;
  infoStrip.classList.remove("hidden");
}

function resetView() {
  selectPart(null);
  camResetActive = true;
}

function deOverlapRail(items, minY, maxY) {
  if (items.length === 0) return;
  items.sort((a, b) => a.desiredY - b.desiredY);

  const step = LABEL_HEIGHT_PX + LABEL_GAP_PX;
  // Forward pass push down
  for (let i = 0; i < items.length; i++) {
    if (i === 0) {
      items[i].railY = Math.max(minY, items[i].desiredY);
    } else {
      items[i].railY = Math.max(items[i].desiredY, items[i - 1].railY + step);
    }
  }
  // Backward pass clamp inside maxY
  for (let i = items.length - 1; i >= 0; i--) {
    const limit = i === items.length - 1 ? maxY : items[i + 1].railY - step;
    if (items[i].railY > limit) {
      items[i].railY = limit;
    }
  }
  // Ensure top never clipped
  if (items[0].railY < minY) {
    items[0].railY = minY;
    for (let i = 1; i < items.length; i++) {
      items[i].railY = Math.max(items[i].railY, items[i - 1].railY + step);
    }
  }
}

function updateDynamicLabels() {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const minY = RAIL_TOP_PAD;
  const maxY = Math.max(minY + LABEL_HEIGHT_PX, vh - RAIL_BOTTOM_PAD - LABEL_HEIGHT_PX);

  dualSenseRoot.updateMatrixWorld(true);

  const candidates = [];
  for (const part of parts) {
    const offset = part.userData.anchorOffset;
    worldAnchor.set(offset[0], offset[1], offset[2]).applyMatrix4(part.matrixWorld);
    const rawDist = camera.position.distanceTo(worldAnchor);

    // Anti-flicker hysteresis: reward currently visible labels by 0.15 units
    const effectiveDist = currentlyShownNames.has(part.name)
      ? rawDist - HYSTERESIS_UNITS
      : rawDist;

    projected.copy(worldAnchor).project(camera);
    const inFront = projected.z >= -1 && projected.z <= 1;
    const sx = (projected.x * 0.5 + 0.5) * vw;
    const sy = (-projected.y * 0.5 + 0.5) * vh;

    if (!inFront) continue;

    candidates.push({
      part,
      rawDist,
      effectiveDist,
      sx,
      sy,
      desiredY: THREE.MathUtils.clamp(sy - LABEL_HEIGHT_PX / 2, minY, maxY),
      railY: 0,
      side: sx < vw * 0.5 ? "left" : "right",
    });
  }

  candidates.sort((a, b) => a.effectiveDist - b.effectiveDist);
  const top5 = candidates.slice(0, MAX_LABELS);
  currentlyShownNames = new Set(top5.map((c) => c.part.name));

  // Balance split subtly if all 5 crowd one edge while spread horizontally
  const leftRail = [];
  const rightRail = [];
  for (const item of top5) {
    if (item.side === "left") leftRail.push(item);
    else rightRail.push(item);
  }

  deOverlapRail(leftRail, minY, maxY);
  deOverlapRail(rightRail, minY, maxY);

  const ordered = [...leftRail, ...rightRail];

  for (let i = 0; i < MAX_LABELS; i++) {
    const slot = labelPool[i];
    const item = ordered[i];
    if (!item) {
      slot.chip.style.opacity = "0";
      slot.chip.style.pointerEvents = "none";
      slot.line.setAttribute("points", "");
      slot.dot.setAttribute("cx", "-999");
      slot.ring.setAttribute("cx", "-999");
      continue;
    }

    const isSelected = item.part.name === selectedPartName;
    const isRight = item.side === "right";

    slot.chip.dataset.partName = item.part.name;
    slot.chip.classList.toggle("right-side", isRight);
    slot.chip.classList.toggle("selected", isSelected);
    slot.idxEl.textContent = `0${i + 1}`;
    slot.nameEl.textContent = item.part.userData.label;
    slot.distEl.textContent = `${item.rawDist.toFixed(2)}m`;
    slot.chip.style.opacity = selectedPartName && !isSelected ? "0.52" : "1";
    slot.chip.style.pointerEvents = "auto";

    const chipW = Math.min(212, Math.max(156, slot.chip.offsetWidth || 176));
    const railX = isRight ? vw - RAIL_MARGIN_X - chipW : RAIL_MARGIN_X;
    const labelCenterY = item.railY + LABEL_HEIGHT_PX * 0.5;
    const labelAttachX = isRight ? railX : railX + chipW;
    const elbowX = isRight ? labelAttachX - 24 : labelAttachX + 24;

    slot.chip.style.transform = `translate3d(${Math.round(railX)}px, ${Math.round(item.railY)}px, 0)`;

    const pts = `${item.sx.toFixed(1)},${item.sy.toFixed(1)} ${elbowX.toFixed(1)},${labelCenterY.toFixed(1)} ${labelAttachX.toFixed(1)},${labelCenterY.toFixed(1)}`;
    slot.line.setAttribute("points", pts);
    slot.line.classList.toggle("selected", isSelected);

    slot.dot.setAttribute("cx", item.sx.toFixed(1));
    slot.dot.setAttribute("cy", item.sy.toFixed(1));
    slot.dot.classList.toggle("selected", isSelected);

    slot.ring.setAttribute("cx", item.sx.toFixed(1));
    slot.ring.setAttribute("cy", item.sy.toFixed(1));
  }
}

function exportGLB() {
  const exporter = new GLTFExporter();
  const exportInRestPose = exportRestCheckbox.checked;
  const savedFactor = explodeCurrent;
  const savedSelection = selectedPartName;

  // Export clean un-dimmed materials and optional rest pose for Android XR animation
  if (savedSelection) {
    selectedPartName = null;
    applySelectionVisuals();
  }
  if (exportInRestPose) {
    applyExplodeFactor(parts, 0);
    dualSenseRoot.updateMatrixWorld(true);
  }

  exporter.parse(
    dualSenseRoot,
    (result) => {
      if (exportInRestPose) {
        applyExplodeFactor(parts, savedFactor);
        dualSenseRoot.updateMatrixWorld(true);
      }
      if (savedSelection) {
        selectedPartName = savedSelection;
        applySelectionVisuals();
      }

      const blob = new Blob([result], { type: "model/gltf-binary" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "dualsense_cfi_zct1w.glb";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);

      showToast(
        exportInRestPose
          ? "Exported dualsense_cfi_zct1w.glb (rest pose)"
          : `Exported dualsense_cfi_zct1w.glb (${Math.round(savedFactor * 100)}%)`,
      );
    },
    (err) => {
      if (exportInRestPose) applyExplodeFactor(parts, savedFactor);
      if (savedSelection) {
        selectedPartName = savedSelection;
        applySelectionVisuals();
      }
      console.error("GLTF export error:", err);
      showToast("GLB export failed — see console");
    },
    { binary: true },
  );
}

// Pointer click-to-inspect (distinguish click from orbit drag)
let pointerDownPos = { x: 0, y: 0 };
renderer.domElement.addEventListener("pointerdown", (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
  camResetActive = false;
});

renderer.domElement.addEventListener("pointerup", (e) => {
  const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (dist > 6) return;

  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointerNDC, camera);
  const hits = raycaster.intersectObjects(dualSenseRoot.children, true);
  if (hits.length > 0) {
    const partName = hits[0].object.userData.partName;
    if (partName) {
      selectPart(partName === selectedPartName ? null : partName);
      return;
    }
  }
  selectPart(null);
});

// UI controls
explodeSlider.addEventListener("pointerdown", () => {
  isSliderDragging = true;
});
window.addEventListener("pointerup", () => {
  isSliderDragging = false;
});

explodeSlider.addEventListener("input", () => {
  explodeTarget = Number(explodeSlider.value) / 100;
  explodeCurrent = explodeTarget;
  applyExplodeFactor(parts, explodeCurrent);
  syncExplodeUI(explodeCurrent);
});

toggleExplodeBtn.addEventListener("click", () => {
  explodeTarget = explodeTarget >= 0.5 ? 0 : 1;
  syncExplodeUI(explodeCurrent);
});

bgModeBtn.addEventListener("click", () => {
  isRoomMode = !isRoomMode;
  document.body.classList.toggle("mode-room", isRoomMode);
  bgModeBtn.classList.toggle("active", isRoomMode);
  guideRing.material.opacity = isRoomMode ? 0.34 : 0.16;
  scene.environmentIntensity = isRoomMode ? 0.92 : 0.72;
});

resetViewBtn.addEventListener("click", resetView);
exportBtn.addEventListener("click", exportGLB);

window.addEventListener("resize", () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

// Subtle idle breathing tilt
let lastTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min((now - lastTime) / 1000, 0.05);
  lastTime = now;

  // Smooth eased explode animation
  const diff = explodeTarget - explodeCurrent;
  if (Math.abs(diff) > 0.0008) {
    const step = 1 - Math.exp(-dt * 6.5);
    explodeCurrent += diff * easeOutCubic(Math.min(1, step));
    if (Math.abs(explodeTarget - explodeCurrent) < 0.002) {
      explodeCurrent = explodeTarget;
    }
    applyExplodeFactor(parts, explodeCurrent);
    syncExplodeUI(explodeCurrent);
  }

  // Smooth camera reset
  if (camResetActive) {
    const k = 1 - Math.exp(-dt * 7.5);
    camera.position.lerp(DEFAULT_CAM_POS, k);
    controls.target.lerp(DEFAULT_TARGET, k);
    if (camera.position.distanceTo(DEFAULT_CAM_POS) < 0.01) {
      camera.position.copy(DEFAULT_CAM_POS);
      controls.target.copy(DEFAULT_TARGET);
      camResetActive = false;
    }
  }

  controls.update();
  renderer.render(scene, camera);
  updateDynamicLabels();
}

applyExplodeFactor(parts, 0);
syncExplodeUI(0);
requestAnimationFrame(animate);
