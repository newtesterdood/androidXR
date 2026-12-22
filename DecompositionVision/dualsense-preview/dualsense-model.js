import * as THREE from "three";

const PART_SPECS = [
  {
    name: "FrontFaceplate",
    label: "Front Faceplate",
    role: "Two-tone polycarbonate outer shell with curved white wings and matte black center trim.",
    category: "ENCLOSURE",
    restPos: [0, 0, 0],
    explodeVec: [0, 0.08, 1.28],
    anchorOffset: [0, -0.18, 0.2],
  },
  {
    name: "RearShell",
    label: "Rear Shell",
    role: "Ergonomic rear housing enclosing battery bay, USB-C port, audio jack, and grip cavities.",
    category: "ENCLOSURE",
    restPos: [0, 0, 0],
    explodeVec: [0, -0.06, -1.68],
    anchorOffset: [0, -0.15, -0.24],
  },
  {
    name: "TouchpadModule",
    label: "Touchpad & Lightbar",
    role: "Two-point capacitive clickpad framed by dual RGB player-indicator LED lightbar channels.",
    category: "INPUT",
    restPos: [0, 0.22, 0.19],
    explodeVec: [0, 0.48, 1.88],
    anchorOffset: [0, 0.02, 0.04],
  },
  {
    name: "DPad",
    label: "D-Pad",
    role: "Four-way directional key cluster on a single pivot resting over conductive membrane domes.",
    category: "INPUT",
    restPos: [-0.46, 0.12, 0.22],
    explodeVec: [-0.28, 0.16, 1.82],
    anchorOffset: [0, 0, 0.04],
  },
  {
    name: "FaceButtons",
    label: "Face Buttons",
    role: "Iconic Triangle, Circle, Cross, and Square action buttons with translucent keycap inlays.",
    category: "INPUT",
    restPos: [0.46, 0.12, 0.22],
    explodeVec: [0.28, 0.16, 1.82],
    anchorOffset: [0, 0, 0.04],
  },
  {
    name: "LeftStick",
    label: "Left Analog Stick",
    role: "Dual-axis ALPS potentiometer gimbal with L3 click switch and textured thumb cap.",
    category: "INPUT",
    restPos: [-0.25, -0.10, 0.16],
    explodeVec: [-0.34, -0.12, 0.96],
    anchorOffset: [0, 0, 0.12],
  },
  {
    name: "RightStick",
    label: "Right Analog Stick",
    role: "Dual-axis ALPS potentiometer gimbal with R3 click switch and textured thumb cap.",
    category: "INPUT",
    restPos: [0.25, -0.10, 0.16],
    explodeVec: [0.34, -0.12, 0.96],
    anchorOffset: [0, 0, 0.12],
  },
  {
    name: "LeftAdaptiveTrigger",
    label: "L1/L2 Adaptive Trigger",
    role: "Motorized worm-and-spur gear assembly providing variable dynamic resistance on L2.",
    category: "ACTUATION",
    restPos: [-0.46, 0.37, -0.02],
    explodeVec: [-0.58, 0.86, -0.08],
    anchorOffset: [0, 0.06, -0.06],
  },
  {
    name: "RightAdaptiveTrigger",
    label: "R1/R2 Adaptive Trigger",
    role: "Motorized worm-and-spur gear assembly providing variable dynamic resistance on R2.",
    category: "ACTUATION",
    restPos: [0.46, 0.37, -0.02],
    explodeVec: [0.58, 0.86, -0.08],
    anchorOffset: [0, 0.06, -0.06],
  },
  {
    name: "MainPCB",
    label: "Main PCB (BDM-010)",
    role: "Central motherboard hosting SoC, Bluetooth 5.1 RF shield, IMU, and ribbon interconnects.",
    category: "ELECTRONICS",
    restPos: [0, 0.03, 0.01],
    explodeVec: [0, 0.02, 0.04],
    anchorOffset: [0, 0.08, 0.04],
  },
  {
    name: "Battery1560mAh",
    label: "Battery 1560mAh",
    role: "Rechargeable 3.65V Li-Ion pouch cell (5.7 Wh) with protection circuit and 3-pin JST lead.",
    category: "POWER",
    restPos: [0, 0.0, -0.12],
    explodeVec: [0, -0.18, -0.84],
    anchorOffset: [0, -0.02, -0.04],
  },
  {
    name: "LeftHapticActuator",
    label: "Left Voice-Coil Actuator",
    role: "High-precision dual-axis voice-coil haptic motor replacing legacy eccentric rumble weights.",
    category: "HAPTICS",
    restPos: [-0.57, -0.27, -0.06],
    explodeVec: [-0.94, -0.44, -0.2],
    anchorOffset: [-0.04, -0.04, 0],
  },
  {
    name: "RightHapticActuator",
    label: "Right Voice-Coil Actuator",
    role: "High-precision dual-axis voice-coil haptic motor replacing legacy eccentric rumble weights.",
    category: "HAPTICS",
    restPos: [0.57, -0.27, -0.06],
    explodeVec: [0.94, -0.44, -0.2],
    anchorOffset: [0.04, -0.04, 0],
  },
];

function createCanvasTexture(width, height, drawFn, colorSpace = THREE.SRGBColorSpace) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  drawFn(ctx, width, height);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = colorSpace;
  tex.anisotropy = 4;
  return tex;
}

function createMaterials() {
  const whiteShell = new THREE.MeshStandardMaterial({
    name: "ShellWhite",
    color: 0xeff2f6,
    roughness: 0.34,
    metalness: 0.04,
  });

  const matteBlack = new THREE.MeshStandardMaterial({
    name: "TrimMatteBlack",
    color: 0x1b2029,
    roughness: 0.56,
    metalness: 0.08,
  });

  const rubberDark = new THREE.MeshStandardMaterial({
    name: "RubberGrip",
    color: 0x14171c,
    roughness: 0.84,
    metalness: 0.02,
  });

  const lightbar = new THREE.MeshStandardMaterial({
    name: "LightbarLED",
    color: 0x62ecff,
    emissive: 0x26d8ff,
    emissiveIntensity: 1.5,
    roughness: 0.2,
    metalness: 0.1,
  });

  const brushedSteel = new THREE.MeshStandardMaterial({
    name: "BrushedSteel",
    color: 0xc9d2dc,
    roughness: 0.28,
    metalness: 0.86,
  });

  const darkMetal = new THREE.MeshStandardMaterial({
    name: "DarkMetal",
    color: 0x4b5563,
    roughness: 0.42,
    metalness: 0.72,
  });

  const copperCoil = new THREE.MeshStandardMaterial({
    name: "CopperCoil",
    color: 0xb86f3e,
    roughness: 0.32,
    metalness: 0.82,
  });

  const kaptonTape = new THREE.MeshStandardMaterial({
    name: "KaptonTape",
    color: 0xd99b26,
    roughness: 0.35,
    metalness: 0.12,
  });

  const ribbonFlex = new THREE.MeshStandardMaterial({
    name: "FlexRibbon",
    color: 0xd17e2c,
    roughness: 0.4,
    metalness: 0.2,
  });

  const nylonGear = new THREE.MeshStandardMaterial({
    name: "NylonGear",
    color: 0xe6e8ec,
    roughness: 0.48,
    metalness: 0.05,
  });

  const goldPad = new THREE.MeshStandardMaterial({
    name: "GoldPad",
    color: 0xd8b154,
    roughness: 0.26,
    metalness: 0.88,
  });

  const icBlack = new THREE.MeshStandardMaterial({
    name: "ICPackage",
    color: 0x16191f,
    roughness: 0.46,
    metalness: 0.18,
  });

  const touchpadTex = createCanvasTexture(256, 160, (ctx, w, h) => {
    ctx.fillStyle = "#edf1f5";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(30, 44, 60, 0.08)";
    for (let y = 12; y < h - 8; y += 10) {
      for (let x = 12; x < w - 8; x += 10) {
        ctx.beginPath();
        ctx.arc(x, y, 1.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.strokeStyle = "rgba(40, 56, 74, 0.18)";
    ctx.lineWidth = 2;
    ctx.strokeRect(4, 4, w - 8, h - 8);
  });

  const touchpadMat = new THREE.MeshStandardMaterial({
    name: "TouchpadSurface",
    map: touchpadTex,
    roughness: 0.36,
    metalness: 0.05,
  });

  const pcbTex = createCanvasTexture(512, 256, (ctx, w, h) => {
    ctx.fillStyle = "#0e5639";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#1f7a55";
    ctx.lineWidth = 2;
    for (let i = 0; i < 42; i++) {
      const y = 14 + (i * 5.5) % (h - 24);
      const x1 = (i * 53) % (w - 90);
      ctx.beginPath();
      ctx.moveTo(x1, y);
      ctx.lineTo(x1 + 38 + (i % 4) * 14, y);
      ctx.lineTo(x1 + 52 + (i % 4) * 14, y + (i % 2 === 0 ? 10 : -10));
      ctx.stroke();
    }
    ctx.fillStyle = "#d4b054";
    for (let x = 24; x < w - 24; x += 36) {
      ctx.beginPath();
      ctx.arc(x, 22, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x, h - 22, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = "rgba(235, 245, 240, 0.72)";
    ctx.font = "bold 18px monospace";
    ctx.fillText("BDM-010  SIE  CFI-ZCT1W", 142, 46);
  });

  const pcbMat = new THREE.MeshStandardMaterial({
    name: "PCBBoard",
    map: pcbTex,
    roughness: 0.42,
    metalness: 0.14,
  });

  const batteryTex = createCanvasTexture(512, 256, (ctx, w, h) => {
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#24303e");
    grad.addColorStop(1, "#18212b");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(120, 220, 255, 0.25)";
    ctx.lineWidth = 4;
    ctx.strokeRect(12, 12, w - 24, h - 24);
    ctx.fillStyle = "#d9e8f5";
    ctx.font = "bold 36px sans-serif";
    ctx.fillText("LIP1708", 38, 72);
    ctx.fillStyle = "#52e5ff";
    ctx.font = "bold 46px monospace";
    ctx.fillText("1560 mAh", 38, 134);
    ctx.fillStyle = "rgba(217, 232, 245, 0.8)";
    ctx.font = "22px monospace";
    ctx.fillText("3.65V  5.7Wh  Li-ion", 38, 178);
    ctx.fillText("SONY INTERACTIVE ENT.", 38, 214);
  });

  const batteryMat = new THREE.MeshStandardMaterial({
    name: "BatteryLabel",
    map: batteryTex,
    roughness: 0.38,
    metalness: 0.25,
  });

  return {
    whiteShell,
    matteBlack,
    rubberDark,
    lightbar,
    brushedSteel,
    darkMetal,
    copperCoil,
    kaptonTape,
    ribbonFlex,
    nylonGear,
    goldPad,
    icBlack,
    touchpadMat,
    pcbMat,
    batteryMat,
  };
}

function createControllerOutlineShape(scaleX = 1, scaleY = 1) {
  const s = new THREE.Shape();
  const sx = (v) => v * scaleX;
  const sy = (v) => v * scaleY;

  s.moveTo(sx(-0.28), sy(0.35));
  s.quadraticCurveTo(sx(0.0), sy(0.38), sx(0.28), sy(0.35));
  s.bezierCurveTo(sx(0.56), sy(0.33), sx(0.72), sy(0.22), sx(0.76), sy(0.02));
  s.bezierCurveTo(sx(0.81), sy(-0.22), sx(0.76), sy(-0.52), sx(0.62), sy(-0.56));
  s.bezierCurveTo(sx(0.51), sy(-0.58), sx(0.42), sy(-0.42), sx(0.34), sy(-0.22));
  s.quadraticCurveTo(sx(0.28), sy(-0.14), sx(0.0), sy(-0.14));
  s.quadraticCurveTo(sx(-0.28), sy(-0.14), sx(-0.34), sy(-0.22));
  s.bezierCurveTo(sx(-0.42), sy(-0.42), sx(-0.51), sy(-0.58), sx(-0.62), sy(-0.56));
  s.bezierCurveTo(sx(-0.76), sy(-0.52), sx(-0.81), sy(-0.22), sx(-0.76), sy(0.02));
  s.bezierCurveTo(sx(-0.72), sy(0.22), sx(-0.56), sy(0.33), sx(-0.28), sy(0.35));
  return s;
}

function createCenterTrimShape() {
  const s = new THREE.Shape();
  s.moveTo(-0.25, 0.34);
  s.quadraticCurveTo(0, 0.36, 0.25, 0.34);
  s.bezierCurveTo(0.32, 0.12, 0.38, -0.05, 0.42, -0.22);
  s.quadraticCurveTo(0.41, -0.34, 0.34, -0.30);
  s.quadraticCurveTo(0.22, -0.17, 0, -0.17);
  s.quadraticCurveTo(-0.22, -0.17, -0.34, -0.30);
  s.quadraticCurveTo(-0.41, -0.34, -0.42, -0.22);
  s.bezierCurveTo(-0.38, -0.05, -0.32, 0.12, -0.25, 0.34);
  return s;
}

function createSymbolMaterial(symbol, strokeColor) {
  const tex = createCanvasTexture(128, 128, (ctx, w, h) => {
    ctx.fillStyle = "#1d222b";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 10;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const c = w / 2;
    if (symbol === "triangle") {
      ctx.beginPath();
      ctx.moveTo(c, 28);
      ctx.lineTo(98, 92);
      ctx.lineTo(30, 92);
      ctx.closePath();
      ctx.stroke();
    } else if (symbol === "circle") {
      ctx.beginPath();
      ctx.arc(c, c, 32, 0, Math.PI * 2);
      ctx.stroke();
    } else if (symbol === "cross") {
      ctx.beginPath();
      ctx.moveTo(36, 36);
      ctx.lineTo(92, 92);
      ctx.moveTo(92, 36);
      ctx.lineTo(36, 92);
      ctx.stroke();
    } else if (symbol === "square") {
      ctx.strokeRect(34, 34, 60, 60);
    }
  });
  return new THREE.MeshStandardMaterial({
    name: `Button_${symbol}`,
    map: tex,
    roughness: 0.25,
    metalness: 0.1,
  });
}

function buildFrontFaceplate(mats) {
  const group = new THREE.Group();

  const shellGeo = new THREE.ExtrudeGeometry(createControllerOutlineShape(1, 1), {
    depth: 0.16,
    bevelEnabled: true,
    bevelSegments: 4,
    steps: 1,
    bevelSize: 0.045,
    bevelThickness: 0.045,
  });
  const shell = new THREE.Mesh(shellGeo, mats.whiteShell);
  shell.position.z = 0.02;
  shell.castShadow = true;
  shell.receiveShadow = true;
  group.add(shell);

  // Matte black inner center trim & lower wing edge
  const trimGeo = new THREE.ExtrudeGeometry(createCenterTrimShape(), {
    depth: 0.06,
    bevelEnabled: true,
    bevelSegments: 2,
    bevelSize: 0.015,
    bevelThickness: 0.015,
  });
  const trim = new THREE.Mesh(trimGeo, mats.matteBlack);
  trim.position.set(0, -0.02, 0.17);
  group.add(trim);

  // Subtle recessed stick rings
  const ringGeo = new THREE.RingGeometry(0.112, 0.132, 32);
  const leftRing = new THREE.Mesh(ringGeo, mats.matteBlack);
  leftRing.position.set(-0.25, -0.10, 0.246);
  const rightRing = new THREE.Mesh(ringGeo, mats.matteBlack);
  rightRing.position.set(0.25, -0.10, 0.246);
  group.add(leftRing, rightRing);

  // Create / Options micro buttons
  const pillGeo = new THREE.CapsuleGeometry(0.014, 0.032, 6, 12);
  const createBtn = new THREE.Mesh(pillGeo, mats.whiteShell);
  createBtn.position.set(-0.29, 0.23, 0.232);
  createBtn.rotation.z = 0.35;
  const optionsBtn = new THREE.Mesh(pillGeo, mats.whiteShell);
  optionsBtn.position.set(0.29, 0.23, 0.232);
  optionsBtn.rotation.z = -0.35;
  group.add(createBtn, optionsBtn);

  // PS Home + Mute button cluster
  const psBtn = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.034, 0.02, 24), mats.matteBlack);
  psBtn.rotation.x = Math.PI / 2;
  psBtn.position.set(0, -0.08, 0.245);
  group.add(psBtn);

  const muteBar = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.016, 0.018), mats.darkMetal);
  muteBar.position.set(0, -0.145, 0.245);
  group.add(muteBar);

  // Front speaker micro-dots
  const spk = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.028, 0.012), mats.rubberDark);
  spk.position.set(0, 0.0, 0.246);
  group.add(spk);

  return group;
}

function buildRearShell(mats) {
  const group = new THREE.Group();

  const shellGeo = new THREE.ExtrudeGeometry(createControllerOutlineShape(0.99, 0.99), {
    depth: 0.17,
    bevelEnabled: true,
    bevelSegments: 4,
    bevelSize: 0.045,
    bevelThickness: 0.048,
  });
  const shell = new THREE.Mesh(shellGeo, mats.whiteShell);
  shell.position.z = -0.25;
  shell.castShadow = true;
  shell.receiveShadow = true;
  group.add(shell);

  // Matte black rear upper spine
  const spine = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.18, 0.14), mats.matteBlack);
  spine.position.set(0, 0.28, -0.22);
  group.add(spine);

  // Subtle textured grip backing pads
  const padGeo = new THREE.CapsuleGeometry(0.105, 0.28, 8, 16);
  const leftPad = new THREE.Mesh(padGeo, mats.rubberDark);
  leftPad.position.set(-0.58, -0.24, -0.245);
  leftPad.rotation.z = -0.24;
  const rightPad = new THREE.Mesh(padGeo, mats.rubberDark);
  rightPad.position.set(0.58, -0.24, -0.245);
  rightPad.rotation.z = 0.24;
  group.add(leftPad, rightPad);

  // USB-C port shroud at top center
  const usbPort = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.03, 0.07), mats.brushedSteel);
  usbPort.position.set(0, 0.37, -0.14);
  group.add(usbPort);

  // 3.5mm audio jack at bottom center
  const jack = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.05, 16), mats.darkMetal);
  jack.rotation.x = Math.PI / 2;
  jack.position.set(0, -0.155, -0.26);
  group.add(jack);

  return group;
}

function buildTouchpadModule(mats) {
  const group = new THREE.Group();

  const padShape = new THREE.Shape();
  padShape.moveTo(-0.22, 0.125);
  padShape.lineTo(0.22, 0.125);
  padShape.lineTo(0.19, -0.115);
  padShape.lineTo(-0.19, -0.115);
  padShape.closePath();

  const padGeo = new THREE.ExtrudeGeometry(padShape, {
    depth: 0.042,
    bevelEnabled: true,
    bevelSegments: 2,
    bevelSize: 0.012,
    bevelThickness: 0.012,
  });
  const pad = new THREE.Mesh(padGeo, mats.touchpadMat);
  pad.castShadow = true;
  group.add(pad);

  // Dual cyan LED lightbar strips framing touchpad sides
  const barGeo = new THREE.BoxGeometry(0.014, 0.245, 0.032);
  const leftBar = new THREE.Mesh(barGeo, mats.lightbar);
  leftBar.position.set(-0.222, 0.005, 0.022);
  leftBar.rotation.z = -0.12;
  const rightBar = new THREE.Mesh(barGeo, mats.lightbar);
  rightBar.position.set(0.222, 0.005, 0.022);
  rightBar.rotation.z = 0.12;
  group.add(leftBar, rightBar);

  // Internal capacitive backing plate
  const backPlate = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.18, 0.014), mats.darkMetal);
  backPlate.position.set(0, 0, -0.014);
  group.add(backPlate);

  return group;
}

function buildDPad(mats) {
  const group = new THREE.Group();

  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.115, 0.125, 0.022, 24), mats.rubberDark);
  base.rotation.x = Math.PI / 2;
  group.add(base);

  const armGeo = new THREE.BoxGeometry(0.068, 0.082, 0.04);
  const dirs = [
    [0, 0.072, 0],
    [0, -0.072, Math.PI],
    [-0.072, 0, Math.PI / 2],
    [0.072, 0, -Math.PI / 2],
  ];
  for (const [x, y, rot] of dirs) {
    const arm = new THREE.Mesh(armGeo, mats.matteBlack);
    arm.position.set(x, y, 0.024);
    arm.rotation.z = rot;
    arm.castShadow = true;
    group.add(arm);
  }
  return group;
}

function buildFaceButtons(mats) {
  const group = new THREE.Group();

  const housing = new THREE.Mesh(new THREE.CylinderGeometry(0.125, 0.135, 0.018, 24), mats.rubberDark);
  housing.rotation.x = Math.PI / 2;
  group.add(housing);

  const buttons = [
    { x: 0, y: 0.088, symbol: "triangle", color: "#4de39f" },
    { x: 0.088, y: 0, symbol: "circle", color: "#ff6b72" },
    { x: 0, y: -0.088, symbol: "cross", color: "#58b8ff" },
    { x: -0.088, y: 0, symbol: "square", color: "#e58aff" },
  ];

  const bodyGeo = new THREE.CylinderGeometry(0.041, 0.043, 0.044, 24);
  const capGeo = new THREE.CircleGeometry(0.038, 24);

  for (const b of buttons) {
    const btn = new THREE.Mesh(bodyGeo, mats.matteBlack);
    btn.rotation.x = Math.PI / 2;
    btn.position.set(b.x, b.y, 0.025);
    btn.castShadow = true;
    group.add(btn);

    const cap = new THREE.Mesh(capGeo, createSymbolMaterial(b.symbol, b.color));
    cap.position.set(b.x, b.y, 0.048);
    group.add(cap);
  }
  return group;
}

function buildAnalogStick(mats) {
  const group = new THREE.Group();

  // ALPS-style gimbal box behind shaft
  const gimbal = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.145, 0.105), mats.brushedSteel);
  gimbal.position.z = -0.055;
  group.add(gimbal);

  // Side potentiometer trim pots
  const potGeo = new THREE.BoxGeometry(0.028, 0.11, 0.075);
  const potX = new THREE.Mesh(potGeo, mats.darkMetal);
  potX.position.set(0.082, 0, -0.055);
  const potY = new THREE.Mesh(potGeo, mats.darkMetal);
  potY.rotation.z = Math.PI / 2;
  potY.position.set(0, -0.082, -0.055);
  group.add(potX, potY);

  // Dome housing
  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.088, 24, 14, 0, Math.PI * 2, 0, Math.PI / 2), mats.matteBlack);
  dome.rotation.x = Math.PI / 2;
  dome.position.z = 0.0;
  group.add(dome);

  // Stem
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.028, 0.10, 16), mats.darkMetal);
  stem.rotation.x = Math.PI / 2;
  stem.position.z = 0.09;
  group.add(stem);

  // Rubberized thumb cap + textured rim
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.088, 0.082, 0.032, 28), mats.rubberDark);
  cap.rotation.x = Math.PI / 2;
  cap.position.z = 0.148;
  cap.castShadow = true;
  group.add(cap);

  const rim = new THREE.Mesh(new THREE.TorusGeometry(0.076, 0.011, 10, 28), mats.matteBlack);
  rim.position.z = 0.162;
  group.add(rim);

  return group;
}

function buildAdaptiveTrigger(mats, side) {
  const group = new THREE.Group();
  const s = side === "left" ? -1 : 1;

  // L1 / R1 bumper
  const bumper = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.052, 0.115), mats.matteBlack);
  bumper.position.set(0, 0.055, 0.045);
  bumper.rotation.z = s * -0.1;
  bumper.castShadow = true;
  group.add(bumper);

  // L2 / R2 curved trigger blade
  const trigger = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.11, 0.085), mats.matteBlack);
  trigger.position.set(0, 0.02, -0.09);
  trigger.rotation.x = 0.42;
  trigger.rotation.z = s * -0.1;
  trigger.castShadow = true;
  group.add(trigger);

  // Adaptive resistance gearbox housing
  const bracket = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.12, 0.12), mats.whiteShell);
  bracket.position.set(s * -0.02, -0.06, -0.04);
  group.add(bracket);

  // Brushed DC micro-motor
  const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.034, 0.11, 18), mats.brushedSteel);
  motor.rotation.z = Math.PI / 2;
  motor.position.set(s * 0.02, -0.07, -0.05);
  group.add(motor);

  // Worm gear + spur gear
  const worm = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.07, 16), mats.copperCoil);
  worm.rotation.z = Math.PI / 2;
  worm.position.set(s * -0.055, -0.07, -0.05);
  group.add(worm);

  const spur = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.024, 18), mats.nylonGear);
  spur.rotation.x = Math.PI / 2;
  spur.position.set(s * -0.055, -0.01, -0.095);
  group.add(spur);

  return group;
}

function buildMainPCB(mats) {
  const group = new THREE.Group();

  const board = new THREE.Mesh(new THREE.BoxGeometry(1.12, 0.46, 0.03), mats.pcbMat);
  board.castShadow = true;
  board.receiveShadow = true;
  group.add(board);

  // Lower wing extensions
  const wingGeo = new THREE.BoxGeometry(0.24, 0.22, 0.03);
  const leftWing = new THREE.Mesh(wingGeo, mats.pcbMat);
  leftWing.position.set(-0.44, -0.22, 0);
  const rightWing = new THREE.Mesh(wingGeo, mats.pcbMat);
  rightWing.position.set(0.44, -0.22, 0);
  group.add(leftWing, rightWing);

  // Main SoC / MCU package
  const soc = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.16, 0.024), mats.icBlack);
  soc.position.set(0, 0.04, 0.026);
  group.add(soc);

  // Bluetooth/RF metal shield can
  const shield = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.12, 0.028), mats.brushedSteel);
  shield.position.set(0.24, 0.08, 0.028);
  group.add(shield);

  // Smaller audio/power ICs
  const auxIC = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.08, 0.02), mats.icBlack);
  auxIC.position.set(-0.22, 0.09, 0.024);
  group.add(auxIC);

  // Flex ribbon strip heading up toward touchpad
  const ribbon = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.16, 0.008), mats.ribbonFlex);
  ribbon.position.set(0, 0.24, 0.022);
  group.add(ribbon);

  // Gold connector header pins
  const header = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.034, 0.032), mats.goldPad);
  header.position.set(0, -0.15, 0.026);
  group.add(header);

  // White JST battery header on rear side
  const jst = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.055, 0.04), mats.whiteShell);
  jst.position.set(0.12, -0.12, -0.028);
  group.add(jst);

  return group;
}

function buildBattery(mats) {
  const group = new THREE.Group();

  // Retention cradle
  const cradle = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.36, 0.03), mats.matteBlack);
  cradle.position.z = 0.038;
  group.add(cradle);

  // Pouch cell
  const cell = new THREE.Mesh(new THREE.BoxGeometry(0.50, 0.31, 0.085), mats.batteryMat);
  cell.castShadow = true;
  group.add(cell);

  // Yellow Kapton protection strip
  const tape = new THREE.Mesh(new THREE.BoxGeometry(0.505, 0.06, 0.089), mats.kaptonTape);
  tape.position.set(0, 0.125, 0);
  group.add(tape);

  // 3-wire connector lead
  const plug = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.045, 0.038), mats.whiteShell);
  plug.position.set(0.12, 0.19, 0.01);
  group.add(plug);

  return group;
}

function buildHapticActuator(mats, side) {
  const group = new THREE.Group();
  const s = side === "left" ? -1 : 1;

  // Outer anodized cylindrical voice-coil housing
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.082, 0.076, 0.30, 24), mats.brushedSteel);
  body.rotation.z = s * -0.24;
  body.castShadow = true;
  group.add(body);

  // Exposed copper coil band
  const coil = new THREE.Mesh(new THREE.CylinderGeometry(0.086, 0.086, 0.082, 24), mats.copperCoil);
  coil.rotation.z = s * -0.24;
  group.add(coil);

  // Ribbed cooling end caps
  const capGeo = new THREE.CylinderGeometry(0.078, 0.078, 0.024, 24);
  const topCap = new THREE.Mesh(capGeo, mats.darkMetal);
  topCap.rotation.z = s * -0.24;
  topCap.position.set(s * -0.034, 0.145, 0);
  const botCap = new THREE.Mesh(capGeo, mats.darkMetal);
  botCap.rotation.z = s * -0.24;
  botCap.position.set(s * 0.034, -0.145, 0);
  group.add(topCap, botCap);

  // Mounting collar bracket
  const collar = new THREE.Mesh(new THREE.TorusGeometry(0.086, 0.012, 8, 24), mats.matteBlack);
  collar.rotation.x = Math.PI / 2;
  collar.rotation.y = s * 0.24;
  collar.position.set(s * -0.015, 0.06, 0);
  group.add(collar);

  return group;
}

export function createDualSenseModel() {
  const root = new THREE.Group();
  root.name = "DualSense_CFI_ZCT1W";

  const mats = createMaterials();
  const builders = {
    FrontFaceplate: () => buildFrontFaceplate(mats),
    RearShell: () => buildRearShell(mats),
    TouchpadModule: () => buildTouchpadModule(mats),
    DPad: () => buildDPad(mats),
    FaceButtons: () => buildFaceButtons(mats),
    LeftStick: () => buildAnalogStick(mats),
    RightStick: () => buildAnalogStick(mats),
    LeftAdaptiveTrigger: () => buildAdaptiveTrigger(mats, "left"),
    RightAdaptiveTrigger: () => buildAdaptiveTrigger(mats, "right"),
    MainPCB: () => buildMainPCB(mats),
    Battery1560mAh: () => buildBattery(mats),
    LeftHapticActuator: () => buildHapticActuator(mats, "left"),
    RightHapticActuator: () => buildHapticActuator(mats, "right"),
  };

  const parts = [];

  for (const spec of PART_SPECS) {
    const part = builders[spec.name]();
    part.name = spec.name;
    part.position.set(...spec.restPos);
    part.userData = {
      restPos: [...spec.restPos],
      explodeVec: [...spec.explodeVec],
      anchorOffset: [...spec.anchorOffset],
      label: spec.label,
      role: spec.role,
      category: spec.category,
    };

    // Tag all descendant meshes with owning part name for instant raycast lookup
    part.traverse((obj) => {
      if (obj.isMesh) {
        obj.userData.partName = spec.name;
      }
    });

    root.add(part);
    parts.push(part);
  }

  return { root, parts };
}

export function applyExplodeFactor(parts, factor) {
  for (const part of parts) {
    const { restPos, explodeVec } = part.userData;
    part.position.set(
      restPos[0] + explodeVec[0] * factor,
      restPos[1] + explodeVec[1] * factor,
      restPos[2] + explodeVec[2] * factor,
    );
  }
}

export const DUALSENSE_PART_SPECS = PART_SPECS;
