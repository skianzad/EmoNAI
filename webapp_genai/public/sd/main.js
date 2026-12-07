import { SYMBOLS, CATEGORIES, matchPrompt, leftoverPrompt, highlightPrompt, addCustomSymbol, loadCustomSymbols, symbolSlug, unknownWords, rejectSymbol, clearRejected, isRejected, syncRejected } from "./symbols.js?v=wire1";

const screen = document.querySelector(".screen");
const sheet = document.getElementById("sheet");
const stage = document.getElementById("stage");
const photoUnder = document.getElementById("photo-under");
const photoOut = document.getElementById("photo-out");
const busy = document.getElementById("busy");
const busyCopy = document.getElementById("busy-copy");
const promptEl = document.getElementById("prompt");
const descEl = document.getElementById("desc");
const boxComposeEl = document.getElementById("box-compose");
const boxMicBtn = document.getElementById("box-mic");
const boxTypeEl = document.getElementById("box-type");
const promptMark = document.getElementById("prompt-mark");
let micTarget = "ai";
let boxTypeTimer = 0;
const barTitle = document.getElementById("bar-title");
const barSub = document.getElementById("bar-sub");
const sketchBtn = document.getElementById("sketch");
const bananaBtn = document.getElementById("banana");
const thumbs = document.getElementById("thumbs");
const fileEl = document.getElementById("file");
const gizmo = document.getElementById("gizmo");
const gizmoBox = gizmo.querySelector(".gizmo-box");
const gizmoCube = gizmo.querySelector(".gizmo-cube");
const editBar = document.getElementById("edit-bar");
const undoBtn = document.getElementById("undo");
const redoBtn = document.getElementById("redo");
const deleteBtn = document.getElementById("delete-obj");
const libEl = document.getElementById("lib");
const libCats = document.getElementById("lib-cats");
const libGrid = document.getElementById("lib-grid");
const libToggle = document.getElementById("lib-toggle");
const libClose = document.getElementById("lib-close");
const layoutsEl = document.getElementById("layouts");
const layoutsScroll = document.getElementById("layouts-scroll");
const layoutsToggle = document.getElementById("layouts-toggle");
const micBtn = document.getElementById("mic");
let speechRec = null;
let micListening = false;

const DESKTOP = document.body.classList.contains("desktop");
// Desktop canvases: a 16:9 presentation slide, or a phone / tablet app wireframe artboard.
const FORMATS = {
  slide: { w: 960, h: 540, en: "Slide 16:9", zh: "幻灯片 16:9", top: 0 },
  phone: { w: 390, h: 844, en: "Phone app", zh: "手机应用", top: 44 },
  tablet: { w: 820, h: 1180, en: "Tablet app", zh: "平板应用", top: 24 },
};
function initialFormat() {
  if (!DESKTOP) return "";
  const asked = new URLSearchParams(location.search).get("format");
  if (FORMATS[asked]) return asked;
  const saved = localStorage.getItem("sd-format");
  return FORMATS[saved] ? saved : "slide";
}
let format = initialFormat();
let PHOTO_W = format ? FORMATS[format].w : 390;
let PHOTO_H = format ? FORMATS[format].h : 520;
// Box labels are drawn this many canvas units per screen pixel so they stay readable on large canvases.
let chromeK = 1;
const HIT_PAD = 8;
const HIT_MIN = 22;
const VIEW_ZOOM_MIN = 0.4;
const VIEW_ZOOM_MAX = 3.5;
const canvasPlane = document.getElementById("canvas-plane");
const photoEl = document.getElementById("photo");
let viewZoom = 1;
let viewPanX = 0;
let viewPanY = 0;
const pinchPointers = new Map();
let pinchGesture = null;

let svgMarkup = "";
let concept = "";
let scenes = [];
let sourcePhoto = "";
let mode = "sketch";
let selected = null;
let gesture = null;
let history = [];
let historyIndex = -1;
let libCat = "animals";
let typeTimer = 0;
let activeLayout = "";

function fit() {
  if (document.body.classList.contains("embed")) {
    screen.style.setProperty("--s", "1");
    layoutArtboard();
    return;
  }
  const box = screen.getBoundingClientRect();
  const scale = Math.min(box.width / 390, box.height / 844);
  screen.style.setProperty("--s", String(scale || 1));
}

// Centre the artboard in the canvas area to the right of the layouts rail.
function layoutArtboard() {
  if (!DESKTOP || !photoEl) return;
  const rail = layoutsEl && !layoutsEl.hidden ? layoutsEl.offsetWidth : 0;
  const bezel = format === "slide" ? 0 : 14;
  const areaW = photoEl.clientWidth - rail;
  const areaH = photoEl.clientHeight;
  const scale = Math.max(0.05, Math.min((areaW - 72 - bezel * 2) / PHOTO_W, (areaH - 76 - bezel * 2) / PHOTO_H));
  const aw = PHOTO_W * scale;
  const ah = PHOTO_H * scale;
  photoEl.dataset.format = format;
  photoEl.style.setProperty("--aw", `${aw}px`);
  photoEl.style.setProperty("--ah", `${ah}px`);
  photoEl.style.setProperty("--ax", `${rail + (areaW - aw) / 2}px`);
  photoEl.style.setProperty("--ay", `${(areaH - ah) / 2 + 8}px`);
  const nextK = Math.round(Math.min(2.4, Math.max(1, PHOTO_W / aw)) * 20) / 20;
  if (nextK !== chromeK) {
    chromeK = nextK;
    redrawBoxes();
  }
  if (selected && !gizmo.hidden) layoutGizmo(selected);
}

function boxScale() {
  const w = PHOTO_W / 390;
  const h = Math.min(1.25, Math.max(1, Math.min(PHOTO_W, PHOTO_H) / 390));
  return { w, h };
}

fit();
new ResizeObserver(fit).observe(screen);
if (DESKTOP && photoEl) new ResizeObserver(layoutArtboard).observe(photoEl);

function emptyNode() {
  return stage.querySelector("#empty");
}

function setBusy(on, copy) {
  busy.hidden = !on;
  if (copy) busyCopy.textContent = copy;
  if (sketchBtn) sketchBtn.disabled = on;
  bananaBtn.disabled = on || !svgMarkup;
  if (micBtn) micBtn.disabled = on;
}

const COPY = {
  en: {
    pick: "Pick a photo",
    work: "Fast preview",
    recents: "Recents",
    panelOrEmpty: "Photo or empty",
    emptyOpen: "Choose a photo, or start empty.",
    emptyBeat: "",
    emptyNext: "",
    placeholder: "Type dog, cat, bird… or open Symbols.",
    placeholderNext: "Type what to add, or open Symbols.",
    sketch: "Sketch",
    symbols: "Symbols",
    banana: "Generate with AI",
    describeFirst: "Describe a scene first.",
    drawing: "Drawing on the photo…",
    laying: "Laying out objects…",
    panelFrom: "Photograph from the sketch.",
  },
  zh: {
    pick: "选择照片",
    work: "快速预览",
    recents: "最近",
    panelOrEmpty: "照片或空白",
    emptyOpen: "选一张照片，或从空白开始。",
    emptyBeat: "",
    emptyNext: "",
    placeholder: "输入狗、猫、鸟…或打开符号库。",
    placeholderNext: "输入要加的物体，或打开符号库。",
    sketch: "草图",
    symbols: "符号",
    banana: "AI 生成",
    describeFirst: "请先描述场景。",
    drawing: "正在照片上画草图…",
    laying: "正在排布物体…",
    panelFrom: "已由草图生成照片。",
  },
};

let uiLang = localStorage.getItem("lang") === "en" ? "en" : "zh";
function copy() {
  if (DESKTOP) return { ...COPY[uiLang], work: uiLang === "zh" ? "快速创作" : "Rapid Creation" };
  return COPY[uiLang];
}

function emptyHint() {
  if (!DESKTOP) return copy().emptyBeat;
  if (format === "slide") {
    return uiLang === "zh" ? "从左侧选择版式，或输入：标题、文字、图片、图表…" : "Pick a slide layout on the left, or type title, text, image, chart…";
  }
  return uiLang === "zh" ? "从左侧选择线框模板，或输入：导航栏、按钮、输入框、列表、卡片…" : "Pick a wireframe template, or type navbar, button, input, list, card, tabbar…";
}

function applyLang(next) {
  if (next === "en" || next === "zh") uiLang = next;
  const text = copy();
  const recents = document.getElementById("shot-count");
  const label = document.getElementById("shot-label");
  if (recents) recents.textContent = text.recents;
  if (label) label.textContent = text.panelOrEmpty;
  if (sketchBtn) sketchBtn.textContent = text.sketch;
  bananaBtn.textContent = text.banana;
  if (libToggle) libToggle.textContent = text.symbols;
  renderLibrary();
  paintPrompt();
  if (promptEl) promptEl.placeholder = sourcePhoto ? text.placeholderNext : text.placeholder;
  const empty = document.getElementById("empty");
  if (empty) {
    if (sheet.dataset.mode === "open") empty.textContent = text.emptyOpen;
    else if (sourcePhoto && !svgMarkup) empty.textContent = text.emptyNext;
    else if (!svgMarkup) empty.textContent = emptyHint();
  }
  if (sheet.dataset.mode === "open") barTitle.textContent = text.pick;
  else barTitle.textContent = text.work;
  renderFormatSwitch();
  renderLayouts();
}

const FORMAT_ICONS = {
  slide: `<svg width="22" height="16" viewBox="0 0 22 16" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="1" y="1.5" width="20" height="12" rx="1.5"/><path d="M8 15h6"/></svg>`,
  phone: `<svg width="22" height="16" viewBox="0 0 22 16" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="7" y="0.8" width="8" height="14.4" rx="2"/><path d="M10 2.8h2"/></svg>`,
  tablet: `<svg width="22" height="16" viewBox="0 0 22 16" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4.5" y="0.8" width="13" height="14.4" rx="2"/><circle cx="11" cy="12.6" r="0.6" fill="currentColor"/></svg>`,
};

function renderFormatSwitch() {
  if (!DESKTOP) return;
  const el = document.getElementById("format-switch");
  if (el) {
    el.innerHTML = Object.entries(FORMATS)
      .map(
        ([id, item]) =>
          `<button type="button" class="format-btn${id === format ? " on" : ""}" data-format="${id}" role="tab" aria-selected="${id === format}">${FORMAT_ICONS[id]}<span>${item[uiLang]}</span></button>`
      )
      .join("");
  }
  const title = document.getElementById("layouts-title");
  if (title) title.textContent = format === "slide" ? (uiLang === "zh" ? "幻灯片版式" : "Slide layouts") : uiLang === "zh" ? "线框模板" : "Wireframe templates";
  stage.dataset.label = `${FORMATS[format][uiLang]} · ${PHOTO_W}×${PHOTO_H}`;
  layoutsEl?.style.setProperty("--ar", `${PHOTO_W} / ${PHOTO_H}`);
  if (layoutsEl) layoutsEl.dataset.format = format;
}

function setFormat(id) {
  if (!DESKTOP || !FORMATS[id] || id === format) return;
  const svg = stage.querySelector("svg");
  if (svg && objectGroups(svg).length) {
    const ask = uiLang === "zh" ? "切换画布格式会清空当前画布，继续吗？" : "Switching the canvas format clears this canvas. Continue?";
    if (!window.confirm(ask)) return;
  }
  format = id;
  localStorage.setItem("sd-format", id);
  PHOTO_W = FORMATS[id].w;
  PHOTO_H = FORMATS[id].h;
  activeLayout = "";
  openBlank();
  renderFormatSwitch();
  renderLayouts();
  layoutArtboard();
}

// Saved scenes keep their own canvas size; match the artboard to it.
function syncFormatToSvg(node) {
  if (!DESKTOP || !node) return;
  const vb = node.viewBox?.baseVal;
  if (!vb?.width || !vb?.height) return;
  if (vb.width === PHOTO_W && vb.height === PHOTO_H) return;
  PHOTO_W = vb.width;
  PHOTO_H = vb.height;
  const match = Object.entries(FORMATS).find(([, item]) => item.w === vb.width && item.h === vb.height);
  const ratio = vb.width / vb.height;
  format = match ? match[0] : ratio > 1.2 ? "slide" : ratio < 0.55 ? "phone" : "tablet";
  renderFormatSwitch();
  renderLayouts();
  layoutArtboard();
}

function setView(view) {
  sheet.dataset.mode = view;
  if (view === "open") {
    barTitle.textContent = copy().pick;
    barSub.textContent = "";
    gizmo.hidden = true;
    editBar.hidden = true;
    hideResult();
    selected = null;
    setLayoutsOpen(DESKTOP);
    setLibOpen(false);
  } else {
    barTitle.textContent = copy().work;
    refreshLayoutsVisibility();
  }
  applyLang(uiLang);
  syncEditButtons();
}

function setStatus(text, error = false) {
  barSub.textContent = text;
  barSub.style.color = error ? "#f0a0a0" : "";
}

function wrapSvg(raw) {
  const match = String(raw).match(/<svg[\s\S]*<\/svg>/i);
  let svg = match ? match[0] : raw;
  if (!/<svg/i.test(svg)) {
    svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${PHOTO_W} ${PHOTO_H}">${svg}</svg>`;
  }
  svg = svg.replace(/<svg([^>]*)>/i, (open, attrs) => {
    let next = attrs;
    if (!/xmlns=/.test(next)) next += ` xmlns="http://www.w3.org/2000/svg"`;
    if (!/viewBox=/.test(next)) next += ` viewBox="0 0 ${PHOTO_W} ${PHOTO_H}"`;
    return `<svg${next}>`;
  });
  return svg;
}

function hideResult() {
  photoOut.hidden = true;
}

function setUnderlay(url) {
  sourcePhoto = url || "";
  if (url) {
    photoUnder.src = url;
    photoUnder.hidden = false;
    stage.classList.add("over-photo");
  } else {
    photoUnder.hidden = true;
    photoUnder.removeAttribute("src");
    stage.classList.remove("over-photo");
  }
}

function serializeSketch() {
  const svg = stage.querySelector("svg");
  if (!svg) return svgMarkup;
  const clone = svg.cloneNode(true);
  clone.querySelectorAll(".hit").forEach((node) => node.remove());
  clone.querySelectorAll(".selected").forEach((node) => node.classList.remove("selected"));
  return clone.outerHTML;
}

function contentBox(group) {
  if (group.dataset.box) return { x: 0, y: 0, width: 100, height: 100 };
  if (group.dataset.marker) return { x: 6, y: 2, width: 88, height: 96 };
  const tile = [...group.children].find((el) => el.tagName && el.tagName.toLowerCase() === "svg");
  if (tile) {
    try {
      const ink = tile.getBBox();
      const vb = tile.viewBox?.baseVal;
      const tw = Number(tile.getAttribute("width") || vb?.width || 64);
      const th = Number(tile.getAttribute("height") || vb?.height || 64);
      if (ink.width && ink.height && vb?.width && vb?.height) {
        return {
          x: ((ink.x - vb.x) / vb.width) * tw,
          y: ((ink.y - vb.y) / vb.height) * th,
          width: (ink.width / vb.width) * tw,
          height: (ink.height / vb.height) * th,
        };
      }
      if (ink.width && ink.height) return ink;
    } catch {
      /* use attributes */
    }
    const width = Number(tile.getAttribute("width") || 64);
    const height = Number(tile.getAttribute("height") || 64);
    return { x: 0, y: 0, width, height };
  }
  let x = Infinity;
  let y = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  let found = false;
  for (const el of group.children) {
    if (el.classList?.contains("hit") || /\bhit\b/.test(el.getAttribute("class") || "")) continue;
    try {
      const box = el.getBBox();
      if (!box.width && !box.height) continue;
      found = true;
      x = Math.min(x, box.x);
      y = Math.min(y, box.y);
      right = Math.max(right, box.x + box.width);
      bottom = Math.max(bottom, box.y + box.height);
    } catch {
      /* ignore */
    }
  }
  if (!found) return group.getBBox();
  return { x, y, width: right - x, height: bottom - y };
}

const SCALE_MIN = 0.08;
const SCALE_MAX = 24;

function scaleXY(group) {
  const sx = Number(group.dataset.sx || group.dataset.scale || 1);
  const sy = Number(group.dataset.sy || group.dataset.scale || 1);
  return {
    sx: Number.isFinite(sx) ? sx : 1,
    sy: Number.isFinite(sy) ? sy : 1,
  };
}

function clampScale(value) {
  return Math.min(SCALE_MAX, Math.max(SCALE_MIN, value));
}

function orbitXY(group) {
  return {
    rx: Number(group.dataset.rx || 0),
    ry: Number(group.dataset.ry || 0),
  };
}

function applyXform(group) {
  const tx = Number(group.dataset.tx || 0);
  const ty = Number(group.dataset.ty || 0);
  const rot = Number(group.dataset.rot || 0);
  const { sx, sy } = scaleXY(group);
  const { rx, ry } = orbitXY(group);
  const cx = Number(group.dataset.cx);
  const cy = Number(group.dataset.cy);
  if (group.dataset.marker) {
    group.dataset.sx = String(sx);
    group.dataset.sy = String(sy);
    group.setAttribute("transform", `translate(${tx + cx} ${ty + cy}) scale(${sx} ${sy}) translate(${-cx} ${-cy})`);
    drawMarker(group);
    return;
  }
  const squashX = Math.max(0.42, Math.abs(Math.cos((ry * Math.PI) / 180))) * Math.sign(Math.cos((ry * Math.PI) / 180) || 1);
  const squashY = Math.max(0.48, Math.abs(Math.cos((rx * Math.PI) / 180)));
  const skew = ry * 0.28;
  group.dataset.sx = String(sx);
  group.dataset.sy = String(sy);
  group.dataset.rx = String(rx);
  group.dataset.ry = String(ry);
  group.setAttribute(
    "transform",
    `translate(${tx + cx} ${ty + cy}) rotate(${rot}) skewX(${skew}) scale(${sx * squashX} ${sy * squashY}) translate(${-cx} ${-cy})`
  );
}

function readXform(group) {
  if (group.dataset.marker) {
    group.dataset.cx = "50";
    group.dataset.cy = "50";
    if (group.dataset.tx === undefined) {
      const m = /translate\(\s*([-\d.]+)[\s,]+([-\d.]+)\s*\)/.exec(group.getAttribute("transform") || "");
      group.dataset.tx = String(m ? Number(m[1]) - 50 : 0);
      group.dataset.ty = String(m ? Number(m[2]) - 50 : 0);
    }
    return;
  }
  const box = contentBox(group);
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  group.dataset.cx = String(cx);
  group.dataset.cy = String(cy);
  const t = group.getAttribute("transform") || "";
  const translates = [...t.matchAll(/translate\(\s*([-\d.]+)[\s,]+([-\d.]+)\s*\)/g)];
  const rot = /rotate\(\s*([-\d.]+)/.exec(t);
  const sc = /scale\(\s*([-\d.]+)(?:[\s,]+([-\d.]+))?\s*\)/.exec(t);
  const sx = sc ? sc[1] : "1";
  const sy = sc && sc[2] ? sc[2] : sx;
  if (translates.length && rot) {
    group.dataset.tx = String(Number(translates[0][1]) - cx);
    group.dataset.ty = String(Number(translates[0][2]) - cy);
    group.dataset.rot = rot[1];
    group.dataset.sx = sx;
    group.dataset.sy = sy;
  } else if (translates.length) {
    group.dataset.tx = translates[0][1];
    group.dataset.ty = translates[0][2];
    group.dataset.rot = "0";
    group.dataset.sx = sx;
    group.dataset.sy = sy;
  } else {
    group.dataset.tx = "0";
    group.dataset.ty = "0";
    group.dataset.rot = "0";
    group.dataset.sx = "1";
    group.dataset.sy = "1";
  }
}

function svgPoint(event) {
  const svg = stage.querySelector("svg");
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}

function frameScale() {
  return Number(getComputedStyle(screen).getPropertyValue("--s")) || 1;
}

function applyCanvasView() {
  if (!canvasPlane) return;
  canvasPlane.style.transform = `translate(${viewPanX}px, ${viewPanY}px) scale(${viewZoom})`;
  if (selected && !gizmo.hidden) layoutGizmo(selected);
}

function resetCanvasView() {
  viewZoom = 1;
  viewPanX = 0;
  viewPanY = 0;
  applyCanvasView();
}

function clampViewZoom(value) {
  return Math.min(VIEW_ZOOM_MAX, Math.max(VIEW_ZOOM_MIN, value));
}

function zoomCanvasAt(clientX, clientY, nextZoom) {
  if (!photoEl) return;
  const rect = photoEl.getBoundingClientRect();
  const s = frameScale();
  const x = (clientX - rect.left) / s;
  const y = (clientY - rect.top) / s;
  const zoom = clampViewZoom(nextZoom);
  const lx = (x - viewPanX) / viewZoom;
  const ly = (y - viewPanY) / viewZoom;
  viewZoom = zoom;
  viewPanX = x - lx * viewZoom;
  viewPanY = y - ly * viewZoom;
  applyCanvasView();
}

function zoomCanvasBy(factor, clientX, clientY) {
  const rect = photoEl?.getBoundingClientRect();
  const cx = clientX ?? (rect ? rect.left + rect.width / 2 : 0);
  const cy = clientY ?? (rect ? rect.top + rect.height / 2 : 0);
  zoomCanvasAt(cx, cy, viewZoom * factor);
}

function beginPan(event) {
  gesture = {
    op: "pan",
    pointer: event.pointerId,
    x: event.clientX,
    y: event.clientY,
    panX: viewPanX,
    panY: viewPanY,
    dragged: false,
  };
  photoEl?.classList.add("is-panning");
  try {
    photoEl?.setPointerCapture(event.pointerId);
  } catch {
    /* synthetic */
  }
}

function photoPointFromGroup(group, x, y) {
  const svg = group.ownerSVGElement;
  const point = svg.createSVGPoint();
  point.x = x;
  point.y = y;
  const screenPt = point.matrixTransform(group.getScreenCTM());
  const frame = document.getElementById("photo").getBoundingClientRect();
  const scale = Number(getComputedStyle(screen).getPropertyValue("--s")) || 1;
  return { x: (screenPt.x - frame.left) / scale, y: (screenPt.y - frame.top) / scale };
}

// Elements sitting inside a layout box travel with it.
function redrawBoxes() {
  const root = stage.querySelector("svg");
  if (!root) return;
  root.querySelectorAll("g[data-box]").forEach((box) => drawMarker(box));
}

function boxKids(group) {
  if (!group?.dataset.box) return [];
  const root = group.ownerSVGElement;
  if (!root) return [];
  const { sx, sy } = scaleXY(group);
  const cx = Number(group.dataset.tx || 0) + 50;
  const cy = Number(group.dataset.ty || 0) + 50;
  return [...root.querySelectorAll("g[data-marker]:not([data-box])")]
    .filter((kid) => {
      const kx = Number(kid.dataset.tx || 0) + 50;
      const ky = Number(kid.dataset.ty || 0) + 50 - 8 * scaleXY(kid).sy;
      return Math.abs(kx - cx) <= 50 * sx && Math.abs(ky - cy) <= 50 * sy;
    })
    .map((kid) => ({ kid, tx: Number(kid.dataset.tx || 0), ty: Number(kid.dataset.ty || 0) }));
}

function moveKids(gesture, dx, dy) {
  for (const item of gesture.kids || []) {
    item.kid.dataset.tx = String(item.tx + dx);
    item.kid.dataset.ty = String(item.ty + dy);
    applyXform(item.kid);
  }
}

function layoutGizmo(group) {
  if (!group || photoOut.hidden === false) {
    gizmo.hidden = true;
    hideBoxText();
    return;
  }
  const box = contentBox(group);
  const { sx, sy } = scaleXY(group);
  const { rx, ry } = orbitXY(group);
  const isMarker = Boolean(group.dataset.marker);
  gizmo.classList.toggle("is-box", Boolean(group.dataset.box));
  const spin = Number(group.dataset.rot || 0);
  const rot = isMarker ? 0 : spin;
  const inkCx = box.x + box.width / 2;
  const inkCy = box.y + box.height / 2;
  const center = photoPointFromGroup(group, inkCx, inkCy);
  const squashX = isMarker ? 1 : Math.max(0.42, Math.abs(Math.cos((ry * Math.PI) / 180)));
  const squashY = isMarker ? 1 : Math.max(0.48, Math.abs(Math.cos((rx * Math.PI) / 180)));
  // The sketch is scaled to fit the screen, so convert canvas units to on-screen pixels.
  const ctm = group.ownerSVGElement?.getScreenCTM();
  const frameScale = Number(getComputedStyle(screen).getPropertyValue("--s")) || 1;
  const unit = ctm && ctm.a ? ctm.a / frameScale : 1;
  const width = Math.max(26, box.width * Math.abs(sx) * squashX * unit + 6);
  const height = Math.max(26, box.height * Math.abs(sy) * squashY * unit + 6);
  gizmo.hidden = false;
  gizmoBox.style.width = `${width}px`;
  gizmoBox.style.height = `${height}px`;
  gizmoBox.style.left = `${center.x - width / 2}px`;
  gizmoBox.style.top = `${center.y - height / 2}px`;
  gizmoBox.style.transform = `rotate(${rot}deg)`;
  gizmo.querySelector(".gizmo-rot").style.top = center.y - height / 2 < 36 ? `${height + 12}px` : "-30px";
  if (gizmoCube) {
    const depth = Math.max(8, Math.min(width, height) * 0.28);
    gizmoCube.style.setProperty("--d", `${depth}px`);
    gizmoCube.style.transform = `${isMarker ? `rotateZ(${spin}deg) ` : ""}rotateX(${-rx}deg) rotateY(${ry}deg)`;
  }
  layoutBoxMic(center.x - width / 2, center.y - height / 2, width, height);
}

// Mic for the selected box — sit at the bottom-left, clear of the close control (top-right).
function layoutBoxMic(left, top, width, height) {
  if (!boxComposeEl) return;
  if (!selected?.dataset.marker || gizmo.hidden || photoOut.hidden === false) {
    hideBoxMic();
    return;
  }
  const photoBox = document.getElementById("photo");
  const maxW = photoBox?.clientWidth || PHOTO_W;
  const maxH = photoBox?.clientHeight || PHOTO_H;
  const micW = 36;
  let x = left - 4;
  let y = top + height + 8;
  x = Math.max(8, Math.min(x, maxW - micW - 8));
  if (y + micW > maxH - 8) y = Math.max(8, top + height - micW - 8);
  boxComposeEl.hidden = false;
  boxComposeEl.style.left = `${x}px`;
  boxComposeEl.style.top = `${y}px`;
  boxComposeEl.style.width = `${micW}px`;
}

function hideBoxMic() {
  if (boxComposeEl) boxComposeEl.hidden = true;
  if (micTarget === "box" && micListening) stopMic();
}

function hideBoxText() {
  hideBoxMic();
}

function syncEditButtons() {
  const hasSketch = Boolean(stage.querySelector("svg"));
  editBar.hidden = sheet.dataset.mode !== "work" || !hasSketch || photoOut.hidden === false;
  undoBtn.disabled = historyIndex <= 0;
  redoBtn.disabled = historyIndex < 0 || historyIndex >= history.length - 1;
  deleteBtn.disabled = !selected;
}

function resetHistory() {
  history = [serializeSketch()];
  historyIndex = 0;
  syncEditButtons();
}

function pushHistory() {
  const next = serializeSketch();
  if (history[historyIndex] === next) {
    syncEditButtons();
    return;
  }
  history = history.slice(0, historyIndex + 1);
  history.push(next);
  if (history.length > 40) history.shift();
  historyIndex = history.length - 1;
  syncEditButtons();
}

function applySketch(svg, { reset = false, art = false } = {}) {
  svgMarkup = wrapSvg(svg);
  hideResult();
  const empty = emptyNode();
  if (empty) empty.hidden = true;
  stage.innerHTML = svgMarkup;
  const node = stage.querySelector("svg");
  syncFormatToSvg(node);
  if (!art) markerize(node);
  if (mode === "edit") {
    node?.querySelectorAll("rect").forEach((rect) => {
      const fill = (rect.getAttribute("fill") || "").toLowerCase();
      const w = Number(rect.getAttribute("width") || 0);
      const h = Number(rect.getAttribute("height") || 0);
      if ((fill === "#ffffff" || fill === "#fff" || fill === "white") && w >= PHOTO_W - 4 && h >= PHOTO_H - 4) {
        rect.remove();
      }
    });
    svgMarkup = node?.outerHTML || svgMarkup;
  }
  selected = null;
  gizmo.hidden = true;
  syncDescInput();
  if (node) bindObjects(node);
  bananaBtn.disabled = !node;
  if (reset) resetHistory();
  else syncEditButtons();
}

function focusBoxTyping() {
  if (!boxTypeEl || !selected?.dataset.marker) return;
  descEl?.blur();
  promptEl?.blur();
  boxTypeEl.value = selected.getAttribute("data-desc") || "";
  // Focus after the pointer gesture so typing lands in the selected box.
  requestAnimationFrame(() => {
    if (!selected?.dataset.marker || !boxTypeEl) return;
    try {
      boxTypeEl.focus({ preventScroll: true });
    } catch {
      boxTypeEl.focus();
    }
  });
}

function selectGroup(group) {
  const svg = stage.querySelector("svg");
  if (!svg) return;
  for (const other of svg.querySelectorAll("g[data-name]")) {
    other.classList.toggle("selected", other === group);
  }
  selected = group;
  if (group) {
    layoutGizmo(group);
    focusBoxTyping();
  } else {
    gizmo.hidden = true;
    hideBoxText();
    boxTypeEl?.blur();
  }
  syncDescInput();
  syncEditButtons();
}

// Words in a box description that name a symbol (phone, dog…) become elements inside the box.
function descParts(text) {
  const raw = String(text || "").trim();
  const found = matchPrompt(raw).filter((item) => SYMBOLS[item.id] && SYMBOLS[item.id].kind !== "layout");
  let rest = ` ${raw} `;
  for (const { id } of found) {
    for (const alias of [...SYMBOLS[id].aliases].sort((a, b) => b.length - a.length)) {
      const escaped = alias.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const pattern = /[\u4e00-\u9fff]/.test(alias) ? escaped : `(?<![a-z0-9])${escaped}(?![a-z0-9])`;
      rest = rest.replace(new RegExp(pattern, "gi"), " ");
    }
  }
  const filler = /(?<![a-z0-9])(a|an|the|and|with|of|in|on|at|to|add|put|make|some|plus|one|two|three|four|five|six|\d+)(?![a-z0-9])|[,.;:]/gi;
  const empty = found.length > 0 && !rest.replace(filler, " ").trim();
  return { found, text: found.length && empty ? "" : raw };
}

function syncHostElements(host) {
  if (!host?.dataset.box) return false;
  const root = host.ownerSVGElement;
  if (!root) return false;
  if (!host.dataset.hid) host.dataset.hid = `h${Date.now().toString(36)}${Math.floor(Math.random() * 1e4).toString(36)}`;
  const hid = host.dataset.hid;
  const wanted = Object.fromEntries(descParts(host.getAttribute("data-desc") || "").found.map((item) => [item.id, item.count]));
  const skip = new Set((host.dataset.skip || "").split(",").filter(Boolean));
  for (const id of [...skip]) if (!wanted[id]) skip.delete(id);
  if (skip.size) host.dataset.skip = [...skip].join(",");
  else delete host.dataset.skip;
  const mine = [...root.querySelectorAll(`g[data-host="${hid}"]`)];
  const ids = [...new Set([...Object.keys(wanted), ...mine.map((node) => node.getAttribute("data-symbol"))])];
  const total = Object.entries(wanted).reduce((sum, [id, n]) => sum + (skip.has(id) ? 0 : n), 0);
  const { sx } = scaleXY(host);
  let changed = false;
  let slot = mine.length;
  for (const id of ids) {
    const need = skip.has(id) ? 0 : wanted[id] || 0;
    const nodes = mine.filter((node) => node.getAttribute("data-symbol") === id);
    while (nodes.length > need) {
      const gone = nodes.pop();
      if (selected === gone) selectGroup(host);
      gone.remove();
      changed = true;
    }
    while (nodes.length < need) {
      const el = stampSymbol(id, { select: false, record: false });
      if (!el) break;
      el.setAttribute("data-host", hid);
      const k = scaleXY(el).sy;
      // Room for the box text above a strip of elements; grow the box when it is too short.
      const textRows = descParts(host.getAttribute("data-desc") || "").text ? Math.min(3, Math.ceil((descParts(host.getAttribute("data-desc") || "").text.length * 6.7) / Math.max(40, 100 * sx - 28))) : 0;
      const needH = 46 + textRows * 17 + 104;
      if (scaleXY(host).sy * 100 < needH) {
        host.dataset.sy = String(needH / 100);
        applyXform(host);
      }
      const hostSy = scaleXY(host).sy;
      const left = Number(host.dataset.tx || 0) + 50 - 50 * sx;
      const bottom = Number(host.dataset.ty || 0) + 50 + 50 * hostSy;
      const x = left + ((slot % Math.max(1, total)) + 0.5) * ((100 * sx) / Math.max(1, total));
      el.dataset.tx = String(x - 50);
      el.dataset.ty = String(bottom - 56 - 50 + 8 * k);
      applyXform(el);
      addHitTarget(el);
      nodes.push(el);
      slot += 1;
      changed = true;
    }
  }
  if (changed) {
    redrawBoxes();
    svgMarkup = serializeSketch();
    layoutGizmo(host);
  }
  return changed;
}

function syncDescInput() {
  // Bottom field is always the general AI prompt — never the selected box's text.
  if (!descEl) return;
  descEl.hidden = false;
  if (document.activeElement !== descEl) {
    descEl.value = promptEl?.value || concept || "";
  }
  descEl.placeholder = uiLang === "zh" ? "描述要生成的内容…" : "Describe what to generate…";
  if (!selected?.dataset.marker || gizmo.hidden) hideBoxText();
}

function commitSketch() {
  svgMarkup = serializeSketch();
  pushHistory();
  saveCurrent();
}

function undo() {
  if (historyIndex <= 0) return;
  historyIndex -= 1;
  applySketch(history[historyIndex]);
  saveCurrent();
  setStatus("Undo.");
}

function redo() {
  if (historyIndex >= history.length - 1) return;
  historyIndex += 1;
  applySketch(history[historyIndex]);
  saveCurrent();
  setStatus("Redo.");
}

function closeSelected() {
  if (!selected) return;
  const group = selected;
  const name = group.getAttribute("data-name") || "object";
  const id = group.getAttribute("data-symbol") || symbolSlug(name);
  const hosted = Boolean(group.dataset.host);
  if (hosted) {
    // An element generated from a box description: remember it was closed while its word is still typed.
    const owner = [...stage.querySelectorAll("g[data-box]")].find((box) => box.dataset.hid === group.dataset.host);
    if (owner) owner.dataset.skip = [...new Set([...(owner.dataset.skip || "").split(",").filter(Boolean), id])].join(",");
  } else if (id) {
    const count = matchPrompt(promptEl.value).find((item) => item.id === id)?.count || 0;
    rejectSymbol(id, count);
  }
  if (group.dataset.box && group.dataset.hid) {
    stage.querySelectorAll(`g[data-host="${group.dataset.hid}"]`).forEach((node) => node.remove());
  }
  group.remove();
  selected = null;
  gizmo.hidden = true;
  hideBoxText();
  syncDescInput();
  redrawBoxes();
  commitSketch();
  bananaBtn.disabled = !stage.querySelector("svg");
  if (!objectGroups(stage.querySelector("svg") || stage).length) clearEmptyStage();
  paintPrompt();
  refreshLayoutsVisibility();
  if (hosted || group.dataset.box) {
    setStatus(uiLang === "zh" ? `${name} 已关闭。` : `Closed ${name}.`);
    return;
  }
  setStatus(uiLang === "zh" ? `${name} 已关闭，词变红后会重新生成。` : `Closed ${name}. The word is red — Sketch will redraw it.`);
}

function groupArea(group) {
  const box = contentBox(group);
  const { sx, sy } = scaleXY(group);
  return Math.max(1, box.width * box.height * Math.abs(sx * sy));
}

function isBackdrop(group) {
  const box = contentBox(group);
  return box.width > PHOTO_W - 8 && box.height > PHOTO_H - 8;
}

function pointInGroup(group, event) {
  const svg = group.ownerSVGElement;
  if (!svg) return false;
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  let local;
  try {
    local = point.matrixTransform(group.getScreenCTM().inverse());
  } catch {
    return false;
  }
  const box = contentBox(group);
  const pad = HIT_PAD;
  return (
    local.x >= box.x - pad &&
    local.x <= box.x + box.width + pad &&
    local.y >= box.y - pad &&
    local.y <= box.y + box.height + pad
  );
}

function smallestAt(event, groups) {
  const hits = groups.filter((group) => !isBackdrop(group) && pointInGroup(group, event));
  if (!hits.length) return null;
  hits.sort((a, b) => groupArea(a) - groupArea(b) || (groups.indexOf(b) - groups.indexOf(a)));
  return hits[0];
}

function addHitTarget(group) {
  group.querySelector(".hit")?.remove();
  let box;
  try {
    box = contentBox(group);
  } catch {
    return;
  }
  if (!box.width && !box.height) return;
  if (isBackdrop(group)) return;
  const pad = group.hasAttribute("data-symbol") ? 3 : HIT_PAD;
  const min = group.hasAttribute("data-symbol") ? 14 : HIT_MIN;
  const width = Math.max(min, box.width + pad * 2);
  const height = Math.max(min, box.height + pad * 2);
  const hit = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  hit.setAttribute("class", "hit");
  hit.setAttribute("x", String(box.x + box.width / 2 - width / 2));
  hit.setAttribute("y", String(box.y + box.height / 2 - height / 2));
  hit.setAttribute("width", String(width));
  hit.setAttribute("height", String(height));
  hit.setAttribute("rx", "6");
  group.insertBefore(hit, group.firstChild);
}

function objectGroups(root) {
  return [...root.querySelectorAll("g[data-name], g[id]")].filter((group) => group.closest("svg") === root);
}

function topLevelGroups(root) {
  return [...root.children].filter((node) => node.tagName && node.tagName.toLowerCase() === "g");
}

function isSceneBackdrop(group) {
  const name = `${group.getAttribute("data-name") || ""} ${group.id || ""}`.toLowerCase();
  return /background|backdrop|horizon|ground|sky|floor|wall|ocean|sea(?!l)|water/.test(name);
}

function beginMove(root, group, event) {
  selectGroup(group);
  const point = svgPoint(event);
  gesture = {
    op: "move",
    pointer: event.pointerId,
    tx: Number(group.dataset.tx || 0),
    ty: Number(group.dataset.ty || 0),
    kids: boxKids(group),
    x: point.x,
    y: point.y,
  };
  try {
    root.setPointerCapture(event.pointerId);
  } catch {
    /* synthetic events have no real pointer */
  }
}

function bindObjects(root) {
  const groups = objectGroups(root);
  for (const group of groups) {
    if (!group.getAttribute("data-name")) {
      group.setAttribute("data-name", group.id || "object");
    }
    addHitTarget(group);
    readXform(group);
  }

  if (root.dataset.bound) return;
  root.dataset.bound = "1";
  root.addEventListener("pointerdown", (event) => {
    if (event.button && event.button !== 0) return;
    if (pinchPointers.size > 1) return;
    const group = smallestAt(event, objectGroups(root));
    if (!group) {
      selectGroup(null);
      event.preventDefault();
      beginPan(event);
      return;
    }
    event.preventDefault();
    event.stopImmediatePropagation();
    beginMove(root, group, event);
  }, true);

  root.addEventListener("pointermove", (event) => {
    if (gesture?.op !== "move" || !selected || event.pointerId !== gesture.pointer) return;
    const point = svgPoint(event);
    selected.dataset.tx = String(gesture.tx + (point.x - gesture.x));
    selected.dataset.ty = String(gesture.ty + (point.y - gesture.y));
    moveKids(gesture, point.x - gesture.x, point.y - gesture.y);
    applyXform(selected);
    layoutGizmo(selected);
  });

  root.addEventListener("pointerup", (event) => {
    if (gesture?.op !== "move" || event.pointerId !== gesture.pointer) return;
    gesture = null;
    redrawBoxes();
    commitSketch();
    if (selected?.dataset.marker) focusBoxTyping();
  });
}

function ensureSketchSvg() {
  let svg = stage.querySelector("svg");
  if (svg) return svg;
  const empty = emptyNode();
  if (empty) empty.remove();
  stage.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${PHOTO_W} ${PHOTO_H}"></svg>`;
  svg = stage.querySelector("svg");
  bindObjects(svg);
  return svg;
}

function captureStamps() {
  return [...stage.querySelectorAll("g[data-symbol]")].map((node) => node.cloneNode(true));
}

function nextSlot(svg) {
  const taken = objectGroups(svg).map((group) => {
    try {
      const box = contentBox(group);
      return { x: box.x + box.width / 2 + Number(group.dataset.tx || 0), y: box.y + box.height / 2 + Number(group.dataset.ty || 0) };
    } catch {
      return { x: 0, y: 0 };
    }
  });
  const cols = [0.205, 0.5, 0.795].map((f) => Math.round(f * PHOTO_W));
  const rows = [0.25, 0.52, 0.79].map((f) => Math.round(f * PHOTO_H));
  for (const y of rows) {
    for (const x of cols) {
      if (!taken.some((point) => Math.hypot(point.x - x, point.y - y) < 70)) return { x, y };
    }
  }
  return { x: cols[0] + 10 + (taken.length % 3) * (PHOTO_W / 4), y: rows[0] + 10 + Math.floor(taken.length / 3) * 70 };
}

const MARKER_SCALE = 0.9;
const MARKER_COLORS = ["#3b82f6", "#f97316", "#10b981", "#a855f7", "#eab308", "#f43f5e", "#06b6d4", "#64748b"];

function mixHex(hex, other, t) {
  const a = hex.replace("#", "");
  const b = other.replace("#", "");
  const ch = (i) => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t);
  return `#${[0, 2, 4].map((i) => ch(i).toString(16).padStart(2, "0")).join("")}`;
}

function markerColor(name) {
  let h = 0;
  for (const ch of String(name).toLowerCase()) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return MARKER_COLORS[h % MARKER_COLORS.length];
}

function escapeXml(text) {
  return String(text).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);
}

function markerName(group) {
  const raw = (group.getAttribute("data-name") || group.id || "object").replace(/^obj[-_]/i, "").replace(/[-_]+/g, " ").trim() || "object";
  return raw.charAt(0).toUpperCase() + raw.slice(1);
}

const BOX_COLORS = {
  "slide-title": "#2563eb",
  "slide-text": "#475569",
  "slide-image": "#059669",
  "slide-outline": "#d97706",
  "slide-flow": "#7c3aed",
  "slide-chart": "#e11d48",
  "slide-table": "#0891b2",
  "ui-nav": "#64748b",
  "ui-tabbar": "#64748b",
  "ui-button": "#2563eb",
  "ui-input": "#64748b",
  "ui-list": "#64748b",
  "ui-card": "#0ea5e9",
};

const UI_FONT = 'font-family="Inter, -apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif"';

function wrapText(text, maxChars, maxLines) {
  const words = String(text || "").trim().split(/\s+/).filter(Boolean);
  const lines = [];
  let line = "";
  for (const word of words) {
    if (line && `${line} ${word}`.length > maxChars) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  if (lines.length > maxLines) {
    lines.length = maxLines;
    lines[maxLines - 1] = `${lines[maxLines - 1].slice(0, Math.max(1, maxChars - 1))}…`;
  }
  return lines.map((item) => (item.length > maxChars ? `${item.slice(0, maxChars - 1)}…` : item));
}

// Skeleton placeholder for each layout type, drawn in pixel space inside the card body.
function boxSkeleton(id, color, x, y, w, h, faint) {
  const bar = (bx, by, bw, bh, fill = "#e3e8ef") => `<rect x="${bx}" y="${by}" width="${Math.max(0, bw)}" height="${bh}" rx="${bh / 2}" fill="${fill}"/>`;
  let out = "";
  if (w < 40 || h < 18) return "";
  if (id === "slide-title") {
    const bh = Math.min(16, Math.max(8, h * 0.4));
    out += bar(x, y, w * 0.72, bh, "#d5deec") + bar(x, y + bh + 9, w * 0.44, 6);
  } else if (id === "slide-text") {
    const rows = Math.min(6, Math.floor((h + 6) / 12));
    const widths = [1, 0.96, 0.9, 0.98, 0.94, 0.58];
    for (let i = 0; i < rows; i += 1) out += bar(x, y + i * 12, w * (i === rows - 1 ? 0.58 : widths[i % 5]), 6);
  } else if (id === "slide-outline") {
    const rows = Math.min(5, Math.floor((h + 8) / 18));
    const widths = [0.82, 0.62, 0.74, 0.5, 0.68];
    for (let i = 0; i < rows; i += 1) {
      const cy = y + i * 18 + 3;
      out += `<circle cx="${x + 3}" cy="${cy}" r="3" fill="${color}" opacity="0.55"/>` + bar(x + 16, cy - 3, (w - 16) * widths[i % 5], 6);
    }
  } else if (id === "slide-image") {
    const r = 8;
    out += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${color}" opacity="0.09"/>`;
    const base = y + h;
    const m1 = [x + w * 0.04, base - 2, x + w * 0.34, y + h * 0.4, x + w * 0.58, base - 2];
    const m2 = [x + w * 0.4, base - 2, x + w * 0.68, y + h * 0.22, x + w * 0.96, base - 2];
    out += `<polygon points="${m1.map((n) => Math.round(n)).join(",").replace(/(\d+,\d+),/g, "$1 ")}" fill="${color}" opacity="0.24"/>`;
    out += `<polygon points="${m2.map((n) => Math.round(n)).join(",").replace(/(\d+,\d+),/g, "$1 ")}" fill="${color}" opacity="0.38"/>`;
    out += `<circle cx="${x + w * 0.2}" cy="${y + Math.min(22, h * 0.24)}" r="${Math.min(8, h * 0.1)}" fill="${color}" opacity="0.45"/>`;
  } else if (id === "slide-flow") {
    const nodeW = Math.min(74, (w - 36) / 3);
    const nodeH = Math.min(30, h * 0.6);
    const cy = y + h / 2;
    for (let i = 0; i < 3; i += 1) {
      const nx = x + i * (nodeW + 18);
      out += `<rect x="${nx}" y="${cy - nodeH / 2}" width="${nodeW}" height="${nodeH}" rx="6" fill="${color}" fill-opacity="0.1" stroke="${color}" stroke-opacity="0.5" stroke-width="1.2"/>`;
      out += bar(nx + 8, cy - 3, nodeW - 16, 6, "#cdd6e4");
      if (i < 2) out += `<path d="M${nx + nodeW + 3} ${cy} H${nx + nodeW + 14} M${nx + nodeW + 10} ${cy - 3.5} L${nx + nodeW + 14} ${cy} L${nx + nodeW + 10} ${cy + 3.5}" fill="none" stroke="${color}" stroke-opacity="0.6" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>`;
    }
  } else if (id === "slide-chart") {
    const bars = [0.42, 0.7, 0.52, 0.92, 0.64];
    const gap = 10;
    const bw = (w - gap * (bars.length - 1)) / bars.length;
    bars.forEach((v, i) => {
      const bh = Math.max(6, (h - 4) * v);
      out += `<rect x="${x + i * (bw + gap)}" y="${y + h - 2 - bh}" width="${bw}" height="${bh}" rx="3" fill="${color}" opacity="${i === 3 ? 0.8 : 0.28}"/>`;
    });
    out += `<line x1="${x}" y1="${y + h}" x2="${x + w}" y2="${y + h}" stroke="#cbd2dc" stroke-width="1.2"/>`;
  } else if (id === "slide-table") {
    const rows = Math.max(2, Math.min(5, Math.floor(h / 20)));
    const rh = h / rows;
    out += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="#fff" stroke="#d5dbe5"/>`;
    out += `<path d="M${x} ${y + 6} Q${x} ${y} ${x + 6} ${y} H${x + w - 6} Q${x + w} ${y} ${x + w} ${y + 6} V${y + rh} H${x} Z" fill="${color}" opacity="0.14"/>`;
    for (let i = 1; i < rows; i += 1) out += `<line x1="${x}" y1="${y + i * rh}" x2="${x + w}" y2="${y + i * rh}" stroke="#e3e8ef"/>`;
    for (let i = 1; i < 3; i += 1) out += `<line x1="${x + (w * i) / 3}" y1="${y}" x2="${x + (w * i) / 3}" y2="${y + h}" stroke="#e3e8ef"/>`;
  }
  return faint ? `<g opacity="0.55">${out}</g>` : out;
}

// Grey-box app components (nav bar, tab bar, button…) drawn in pixel space.
function uiMarkup(id, W, H, color, desc) {
  const bar = (x, y, w, h, fill = "#e2e8f0") => `<rect x="${x}" y="${y}" width="${Math.max(0, w)}" height="${h}" rx="${h / 2}" fill="${fill}"/>`;
  const label = (x, y, text, size, fill, anchor = "start", weight = 600) =>
    `<text x="${x}" y="${y}" ${UI_FONT} font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}">${escapeXml(text)}</text>`;
  const stroke = `fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"`;
  const cy = H / 2;
  let out = "";
  if (id === "ui-nav") {
    out += `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/><line x1="0" y1="${H - 0.5}" x2="${W}" y2="${H - 0.5}" stroke="#e2e8f0"/>`;
    out += `<path d="M24 ${cy - 7} L17 ${cy} L24 ${cy + 7}" ${stroke}/>`;
    if (desc) out += label(W / 2, cy + 5, wrapText(desc, Math.floor(W / 9), 1)[0], 15, "#0f172a", "middle");
    else out += bar(W / 2 - Math.min(64, W * 0.18), cy - 5, Math.min(128, W * 0.36), 10, "#cbd5e1");
    for (let i = 0; i < 3; i += 1) out += `<circle cx="${W - 30 + i * 6}" cy="${cy}" r="1.9" fill="#94a3b8"/>`;
  } else if (id === "ui-tabbar") {
    out += `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/><line x1="0" y1="0.5" x2="${W}" y2="0.5" stroke="#e2e8f0"/>`;
    const n = W > 600 ? 5 : 4;
    const icon = Math.min(11, H * 0.2);
    for (let i = 0; i < n; i += 1) {
      const x = (W / n) * (i + 0.5);
      const on = i === 0;
      out += `<rect x="${x - icon}" y="${H * 0.36 - icon}" width="${icon * 2}" height="${icon * 2}" rx="${icon * 0.55}" fill="${on ? color : "none"}" fill-opacity="${on ? 0.9 : 0}" stroke="${on ? color : "#94a3b8"}" stroke-width="1.6"/>`;
      out += bar(x - 12, H * 0.36 + icon + 6, 24, 4, on ? "#93c5fd" : "#e2e8f0");
    }
  } else if (id === "ui-button") {
    const r = Math.min(H / 2, 12);
    out += `<rect x="0" y="0" width="${W}" height="${H}" rx="${r}" fill="${color}"/>`;
    if (desc) out += label(W / 2, cy + 5, wrapText(desc, Math.floor(W / 8.5), 1)[0], 14, "#ffffff", "middle");
    else out += bar(W / 2 - Math.min(44, W * 0.2), cy - 4, Math.min(88, W * 0.4), 8, "rgba(255,255,255,0.75)");
  } else if (id === "ui-input") {
    out += `<rect x="0.75" y="0.75" width="${W - 1.5}" height="${H - 1.5}" rx="${Math.min(12, H / 2)}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>`;
    out += `<circle cx="20" cy="${cy - 1.5}" r="5.5" ${stroke}/><path d="M24 ${cy + 2.5} L28 ${cy + 6.5}" ${stroke}/>`;
    if (desc) out += label(38, cy + 5, wrapText(desc, Math.floor((W - 50) / 7.5), 1)[0], 13, "#64748b", "start", 500);
    else out += bar(38, cy - 3, Math.min(160, W * 0.45), 6, "#dbe2ea");
  } else if (id === "ui-list") {
    const rows = Math.max(1, Math.min(8, Math.floor(H / 56)));
    const rh = H / rows;
    const r = Math.min(15, rh * 0.28);
    for (let i = 0; i < rows; i += 1) {
      const y = i * rh;
      const my = y + rh / 2;
      out += `<circle cx="${14 + r}" cy="${my}" r="${r}" fill="#e2e8f0"/>`;
      out += bar(28 + r * 2, my - 9, (W - 70) * (i % 2 ? 0.46 : 0.6), 7, "#cbd5e1") + bar(28 + r * 2, my + 4, (W - 70) * 0.38, 5);
      out += `<path d="M${W - 18} ${my - 5} L${W - 13} ${my} L${W - 18} ${my + 5}" ${stroke}/>`;
      if (i < rows - 1) out += `<line x1="${28 + r * 2}" y1="${y + rh}" x2="${W}" y2="${y + rh}" stroke="#eef1f5"/>`;
    }
  } else if (id === "ui-card") {
    const ih = H * 0.58;
    out += `<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="12" fill="#ffffff" stroke="#d5dbe5"/>`;
    out += `<path d="M0.5 12.5 Q0.5 0.5 12.5 0.5 H${W - 12.5} Q${W - 0.5} 0.5 ${W - 0.5} 12.5 V${ih} H0.5 Z" fill="${color}" opacity="0.1"/>`;
    out += `<polygon points="${W * 0.08},${ih} ${W * 0.36},${ih * 0.42} ${W * 0.6},${ih}" fill="${color}" opacity="0.22"/>`;
    out += `<polygon points="${W * 0.42},${ih} ${W * 0.7},${ih * 0.28} ${W * 0.94},${ih}" fill="${color}" opacity="0.34"/>`;
    const ty = ih + Math.max(10, (H - ih) * 0.2);
    if (desc) {
      wrapText(desc, Math.floor((W - 28) / 7.4), Math.max(1, Math.floor((H - ty - 8) / 17))).forEach((line, i) => {
        out += label(14, ty + 11 + i * 17, line, 13, "#1e293b", "start", 500);
      });
    } else {
      out += bar(14, ty, W * 0.62, 8, "#cbd5e1") + bar(14, ty + 16, W * 0.42, 6);
    }
  }
  return out;
}

// A layout box (title, text, image, flowchart…) drawn as a clean card in pixel space.
function boxMarkup(group) {
  const { sx, sy } = scaleXY(group);
  const id = group.getAttribute("data-symbol") || "";
  const color = BOX_COLORS[id] || "#475569";
  const name = markerName(group);
  const desc = descParts(group.getAttribute("data-desc") || "").text;
  const W = (100 * sx) / chromeK;
  const H = (100 * sy) / chromeK;
  if (id.startsWith("ui-") && (!desc || id !== "ui-list")) {
    return `<g transform="scale(${chromeK / sx} ${chromeK / sy})">${uiMarkup(id, W, H, color, desc)}</g>`;
  }
  const pad = 14;
  const head = H >= 58 ? 34 : 0;
  let out = `<g transform="scale(${chromeK / sx} ${chromeK / sy})">`;
  out += `<rect x="0" y="4" width="${W}" height="${H}" rx="11" fill="#0f172a" opacity="0.045"/>`;
  out += `<rect x="0" y="2" width="${W}" height="${H}" rx="11" fill="#0f172a" opacity="0.06"/>`;
  out += `<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="10.5" fill="#ffffff" fill-opacity="0.97" stroke="#cfd6e0" stroke-width="1"/>`;
  out += `<rect x="0.5" y="${H >= 58 ? 10 : 6}" width="3" height="${H >= 58 ? 14 : H - 12}" rx="1.5" fill="${color}"/>`;
  if (head) {
    out += `<text x="${pad}" y="21" ${UI_FONT} font-size="10" font-weight="650" letter-spacing="0.9" fill="#64748b">${escapeXml(name.toUpperCase())}</text>`;
    out += `<line x1="${pad}" y1="${head}" x2="${W - pad}" y2="${head}" stroke="#eef1f5"/>`;
  } else {
    out += `<text x="${pad}" y="${H / 2 + 3.5}" ${UI_FONT} font-size="10" font-weight="650" letter-spacing="0.9" fill="#64748b">${escapeXml(name.toUpperCase())}</text>`;
  }
  const bx = pad;
  const by = head ? head + 12 : 8;
  const bw = W - pad * 2;
  const bh = H - by - pad;
  const maxLines = Math.max(1, Math.floor((bh + 4) / 17));
  const lines = desc ? wrapText(desc, Math.max(6, Math.floor(bw / 6.7)), maxLines) : [];
  if (lines.length) {
    lines.forEach((line, i) => {
      out += `<text x="${bx}" y="${by + 11 + i * 17}" ${UI_FONT} font-size="12.5" font-weight="500" fill="#1e293b">${escapeXml(line)}</text>`;
    });
    if (group === selected) {
      const last = lines[lines.length - 1] || "";
      const caretX = bx + Math.min(bw - 2, last.length * 6.7 + 1);
      const caretY = by + (lines.length - 1) * 17;
      out += `<rect x="${caretX}" y="${caretY}" width="1.5" height="14" fill="#2563eb"><animate attributeName="opacity" values="1;0;1" dur="1s" repeatCount="indefinite"/></rect>`;
    }
  } else if (head && !boxKids(group).length) {
    out += boxSkeleton(id, color, bx, by, bw, Math.max(18, bh), false);
    if (group === selected) {
      out += `<rect x="${bx}" y="${by}" width="1.5" height="14" fill="#2563eb"><animate attributeName="opacity" values="1;0;1" dur="1s" repeatCount="indefinite"/></rect>`;
    }
  }
  out += "</g>";
  return out;
}

function growBoxForText(group) {
  if (!group?.dataset.box) return;
  const { sx, sy } = scaleXY(group);
  const desc = descParts(group.getAttribute("data-desc") || "").text;
  const textRows = desc ? Math.min(8, Math.ceil((desc.length * 6.7) / Math.max(40, (100 * sx) / chromeK - 28))) : 0;
  const kids = boxKids(group).length;
  const needH = (46 + textRows * 17) * chromeK + (kids ? 104 : 0);
  if (sy * 100 < needH) {
    group.dataset.sy = String(needH / 100);
    applyXform(group);
  }
}

function writeIntoSelected(text, { replace = false } = {}) {
  if (!selected?.dataset.marker) return;
  const prev = selected.getAttribute("data-desc") || "";
  const next = replace ? String(text || "") : `${prev}${text}`;
  if (next) selected.setAttribute("data-desc", next);
  else selected.removeAttribute("data-desc");
  if (boxTypeEl && document.activeElement === boxTypeEl && boxTypeEl.value !== next) {
    const cursor = boxTypeEl.selectionStart;
    boxTypeEl.value = next;
    try {
      boxTypeEl.setSelectionRange(cursor, cursor);
    } catch {
      /* ignore */
    }
  }
  growBoxForText(selected);
  drawMarker(selected);
  addHitTarget(selected);
  if (selected.dataset.box) syncHostElements(selected);
  layoutGizmo(selected);
}

// A sphere with an arrow showing which way the object faces, plus its name.
// The arrow is the object's forward axis [1,0,0] turned by the same 3D rotation as the gizmo cube.
function drawMarker(group) {
  const ns = "http://www.w3.org/2000/svg";
  let tile = [...group.children].find((el) => el.tagName && el.tagName.toLowerCase() === "svg");
  if (!tile) {
    tile = document.createElementNS(ns, "svg");
    tile.setAttribute("width", "100");
    tile.setAttribute("height", "100");
    tile.setAttribute("viewBox", "0 0 100 100");
    tile.setAttribute("overflow", "visible");
    group.appendChild(tile);
  }
  if (group.dataset.box) {
    tile.innerHTML = boxMarkup(group);
    return;
  }
  const name = markerName(group);
  const color = markerColor(name);
  const [vx, vy, vz] = turn3d([1, 0, 0], Number(group.dataset.rot || 0), Number(group.dataset.rx || 0), Number(group.dataset.ry || 0));
  const R = 18;
  const CX = 50;
  const CY = 42;
  const flat = Math.hypot(vx, vy);
  const ux = flat > 0.01 ? vx / flat : 1;
  const uy = flat > 0.01 ? vy / flat : 0;
  const reach = flat * (R + 22);
  const front = vz >= 0;
  const fmt = (n) => Math.round(n * 100) / 100;
  const showArrow = Boolean(group.dataset.arrow);
  let arrow = "";
  if (showArrow && reach > 6) {
    const head = Math.min(11, reach);
    const bx = CX + ux * (reach - head);
    const by = CY + uy * (reach - head);
    const tx = CX + ux * reach;
    const ty = CY + uy * reach;
    const px = -uy * 6.5;
    const py = ux * 6.5;
    const tri = `${fmt(tx)},${fmt(ty)} ${fmt(bx + px)},${fmt(by + py)} ${fmt(bx - px)},${fmt(by - py)}`;
    arrow =
      `<g opacity="${front ? 1 : 0.6}" stroke-linecap="round" stroke-linejoin="round">` +
      `<line x1="${CX}" y1="${CY}" x2="${fmt(bx)}" y2="${fmt(by)}" stroke="#fff" stroke-width="7"/>` +
      `<polygon points="${tri}" fill="#fff" stroke="#fff" stroke-width="4"/>` +
      `<line x1="${CX}" y1="${CY}" x2="${fmt(bx)}" y2="${fmt(by)}" stroke="#0f172a" stroke-width="3.2"/>` +
      `<polygon points="${tri}" fill="#0f172a" stroke="#0f172a" stroke-width="1"/></g>`;
  }
  let glyph = "";
  if (showArrow && flat < 0.5 && Math.abs(vz) > 0.5) {
    glyph = front
      ? `<circle cx="${CX}" cy="${CY}" r="7" fill="none" stroke="#fff" stroke-width="2.4"/><circle cx="${CX}" cy="${CY}" r="2.6" fill="#fff"/>`
      : `<circle cx="${CX}" cy="${CY}" r="7" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M${CX - 3.5} ${CY - 3.5}L${CX + 3.5} ${CY + 3.5}M${CX + 3.5} ${CY - 3.5}L${CX - 3.5} ${CY + 3.5}" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/>`;
  }
  const gid = `mkg-${color.slice(1)}`;
  const defs = `<defs><radialGradient id="${gid}" cx="34%" cy="28%" r="78%"><stop offset="0" stop-color="${mixHex(color, "#ffffff", 0.55)}"/><stop offset="0.5" stop-color="${color}"/><stop offset="1" stop-color="${mixHex(color, "#0f172a", 0.38)}"/></radialGradient></defs>`;
  const sphere =
    `<ellipse cx="${CX}" cy="${CY + R + 4}" rx="${R * 0.82}" ry="3.4" fill="#0f172a" opacity="0.1"/>` +
    `<ellipse cx="${CX}" cy="${CY + R + 3.4}" rx="${R * 0.6}" ry="2.2" fill="#0f172a" opacity="0.1"/>` +
    `<circle cx="${CX}" cy="${CY}" r="${R + 2.4}" fill="#fff"/>` +
    `<circle cx="${CX}" cy="${CY}" r="${R}" fill="url(#${gid})"/>` +
    `<ellipse cx="${CX - 5.5}" cy="${CY - 7.5}" rx="5.5" ry="3.4" transform="rotate(-32 ${CX - 5.5} ${CY - 7.5})" fill="#fff" opacity="0.55"/>`;
  const text = name.length > 16 ? `${name.slice(0, 15)}…` : name;
  const pillW = Math.round(text.length * 6.3 + 18);
  const label =
    `<rect x="${CX - pillW / 2}" y="76" width="${pillW}" height="19" rx="9.5" fill="#0f172a" opacity="0.08"/>` +
    `<rect x="${CX - pillW / 2}" y="74.5" width="${pillW}" height="19" rx="9.5" fill="#fff" fill-opacity="0.97" stroke="#cfd6e0"/>` +
    `<text x="${CX}" y="87.6" text-anchor="middle" ${UI_FONT} font-size="11.5" font-weight="600" fill="#0f172a">${escapeXml(text)}</text>`;
  tile.innerHTML = defs + (front || !showArrow ? `${sphere}${arrow}${glyph}${label}` : `${arrow}${sphere}${glyph}${label}`);
}

function makeMarker(group, name, x, y, { box = false } = {}) {
  [...group.children].forEach((child) => child.remove());
  group.removeAttribute("transform");
  group.setAttribute("data-name", name);
  group.dataset.marker = "1";
  group.dataset.rot = "0";
  group.dataset.rx = "0";
  group.dataset.ry = "0";
  if (box) group.dataset.box = "1";
  group.dataset.sx = String(box ? 2.4 : MARKER_SCALE);
  group.dataset.sy = String(box ? 1.3 : MARKER_SCALE);
  group.dataset.cx = "50";
  group.dataset.cy = "50";
  group.dataset.tx = String(x - 50);
  group.dataset.ty = String(y - 50);
  group.dataset.fitted = "1";
  applyXform(group);
}

// Replace every drawn object with a sphere + facing arrow + name label; drop the rest of the sketch.
function markerize(root) {
  if (!root) return;
  const taken = [];
  for (const node of [...root.children]) {
    const tag = node.tagName.toLowerCase();
    if (tag === "defs" || tag === "style") continue;
    if (tag !== "g" || isSceneBackdrop(node)) {
      node.remove();
      continue;
    }
    if (node.dataset.marker) {
      applyXform(node);
      continue;
    }
    let x = PHOTO_W / 2;
    let y = PHOTO_H / 2;
    try {
      const box = groupInkBox(node);
      if (box.width || box.height) {
        const p = stampPoint(node, box.x + box.width / 2, box.y + box.height / 2);
        if (Number.isFinite(p.x) && Number.isFinite(p.y)) {
          x = p.x;
          y = p.y;
        }
      }
    } catch {
      /* no layout yet: fall back to the middle */
    }
    taken.push([node, x, y]);
  }
  for (const [node, x, y] of taken) makeMarker(node, markerName(node), x, y);
}

function iconTile(body) {
  const ns = "http://www.w3.org/2000/svg";
  const tile = document.createElementNS(ns, "svg");
  tile.setAttribute("width", "64");
  tile.setAttribute("height", "64");
  tile.setAttribute("viewBox", "0 0 64 64");
  tile.setAttribute("overflow", "visible");
  const raw = String(body || "");
  tile.innerHTML = /<svg[\s>]/i.test(raw) ? raw.replace(/^[\s\S]*?<svg[^>]*>/i, "").replace(/<\/svg>\s*$/i, "") : raw;
  return tile;
}

function fitIconTile(tile) {
  let box;
  try {
    box = tile.getBBox();
  } catch {
    return;
  }
  if (!box.width || !box.height) return;
  const pad = 2;
  const x = box.x - pad;
  const y = box.y - pad;
  const w = Math.max(10, box.width + pad * 2);
  const h = Math.max(10, box.height + pad * 2);
  tile.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
  tile.setAttribute("width", String(w));
  tile.setAttribute("height", String(h));
}

function fitStampTile(group) {
  const tile = [...group.children].find((el) => el.tagName && el.tagName.toLowerCase() === "svg");
  if (!tile) return;
  const prevW = Number(tile.getAttribute("width") || 64);
  const prevH = Number(tile.getAttribute("height") || 64);
  fitIconTile(tile);
  const w = Number(tile.getAttribute("width") || prevW);
  const h = Number(tile.getAttribute("height") || prevH);
  const cx = w / 2;
  const cy = h / 2;
  const oldCx = Number(group.dataset.cx);
  const oldCy = Number(group.dataset.cy);
  if (Number.isFinite(oldCx) && Number.isFinite(oldCy)) {
    group.dataset.tx = String(Number(group.dataset.tx || 0) + oldCx - cx);
    group.dataset.ty = String(Number(group.dataset.ty || 0) + oldCy - cy);
  }
  if (!group.dataset.fitted) {
    const boost = Math.max(prevW, prevH) / Math.max(w, h, 1);
    group.dataset.sx = String(Number(group.dataset.sx || 1.65) * boost);
    group.dataset.sy = String(Number(group.dataset.sy || 1.65) * boost);
    group.dataset.fitted = "1";
  }
  group.dataset.cx = String(cx);
  group.dataset.cy = String(cy);
  applyXform(group);
}

// Default size (in 100px tile units) and stacking for new layout boxes.
const BOX_SIZES = {
  "slide-title": [3.4, 0.82],
  "slide-text": [3.4, 0.9],
  "slide-outline": [3.4, 1.2],
  "slide-image": [2.1, 1.3],
  "slide-flow": [3.4, 1.1],
  "slide-chart": [2.1, 1.3],
  "slide-table": [3.4, 1.1],
  "ui-nav": [3.9, 0.56],
  "ui-tabbar": [3.9, 0.7],
  "ui-button": [3.4, 0.5],
  "ui-input": [3.4, 0.48],
  "ui-list": [3.6, 2.2],
  "ui-card": [3.4, 1.9],
};
const EDGE_BOXES = new Set(["ui-nav", "ui-tabbar"]);

// Preset PowerPoint layouts. Rects are percent of the canvas (x, y, w, h).
const LAYOUT_SWATCH = {
  "slide-title": "#3b82f6",
  "slide-text": "#94a3b8",
  "slide-outline": "#f59e0b",
  "slide-image": "#22c55e",
  "slide-flow": "#a855f7",
  "slide-chart": "#ef4444",
  "slide-table": "#06b6d4",
  "ui-nav": "#cbd5e1",
  "ui-tabbar": "#cbd5e1",
  "ui-button": "#3b82f6",
  "ui-input": "#e2e8f0",
  "ui-list": "#94a3b8",
  "ui-card": "#7dd3fc",
};

const SLIDE_LAYOUTS = [
  {
    id: "1",
    en: "Text + image",
    zh: "图文",
    boxes: [
      { id: "slide-title", x: 5, y: 4, w: 90, h: 12 },
      { id: "slide-text", x: 5, y: 18, w: 43, h: 48 },
      { id: "slide-image", x: 52, y: 18, w: 43, h: 48 },
      { id: "slide-chart", x: 5, y: 70, w: 90, h: 24 },
    ],
  },
  {
    id: "2",
    en: "Image focus",
    zh: "大图",
    boxes: [
      { id: "slide-title", x: 5, y: 4, w: 90, h: 12 },
      { id: "slide-image", x: 5, y: 18, w: 56, h: 74 },
      { id: "slide-text", x: 64, y: 18, w: 31, h: 74 },
    ],
  },
  {
    id: "3",
    en: "Stacked",
    zh: "上下",
    boxes: [
      { id: "slide-title", x: 5, y: 4, w: 90, h: 12 },
      { id: "slide-text", x: 5, y: 18, w: 90, h: 36 },
      { id: "slide-image", x: 5, y: 57, w: 90, h: 35 },
    ],
  },
  {
    id: "4",
    en: "Chart",
    zh: "图表",
    boxes: [
      { id: "slide-title", x: 5, y: 4, w: 90, h: 12 },
      { id: "slide-chart", x: 5, y: 18, w: 56, h: 74 },
      { id: "slide-text", x: 64, y: 18, w: 31, h: 74 },
    ],
  },
  {
    id: "5",
    en: "Text only",
    zh: "纯文字",
    boxes: [
      { id: "slide-title", x: 5, y: 4, w: 90, h: 12 },
      { id: "slide-text", x: 5, y: 18, w: 90, h: 74 },
    ],
  },
  {
    id: "6",
    en: "Title slide",
    zh: "封面",
    boxes: [
      { id: "slide-title", x: 12, y: 30, w: 76, h: 20 },
      { id: "slide-text", x: 22, y: 55, w: 56, h: 14 },
    ],
  },
  {
    id: "7",
    en: "Process",
    zh: "流程",
    boxes: [
      { id: "slide-title", x: 5, y: 4, w: 90, h: 12 },
      { id: "slide-flow", x: 5, y: 22, w: 90, h: 34 },
      { id: "slide-outline", x: 5, y: 60, w: 90, h: 32 },
    ],
  },
];

const PHONE_LAYOUTS = [
  {
    id: "p1",
    en: "Feed",
    zh: "信息流",
    boxes: [
      { id: "ui-nav", x: 0, y: 5, w: 100, h: 7 },
      { id: "ui-input", x: 5, y: 13.5, w: 90, h: 5.5 },
      { id: "ui-card", x: 5, y: 21, w: 90, h: 30 },
      { id: "ui-list", x: 5, y: 53, w: 90, h: 36 },
      { id: "ui-tabbar", x: 0, y: 91, w: 100, h: 9 },
    ],
  },
  {
    id: "p2",
    en: "Detail",
    zh: "详情",
    boxes: [
      { id: "ui-nav", x: 0, y: 5, w: 100, h: 7 },
      { id: "slide-image", x: 0, y: 12, w: 100, h: 33 },
      { id: "slide-title", x: 6, y: 47, w: 88, h: 9 },
      { id: "slide-text", x: 6, y: 58, w: 88, h: 21 },
      { id: "ui-button", x: 6, y: 83, w: 88, h: 6.5 },
    ],
  },
  {
    id: "p3",
    en: "Sign in",
    zh: "登录",
    boxes: [
      { id: "slide-title", x: 8, y: 15, w: 84, h: 10 },
      { id: "ui-input", x: 8, y: 33, w: 84, h: 6.5 },
      { id: "ui-input", x: 8, y: 42, w: 84, h: 6.5 },
      { id: "ui-button", x: 8, y: 53, w: 84, h: 6.5 },
      { id: "slide-text", x: 8, y: 65, w: 84, h: 10 },
    ],
  },
  {
    id: "p4",
    en: "Dashboard",
    zh: "仪表盘",
    boxes: [
      { id: "ui-nav", x: 0, y: 5, w: 100, h: 7 },
      { id: "slide-chart", x: 5, y: 14, w: 90, h: 26 },
      { id: "ui-card", x: 5, y: 42, w: 43.5, h: 21 },
      { id: "ui-card", x: 51.5, y: 42, w: 43.5, h: 21 },
      { id: "ui-list", x: 5, y: 65, w: 90, h: 24 },
      { id: "ui-tabbar", x: 0, y: 91, w: 100, h: 9 },
    ],
  },
  {
    id: "p5",
    en: "Gallery",
    zh: "相册",
    boxes: [
      { id: "ui-nav", x: 0, y: 5, w: 100, h: 7 },
      { id: "slide-image", x: 5, y: 14, w: 43.5, h: 24 },
      { id: "slide-image", x: 51.5, y: 14, w: 43.5, h: 24 },
      { id: "slide-image", x: 5, y: 40, w: 43.5, h: 24 },
      { id: "slide-image", x: 51.5, y: 40, w: 43.5, h: 24 },
      { id: "slide-image", x: 5, y: 66, w: 43.5, h: 23 },
      { id: "slide-image", x: 51.5, y: 66, w: 43.5, h: 23 },
      { id: "ui-tabbar", x: 0, y: 91, w: 100, h: 9 },
    ],
  },
];

const TABLET_LAYOUTS = [
  {
    id: "t1",
    en: "Split view",
    zh: "分栏",
    boxes: [
      { id: "ui-nav", x: 0, y: 2, w: 100, h: 5.5 },
      { id: "ui-list", x: 3, y: 10, w: 32, h: 87 },
      { id: "slide-title", x: 38, y: 10, w: 59, h: 7 },
      { id: "slide-image", x: 38, y: 19, w: 59, h: 40 },
      { id: "slide-text", x: 38, y: 61, w: 59, h: 25 },
      { id: "ui-button", x: 38, y: 89, w: 26, h: 4.5 },
    ],
  },
  {
    id: "t2",
    en: "Dashboard",
    zh: "仪表盘",
    boxes: [
      { id: "ui-nav", x: 0, y: 2, w: 100, h: 5.5 },
      { id: "slide-chart", x: 3, y: 10, w: 62, h: 36 },
      { id: "ui-card", x: 68, y: 10, w: 29, h: 36 },
      { id: "ui-card", x: 3, y: 49, w: 30, h: 22 },
      { id: "ui-card", x: 35, y: 49, w: 30, h: 22 },
      { id: "ui-card", x: 67, y: 49, w: 30, h: 22 },
      { id: "ui-list", x: 3, y: 74, w: 94, h: 16 },
      { id: "ui-tabbar", x: 0, y: 93, w: 100, h: 7 },
    ],
  },
  {
    id: "t3",
    en: "Article",
    zh: "文章",
    boxes: [
      { id: "ui-nav", x: 0, y: 2, w: 100, h: 5.5 },
      { id: "slide-image", x: 3, y: 10, w: 94, h: 36 },
      { id: "slide-title", x: 3, y: 49, w: 94, h: 7 },
      { id: "slide-text", x: 3, y: 58, w: 94, h: 30 },
      { id: "ui-button", x: 3, y: 91, w: 30, h: 4.5 },
    ],
  },
  {
    id: "t4",
    en: "Gallery",
    zh: "相册",
    boxes: [
      { id: "ui-nav", x: 0, y: 2, w: 100, h: 5.5 },
      ...[10, 37, 64].flatMap((y) =>
        [3, 35, 67].map((x) => ({ id: "slide-image", x, y, w: 30, h: 25 }))
      ),
      { id: "ui-tabbar", x: 0, y: 93, w: 100, h: 7 },
    ],
  },
  {
    id: "t5",
    en: "Form",
    zh: "表单",
    boxes: [
      { id: "slide-title", x: 12, y: 9, w: 76, h: 8 },
      { id: "ui-input", x: 12, y: 21, w: 76, h: 5 },
      { id: "ui-input", x: 12, y: 29, w: 76, h: 5 },
      { id: "ui-input", x: 12, y: 37, w: 76, h: 5 },
      { id: "ui-input", x: 12, y: 45, w: 76, h: 5 },
      { id: "slide-text", x: 12, y: 54, w: 76, h: 14 },
      { id: "ui-button", x: 12, y: 72, w: 76, h: 5 },
    ],
  },
];

function currentLayouts() {
  if (format === "phone") return PHONE_LAYOUTS;
  if (format === "tablet") return TABLET_LAYOUTS;
  return SLIDE_LAYOUTS;
}

function nextBoxSlot(svg, w, h, id = "") {
  const inset = format ? FORMATS[format].top : 0;
  if (id === "ui-nav") return { x: PHOTO_W / 2, y: inset + h / 2 };
  if (id === "ui-tabbar") return { x: PHOTO_W / 2, y: PHOTO_H - h / 2 };
  let bottom = 0;
  let floor = PHOTO_H;
  for (const group of svg.querySelectorAll("g[data-box]")) {
    const sy = scaleXY(group).sy * 100;
    const cy = Number(group.dataset.ty || 0) + 50;
    if (group.getAttribute("data-symbol") === "ui-tabbar") floor = Math.min(floor, cy - sy / 2);
    else bottom = Math.max(bottom, cy + sy / 2);
  }
  const gap = 10;
  let top = bottom ? bottom + gap : Math.max(14, inset + 10);
  if (top + h > floor - 8) top = Math.max(8, floor - 8 - h);
  return { x: PHOTO_W / 2, y: top + h / 2 };
}

function stampSymbol(id, { select = true, record = true, rect = null } = {}) {
  const def = SYMBOLS[id];
  if (!def) return null;
  hideResult();
  if (sheet.dataset.mode !== "work") setView("work");
  const svg = ensureSketchSvg();
  const count = svg.querySelectorAll(`[data-symbol="${id}"]`).length;
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  group.setAttribute("data-name", def.en);
  group.setAttribute("data-symbol", id);
  group.setAttribute("id", `sym-${id}-${count + 1}`);
  if (def.kind === "layout") {
    const base = BOX_SIZES[id] || [3.4, 1.2];
    const k = boxScale();
    const size = EDGE_BOXES.has(id)
      ? [PHOTO_W / 100, base[1] * k.h]
      : [Math.min(base[0] * k.w, (PHOTO_W - 28) / 100), base[1] * k.h];
    let cx;
    let cy;
    let sx = size[0];
    let sy = size[1];
    if (rect) {
      const w = (rect.w / 100) * PHOTO_W;
      const h = (rect.h / 100) * PHOTO_H;
      cx = (rect.x / 100) * PHOTO_W + w / 2;
      cy = (rect.y / 100) * PHOTO_H + h / 2;
      sx = w / 100;
      sy = h / 100;
    } else {
      activeLayout = "";
      const slot = nextBoxSlot(svg, size[0] * 100, size[1] * 100, id);
      cx = slot.x;
      cy = slot.y;
    }
    const firstObject = [...svg.children].find((node) => node.tagName.toLowerCase() === "g" && !node.dataset.box);
    svg.insertBefore(group, firstObject || null);
    makeMarker(group, def.en, cx, cy, { box: true });
    group.dataset.sx = String(sx);
    group.dataset.sy = String(sy);
    applyXform(group);
  } else {
    const slot = nextSlot(svg);
    svg.appendChild(group);
    makeMarker(group, def.en, slot.x, slot.y);
  }
  addHitTarget(group);
  svgMarkup = serializeSketch();
  bananaBtn.disabled = false;
  if (select) selectGroup(group);
  if (record) {
    if (!history.length) resetHistory();
    else commitSketch();
  }
  syncEditButtons();
  refreshLayoutsVisibility();
  return group;
}

function clearLayoutBoxes() {
  const svg = stage.querySelector("svg");
  if (!svg) return;
  for (const box of [...svg.querySelectorAll("g[data-box]")]) {
    if (box.dataset.hid) {
      svg.querySelectorAll(`g[data-host="${box.dataset.hid}"]`).forEach((node) => node.remove());
    }
    box.remove();
  }
  if (selected?.dataset.box || selected?.dataset.host) {
    selected = null;
    gizmo.hidden = true;
    syncDescInput();
  }
}

function applySlideLayout(layoutId) {
  hideResult();
  if (sheet.dataset.mode !== "work") setView("work");
  setLibOpen(false);
  const layout = currentLayouts().find((item) => item.id === layoutId);
  clearLayoutBoxes();
  activeLayout = layout ? layout.id : "";
  if (!layout) {
    if (!stage.querySelector("g[data-name], g[id]")) clearEmptyStage();
    else {
      svgMarkup = serializeSketch();
      bananaBtn.disabled = !svgMarkup;
      if (!history.length) resetHistory();
      else commitSketch();
    }
    renderLayouts();
    syncEditButtons();
    refreshLayoutsVisibility();
    setStatus(uiLang === "zh" ? "空白版面，可自行添加框。" : "Blank layout — add boxes yourself.");
    return;
  }
  ensureSketchSvg();
  let last = null;
  for (const box of layout.boxes) {
    last = stampSymbol(box.id, { select: false, record: false, rect: box });
  }
  if (last) selectGroup(last);
  svgMarkup = serializeSketch();
  bananaBtn.disabled = false;
  if (!history.length) resetHistory();
  else commitSketch();
  renderLayouts();
  syncEditButtons();
  refreshLayoutsVisibility();
  const layoutName = layout[uiLang] || layout.id;
  setStatus(uiLang === "zh" ? `已应用版面「${layoutName}」。` : `Applied layout “${layoutName}”.`);
}

function layoutPreviewHtml(boxes) {
  return boxes
    .map(
      (box) =>
        `<i style="left:${box.x}%;top:${box.y}%;width:${box.w}%;height:${box.h}%;background:${LAYOUT_SWATCH[box.id] || "#94a3b8"}"></i>`
    )
    .join("");
}

function renderLayouts() {
  if (!layoutsScroll) return;
  const cards = currentLayouts().map((layout) => {
    const name = DESKTOP ? layout[uiLang] || layout.id : layout.id;
    return (
      `<button type="button" class="layout-card${activeLayout === layout.id ? " on" : ""}" data-layout="${layout.id}" role="option" aria-selected="${activeLayout === layout.id}" aria-label="${escapeXml(layout[uiLang] || `Layout ${layout.id}`)}">` +
      `<span class="layout-preview">${layoutPreviewHtml(layout.boxes)}</span>` +
      `<span class="layout-n">${escapeXml(name)}</span>` +
      `</button>`
    );
  }).join("");
  const blank = DESKTOP ? `<span>${uiLang === "zh" ? "空白" : "Blank"}</span>` : "";
  layoutsScroll.innerHTML =
    cards +
    `<button type="button" class="layout-add" data-layout="" aria-label="Blank layout">+${blank}</button>`;
}

function setLayoutsOpen(on) {
  if (!layoutsEl) return;
  if (on) setLibOpen(false);
  const changed = layoutsEl.hidden === on;
  layoutsEl.hidden = !on;
  layoutsToggle?.classList.toggle("on", on);
  if (on) renderLayouts();
  if (changed) layoutArtboard();
}

function canvasElementCount() {
  const root = stage.querySelector("svg");
  if (!root) return 0;
  return root.querySelectorAll("g[data-marker]").length;
}

// Layout presets stay hidden until the canvas has at least one element.
function refreshLayoutsVisibility() {
  if (DESKTOP) {
    setLayoutsOpen(true);
    return;
  }
  if (sheet.dataset.mode !== "work") {
    setLayoutsOpen(false);
    return;
  }
  setLayoutsOpen(canvasElementCount() > 0);
}

function paintPrompt() {
  if (!promptMark) return;
  syncRejected(promptEl.value);
  promptMark.innerHTML = `${highlightPrompt(promptEl.value)}\n`;
  promptMark.scrollTop = promptEl.scrollTop;
}

function stampWord(id) {
  const symbol = SYMBOLS[id];
  if (!symbol) return "";
  return uiLang === "zh" ? symbol.zh : symbol.word || symbol.en.toLowerCase();
}

function insertSymbolWord(id) {
  const word = stampWord(id);
  if (!word) return;
  clearRejected(id);
  const start = promptEl.selectionStart ?? promptEl.value.length;
  const end = promptEl.selectionEnd ?? promptEl.value.length;
  const before = promptEl.value.slice(0, start);
  const after = promptEl.value.slice(end);
  const left = before && !/\s$/.test(before) ? " " : "";
  const right = after && !/^\s/.test(after) ? " " : "";
  promptEl.value = `${before}${left}${word}${right}${after}`;
  concept = promptEl.value.trim() || concept;
  paintPrompt();
  placeFromPrompt();
}

function stripSymbolFromPrompt(id) {
  const aliases = [...SYMBOLS[id].aliases].sort((a, b) => b.length - a.length);
  let next = promptEl.value;
  for (const alias of aliases) {
    const escaped = alias.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (/[\u4e00-\u9fff]/.test(alias)) {
      const at = next.lastIndexOf(alias);
      if (at >= 0) {
        next = `${next.slice(0, at)}${next.slice(at + alias.length)}`.replace(/\s{2,}/g, " ").trim();
        promptEl.value = next;
        concept = next || concept;
        paintPrompt();
        return;
      }
      continue;
    }
    const pattern = new RegExp(`(^|\\s)${escaped}(?=\\s|$)`, "i");
    if (pattern.test(next)) {
      next = next.replace(pattern, "$1").replace(/\s{2,}/g, " ").trim();
      promptEl.value = next;
      concept = next || concept;
      paintPrompt();
      return;
    }
  }
}

function clearEmptyStage() {
  const svg = stage.querySelector("svg");
  if (!svg) return;
  if (objectGroups(svg).length) return;
  selected = null;
  gizmo.hidden = true;
  svgMarkup = "";
  bananaBtn.disabled = true;
  history = [];
  historyIndex = -1;
  stage.innerHTML = `<p id="empty">${sourcePhoto ? copy().emptyNext : emptyHint()}</p>`;
  syncEditButtons();
  refreshLayoutsVisibility();
}

function placeFromPrompt() {
  if (!promptEl) return;
  tagExistingByName();
  syncRejected(promptEl.value);
  const wanted = Object.fromEntries(matchPrompt(promptEl.value).map((item) => [item.id, item.count]));
  const present = [...stage.querySelectorAll("g[data-symbol]:not([data-host])")].map((node) => node.getAttribute("data-symbol"));
  const ids = [...new Set([...Object.keys(wanted), ...present])];
  // Keep the typed prompt in the text box while drafting (don't jump into the new item's empty note).
  const drafting = document.activeElement === descEl && !selected?.dataset.marker;
  let changed = 0;
  let last = null;
  for (const id of ids) {
    const need = wanted[id] || 0;
    const nodes = [...stage.querySelectorAll(`g[data-symbol="${id}"]:not([data-host])`)];
    while (nodes.length > need) {
      const gone = nodes.pop();
      if (selected === gone) {
        selected = null;
        gizmo.hidden = true;
      }
      gone.remove();
      changed += 1;
    }
    while (nodes.length < need) {
      if (isRejected(id)) break;
      last = stampSymbol(id, { select: false, record: false });
      nodes.push(last);
      changed += 1;
    }
  }
  if (!changed) return;
  // Never auto-select new stamps — the user should keep typing uninterrupted.
  syncDescInput();
  if (document.activeElement === descEl || document.activeElement === promptEl || drafting) {
    try {
      (document.activeElement === promptEl ? promptEl : descEl)?.focus({ preventScroll: true });
    } catch {
      descEl?.focus();
    }
  }
  if (!stage.querySelector("g[data-name], g[id]")) {
    clearEmptyStage();
    setStatus(uiLang === "zh" ? "已按提示词更新符号。" : "Symbols follow the prompt.");
    return;
  }
  svgMarkup = serializeSketch();
  bananaBtn.disabled = !svgMarkup;
  if (!history.length) resetHistory();
  else commitSketch();
  syncEditButtons();
  refreshLayoutsVisibility();
  setStatus(uiLang === "zh" ? "已按提示词更新符号。" : "Symbols follow the prompt.");
}

function renderLibrary() {
  if (!libCats || !libGrid) return;
  const zh = uiLang === "zh";
  libCats.innerHTML = CATEGORIES.map(
    (cat) => `<button type="button" class="${cat.id === libCat ? "on" : ""}" data-cat="${cat.id}">${zh ? cat.zh : cat.en}</button>`
  ).join("");
  const ids = CATEGORIES.find((cat) => cat.id === libCat)?.ids || [];
  libGrid.innerHTML = ids
    .map((id) => {
      const symbol = SYMBOLS[id];
      return `<button type="button" class="lib-item" data-symbol="${id}" aria-label="${symbol.en}"><svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">${symbol.body}</svg><span>${zh ? symbol.zh : symbol.en}</span></button>`;
    })
    .join("");
}

function setLibOpen(on) {
  if (!libEl) return;
  if (on && !DESKTOP && layoutsEl && !layoutsEl.hidden) {
    layoutsEl.hidden = true;
    layoutsToggle?.classList.remove("on");
  }
  libEl.hidden = !on;
  libToggle?.classList.toggle("on", on);
  if (on) renderLibrary();
}

function setMicListening(on) {
  micListening = on;
  const active = micTarget === "box" ? boxMicBtn : micBtn;
  const idle = micTarget === "box" ? micBtn : boxMicBtn;
  active?.classList.toggle("on", on);
  active?.setAttribute("aria-pressed", on ? "true" : "false");
  idle?.classList.remove("on");
  idle?.setAttribute("aria-pressed", "false");
}

function stopMic() {
  try {
    speechRec?.stop();
  } catch {
    /* already stopped */
  }
  speechRec = null;
  setMicListening(false);
}

function applyMicText(transcript) {
  const text = String(transcript || "").trim();
  if (!text) return;
  if (micTarget === "box" && selected?.dataset.marker) {
    const prev = (selected.getAttribute("data-desc") || "").trim();
    const next = prev ? `${prev} ${text}` : text;
    writeIntoSelected(next, { replace: true });
    if (boxTypeEl) boxTypeEl.value = next;
    commitSketch();
    setStatus(uiLang === "zh" ? "已写入框内。" : "Added inside the box.");
    return;
  }
  if (!descEl) return;
  const prev = (descEl.value || "").trim();
  descEl.value = prev ? `${prev} ${text}` : text;
  descEl.dispatchEvent(new Event("input", { bubbles: true }));
  descEl.dispatchEvent(new Event("change", { bubbles: true }));
  setStatus(uiLang === "zh" ? "已写入生成提示。" : "Added to the AI prompt.");
}

function toggleMic(target = "ai") {
  if (micListening && micTarget === target) {
    stopMic();
    return;
  }
  if (micListening) stopMic();
  micTarget = target === "box" ? "box" : "ai";
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Recognition) {
    setStatus(uiLang === "zh" ? "此浏览器不支持语音输入。" : "Voice input is not supported in this browser.", true);
    return;
  }
  const recognition = new Recognition();
  recognition.lang = uiLang === "zh" ? "zh-CN" : "en-US";
  recognition.interimResults = false;
  recognition.continuous = false;
  recognition.onresult = (event) => {
    const said = event.results?.[0]?.[0]?.transcript || "";
    applyMicText(said);
  };
  recognition.onerror = () => {
    setMicListening(false);
    speechRec = null;
    setStatus(uiLang === "zh" ? "没听清，请再试一次。" : "Could not hear that — try again.", true);
  };
  recognition.onend = () => {
    setMicListening(false);
    speechRec = null;
  };
  speechRec = recognition;
  setMicListening(true);
  setStatus(uiLang === "zh" ? "正在听…" : "Listening…");
  try {
    recognition.start();
  } catch {
    stopMic();
    setStatus(uiLang === "zh" ? "无法启动麦克风。" : "Could not start the microphone.", true);
  }
}

function groupToIcon(group) {
  const clone = group.cloneNode(true);
  clone.querySelectorAll(".hit").forEach((node) => node.remove());
  clone.classList.remove("selected");
  let box = { x: 0, y: 0, width: 64, height: 64 };
  try {
    box = contentBox(group);
  } catch {
    /* overlay may not have a layout box yet */
  }
  if (!box.width && !box.height) {
    box = { x: 0, y: 0, width: 64, height: 64 };
  }
  const inner = clone.innerHTML;
  if (!inner) return "";
  const size = Math.max(box.width, box.height, 8);
  const scale = 52 / size;
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  return `<g transform="translate(${32 - cx * scale} ${32 - cy * scale}) scale(${scale})">${inner}</g>`;
}

function groupLabel(group) {
  return `${group.getAttribute("data-name") || ""} ${group.id || ""}`.toLowerCase().replace(/^obj[-_]/, "");
}

function harvestGenerated() {
  const root = stage.querySelector("svg");
  if (!root) return 0;
  const groups = topLevelGroups(root).filter((group) => !isSceneBackdrop(group));
  const pending = unknownWords(promptEl.value);
  const saved = [];

  function saveGroup(group, name) {
    const label = String(name || groupLabel(group).replace(/[-_]+/g, " ")).trim() || "symbol";
    const body = groupToIcon(group);
    if (!body) return null;
    const aliases = [...new Set(label.toLowerCase().split(/[\s/_-]+/).filter(Boolean))];
    const def = addCustomSymbol({
      id: symbolSlug(label),
      en: label,
      aliases,
      body,
    });
    group.setAttribute("data-symbol", def.id);
    group.setAttribute("data-name", def.en);
    saved.push(def);
    clearRejected(def.id);
    return def;
  }

  for (const word of pending) {
    const group = groups.find((item) => !item.getAttribute("data-symbol") && groupLabel(item).includes(word));
    if (group) saveGroup(group, word);
  }
  for (const group of groups) {
    if (group.getAttribute("data-symbol")) continue;
    const raw = groupLabel(group).replace(/[-_]+/g, " ").trim();
    if (!raw || /^object\d*$/i.test(raw) || /^g\d+$/i.test(raw)) {
      const word = pending.find((item) => !SYMBOLS[symbolSlug(item)]?.custom && !groups.some((g) => g.getAttribute("data-symbol") === symbolSlug(item)));
      if (word) saveGroup(group, word);
      continue;
    }
    saveGroup(group, raw);
  }
  if (!saved.length) return 0;
  renderLibrary();
  paintPrompt();
  fetch("/api/sd/library", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ symbols: saved }),
  }).catch(() => {});
  return saved.length;
}

function tagExistingByName() {
  const root = stage.querySelector("svg");
  if (!root) return;
  const words = unknownWords(promptEl.value);
  const groups = topLevelGroups(root).filter((group) => !group.getAttribute("data-symbol") && !isSceneBackdrop(group));
  if (!groups.length) return;
  let tagged = 0;
  for (const group of groups) {
    const label = groupLabel(group);
    const word = words.find((item) => item.length >= 2 && (label === item || label.split(/[\s/_-]+/).includes(item) || label.includes(item)));
    if (!word && !SYMBOLS[symbolSlug(label)]) continue;
    const body = groupToIcon(group);
    if (!body) continue;
    const name = word || label.replace(/[-_]+/g, " ").trim();
    const def = addCustomSymbol({
      id: symbolSlug(name),
      en: name,
      aliases: name.toLowerCase().split(/[\s/_-]+/),
      body,
    });
    group.setAttribute("data-symbol", def.id);
    group.setAttribute("data-name", def.en);
    clearRejected(def.id);
    tagged += 1;
  }
  if (tagged) {
    renderLibrary();
    paintPrompt();
  }
}

function showSketch(svg) {
  const stamps = captureStamps();
  applySketch(svg, { reset: true, art: true });
  const root = stage.querySelector("svg");
  if (root && stamps.length) {
    for (const stamp of stamps) root.appendChild(stamp);
  }
  const added = harvestGenerated();
  tagExistingByName();
  if (root) {
    markerize(root);
    bindObjects(root);
    svgMarkup = serializeSketch();
    resetHistory();
    bananaBtn.disabled = false;
  }
  paintPrompt();
  barSub.textContent = mode === "edit" ? "Move, resize, rotate" : "Sketch ready";
  setStatus(
    added
      ? uiLang === "zh"
        ? `已保存 ${added} 个符号到库。`
        : `Saved ${added} symbol${added === 1 ? "" : "s"} to the library.`
      : mode === "edit"
        ? "Move, resize, or rotate, then Banana."
        : "Move, resize, or rotate, then Nano Banana."
  );
}

function showPhoto(url) {
  photoOut.src = url;
  photoOut.hidden = false;
  gizmo.hidden = true;
  editBar.hidden = true;
  barSub.textContent = "Photograph";
  bananaBtn.disabled = !svgMarkup;
}

function renderThumbs() {
  const items = scenes
    .map((scene) => {
      const src = scene.photo || scene.source || scene.sketch;
      if (!src) return "";
      const on = scene.concept === concept ? " active" : "";
      return `<div class="thumb-wrap"><button type="button" class="thumb${on}" data-id="${scene.id}" aria-label="${scene.concept}"><img src="${src}?v=${scene.updated || 1}" alt="" /></button><button type="button" class="thumb-del" data-id="${scene.id}" aria-label="Remove ${scene.concept}">×</button></div>`;
    })
    .join("");
  thumbs.innerHTML = `<button type="button" class="thumb blank" data-id="blank" aria-label="Empty">Empty</button>${items}<button type="button" class="add" id="load" aria-label="Add a photo">+</button>`;
}

async function refreshScenes() {
  const response = await fetch("/api/sd/scenes");
  const body = await response.json().catch(() => ({}));
  scenes = body.scenes || [];
  renderThumbs();
}

async function saveCurrent(image) {
  const hasBoxes = Boolean(stage.querySelector("g[data-box]"));
  const name = concept || (hasBoxes ? "Slide layout" : "");
  if (!name || (!svgMarkup && !sourcePhoto)) return;
  await fetch("/api/sd/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      concept: name,
      layout: slideLayout(),
      svg: serializeSketch(),
      image,
      source: sourcePhoto.startsWith("data:") ? sourcePhoto : undefined,
    }),
  });
  await refreshScenes();
}

function wrapDeg(value) {
  return ((Number(value) + 180) % 360 + 360) % 360 - 180;
}

function turn3d(v, rot, rx, ry) {
  const a = (ry * Math.PI) / 180;
  const b = (-rx * Math.PI) / 180;
  const c = (rot * Math.PI) / 180;
  const x1 = v[0] * Math.cos(a) + v[2] * Math.sin(a);
  const z1 = -v[0] * Math.sin(a) + v[2] * Math.cos(a);
  const y2 = v[1] * Math.cos(b) - z1 * Math.sin(b);
  const z2 = v[1] * Math.sin(b) + z1 * Math.cos(b);
  return [x1 * Math.cos(c) - y2 * Math.sin(c), x1 * Math.sin(c) + y2 * Math.cos(c), z2];
}

function pitchView(rx) {
  const x = wrapDeg(rx);
  const a = Math.abs(x);
  if (a < 12) return "level camera, not from above or below";
  if (x > 0) return `seen from above (pitch ${Math.round(a)}°) — top of the object is visible`;
  return `seen from below (pitch ${Math.round(a)}°) — underside is visible`;
}

function planeSpin(rot) {
  const r = wrapDeg(rot);
  const a = Math.abs(r);
  if (a < 8) return "upright in the picture plane";
  const way = r > 0 ? "clockwise" : "counterclockwise";
  if (a < 50) return `leaning ${way} ${Math.round(a)}°`;
  if (a < 130) {
    const top = r > 0 ? "right" : "left";
    return `on its side, spun ${way} ${Math.round(a)}° so the original top points toward the ${top} of the frame`;
  }
  return `upside down (${way} ${Math.round(a)}°) — keep it inverted, do not flip it back upright`;
}

function groupInkBox(group) {
  const hit = group.querySelector(".hit");
  if (hit) hit.setAttribute("display", "none");
  let box;
  try {
    box = group.getBBox();
  } catch {
    box = { x: 0, y: 0, width: 0, height: 0 };
  }
  if (hit) hit.removeAttribute("display");
  return box;
}

const DRAWN_FACING = {
  dog: [-1, 0, 0],
  fish: [-1, 0, 0],
  horse: [-1, 0, 0],
  rabbit: [-1, 0, 0],
  whale: [-1, 0, 0],
  bird: [1, 0, 0],
  plane: [1, 0, 0],
  car: [-1, 0, 0],
  bus: [1, 0, 0],
  bike: [1, 0, 0],
  boat: [1, 0, 0],
  cat: [0, 0, 1],
  person: [0, 0, 1],
  man: [0, 0, 1],
  woman: [0, 0, 1],
  child: [0, 0, 1],
};

function compassWord(deg) {
  const dirs = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

function stampRecords() {
  const root = stage.querySelector("svg");
  if (!root) return [];
  const w = root.viewBox?.baseVal?.width || PHOTO_W;
  const h = root.viewBox?.baseVal?.height || PHOTO_H;
  return topLevelGroups(root)
    .filter((group) => !isSceneBackdrop(group) && !isBackdrop(group))
    .map((group, index) => {
      const isBox = Boolean(group.dataset.box);
      const marker = Boolean(group.dataset.marker) && !isBox;
      const box = groupInkBox(group);
      const rot = wrapDeg(group.dataset.rot || 0);
      const ry = wrapDeg(group.dataset.ry || 0);
      const rx = wrapDeg(group.dataset.rx || 0);
      const id = group.getAttribute("data-symbol") || symbolSlug(group.getAttribute("data-name") || "");
      const name = group.getAttribute("data-name") || group.id || "object";
      const drawn = marker ? [1, 0, 0] : DRAWN_FACING[id];
      let cx = (box.x + box.width / 2) / w;
      let cy = (box.y + box.height / 2) / h;
      if (marker || isBox) {
        try {
          const p = stampPoint(group, 50, isBox ? 50 : 42);
          cx = p.x / w;
          cy = p.y / h;
        } catch {
          /* keep the box centre */
        }
      }
      return {
        n: index + 1,
        name,
        id,
        marker,
        isBox,
        desc: isBox ? descParts(group.getAttribute("data-desc") || "").text : group.getAttribute("data-desc") || "",
        type: id.replace(/^slide-/, ""),
        arrow: Boolean(group.dataset.arrow),
        size: scaleXY(group).sx / MARKER_SCALE,
        x: cx,
        y: cy,
        wp: isBox ? (100 * scaleXY(group).sx) / w : box.width / w,
        hp: isBox ? (100 * scaleXY(group).sy) / h : box.height / h,
        rot,
        ry,
        rx,
        flipped: Math.cos((ry * Math.PI) / 180) < 0,
        face: drawn ? turn3d(drawn, rot, rx, ry) : null,
      };
    });
}

function markerFacing(item) {
  const [fx, fy, fz] = item.face;
  if (Math.hypot(fx, fy) < 0.5 && Math.abs(fz) > 0.5) {
    return fz > 0 ? "facing straight at the camera" : "facing straight away from the camera, we see its back";
  }
  const h = fx > 0.38 ? "right" : fx < -0.38 ? "left" : "";
  const v = fy > 0.38 ? "toward the camera" : fy < -0.38 ? "away from the camera, into the scene" : "";
  let line;
  if (h && v) line = `facing ${v} and to the ${h} of the frame, a three-quarter view`;
  else if (h) line = `facing the ${h} edge of the frame, in side profile`;
  else line = `facing ${v}`;
  if (fz > 0.35) line += ", turned partly toward the camera";
  else if (fz < -0.35) line += ", turned partly away from the camera";
  return line;
}

function sizeWord(item) {
  if (!item.marker) return "";
  if (item.size > 1.4) return ", drawn large so it is close to the camera";
  if (item.size < 0.65) return ", drawn small so it is far from the camera";
  return "";
}

function facingLine(item) {
  if (item.marker) return item.arrow && item.face ? markerFacing(item) : "";
  const bits = [];
  if (item.face) {
    const [fx, fy, fz] = item.face;
    const flat = Math.hypot(fx, fy);
    if (fz > 0.92) bits.push("facing the camera");
    else if (fz < -0.92) bits.push("facing away from the camera, we see its back");
    else {
      bits.push(`its head points to the ${compassWord((Math.atan2(fy, fx) * 180) / Math.PI)} of the frame`);
      if (fz > 0.35 && flat > 0.2) bits.push("angled partly toward the camera");
      if (fz < -0.35 && flat > 0.2) bits.push("angled partly away from the camera");
    }
  } else if (item.flipped) {
    bits.push("drawn mirrored — keep that left-right facing exactly as in the sketch");
  } else {
    bits.push("keep the left-right facing exactly as drawn");
  }
  const spin = Math.abs(item.rot);
  if (spin > 130) bits.push("upside down");
  else if (spin > 50) bits.push("lying on its side");
  if (Math.abs(item.rx) > 12) bits.push(pitchView(item.rx));
  return bits.join(", ");
}

// Boxes hold elements (a phone, a dog…): an object whose centre sits inside a box belongs to it.
function ownerBox(item, boxes) {
  const hits = boxes.filter(
    (box) => Math.abs(item.x - box.x) <= box.wp / 2 && Math.abs(item.y - box.y) <= box.hp / 2
  );
  hits.sort((a, b) => a.wp * a.hp - b.wp * b.hp);
  return hits[0] || null;
}

function inBoxPoint(item, box) {
  return {
    x: Math.round(Math.min(1, Math.max(0, (item.x - box.x) / box.wp + 0.5)) * 100),
    y: Math.round(Math.min(1, Math.max(0, (item.y - box.y) / box.hp + 0.5)) * 100),
  };
}

function layoutNotes() {
  const all = stampRecords();
  if (!all.length) return "";
  const boxes = all.filter((item) => item.isBox);
  const objects = all.filter((item) => !item.isBox);
  const inside = new Map();
  for (const item of objects) {
    const owner = ownerBox(item, boxes);
    if (owner) inside.set(owner, [...(inside.get(owner) || []), item]);
  }
  const items = objects.filter((item) => !boxes.some((box) => (inside.get(box) || []).includes(item)));
  const counts = {};
  for (const item of items) counts[item.name] = (counts[item.name] || 0) + 1;
  const tally = Object.entries(counts)
    .map(([name, n]) => `${n} ${name}`)
    .join(", ");
  const rows = items.map((item) => {
    const x = Math.round(item.x * 100);
    const y = Math.round(item.y * 100);
    const w = Math.round(item.wp * 100);
    const h = Math.round(item.hp * 100);
    if (item.marker) {
      const facing = facingLine(item);
      const note = item.desc ? `, note: ${item.desc}` : "";
      return `The ${item.name} marker is ${x} percent from the left and ${y} percent from the top${sizeWord(item)}${facing ? `, ${facing}` : ""}${note}`;
    }
    return `The ${item.name} sits ${x} percent from the left and ${y} percent from the top, about ${w} by ${h} percent of the frame, ${facingLine(item)}`;
  });
  const rel = [];
  for (let i = 0; i < items.length; i += 1) {
    for (let j = i + 1; j < items.length; j += 1) {
      const a = items[i];
      const b = items[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      if (Math.hypot(dx, dy) < 0.08) continue;
      const horiz = Math.abs(dx) > 0.08 ? (dx < 0 ? "left of" : "right of") : "";
      const vert = Math.abs(dy) > 0.08 ? (dy < 0 ? "above" : "below") : "";
      const where = [vert, horiz].filter(Boolean).join(" and ");
      if (where) rel.push(`the ${a.name} is ${where} the ${b.name}`);
    }
  }
  const boxRows = boxes.map((item) => {
    const left = Math.max(0, Math.round((item.x - item.wp / 2) * 100));
    const top = Math.max(0, Math.round((item.y - item.hp / 2) * 100));
    const width = Math.round(item.wp * 100);
    const height = Math.round(item.hp * 100);
    const what = item.desc ? `, text: ${item.desc}` : "";
    const kids = (inside.get(item) || []).map((kid) => {
      const at = inBoxPoint(kid, item);
      const facing = facingLine(kid);
      const note = kid.desc ? `, note: ${kid.desc}` : "";
      return `the ${kid.name} is ${at.x} percent across and ${at.y} percent down inside the box${sizeWord(kid)}${facing ? `, ${facing}` : ""}${note}`;
    });
    const elements = kids.length ? `. Elements inside this ${item.type} box: ${kids.join("; ")}` : "";
    return `A ${item.type} box starts ${left} percent from the left and ${top} percent from the top, ${width} percent wide and ${height} percent tall${what}${elements}`;
  });
  return [
    items.length ? `Keep ${tally} in these places:` : "",
    rows.length ? rows.join(". ") + "." : "",
    rel.length ? rel.join(". ") + "." : "",
    boxRows.length ? `Layout boxes: ${boxRows.join(". ")}.` : "",
  ]
    .filter(Boolean)
    .join(" ");
}

// Structured layout for later generation (for example by an MCP tool). Percentages are of the canvas.
function slideLayout() {
  const root = stage.querySelector("svg");
  if (!root) return null;
  const records = stampRecords().filter((item) => item.marker || item.isBox);
  const boxes = records.filter((item) => item.isBox);
  const pct = (v) => Math.round(v * 1000) / 10;
  const objectEntry = (item, box) => {
    const out = { kind: "object", type: "object", label: item.name, description: item.desc || "" };
    if (box) {
      const at = inBoxPoint(item, box);
      out.x = at.x;
      out.y = at.y;
    } else {
      out.x = pct(item.x);
      out.y = pct(item.y);
    }
    const facing = facingLine(item);
    if (facing) out.facing = facing;
    return out;
  };
  const items = [];
  const entryFor = new Map();
  for (const item of records) {
    if (item.isBox) {
      const entry = {
        kind: "box",
        type: item.type,
        label: item.name,
        description: item.desc || "",
        left: pct(Math.max(0, item.x - item.wp / 2)),
        top: pct(Math.max(0, item.y - item.hp / 2)),
        width: pct(item.wp),
        height: pct(item.hp),
        elements: [],
      };
      entryFor.set(item, entry);
      items.push(entry);
    }
  }
  for (const item of records.filter((entry) => !entry.isBox)) {
    const owner = ownerBox(item, boxes);
    if (owner) {
      entryFor.get(owner).elements.push(objectEntry(item, owner));
    } else {
      items.push(objectEntry(item, null));
    }
  }
  items.sort((a, b) => (a.top ?? a.y) - (b.top ?? b.y) || (a.left ?? a.x) - (b.left ?? b.x));
  return {
    version: 1,
    canvas: { width: root.viewBox?.baseVal?.width || PHOTO_W, height: root.viewBox?.baseVal?.height || PHOTO_H },
    units: "percent of canvas; elements inside a box use percent of that box",
    items,
  };
}
window.sdSlideLayout = slideLayout;

function poseNotes() {
  const items = stampRecords();
  if (!items.length) return "";
  return items
    .filter((item) => !item.isBox)
    .map((item) => [item, facingLine(item)])
    .filter(([, line]) => line)
    .map(([item, line]) => `The ${item.name} is ${line}.`)
    .join(" ");
}

function stampPoint(group, x, y) {
  const svg = group.ownerSVGElement;
  const point = svg.createSVGPoint();
  point.x = x;
  point.y = y;
  const screen = point.matrixTransform(group.getScreenCTM());
  return screen.matrixTransform(svg.getScreenCTM().inverse());
}

async function svgToPng(svg, { clear = true } = {}) {
  const live = stage.querySelector("svg");
  let markup = wrapSvg(svg);
  if (live) {
    const clone = live.cloneNode(true);
    clone.querySelectorAll(".hit").forEach((node) => node.remove());
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(PHOTO_W));
    clone.setAttribute("height", String(PHOTO_H));
    if (!clone.getAttribute("viewBox")) clone.setAttribute("viewBox", `0 0 ${PHOTO_W} ${PHOTO_H}`);
    markup = new XMLSerializer().serializeToString(clone);
  }
  const blob = new Blob([markup], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = PHOTO_W * 2;
    canvas.height = PHOTO_H * 2;
    const ctx = canvas.getContext("2d");
    if (clear) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/png");
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function compositeEdit() {
  const canvas = document.createElement("canvas");
  canvas.width = PHOTO_W * 2;
  canvas.height = PHOTO_H * 2;
  const ctx = canvas.getContext("2d");
  if (sourcePhoto) {
    const photo = new Image();
    photo.src = sourcePhoto;
    await photo.decode();
    const scale = Math.max(canvas.width / photo.naturalWidth, canvas.height / photo.naturalHeight);
    const w = photo.naturalWidth * scale;
    const h = photo.naturalHeight * scale;
    ctx.drawImage(photo, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  }
  const overlay = await svgToPng(serializeSketch(), { clear: false });
  const mark = new Image();
  mark.src = overlay;
  await mark.decode();
  ctx.drawImage(mark, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/png");
}

function dataPayload(dataUrl) {
  return {
    image: String(dataUrl).replace(/^data:[^;]+;base64,/, ""),
    mime: String(dataUrl).match(/^data:([^;]+);/)?.[1] || "image/png",
  };
}

function publicSceneUrl(src) {
  if (!src) return "";
  let path = String(src).split("?")[0];
  if (path.startsWith("http://") || path.startsWith("https://")) {
    try {
      path = new URL(path).pathname;
    } catch {
      return "";
    }
  }
  return path.startsWith("/sd-scenes/") ? path : "";
}

async function compactPhoto(src) {
  const image = new Image();
  image.src = src;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = PHOTO_W;
  canvas.height = PHOTO_H;
  const ctx = canvas.getContext("2d");
  const scale = Math.max(canvas.width / image.naturalWidth, canvas.height / image.naturalHeight);
  const w = image.naturalWidth * scale;
  const h = image.naturalHeight * scale;
  ctx.drawImage(image, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  return dataPayload(canvas.toDataURL("image/jpeg", 0.72));
}

async function imagePayload(src) {
  if (!src) throw new Error("Add a photo first.");
  if (src.startsWith("data:")) return dataPayload(src);
  const response = await fetch(src);
  if (!response.ok) throw new Error("Could not read the photo.");
  const blob = await response.blob();
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read the photo."));
    reader.readAsDataURL(blob);
  });
  return dataPayload(dataUrl);
}

async function coverFile(file) {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = PHOTO_W * 2;
    canvas.height = PHOTO_H * 2;
    const ctx = canvas.getContext("2d");
    const scale = Math.max(canvas.width / image.naturalWidth, canvas.height / image.naturalHeight);
    const w = image.naturalWidth * scale;
    const h = image.naturalHeight * scale;
    ctx.drawImage(image, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
    return canvas.toDataURL("image/jpeg", 0.9);
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function runSketch() {
  const onPhoto = Boolean(sourcePhoto);
  concept = promptEl.value.trim() || concept || (onPhoto ? "Photo edit" : "");
  placeFromPrompt();
  const rest = leftoverPrompt(promptEl.value);
  const hasStamps = Boolean(stage.querySelector("g[data-symbol]"));
  if (!concept && !onPhoto && !hasStamps) {
    setStatus(copy().describeFirst, true);
    return;
  }
  if (!rest && hasStamps) {
    mode = onPhoto ? "edit" : "sketch";
    setStatus(uiLang === "zh" ? "符号已在画面上，无需重新生成。" : "Library symbols are already on the canvas.");
    bananaBtn.disabled = false;
    return;
  }
  mode = onPhoto ? "edit" : "sketch";
  setBusy(true, onPhoto ? "Marking" : "Sketching");
  setStatus(onPhoto ? copy().drawing : copy().laying);
  try {
    const placed = [...stage.querySelectorAll("g[data-symbol]")].map((node) => node.getAttribute("data-name")).filter(Boolean);
    const bodyIn = {
      concept: rest || concept,
      keep: placed,
      force: true,
    };
    if (onPhoto) {
      const packed = await compactPhoto(sourcePhoto);
      bodyIn.image = packed.image;
      bodyIn.mime = packed.mime;
    }
    const response = await fetch(onPhoto ? "/api/sd/overlay" : "/api/sd/sketch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyIn),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || "Sketch failed");
    showSketch(body.svg);
    await refreshScenes();
  } catch (error) {
    setStatus(error.message || "Sketch failed", true);
  } finally {
    setBusy(false);
  }
}

async function runBanana() {
  if (!svgMarkup) return;
  const slide = Boolean(stage.querySelector("g[data-box]"));
  const topic = slide ? leftoverPrompt(promptEl.value) : "";
  concept = slide ? topic || "Presentation slide" : promptEl.value.trim() || concept;
  const edit = slide ? concept : promptEl.value.trim();
  setBusy(true, "Nano Banana");
  setStatus("Making the photograph…");
  barSub.textContent = "Nano Banana";
  try {
    const pose = poseNotes();
    const layout = layoutNotes();
    const payload = {
      concept,
      prompt: edit,
      pose,
      layout,
      slide,
      svg: serializeSketch(),
      mode,
      force: true,
    };
    if (mode === "edit" && sourcePhoto) {
      const original = await imagePayload(sourcePhoto);
      const overlay = dataPayload(await compositeEdit());
      payload.image = original.image;
      payload.mime = original.mime;
      payload.overlay = overlay.image;
      payload.overlayMime = overlay.mime;
    } else {
      const dataUrl = await svgToPng(serializeSketch());
      const packed = dataPayload(dataUrl);
      payload.image = packed.image;
      payload.mime = packed.mime;
    }
    const response = await fetch("/api/sd/banana", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || "Nano Banana failed");
    showPhoto(body.image);
    setStatus(copy().panelFrom);
    await refreshScenes();
  } catch (error) {
    setStatus(error.message || "Nano Banana failed", true);
    barSub.textContent = mode === "edit" ? "Move, resize, rotate" : "Sketch ready";
  } finally {
    setBusy(false);
  }
}

function openBlank() {
  mode = "sketch";
  concept = "";
  promptEl.value = "";
  clearRejected();
  promptEl.placeholder = copy().placeholder;
  paintPrompt();
  setUnderlay("");
  hideResult();
  svgMarkup = "";
  history = [];
  historyIndex = -1;
  selected = null;
  bananaBtn.disabled = true;
  stage.innerHTML = `<p id="empty">${emptyHint()}</p>`;
  resetCanvasView();
  setView("work");
  syncDescInput();
  barSub.textContent = "";
}

async function openScene(scene) {
  clearRejected();
  promptEl.value = scene.concept || "";
  paintPrompt();
  concept = scene.concept || "";
  const photoUrl = scene.photo || scene.source;
  mode = photoUrl ? "edit" : "sketch";
  promptEl.placeholder = photoUrl ? copy().placeholderNext : copy().placeholder;
  setUnderlay(photoUrl || "");
  hideResult();
  renderThumbs();
  setView("work");
  svgMarkup = "";
  history = [];
  historyIndex = -1;
  selected = null;
  bananaBtn.disabled = true;
  if (photoUrl) {
    stage.innerHTML = `<p id="empty">${copy().emptyNext}</p>`;
    syncEditButtons();
    barSub.textContent = "";
    return;
  }
  if (scene.sketch) {
    const svg = await fetch(`${scene.sketch}?v=${scene.updated || 1}`).then((response) => response.text());
    showSketch(svg);
    barSub.textContent = "";
    return;
  }
  stage.innerHTML = `<p id="empty">${emptyHint()}</p>`;
  syncEditButtons();
  barSub.textContent = "";
}

thumbs.addEventListener("click", async (event) => {
  const add = event.target.closest("#load");
  if (add) {
    fileEl.click();
    return;
  }
  const remove = event.target.closest(".thumb-del");
  if (remove) {
    event.stopPropagation();
    const id = remove.dataset.id;
    const response = await fetch("/api/sd/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    if (!response.ok) return;
    scenes = scenes.filter((item) => item.id !== id);
    renderThumbs();
    return;
  }
  const thumb = event.target.closest(".thumb");
  if (!thumb) return;
  if (thumb.dataset.id === "blank") {
    openBlank();
    return;
  }
  const scene = scenes.find((item) => item.id === thumb.dataset.id);
  if (!scene) return;
  await openScene(scene);
});

fileEl.addEventListener("change", async () => {
  const file = fileEl.files?.[0];
  fileEl.value = "";
  if (!file) return;
  mode = "edit";
  hideResult();
  svgMarkup = "";
  bananaBtn.disabled = true;
  const dataUrl = await coverFile(file);
  setUnderlay(dataUrl);
  concept = promptEl.value.trim() || file.name.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " ");
  if (!promptEl.value.trim()) promptEl.value = "";
  promptEl.placeholder = "What should change?";
  history = [];
  historyIndex = -1;
  selected = null;
  stage.innerHTML = `<p id="empty">${copy().emptyNext}</p>`;
  syncEditButtons();
  setView("work");
  barSub.textContent = "";
  await saveCurrent();
});

document.getElementById("back").addEventListener("click", () => {
  if (!photoOut.hidden) {
    hideResult();
    layoutGizmo(selected);
    syncEditButtons();
    barSub.textContent = "";
    return;
  }
  setView("open");
  selectGroup(null);
  stage.innerHTML = `<p id="empty">Choose a photo, or start empty.</p>`;
  setUnderlay("");
  hideResult();
  bananaBtn.disabled = true;
  renderThumbs();
});

undoBtn.addEventListener("click", undo);
redoBtn.addEventListener("click", redo);
deleteBtn.addEventListener("click", closeSelected);

let descTimer = 0;

descEl?.addEventListener("input", () => {
  if (sheet.dataset.mode !== "work") setView("work");
  if (promptEl) promptEl.value = descEl.value;
  concept = descEl.value.trim() || concept;
  paintPrompt();
  // Known words (title, text, image…) still stamp elements; leftover text is the AI prompt.
  clearTimeout(typeTimer);
  typeTimer = window.setTimeout(() => {
    placeFromPrompt();
    refreshLayoutsVisibility();
  }, 140);
});

descEl?.addEventListener("change", () => {
  if (promptEl) promptEl.value = descEl.value;
  concept = descEl.value.trim() || concept;
  paintPrompt();
  placeFromPrompt();
  refreshLayoutsVisibility();
  saveCurrent();
});

boxComposeEl?.addEventListener("pointerdown", (event) => event.stopPropagation());
boxMicBtn?.addEventListener("pointerdown", (event) => event.stopPropagation());
boxMicBtn?.addEventListener("click", (event) => {
  event.preventDefault();
  event.stopPropagation();
  if (!selected?.dataset.marker) return;
  toggleMic("box");
});

boxTypeEl?.addEventListener("input", () => {
  if (!selected?.dataset.marker) return;
  writeIntoSelected(boxTypeEl.value, { replace: true });
  clearTimeout(boxTypeTimer);
  boxTypeTimer = window.setTimeout(() => commitSketch(), 280);
});

boxTypeEl?.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    event.preventDefault();
    selectGroup(null);
    return;
  }
  // Empty box + Backspace/Delete closes it.
  if ((event.key === "Backspace" || event.key === "Delete") && selected && !(selected.getAttribute("data-desc") || "") && !boxTypeEl.value) {
    event.preventDefault();
    closeSelected();
  }
});

window.addEventListener("keydown", (event) => {
  if (event.target === promptEl || event.target === descEl || event.target === boxTypeEl) return;
  const key = event.key.toLowerCase();
  if ((event.metaKey || event.ctrlKey) && key === "z") {
    event.preventDefault();
    if (event.shiftKey) redo();
    else undo();
    return;
  }
  if ((event.metaKey || event.ctrlKey) && key === "y") {
    event.preventDefault();
    redo();
    return;
  }
  // Fallback if the hidden box field is not focused: still type into the selected card.
  if (selected?.dataset.marker && !event.metaKey && !event.ctrlKey && !event.altKey) {
    if (event.key.length === 1 || event.key === "Enter" || event.key === "Backspace") {
      focusBoxTyping();
    }
  }
  if ((event.key === "Backspace" || event.key === "Delete") && selected && !(selected.getAttribute("data-desc") || "")) {
    event.preventDefault();
    closeSelected();
  }
});

function onTransformMove(event) {
  if (gesture?.op === "pan" && event.pointerId === gesture.pointer) {
    const s = frameScale();
    const dx = (event.clientX - gesture.x) / s;
    const dy = (event.clientY - gesture.y) / s;
    if (Math.hypot(dx, dy) > 3) gesture.dragged = true;
    viewPanX = gesture.panX + dx;
    viewPanY = gesture.panY + dy;
    applyCanvasView();
    return;
  }
  if (!selected || !gesture || event.pointerId !== gesture.pointer) return;
  const point = svgPoint(event);
  if (gesture.op === "move") {
    selected.dataset.tx = String(gesture.tx + (point.x - gesture.x));
    selected.dataset.ty = String(gesture.ty + (point.y - gesture.y));
    moveKids(gesture, point.x - gesture.x, point.y - gesture.y);
  } else if (gesture.op === "scale") {
    const rad = (-gesture.axisRot * Math.PI) / 180;
    const dx = point.x - gesture.cx;
    const dy = point.y - gesture.cy;
    const localX = dx * Math.cos(rad) - dy * Math.sin(rad);
    const localY = dx * Math.sin(rad) + dy * Math.cos(rad);
    const uniform = gesture.shift;
    let sx = gesture.sx;
    let sy = gesture.sy;
    if (gesture.edge === "e" || gesture.edge === "w" || gesture.corner) {
      const signX = gesture.edge === "w" || gesture.corner === "nw" || gesture.corner === "sw" ? -1 : 1;
      sx = clampScale((signX * localX) / gesture.halfW);
    }
    if (gesture.edge === "n" || gesture.edge === "s" || gesture.corner) {
      const signY = gesture.edge === "n" || gesture.corner === "nw" || gesture.corner === "ne" ? -1 : 1;
      sy = clampScale((signY * localY) / gesture.halfH);
    }
    if (uniform && gesture.corner) {
      const start = Math.max(8, Math.hypot(gesture.halfW * gesture.sx, gesture.halfH * gesture.sy));
      const factor = Math.hypot(localX, localY) / start;
      sx = clampScale(gesture.sx * factor);
      sy = clampScale(gesture.sy * factor);
    }
    selected.dataset.sx = String(sx);
    selected.dataset.sy = String(sy);
  } else if (gesture.op === "rotate") {
    const ang = Math.atan2(point.y - gesture.cy, point.x - gesture.cx);
    selected.dataset.rot = String(gesture.rot + ((ang - gesture.ang) * 180) / Math.PI);
  } else if (gesture.op === "orbit") {
    if (Math.hypot(point.x - gesture.x, point.y - gesture.y) > 3) {
      gesture.moved = true;
      selected.dataset.arrow = "1";
    }
    selected.dataset.ry = String(gesture.ry + (point.x - gesture.x) * 0.7);
    selected.dataset.rx = String(Math.max(-70, Math.min(70, gesture.rx + (point.y - gesture.y) * 0.45)));
  }
  applyXform(selected);
  layoutGizmo(selected);
}

function onTransformUp(event) {
  if (!gesture || event.pointerId !== gesture.pointer) return;
  if (gesture.op === "pan") {
    gesture = null;
    photoEl?.classList.remove("is-panning");
    return;
  }
  if (gesture.op === "orbit" && !gesture.moved && selected?.dataset.marker) {
    // A tap on 3D shows or hides the facing arrow.
    if (selected.dataset.arrow) delete selected.dataset.arrow;
    else selected.dataset.arrow = "1";
    applyXform(selected);
    layoutGizmo(selected);
  }
  const wasSelected = selected;
  gesture = null;
  redrawBoxes();
  commitSketch();
  if (wasSelected?.dataset.marker) focusBoxTyping();
}

gizmo.addEventListener("pointerdown", (event) => {
  if (!selected) return;
  if (event.target.closest(".gizmo-close")) {
    event.preventDefault();
    event.stopPropagation();
    closeSelected();
    return;
  }
  const handle = event.target.closest("[data-op]");
  const op = handle?.dataset.op || "move";
  event.preventDefault();
  event.stopPropagation();
  if (!handle) {
    // The selection frame sits over everything inside it: a smaller object under the pointer (an element in a box) wins.
    const root = stage.querySelector("svg");
    const under = root ? smallestAt(event, objectGroups(root)) : null;
    if (under && under !== selected) {
      beginMove(root, under, event);
      return;
    }
  }
  const point = svgPoint(event);
  const box = contentBox(selected);
  const { sx, sy } = scaleXY(selected);
  const cx = Number(selected.dataset.cx) + Number(selected.dataset.tx || 0);
  const cy = Number(selected.dataset.cy) + Number(selected.dataset.ty || 0);
  gesture = {
    op,
    pointer: event.pointerId,
    tx: Number(selected.dataset.tx || 0),
    ty: Number(selected.dataset.ty || 0),
    kids: op === "move" ? boxKids(selected) : [],
    axisRot: selected.dataset.marker ? 0 : Number(selected.dataset.rot || 0),
    rot: Number(selected.dataset.rot || 0),
    rx: Number(selected.dataset.rx || 0),
    ry: Number(selected.dataset.ry || 0),
    sx,
    sy,
    corner: handle?.dataset.corner || "",
    edge: handle?.dataset.edge || "",
    shift: event.shiftKey,
    x: point.x,
    y: point.y,
    cx,
    cy,
    halfW: Math.max(4, box.width / 2),
    halfH: Math.max(4, box.height / 2),
    dist: Math.max(8, Math.hypot(point.x - cx, point.y - cy)),
    ang: Math.atan2(point.y - cy, point.x - cx),
  };
  try {
    (handle || gizmoBox).setPointerCapture(event.pointerId);
  } catch {
    /* synthetic events have no real pointer */
  }
});

photoEl?.addEventListener(
  "wheel",
  (event) => {
    if (photoOut.hidden === false || sheet.dataset.mode !== "work") return;
    event.preventDefault();
    // Alt/Option + wheel still resizes the selected object; plain wheel zooms the canvas.
    if (event.altKey && selected) {
      const { sx, sy } = scaleXY(selected);
      const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
      selected.dataset.sx = String(clampScale(sx * factor));
      selected.dataset.sy = String(clampScale(sy * factor));
      applyXform(selected);
      layoutGizmo(selected);
      return;
    }
    const factor = event.deltaY < 0 ? 1.1 : 1 / 1.1;
    zoomCanvasAt(event.clientX, event.clientY, viewZoom * factor);
  },
  { passive: false }
);

function syncPinch(event) {
  pinchPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (pinchPointers.size < 2) return;
  const pts = [...pinchPointers.values()];
  const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  const midX = (pts[0].x + pts[1].x) / 2;
  const midY = (pts[0].y + pts[1].y) / 2;
  if (!pinchGesture) {
    pinchGesture = { dist: Math.max(1, dist), zoom: viewZoom, panX: viewPanX, panY: viewPanY, midX, midY };
    gesture = null;
    photoEl?.classList.add("is-panning");
    return;
  }
  const scale = dist / pinchGesture.dist;
  zoomCanvasAt(pinchGesture.midX, pinchGesture.midY, pinchGesture.zoom * scale);
  const s = frameScale();
  viewPanX += (midX - pinchGesture.midX) / s;
  viewPanY += (midY - pinchGesture.midY) / s;
  pinchGesture.midX = midX;
  pinchGesture.midY = midY;
  applyCanvasView();
}

photoEl?.addEventListener("pointerdown", (event) => {
  if (sheet.dataset.mode !== "work" || photoOut.hidden === false) return;
  if (event.target.closest("#gizmo, #box-compose, #layouts, #lib, #edit-bar, #busy")) return;
  pinchPointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (pinchPointers.size === 2) {
    event.preventDefault();
    const pts = [...pinchPointers.values()];
    pinchGesture = {
      dist: Math.max(1, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y)),
      zoom: viewZoom,
      panX: viewPanX,
      panY: viewPanY,
      midX: (pts[0].x + pts[1].x) / 2,
      midY: (pts[0].y + pts[1].y) / 2,
    };
    gesture = null;
    photoEl.classList.add("is-panning");
    return;
  }
  // Pan when dragging empty canvas (no SVG hit target under the pointer).
  if (
    pinchPointers.size === 1 &&
    !event.target.closest("g[data-name], .gizmo-box, #box-compose") &&
    (event.target === photoEl ||
      event.target === canvasPlane ||
      event.target === stage ||
      event.target.id === "empty" ||
      event.target === photoUnder)
  ) {
    selectGroup(null);
    beginPan(event);
  }
});

photoEl?.addEventListener("pointermove", (event) => {
  if (!pinchPointers.has(event.pointerId)) return;
  if (pinchPointers.size >= 2 || pinchGesture) syncPinch(event);
});

function endPinchPointer(event) {
  pinchPointers.delete(event.pointerId);
  if (pinchPointers.size < 2) {
    pinchGesture = null;
    photoEl?.classList.remove("is-panning");
  }
}
photoEl?.addEventListener("pointerup", endPinchPointer);
photoEl?.addEventListener("pointercancel", endPinchPointer);

window.addEventListener("pointermove", onTransformMove);
window.addEventListener("pointerup", onTransformUp);
window.addEventListener("pointercancel", onTransformUp);

sketchBtn?.addEventListener("click", runSketch);
bananaBtn.addEventListener("click", runBanana);
micBtn?.addEventListener("click", () => toggleMic("ai"));
promptEl?.addEventListener("input", () => {
  concept = promptEl.value.trim() || concept;
  paintPrompt();
  clearTimeout(typeTimer);
  typeTimer = window.setTimeout(placeFromPrompt, 140);
});
promptEl?.addEventListener("scroll", () => {
  if (promptMark) promptMark.scrollTop = promptEl.scrollTop;
});
promptEl?.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    runSketch();
  }
});

libToggle?.addEventListener("click", () => {
  if (sheet.dataset.mode !== "work") setView("work");
  setLibOpen(libEl.hidden);
});
libClose?.addEventListener("click", () => setLibOpen(false));
libCats?.addEventListener("click", (event) => {
  const button = event.target.closest("[data-cat]");
  if (!button) return;
  libCat = button.dataset.cat;
  renderLibrary();
});
libGrid?.addEventListener("click", (event) => {
  const button = event.target.closest("[data-symbol]");
  if (!button) return;
  const id = button.dataset.symbol;
  insertSymbolWord(id);
});

layoutsToggle?.addEventListener("click", () => {
  if (sheet.dataset.mode !== "work") setView("work");
  setLayoutsOpen(Boolean(layoutsEl?.hidden));
});
layoutsScroll?.addEventListener("click", (event) => {
  const card = event.target.closest("[data-layout]");
  if (!card) return;
  applySlideLayout(card.dataset.layout || "");
});

document.getElementById("format-switch")?.addEventListener("click", (event) => {
  const button = event.target.closest("[data-format]");
  if (button) setFormat(button.dataset.format);
});

renderLayouts();

window.addEventListener("message", (event) => {
  if (event.data?.type === "lang") applyLang(event.data.lang);
});
applyLang(uiLang);
if (DESKTOP) {
  openBlank();
  layoutArtboard();
}
refreshScenes().then(() => {
  if (!DESKTOP) setView("open");
});
fetch("/api/sd/library")
  .then((response) => response.json())
  .then((body) => {
    loadCustomSymbols(body.symbols || []);
    renderLibrary();
    paintPrompt();
  })
  .catch(() => {});
