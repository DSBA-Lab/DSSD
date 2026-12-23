// Three synchronized panels: how each method builds the noise of one frame.
import { $, $$, METHODS, alphaBar, animate, correlation, gaussian, hideTooltip, mix, onVisible, operator, reducedMotion, segmented, showTooltip, svg } from "./core.js";

const FRAMES = 13, PIXELS = 24;
const CELL = 28, WIDTH = CELL * FRAMES;
const FIELD_TOP = 100, ROW = 7, FIELD_BOTTOM = FIELD_TOP + ROW * PIXELS;
const TRACE_MID = FIELD_BOTTOM + 46, HEIGHT = FIELD_BOTTOM + 112;

const root = $("#compare");
const state = { t: 850, trainedOn: "sevir", frame: 9, pixel: 8 };
let base = [];
let kappa = {};
let cancel = () => {};

const drawNoise = () => { base = Array.from({ length: FRAMES }, () => Array.from({ length: PIXELS }, gaussian)); };
const target = () => Object.fromEntries(Object.keys(METHODS).map((m) => [m, correlation(m, state.t, FRAMES, state.trainedOn)]));

const panels = $$(".panel", root).map((node) => {
  const plot = $(".plot", node);
  const canvas = document.createElement("canvas");
  canvas.width = FRAMES;
  canvas.height = PIXELS;
  canvas.style.top = `${(100 * FIELD_TOP) / HEIGHT}%`;
  canvas.style.height = `${(100 * ROW * PIXELS) / HEIGHT}%`;
  const overlay = svg("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, tabindex: 0, role: "img" });
  plot.append(canvas, overlay);
  const panel = { method: node.dataset.method, canvas, overlay, share: $(".share", node) };

  const pick = (event) => {
    const box = overlay.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * WIDTH;
    const y = ((event.clientY - box.top) / box.height) * HEIGHT;
    stopSweep();
    state.frame = Math.max(0, Math.min(FRAMES - 1, Math.floor(x / CELL)));
    if (y >= FIELD_TOP && y < FIELD_BOTTOM) state.pixel = Math.floor((y - FIELD_TOP) / ROW);
    render();
  };
  overlay.addEventListener("pointermove", pick);
  overlay.addEventListener("pointerdown", pick);
  overlay.addEventListener("keydown", (event) => {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!move) return;
    event.preventDefault();
    stopSweep();
    state.frame = Math.max(0, Math.min(FRAMES - 1, state.frame + move[0]));
    state.pixel = Math.max(0, Math.min(PIXELS - 1, state.pixel + move[1]));
    render();
  });
  return panel;
});

function renderPanel({ method, canvas, overlay, share }) {
  const w = operator(kappa[method]);
  const { frame, pixel } = state;
  const noise = w.map((row) => base[0].map((_, p) => row.reduce((sum, weight, j) => sum + weight * base[j][p], 0)));

  const context = canvas.getContext("2d");
  const image = context.createImageData(FRAMES, PIXELS);
  for (let p = 0; p < PIXELS; p++) {
    for (let f = 0; f < FRAMES; f++) {
      const grey = 128 + 52 * noise[f][p];
      image.data.set([grey, grey, grey, 255], 4 * (p * FRAMES + f));
    }
  }
  context.putImageData(image, 0, 0);

  overlay.replaceChildren();
  const color = METHODS[method].color;
  const x = (f) => (f + 0.5) * CELL;

  // Weights of the selected frame on the fresh noise of earlier frames.
  for (let j = 0; j < frame; j++) {
    const weight = w[frame][j];
    if (Math.abs(weight) < 0.02) continue;
    const lift = FIELD_TOP - 24 - 8 * (frame - j);
    svg("path", {
      d: `M${x(j)},${FIELD_TOP - 4} C${x(j)},${lift} ${x(frame)},${lift} ${x(frame)},${FIELD_TOP - 4}`,
      fill: "none", stroke: color, "stroke-width": Math.max(1, 11 * Math.abs(weight)),
      "stroke-dasharray": weight < 0 ? "5 4" : "none", opacity: 0.85,
    }, overlay);
  }
  svg("circle", { cx: x(frame), cy: FIELD_TOP - 6, r: 2 + 5 * w[frame][frame], fill: "var(--ink)" }, overlay);

  svg("rect", { x: frame * CELL, y: FIELD_TOP, width: CELL, height: ROW * PIXELS, class: "selected-frame" }, overlay);
  svg("rect", { x: 0, y: FIELD_TOP + pixel * ROW, width: WIDTH, height: ROW, class: "selected-pixel" }, overlay);

  // Value of the selected pixel over time.
  const y = (f) => TRACE_MID - 13 * Math.max(-3, Math.min(3, noise[f][pixel]));
  svg("line", { x1: 0, x2: WIDTH, y1: TRACE_MID, y2: TRACE_MID, class: "axis" }, overlay);
  svg("polyline", { points: noise.map((_, f) => `${x(f)},${y(f)}`).join(" "), class: "trace", stroke: color }, overlay);
  svg("circle", { cx: x(frame), cy: y(frame), r: 5, fill: color, class: "ringed" }, overlay);
  svg("text", { x: x(frame), y: HEIGHT - 6, "text-anchor": "middle" }, overlay, frame + 1);

  const fresh = Math.round(100 * w[frame][frame] ** 2);
  share.textContent = `${fresh}% new, ${100 - fresh}% from earlier frames`;
  overlay.setAttribute("aria-label", `${METHODS[method].name}: noise in frame ${frame + 1} is ${fresh}% new and ${100 - fresh}% inherited. Use arrow keys to change the frame and pixel.`);
}

/* ---------- Correlation chart ---------- */

const chart = $("#correlation");
const CHART = { width: 1072, height: 236, left: 44, right: 20, top: 14, bottom: 34 };
const lagX = (k) => CHART.left + 12 + (k * (CHART.width - CHART.left - CHART.right - 24)) / (FRAMES - 1);
const valueY = (v) => CHART.top + ((1 - v) / 1.7) * (CHART.height - CHART.top - CHART.bottom);
let hoveredLag = null;

function renderChart() {
  CHART.width = Math.max(310, chart.clientWidth);
  chart.setAttribute("viewBox", `0 0 ${CHART.width} ${CHART.height}`);
  chart.replaceChildren();
  for (const v of [1, 0.5, 0, -0.5]) {
    svg("line", { x1: CHART.left, x2: CHART.width - CHART.right, y1: valueY(v), y2: valueY(v), class: v === 0 ? "axis" : "grid" }, chart);
    svg("text", { x: CHART.left - 10, y: valueY(v) + 4, "text-anchor": "end" }, chart, v);
  }
  for (let k = 0; k < FRAMES; k++) svg("text", { x: lagX(k), y: CHART.height - 10, "text-anchor": "middle" }, chart, k);
  if (hoveredLag !== null) svg("line", { x1: lagX(hoveredLag), x2: lagX(hoveredLag), y1: CHART.top, y2: CHART.height - CHART.bottom, class: "axis" }, chart);
  for (const method of Object.keys(METHODS)) {
    const color = METHODS[method].color;
    svg("polyline", { points: kappa[method].map((v, k) => `${lagX(k)},${valueY(v)}`).join(" "), class: "trace", stroke: color }, chart);
    kappa[method].forEach((v, k) => svg("circle", { cx: lagX(k), cy: valueY(v), r: k === hoveredLag ? 6 : 4, fill: color, class: "ringed" }, chart));
  }
}

function hoverLag(k, clientX, clientY) {
  hoveredLag = k;
  renderChart();
  showTooltip(clientX, clientY, k === 1 ? "1 frame apart" : `${k} frames apart`,
    Object.keys(METHODS).map((m) => ({ color: METHODS[m].color, value: kappa[m][k].toFixed(3), label: METHODS[m].name })));
}
const leaveChart = () => { hoveredLag = null; hideTooltip(); renderChart(); };
function inspect(event) {
  const box = chart.getBoundingClientRect();
  const x = ((event.clientX - box.left) / box.width) * CHART.width;
  const k = Math.round(((x - lagX(0)) / (lagX(1) - lagX(0))));
  hoverLag(Math.max(0, Math.min(FRAMES - 1, k)), event.clientX, event.clientY);
}
chart.addEventListener("pointermove", inspect);
chart.addEventListener("pointerdown", inspect);
chart.addEventListener("pointerleave", leaveChart);
chart.addEventListener("blur", leaveChart);
chart.addEventListener("keydown", (event) => {
  const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (!move) return;
  event.preventDefault();
  const k = Math.max(0, Math.min(FRAMES - 1, (hoveredLag ?? -1) + move));
  const box = chart.getBoundingClientRect();
  hoverLag(k, box.left + (lagX(k) / CHART.width) * box.width, box.top + 40);
});

/* ---------- Controls ---------- */

function render() {
  panels.forEach(renderPanel);
  renderChart();
  if ($(".numbers").open) renderTable();
}

function renderTable() {
  const table = $("#lag-values");
  table.replaceChildren();
  const heading = table.createTHead().insertRow();
  for (const name of ["Lag", ...Object.values(METHODS).map(m => m.name)]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = name;
    heading.append(th);
  }
  const body = table.createTBody();
  for (let k = 0; k < FRAMES; k++) {
    const row = body.insertRow();
    row.insertCell().textContent = k;
    for (const method of Object.keys(METHODS)) row.insertCell().textContent = kappa[method][k].toFixed(3);
  }
}
$(".numbers").addEventListener("toggle", renderTable);
new ResizeObserver(renderChart).observe(chart);

function morph(change) {
  const from = kappa;
  change();
  const to = target();
  cancel();
  cancel = animate(600, (p) => {
    kappa = Object.fromEntries(Object.keys(to).map((m) => [m, mix(from[m], to[m], p)]));
    render();
  });
}

const slider = $("#compare-step");
const showStep = () => { $("#compare-noise").textContent = `${Math.round(100 * (1 - alphaBar(state.t)))}%`; };
slider.addEventListener("input", () => {
  cancel();
  state.t = Number(slider.value);
  kappa = target();
  showStep();
  render();
});
segmented($("#trained-on"), (value) => morph(() => { state.trainedOn = value; }));
$("#new-noise").addEventListener("click", () => {
  const from = base;
  drawNoise();
  const to = base;
  // Rotating between two samples keeps unit variance along the way.
  animate(500, (p) => {
    const angle = (p * Math.PI) / 2;
    base = to.map((row, f) => row.map((v, i) => Math.cos(angle) * from[f][i] + Math.sin(angle) * v));
    render();
  });
});

// One pass over the frames the first time the figure is seen.
let sweep = null;
let swept = reducedMotion;
function stopSweep() { clearInterval(sweep); sweep = null; swept = true; }
onVisible($(".panels", root), (visible) => {
  if (!visible || swept) return;
  swept = true;
  state.frame = 0;
  sweep = setInterval(() => {
    if (state.frame >= 9) return stopSweep();
    state.frame++;
    render();
  }, 260);
}, 0.5);

drawNoise();
kappa = target();
showStep();
render();
