// The main figure, rebuilt so that every tile is computed from the operator.
import { $, $$, METHODS, alphaBar, animate, correlation, gaussian, mix, operator, segmented, svg } from "./core.js";

const OBSERVED = 3, FUTURE = 3, FRAMES = OBSERVED + FUTURE;
const SIZE = 96, NOISE_CELLS = 24;
const WIDTH = 720, HEIGHT = 680;
const COLUMNS = [60, 170, 280, 440, 550, 660];
const TOP = { frames: 34, mixed: 222, noise: 376, noisy: 544 };
const CHAIN_Y = 176;

const stage = $("#stage");
const state = { t: 500, method: "dssd", step: 1, hover: null };
let kappa = correlation(state.method, state.t, FRAMES);
let cancel = () => {};
let clip = null; // FRAMES arrays of RGB values in [-1, 1]
const fresh = Array.from({ length: FUTURE }, () => Float32Array.from({ length: NOISE_CELLS ** 2 }, gaussian));

/* ---------- Tiles ---------- */

function tile(column, top, group, label) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SIZE;
  canvas.dataset.group = group;
  canvas.style.left = `${(100 * (COLUMNS[column] - SIZE / 2)) / WIDTH}%`;
  canvas.style.top = `${(100 * top) / HEIGHT}%`;
  canvas.style.width = `${(100 * SIZE) / WIDTH}%`;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  stage.append(canvas);
  return canvas;
}
const range = (n) => [...Array(n).keys()];
const tiles = {
  frames: range(FRAMES).map((i) => tile(i, TOP.frames, "frames", i < OBSERVED ? `Observed frame ${i + 1}` : `Future frame ${i - OBSERVED + 1}`)),
  mixed: range(FUTURE).map((i) => tile(OBSERVED + i, TOP.mixed, "mixed", `Mixed future frame ${i + 1}`)),
  fresh: range(FUTURE).map((i) => tile(i, TOP.noise, "noise", `Independent noise ${i + 1}`)),
  noise: range(FUTURE).map((i) => tile(OBSERVED + i, TOP.noise, "noise", `Correlated noise ${i + 1}`)),
  noisy: range(FUTURE).map((i) => tile(OBSERVED + i, TOP.noisy, "noisy", `Noisy future frame ${i + 1}`)),
};
const overlay = svg("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, "aria-hidden": "true" });
stage.append(overlay);

// value(pixel, channel) in [-1, 1]
function paint(canvas, value) {
  const context = canvas.getContext("2d");
  const image = context.createImageData(SIZE, SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    for (let c = 0; c < 3; c++) image.data[4 * i + c] = 127.5 * (1 + value(i, c));
    image.data[4 * i + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}
const cell = Int32Array.from({ length: SIZE * SIZE }, (_, i) => {
  const scale = SIZE / NOISE_CELLS;
  return Math.floor(Math.floor(i / SIZE) / scale) * NOISE_CELLS + Math.floor((i % SIZE) / scale);
});
const NOISE_CONTRAST = 0.45; // display only

function combine(weights, sources) {
  const out = new Float32Array(sources[0].length);
  weights.forEach((w, k) => { if (w) for (let i = 0; i < out.length; i++) out[i] += w * sources[k][i]; });
  return out;
}

/* ---------- Drawing ---------- */

const arrow = (x1, y1, x2, y2, group) =>
  svg("line", { x1, y1, x2, y2, class: "arrow", "marker-end": "url(#head)", "data-group": group }, overlay);
const label = (x, y, text, group, className = "", anchor = "middle") =>
  svg("text", { x, y, class: className, "text-anchor": anchor, "data-group": group }, overlay, text);

function drawOverlay(w) {
  const { method, hover } = state;
  const color = METHODS[method].color;
  overlay.replaceChildren();
  const defs = svg("defs", {}, overlay);
  const head = svg("marker", { id: "head", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
  svg("path", { d: "M0,0 L8,4 L0,8 Z", fill: "#6c7a87" }, head);

  // Frames and the chain that carries the state forward.
  label(170, 18, "Observed frames", "frames", "strong");
  label(550, 18, "Future frames", "frames", "strong");
  svg("line", { x1: 360, x2: 360, y1: 8, y2: TOP.frames + SIZE + 6, class: "divider", "data-group": "frames" }, overlay);
  const chain = { standard: "copy", dydiff: "EMA", dssd: "SSM" }[method];
  COLUMNS.forEach((x, i) => {
    arrow(x, TOP.frames + SIZE + 2, x, CHAIN_Y - 17, "mixed");
    if (i < FRAMES - 1 && method !== "standard") arrow(x + 32, CHAIN_Y, COLUMNS[i + 1] - 34, CHAIN_Y, "mixed");
    svg("rect", { x: x - 31, y: CHAIN_Y - 16, width: 62, height: 32, rx: 5, fill: color, "data-group": "mixed" }, overlay);
    label(x, CHAIN_Y + 5, chain, "mixed", method === "dydiff" ? "on-light" : "on-dark");
    if (i >= OBSERVED) arrow(x, CHAIN_Y + 17, x, TOP.mixed - 3, "mixed");
  });

  // Correlation induced by the operator at this step.
  const left = 40, base = 288, step = 46;
  label(12, 226, "Correlation by frame distance", "mixed", "strong", "start");
  svg("line", { x1: 12, x2: 328, y1: base, y2: base, class: "axis", "data-group": "mixed" }, overlay);
  kappa.forEach((v, k) => {
    const height = Math.abs(v) * 48;
    svg("rect", { x: left + k * step - 9, y: v >= 0 ? base - height : base, width: 18, height: Math.max(height, 0.5), fill: color, "data-group": "mixed" }, overlay);
    label(left + k * step, 334, k, "mixed");
  });

  // Mixed frames + mixed noise = noisy frames, read down each column.
  const signal = Math.sqrt(alphaBar(state.t)), noise = Math.sqrt(1 - alphaBar(state.t));
  label(550, 340, "Mixed future", "mixed");
  label(170, 366, "Independent noise", "noise", "strong");
  label(550, 366, method === "standard" ? "Same noise" : "Correlated noise", "noise", "strong");
  arrow(332, TOP.noise + SIZE / 2, 388, TOP.noise + SIZE / 2, "noise");
  label(360, TOP.noise + SIZE / 2 - 10, method === "standard" ? "copy" : "mix", "noise");
  for (const x of COLUMNS.slice(OBSERVED)) arrow(x, TOP.noise + SIZE + 4, x, TOP.noisy - 4, "noisy");
  label(550, 662, "Noisy future given to the denoiser", "noisy", "strong");
  label(12, 574, "Each noisy frame is", "noisy", "strong", "start");
  label(12, 600, `${signal.toFixed(2)} × mixed frame`, "noisy", "sum", "start");
  label(12, 624, `+ ${noise.toFixed(2)} × ${method === "standard" ? "independent" : "correlated"} noise`, "noisy", "sum", "start");

  // Sources of the selected tile.
  const selected = hover ?? { 2: { row: "mixed", index: 2 }, 3: { row: "noise", index: 2 } }[state.step];
  if (!selected) return;
  const mixed = selected.row === "mixed";
  const weights = mixed ? w[OBSERVED + selected.index] : w[selected.index].slice(0, FUTURE);
  const tx = COLUMNS[OBSERVED + selected.index], top = TOP[selected.row], from = mixed ? TOP.frames : TOP.noise;
  svg("rect", { x: tx - SIZE / 2, y: top, width: SIZE, height: SIZE, class: "picked", stroke: color }, overlay);
  weights.forEach((weight, i) => {
    if (i > (mixed ? OBSERVED : 0) + selected.index) return;
    const x = COLUMNS[i];
    if (Math.abs(weight) >= 0.02) {
      svg("rect", { x: x - SIZE / 2, y: from, width: SIZE, height: SIZE, class: "picked", stroke: color,
        "stroke-width": 1 + 7 * Math.abs(weight), "stroke-dasharray": weight < 0 ? "6 4" : "none" }, overlay);
    }
    svg("rect", { x: x - 27, y: from + SIZE - 25, width: 54, height: 21, rx: 3, class: "badge" }, overlay);
    label(x, from + SIZE - 10, `${weight < 0 ? "−" : "+"}${Math.abs(weight).toFixed(2)}`, "", "badge-text");
  });
}

function render() {
  if (!clip) return;
  const w = operator(kappa);
  const signal = Math.sqrt(alphaBar(state.t)), noise = Math.sqrt(1 - alphaBar(state.t));
  for (let j = 0; j < FUTURE; j++) {
    const mixed = combine(w[OBSERVED + j], clip);
    // Leading block of the same factor: noise is mixed within the future only.
    const correlated = combine(w[j].slice(0, FUTURE), fresh);
    paint(tiles.mixed[j], (i, c) => mixed[3 * i + c]);
    paint(tiles.noise[j], (i) => NOISE_CONTRAST * correlated[cell[i]]);
    paint(tiles.noisy[j], (i, c) => signal * mixed[3 * i + c] + noise * NOISE_CONTRAST * correlated[cell[i]]);
  }
  drawOverlay(w);
  showStep();
}

/* ---------- Interaction ---------- */

for (const row of ["mixed", "noise"]) {
  tiles[row].forEach((canvas, index) => {
    canvas.tabIndex = 0;
    const enter = () => { state.hover = { row, index }; render(); };
    const leave = () => { state.hover = null; render(); };
    canvas.addEventListener("pointerenter", enter);
    canvas.addEventListener("pointerleave", leave);
    canvas.addEventListener("focus", enter);
    canvas.addEventListener("blur", leave);
  });
}

const GROUP_STEP = { frames: 1, mixed: 2, noise: 3, noisy: 4 };
function showStep() {
  for (const node of $$("[data-group]", stage)) {
    node.classList.toggle("ahead", (GROUP_STEP[node.dataset.group] ?? 0) > state.step);
  }
}
const steps = $$("#method-steps > li");
const observer = new IntersectionObserver((entries) => {
  const entry = entries.find((e) => e.isIntersecting);
  if (!entry) return;
  state.step = steps.indexOf(entry.target) + 1;
  steps.forEach((s) => s.classList.toggle("current", s === entry.target));
  render();
}, { rootMargin: "-55% 0px -44% 0px" });
steps.forEach((s) => observer.observe(s));

const slider = $("#forward-step");
const showNoise = () => { $("#forward-noise").textContent = `${Math.round(100 * (1 - alphaBar(state.t)))}%`; };
slider.addEventListener("input", () => {
  cancel();
  state.t = Number(slider.value);
  kappa = correlation(state.method, state.t, FRAMES);
  showNoise();
  render();
});
segmented($("#forward-method"), (value) => {
  const from = kappa;
  state.method = value;
  const to = correlation(value, state.t, FRAMES);
  cancel();
  cancel = animate(600, (p) => { kappa = mix(from, to, p); render(); });
});
showNoise();

const image = new Image();
image.src = "assets/clip.webp";
image.decode().then(() => {
  clip = tiles.frames.map((canvas, i) => {
    const context = canvas.getContext("2d");
    context.drawImage(image, 150 * i, 0, 150, 150, 0, 0, SIZE, SIZE);
    const { data } = context.getImageData(0, 0, SIZE, SIZE);
    const values = new Float32Array(3 * SIZE * SIZE);
    for (let p = 0; p < SIZE * SIZE; p++) for (let c = 0; c < 3; c++) values[3 * p + c] = data[4 * p + c] / 127.5 - 1;
    return values;
  });
  fresh.forEach((noise, i) => paint(tiles.fresh[i], (p) => NOISE_CONTRAST * noise[cell[p]]));
  render();
});
