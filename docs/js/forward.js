// The main figure, rebuilt so that every tile is computed from the operator.
import { $, $$, METHODS, alphaBar, animate, correlation, gaussian, mix, operator, segmented, svg } from "./core.js";

const OBSERVED = 3, FUTURE = 3, FRAMES = OBSERVED + FUTURE;
const SIZE = 96, NOISE_CELLS = 24;
const WIDTH = 720, HEIGHT = 680;
const COLUMNS = [60, 170, 280, 440, 550, 660];
const TOP = { frames: 34, mixed: 222, noise: 376, noisy: 544 };
const CHAIN_Y = 176;

const stage = $("#stage");
const state = { t: 500, method: "dssd", step: 0, hover: null };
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
  noise: range(FUTURE).map((i) => tile(OBSERVED + i, TOP.noise, "noise", `Noise for future frame ${i + 1}`)),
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

const signed = (v) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(2)}`;
const signedLag = (v) => {
  const digits = Math.abs(v).toFixed(3);
  return digits === "0.000" ? digits : `${v < 0 ? "−" : "+"}${digits}`;
};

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
  const left = 38, base = 288, step = 53;
  label(12, 226, "Correlation by frame distance", "correlation", "strong", "start");
  svg("line", { x1: 12, x2: 328, y1: base, y2: base, class: "axis", "data-group": "correlation" }, overlay);
  kappa.forEach((v, k) => {
    const height = Math.abs(v) * 40;
    svg("rect", { x: left + k * step - 9, y: v >= 0 ? base - height : base, width: 18, height: Math.max(height, 0.5), fill: color, "data-group": "correlation" }, overlay);
    label(left + k * step, (v >= 0 ? base - height : base) - 4, signedLag(v).replace(/^\+/, ""), "correlation", "strong lag-value");
    label(left + k * step, 334, k, "correlation");
  });

  // Mixed frames + mixed noise = noisy frames, read down each column.
  const signal = Math.sqrt(alphaBar(state.t)), noise = Math.sqrt(1 - alphaBar(state.t));
  // The signal passes to the right of each noise tile and meets the noise at the plus sign.
  const plusY = 508;
  for (const x of COLUMNS.slice(OBSERVED)) {
    const lane = x + 55;
    svg("path", { d: `M${x + SIZE / 2},${TOP.mixed + SIZE / 2} H${lane} V${plusY} H${x + 11}`, class: "arrow", fill: "none", "marker-end": "url(#head)", "data-group": "noisy" }, overlay);
    arrow(x, TOP.noise + SIZE + 2, x, plusY - 11, "noisy");
    arrow(x, plusY + 10, x, TOP.noisy - 3, "noisy");
    svg("circle", { cx: x, cy: plusY, r: 9, class: "arrow", fill: "#fff", "data-group": "noisy" }, overlay);
    label(x, plusY + 5, "+", "noisy", "strong");
  }
  label(550, 340, method === "standard" ? "Unmixed future" : "Mixed future", "mixed");
  label(170, 366, "Independent noise", "noise", "strong");
  const noiseTitle = label(550, 366, method === "standard" ? "Same noise" : "Correlated noise", "noise", "strong");
  noiseTitle.setAttribute("style", "paint-order: stroke; stroke: #fff; stroke-width: 6px");
  arrow(332, TOP.noise + SIZE / 2, 388, TOP.noise + SIZE / 2, "noise");
  label(360, TOP.noise + SIZE / 2 - 10, method === "standard" ? "copy" : "mix", "noise");
  label(550, 662, "Noisy future given to the denoiser", "noisy", "strong");
  label(12, 574, "Shared schedule weights", "noisy", "strong", "start");
  label(12, 600, `Signal: ${signal.toFixed(2)} × ${method === "standard" ? "unmixed" : "mixed"} frame`, "noisy", "sum", "start");
  label(12, 624, `Noise: ${noise.toFixed(2)} × ${method === "standard" ? "independent" : "correlated"} noise`, "noisy", "sum", "start");

  // Sources of the tile under the pointer or in focus. No data-group: never muted.
  if (!hover) return;
  const { row, index } = hover;
  const target = COLUMNS[OBSERVED + index];
  const sources = {
    mixed: () => w[OBSERVED + index].slice(0, OBSERVED + index + 1).map((weight, i) => ({ weight, x: COLUMNS[i], y: TOP.frames })),
    noise: () => w[index].slice(0, index + 1).map((weight, i) => ({ weight, x: COLUMNS[i], y: TOP.noise })),
    noisy: () => [{ weight: signal, x: target, y: TOP.mixed }, { weight: noise, x: target, y: TOP.noise }],
  }[row]();
  svg("rect", { x: target - SIZE / 2, y: TOP[row], width: SIZE, height: SIZE, class: "picked", stroke: color }, overlay);
  for (const { weight, x, y } of sources) {
    if (Math.abs(weight) >= 0.02) {
      svg("rect", { x: x - SIZE / 2, y, width: SIZE, height: SIZE, class: "picked", stroke: color,
        "stroke-width": 1 + 7 * Math.abs(weight), "stroke-dasharray": weight < 0 ? "6 4" : "none" }, overlay);
    }
    svg("rect", { x: x - 27, y: y + SIZE - 25, width: 54, height: 21, rx: 3, class: "badge" }, overlay);
    label(x, y + SIZE - 10, `${weight < 0 ? "" : "+"}${signed(weight)}`, "", "badge-text");
  }
}

function render() {
  [["#lag-one", 1], ["#lag-two", 2]].forEach(([id, k]) => {
    const output = $(id);
    if (output) output.textContent = signedLag(kappa[k]);
  });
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

for (const row of ["mixed", "noise", "noisy"]) {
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

const GROUP_STEPS = { frames: [1], mixed: [2], correlation: [2, 3, 4], noise: [3], noisy: [4] };
function showStep() {
  for (const node of $$("[data-group]", stage)) {
    const steps = GROUP_STEPS[node.dataset.group];
    node.classList.toggle("muted-step", Boolean(state.step && steps && !steps.includes(state.step)));
  }
}

const stepButtons = $$("#method-steps button[data-step]");
const showAll = $("#show-all");
const caption = document.createElement("p");
caption.className = "step-caption";
caption.setAttribute("aria-live", "polite");
$("#method-steps").after(caption);

// Titles and descriptions of steps 2 and 3. The DSSD text is the one in the page.
const stepParts = (step) => [$("strong", stepButtons[step - 1]), $("span", stepButtons[step - 1])];
const STEP_TEXT = {
  standard: {
    2: ["Keep the frames separate", "Standard diffusion does not mix frames. Each future frame keeps only its own content."],
    3: ["Use independent noise", "Each future frame receives its own noise, so the noise is uncorrelated between frames."],
  },
  dydiff: {
    2: ["Mix the frames", "A moving average carries information forward, with weights that fade with frame distance. Select a mixed frame to inspect the weight of each input."],
    3: ["Correlate the noise", "The same moving average mixes noise within the future window only. The correlation decays with frame distance and never turns negative."],
  },
  dssd: Object.fromEntries([2, 3].map((step) => [step, stepParts(step).map((node) => node.textContent)])),
};
function showCaption() {
  caption.textContent = state.step ? stepParts(state.step)[1].textContent : "Select a step to highlight it in the diagram.";
}
function describeMethod() {
  for (const [step, text] of Object.entries(STEP_TEXT[state.method])) stepParts(step).forEach((node, i) => { node.textContent = text[i]; });
  showCaption();
}
function selectStep(step) {
  state.step = step;
  if (stage.contains(document.activeElement)) document.activeElement.blur();
  state.hover = null;
  stepButtons.forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.step) === step)));
  showCaption();
  showAll.setAttribute("aria-pressed", String(step === 0));
  render();
}
stepButtons.forEach((b) => b.addEventListener("click", () => {
  const step = Number(b.dataset.step);
  selectStep(step === state.step ? 0 : step);
}));
showAll.addEventListener("click", () => selectStep(0));
selectStep(0);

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
  describeMethod();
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
