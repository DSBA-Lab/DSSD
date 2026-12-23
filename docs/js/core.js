import { TIMESTEPS, TRAINED } from "./operators.js";

export const METHODS = {
  standard: { name: "Standard diffusion", color: "var(--standard)" },
  dydiff: { name: "DyDiff", color: "var(--dydiff)" },
  dssd: { name: "DSSD (Ours)", color: "var(--dssd)" },
};

export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

export function svg(tag, attributes = {}, parent = null, text = null) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== null) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}

/* ---------- Diffusion schedule and temporal operators ---------- */

// The sliders count noise steps from clean (0). Saved steps are zero-based indices.
const noiseSteps = TIMESTEPS.map((index) => index + 1);

// Cosine schedule: share of signal variance left at diffusion step t.
export function alphaBar(t) {
  const f = (s) => Math.cos(((s / 1000 + 0.008) / 1.008) * (Math.PI / 2)) ** 2;
  return f(t) / f(0);
}

// Noise correlation between frames 0..length-1 apart. Convex combinations of
// correlations are valid correlations, so interpolating between steps is safe.
export function correlation(method, t, length, trainedOn = "sevir") {
  const identity = Array.from({ length }, (_, k) => (k === 0 ? 1 : 0));
  if (method === "standard" || t <= 0) return identity;
  if (method === "dydiff") {
    const decay = Math.sqrt(0.5 * (1 - alphaBar(t)));
    return identity.map((_, k) => decay ** k);
  }
  const table = TRAINED[trainedOn];
  const next = noiseSteps.findIndex((s) => s >= t);
  if (next === -1) return table.at(-1).slice(0, length);
  const [t0, low] = next === 0 ? [0, identity] : [noiseSteps[next - 1], table[next - 1]];
  return mix(low, table[next].slice(0, length), (t - t0) / (noiseSteps[next] - t0));
}

export const mix = (a, b, amount) => b.map((value, k) => a[k] + (value - a[k]) * amount);

// Lower-triangular W with W W^T equal to the Toeplitz matrix of kappa.
export function operator(kappa) {
  const n = kappa.length;
  const w = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = kappa[i - j];
      for (let k = 0; k < j; k++) sum -= w[i][k] * w[j][k];
      w[i][j] = i === j ? Math.sqrt(Math.max(sum, 1e-9)) : sum / w[j][j];
    }
  }
  return w;
}

export const gaussian = () =>
  Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

/* ---------- Small interface helpers ---------- */

// Calls step(progress) with eased progress until it reaches 1. Returns a cancel function.
export function animate(duration, step) {
  if (reducedMotion) { step(1); return () => {}; }
  let frame;
  const start = performance.now();
  const tick = (now) => {
    const x = Math.min((now - start) / duration, 1);
    step(1 - (1 - x) ** 3);
    if (x < 1) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(frame);
}

// A row of buttons where one is selected.
export function segmented(root, onChange) {
  const buttons = $$("button", root);
  const select = (value) =>
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.value === value)));
  buttons.forEach((b) => b.addEventListener("click", () => { select(b.value); onChange(b.value); }));
  return select;
}

export function onVisible(node, callback, threshold = 0.4) {
  new IntersectionObserver((entries) => entries.forEach((e) => callback(e.isIntersecting)), { threshold }).observe(node);
}

const tip = document.createElement("div");
tip.className = "tooltip";
tip.setAttribute("role", "status");
document.body.append(tip);

// rows: [{ color, value, label }]
export function showTooltip(x, y, title, rows) {
  tip.replaceChildren();
  const heading = document.createElement("p");
  heading.textContent = title;
  tip.append(heading);
  for (const row of rows) {
    const line = document.createElement("div");
    const key = document.createElement("i");
    key.style.background = row.color;
    const value = document.createElement("b");
    value.textContent = row.value;
    line.append(key, value, ` ${row.label}`);
    tip.append(line);
  }
  tip.classList.add("visible");
  const left = Math.min(x + 16, innerWidth - tip.offsetWidth - 8);
  tip.style.transform = `translate(${Math.max(left, 8)}px, ${Math.max(y - tip.offsetHeight - 12, 8)}px)`;
}
export const hideTooltip = () => tip.classList.remove("visible");
