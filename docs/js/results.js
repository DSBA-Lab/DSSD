// Results chart and table, linked by hover. Values are those of the paper.
import { $, METHODS, animate, hideTooltip, segmented, showTooltip, svg } from "./core.js";

const SCIENCE = [["CRPS", -1], ["CRPS, avg-pool", -1], ["CRPS, max-pool", -1], ["CSI", 1], ["Variogram", -1], ["Energy", -1], ["RMSE", -1]];
const ROBOT = [["CRPS", -1], ["RMSE", -1], ["Energy", -1], ["Variogram", -1], ["PSNR", 1], ["SSIM", 1], ["LPIPS", -1], ["FVD", -1]];
// Strings keep the number of decimals reported in the paper.
const RESULTS = {
  sevir: { metrics: SCIENCE,
    standard: ["4.174", "2.737", "6.599", "0.5518", "2.339", "10.862", "15.420"],
    dydiff: ["4.642", "3.169", "7.955", "0.3911", "4.492", "13.024", "25.540"],
    dssd: ["3.975", "2.421", "5.995", "0.5707", "2.129", "10.263", "14.585"] },
  turbulence: { metrics: SCIENCE,
    standard: ["0.01148", "0.00751", "0.01065", "0.9641", "0.00262", "0.01920", "0.02600"],
    dydiff: ["0.01100", "0.00752", "0.01123", "0.9674", "0.00260", "0.01791", "0.02427"],
    dssd: ["0.00756", "0.00440", "0.00757", "0.9779", "0.00147", "0.01178", "0.01582"] },
  bair: { metrics: ROBOT,
    standard: ["17.788", "42.907", "30.176", "11.078", "15.036", "0.5938", "0.2246", "1329.2"],
    dydiff: ["17.691", "42.815", "30.092", "11.412", "15.149", "0.5999", "0.2220", "1417.4"],
    dssd: ["16.825", "42.367", "29.661", "8.548", "15.717", "0.6205", "0.2007", "766.0"] },
  robonet: { metrics: ROBOT,
    standard: ["8.782", "23.523", "15.130", "5.939", "22.680", "0.7889", "0.1370", "659.2"],
    dydiff: ["8.383", "23.735", "14.705", "6.504", "22.630", "0.7865", "0.1377", "770.6"],
    dssd: ["8.108", "23.485", "14.548", "4.409", "22.693", "0.7858", "0.1379", "430.2"] },
};

const chart = $("#results-chart");
const table = $("#results-table");
const COMPARED = ["dydiff", "dssd"];
const ROW = 52, TOP = 34;
const direction = (d) => d < 0 ? "↓ Lower" : "↑ Higher";
const shortName = (name) => name.replace(", avg-pool", " avg").replace(", max-pool", " max");
function isBest(method, i) {
  const data = RESULTS[dataset];
  const score = (m) => data.metrics[i][1] * Number(data[m][i]);
  return Object.keys(METHODS).every((m) => score(method) >= score(m));
}
let dataset = "sevir";
let shown = null; // plotted percentages and axis range, kept for transitions
let cancel = () => {};

// Improvement over standard diffusion in percent; positive is better.
function improvement(name, method, i) {
  const base = Number(RESULTS[name].standard[i]);
  return (100 * RESULTS[name].metrics[i][1] * (Number(RESULTS[name][method][i]) - base)) / base;
}
const signed = (v) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(1)}%`;

function view(name) {
  const values = Object.fromEntries(COMPARED.map((m) => [m, RESULTS[name].metrics.map((_, i) => improvement(name, m, i))]));
  const all = COMPARED.flatMap((m) => values[m]);
  return { values, low: Math.min(0, ...all) * 1.12 - 2, high: Math.max(0, ...all) * 1.12 + 2 };
}

function draw({ values, low, high }) {
  const { metrics } = RESULTS[dataset];
  const WIDTH = Math.max(chart.clientWidth, 300);
  const compact = WIDTH < 540;
  const LEFT = compact ? 109 : 150, RIGHT = compact ? 57 : 70;
  const height = TOP + ROW * metrics.length + 8;
  const x = (v) => LEFT + ((v - low) / (high - low)) * (WIDTH - LEFT - RIGHT);
  chart.setAttribute("viewBox", `0 0 ${WIDTH} ${height}`);
  chart.replaceChildren();
  const spacing = [2, 5, 10, 20, 25, 50].find((s) => (high - low) / s <= Math.min(8, (WIDTH - LEFT - RIGHT) / 64)) ?? 100;
  for (let v = Math.ceil(low / spacing) * spacing; v <= high; v += spacing) {
    svg("line", { x1: x(v), x2: x(v), y1: TOP - 8, y2: height, class: v === 0 ? "axis" : "grid" }, chart);
    svg("text", { x: x(v), y: 16, "text-anchor": "middle" }, chart, v === 0 ? (compact ? "0%" : "Standard") : `${v > 0 ? "+" : "−"}${Math.abs(v)}%`);
  }
  if (compact) {
    const title = svg("text", { x: WIDTH - 2, y: 12, "text-anchor": "end" }, chart, "DSSD ");
    svg("tspan", { x: WIDTH - 2, dy: 13, class: "ours" }, title, "(Ours)");
  }
  metrics.forEach(([metric, d], i) => {
    const y = TOP + ROW * i;
    const goal = `${direction(d)} is better`;
    const row = svg("g", { class: "row", "data-metric": i, tabindex: 0, role: "img",
      "aria-label": `${metric}, ${goal}: ${COMPARED.map((m) => `${METHODS[m].name} ${signed(improvement(dataset, m, i))}`).join(", ")} against standard diffusion` }, chart);
    svg("rect", { x: 0, y, width: WIDTH, height: ROW, class: "hit" }, row);
    svg("text", { x: 4, y: y + 21, class: "metric" }, row, compact ? shortName(metric) : metric);
    svg("text", { x: 4, y: y + 39, class: "goal" }, row, goal);
    COMPARED.forEach((m, k) => {
      const v = values[m][i], from = x(0), to = x(v), length = Math.abs(to - from);
      const r = Math.min(4, length), d = v < 0 ? -1 : 1, top = y + 11 + 16 * k, h = 14;
      svg("path", { d: `M${from},${top} H${to - d * r} Q${to},${top} ${to},${top + r} V${top + h - r} Q${to},${top + h} ${to - d * r},${top + h} H${from} Z`, fill: METHODS[m].color }, row);
      if (m === "dssd") svg("text", { x: compact ? WIDTH - 2 : to + d * 8, y: top + 12, class: "value", "text-anchor": compact || v < 0 ? "end" : "start" }, row, signed(v));
    });
    const focus = (event) => {
      highlight(i);
      const box = row.getBoundingClientRect();
      showTooltip(event.clientX ?? box.left + box.width / 2, event.clientY ?? box.top, `${metric} · ${goal}`,
        Object.keys(METHODS).map((method) => ({ color: METHODS[method].color, value: RESULTS[dataset][method][i], label: METHODS[method].name + (isBest(method, i) ? " ✓ Best" : "") })));
    };
    const blur = () => { highlight(null); hideTooltip(); };
    row.addEventListener("pointerdown", focus);
    row.addEventListener("pointermove", focus);
    row.addEventListener("pointerleave", blur);
    row.addEventListener("focus", focus);
    row.addEventListener("blur", blur);
  });
}

function highlight(i) {
  for (const node of document.querySelectorAll("#results [data-metric]")) {
    node.classList.toggle("active", i !== null && Number(node.dataset.metric) === i);
  }
}

function drawTable() {
  const { metrics } = RESULTS[dataset];
  const cell = (tag, text, i = null) => {
    const node = document.createElement(tag);
    node.textContent = text;
    if (i !== null) {
      node.dataset.metric = i;
      node.addEventListener("pointerenter", () => highlight(i));
      node.addEventListener("pointerleave", () => highlight(null));
    }
    return node;
  };
  const head = document.createElement("tr");
  const narrow = chart.clientWidth < 940;
  head.append(cell("th", "Method"), ...metrics.map(([name, d], i) => {
    const heading = cell("th", narrow ? shortName(name) : name, i);
    const goal = cell("span", direction(d));
    goal.className = "goal";
    heading.append(goal);
    heading.setAttribute("aria-label", `${name}, ${direction(d)} is better`);
    return heading;
  }));
  head.querySelectorAll("th").forEach((th) => (th.scope = "col"));
  const rows = Object.keys(METHODS).map((method) => {
    const row = document.createElement("tr");
    const name = cell("th", METHODS[method].name);
    name.scope = "row";
    const key = document.createElement("i");
    key.style.background = METHODS[method].color;
    name.prepend(key);
    row.append(name, ...metrics.map((_, i) => {
      const td = cell("td", RESULTS[dataset][method][i], i);
      if (isBest(method, i)) {
        td.className = "best";
        td.setAttribute("aria-label", `${td.textContent}, best score`);
      }
      return td;
    }));
    return row;
  });
  if (narrow) {
    const transpose = [head, ...rows].map(row => [...row.children]);
    const columns = transpose[0].map((_, i) => {
      const tr = document.createElement("tr");
      for (const cells of transpose) tr.append(cells[i]);
      return tr;
    });
    columns[0].firstChild.textContent = "Metric";
    columns[0].children[1].lastChild.textContent = "Standard";
    for (const th of columns[0].children) th.scope = "col";
    for (const row of columns.slice(1)) row.firstChild.scope = "row";
    $("thead", table).replaceChildren(columns[0]);
    $("tbody", table).replaceChildren(...columns.slice(1));
  } else {
    $("thead", table).replaceChildren(head);
    $("tbody", table).replaceChildren(...rows);
  }
}

function select(name) {
  const from = RESULTS[dataset].metrics === RESULTS[name].metrics ? shown : null;
  dataset = name;
  const to = view(name);
  hideTooltip();
  drawTable();
  cancel();
  cancel = animate(650, (p) => {
    const lerp = (a, b) => a + (b - a) * p;
    shown = {
      low: lerp(from?.low ?? to.low, to.low),
      high: lerp(from?.high ?? to.high, to.high),
      values: Object.fromEntries(COMPARED.map((m) => [m, to.values[m].map((v, i) => lerp(from?.values[m][i] ?? 0, v))])),
    };
    draw(shown);
  });
}

segmented($("#results-dataset"), select);
select("sevir");

// Dataset changes can change the SVG height. Rebuilding on those notifications
// would remove a row just as the user focuses it.
let chartWidth = chart.clientWidth;
new ResizeObserver(() => {
  if (chartWidth === chart.clientWidth) return;
  chartWidth = chart.clientWidth;
  if (shown) draw(shown);
  drawTable();
}).observe(chart);
