// Forecast viewer. Each sprite has one column per frame and one row per entry of ROWS.
import { $, $$, onVisible, reducedMotion, segmented } from "./core.js";

const ROWS = ["Ground truth", "Standard diffusion", "DyDiff", "DSSD", "error", "error", "error"];
const DATASETS = {
  sevir: { frames: [1, 2, 3, 4, 5, 6], note: "SEVIR storm radar. 7 frames observed, 6 predicted." },
  turbulence: { frames: [1, 2, 3, 5, 7, 8, 9, 11], note: "Turbulence, vertical velocity. 4 frames observed, 11 predicted." },
  bair: { frames: [1, 3, 5, 7, 9, 11, 13, 15], note: "BAIR robot pushing. 1 frame observed, 15 predicted." },
  robonet: { frames: [1, 2, 3, 4, 6, 7, 8, 10], note: "RoboNet manipulation. 2 frames observed, 10 predicted." },
};
const viewer = $("#viewer");
const tiles = $$(".tile", viewer);
const slider = $("#frame");
const play = $("#play");
const state = { dataset: "sevir", view: "forecast", index: 0, playing: false };
let timer = null;

function render() {
  const { frames } = DATASETS[state.dataset];
  slider.value = state.index;
  $("#frame-value").textContent = `t+${frames[state.index]}`;
  slider.setAttribute("aria-valuetext", `t+${frames[state.index]}`);
  tiles.forEach((tile, i) => {
    const row = state.view === "error" && i > 0 ? i + 3 : i;
    tile.style.backgroundPosition = `${(100 * state.index) / (frames.length - 1)}% ${(100 * row) / (ROWS.length - 1)}%`;
    tile.setAttribute("aria-label", `${ROWS[i]}${row > 3 ? " absolute error" : ""} at t+${frames[state.index]}`);
  });
}

function selectDataset(name) {
  Object.assign(state, { dataset: name, index: 0 });
  const { frames, note } = DATASETS[name];
  slider.max = frames.length - 1;
  $("#dataset-note").textContent = note;
  tiles.forEach((tile) => {
    tile.style.backgroundImage = `url(assets/${name}.webp)`;
    tile.style.backgroundSize = `${100 * frames.length}% ${100 * ROWS.length}%`;
  });
  render();
}

function setPlaying(playing) {
  state.playing = playing;
  play.textContent = playing ? "Pause" : "Play";
  clearInterval(timer);
  if (playing) timer = setInterval(() => {
    state.index = (state.index + 1) % DATASETS[state.dataset].frames.length;
    render();
  }, 480);
}

segmented($("#dataset"), selectDataset);
segmented($("#view"), (value) => { state.view = value; render(); });
slider.addEventListener("input", () => { setPlaying(false); state.index = Number(slider.value); render(); });
let userPaused = reducedMotion;
play.addEventListener("click", () => { setPlaying(!state.playing); userPaused = !state.playing; });

// Moving across any tile scrubs through time in all of them.
tiles.forEach((tile) => {
  const scrub = (event) => {
    if (state.playing) setPlaying(false);
    const box = tile.getBoundingClientRect();
    const count = DATASETS[state.dataset].frames.length;
    state.index = Math.max(0, Math.min(count - 1, Math.floor(((event.clientX - box.left) / box.width) * count)));
    render();
  };
  tile.addEventListener("pointermove", scrub);
  tile.addEventListener("pointerdown", scrub);
  tile.addEventListener("pointerleave", () => { if (!userPaused) setPlaying(true); });
});
onVisible($("#tiles"), (visible) => { if (!userPaused) setPlaying(visible); }, 0.3);
selectDataset("sevir");
