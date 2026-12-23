import { $, $$, METHODS, onVisible, reducedMotion, segmented } from './core.js';

// Each column of a sprite is a lead time from the paper, not necessarily consecutive.
const DATASETS = {
  sevir: { frames: [1, 2, 3, 4, 5, 6], note: 'SEVIR storm radar. 7 frames observed, 6 predicted.' },
  turbulence: { frames: [1, 2, 3, 5, 7, 8, 9, 11], note: 'Turbulence, vertical velocity. 4 frames observed, 11 predicted.' },
  bair: { frames: [1, 3, 5, 7, 9, 11, 13, 15], note: 'BAIR robot pushing. 1 frame observed, 15 predicted.' },
  robonet: { frames: [1, 2, 3, 4, 6, 7, 8, 10], note: 'RoboNet manipulation. 2 frames observed, 10 predicted.' },
};
const names = ['Ground truth', METHODS.standard.name, METHODS.dydiff.name, METHODS.dssd.name];
const strip = $('#strip');
const comparison = $('#comparison');
const expand = $('#expand');
const tiles = $$('.tile', comparison);
const slider = $('#frame');
const play = $('#play');
let dataset, frames, index, errors = false;
let autoplay = !reducedMotion, visible = false, timer;

function show(node, row, column) {
  node.style.backgroundPosition = `${100 * column / (frames.length - 1)}% ${100 * row / 6}%`;
}

function render(at) {
  index = at;
  slider.value = index;
  const time = `t+${frames[index]}`;
  $('#frame-value').textContent = time;
  slider.setAttribute('aria-valuetext', time);
  [...strip.children].forEach((button, i) => button.setAttribute('aria-pressed', !comparison.hidden && i === index));
  tiles.forEach((tile, i) => {
    const error = errors && i > 0;
    show(tile, error ? i + 3 : i, index);
    tile.setAttribute('aria-label', `${names[i]}${error ? ' absolute error' : ''} at ${time}`);
  });
}

function playback() {
  clearInterval(timer);
  play.textContent = autoplay ? 'Pause' : 'Play';
  if (visible && autoplay && !comparison.hidden) {
    timer = setInterval(() => render((index + 1) % frames.length), 540);
  }
}

function toggle(open, at) {
  comparison.hidden = !open;
  expand.setAttribute('aria-expanded', open);
  expand.textContent = open ? 'Hide comparison' : 'Compare methods';
  if (at !== undefined) autoplay = false;
  render(at ?? index);
  playback();
}

function selectDataset(name) {
  dataset = DATASETS[name];
  frames = dataset.frames;
  slider.max = frames.length - 1;
  $('#dataset-note').textContent = dataset.note;
  strip.style.setProperty('--count', frames.length);
  strip.style.setProperty('--half', frames.length / 2);
  strip.replaceChildren();
  frames.forEach((frame, i) => {
    const button = document.createElement('button');
    const still = document.createElement('span');
    still.className = 'still';
    show(still, 3, i);
    button.append(still, `t+${frame}`);
    button.setAttribute('aria-label', `Compare forecasts at t+${frame}`);
    button.setAttribute('aria-controls', 'comparison');
    button.addEventListener('click', () => toggle(true, i));
    strip.append(button);
  });
  for (const tile of [...tiles, ...$$('.still', strip)]) {
    tile.style.backgroundImage = `url(assets/${name}.webp)`;
    tile.style.backgroundSize = `${100 * frames.length}% 700%`;
  }
  render(0);
}

segmented($('#dataset'), selectDataset);
segmented($('#view'), (value) => { errors = value === 'error'; render(index); });
expand.addEventListener('click', () => toggle(comparison.hidden));
play.addEventListener('click', () => { autoplay = !autoplay; playback(); });
slider.addEventListener('input', () => { autoplay = false; playback(); render(Number(slider.value)); });
tiles.forEach((tile) => {
  function scrub(event) {
    const box = tile.getBoundingClientRect();
    const pos = Math.floor((event.clientX - box.left) / box.width * frames.length);
    clearInterval(timer);
    render(Math.max(0, Math.min(frames.length - 1, pos)));
  }
  tile.addEventListener('pointermove', scrub);
  tile.addEventListener('pointerdown', scrub);
  tile.addEventListener('pointerleave', playback);
});
selectDataset($('#dataset [aria-pressed=true]').value);
// Play as soon as the controls are visible, even if the frames are below the fold.
onVisible(comparison, (shown) => { visible = shown; playback(); }, 0);
