// Decorative wavefronts at the edges of the paper title. The dots disperse
// toward the text. A fixed seed keeps the texture still across resizes.
const canvas = document.getElementById('currents');
const ctx = canvas.getContext('2d');

function draw() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const scale = Math.min(devicePixelRatio, 2);
  canvas.width = width * scale;
  canvas.height = height * scale;
  ctx.scale(scale, scale);
  let seed = 67;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const span = width < 760 ? width * .21 : Math.min(width * .39, 720);
  for (const right of [false, true]) {
    ctx.save();
    if (right) { ctx.translate(width, 0); ctx.scale(-1, 1); }
    for (let row = 0; row < 54; row++) {
      const v = row / 53;
      const tone = right ? 253 - 48 * v : 192 + 61 * v;
      ctx.fillStyle = `hsl(${tone} 81% 57%)`;
      for (let x = 0; x < span; x += 4.2) {
        const t = x / span;
        const phase = (right ? 1.7 : -.2) + t * 6 + v * 2;
        const band = .64 + .16 * Math.sin(phase) + .17 * (v - .5) + .12 * Math.sin(phase * 1.5 - v * 4);
        const fade = (1 - t ** 1.6) ** 2;
        const jitter = 1.5 + 125 * t ** 2 + (random() < .1 ? 94 : 0);
        const px = x + (random() - .5) * jitter;
        const py = height * band + (random() - .5) * jitter;
        ctx.globalAlpha = fade * (.38 + random() * .52) * (width < 760 ? .38 : 1);
        ctx.beginPath();
        ctx.arc(px, py, .55 + random() * .67, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
}
new ResizeObserver(draw).observe(canvas);
