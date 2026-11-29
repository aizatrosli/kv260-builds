// Builds slides.html (one self-contained page) and slides.pdf from source/.
// Usage: node build.js            (needs Playwright with Chromium)
const fs = require('fs');
const path = require('path');

const here = __dirname;
const src = path.join(here, 'source');
const deck = JSON.parse(fs.readFileSync(path.join(src, 'deck.json'), 'utf8'));
const css = fs.readFileSync(path.join(src, 'deck.css'), 'utf8');
const slides = deck.order
  .map(id => fs.readFileSync(path.join(src, 'slides', id + '.html'), 'utf8').trim())
  .join('\n');
const fonts = Object.values(deck.faces)
  .map(f => `<link rel="stylesheet" href="${f.href}">`)
  .join('\n');

// Base rules: fixed 1920x1080 slides, notes hidden on screen, page breaks for print.
const base = `
* { margin: 0; box-sizing: content-box; }
html { background: #0B151C; }
body > section { width: 1920px; height: 1080px; overflow: hidden; box-sizing: border-box; position: relative; margin: 0 auto 24px; }
aside { display: none; }
table { width: 100%; border-collapse: separate; border-spacing: 0; border-top: 2px solid #0003; }
th, td { padding: .35em .6em; text-align: left; border-bottom: 2px solid #0003; }
th { font-weight: 600; }
x-shape { display: block; }
x-shape[kind="arrow-right"] { clip-path: polygon(0 30%, 60% 30%, 60% 0, 100% 50%, 60% 100%, 60% 70%, 0 70%); }
x-shape[kind="arrow-left"] { clip-path: polygon(100% 30%, 40% 30%, 40% 0, 0 50%, 40% 100%, 40% 70%, 100% 70%); }
@media print {
  @page { size: 1920px 1080px; margin: 0; }
  html { background: none; }
  body { zoom: 1 !important; }
  body > section { margin: 0; break-after: page; }
  .rise, .fade { animation: none !important; }
}`;

// Scale the 1920px slides to the window width. Arrow keys and PageUp/PageDown move one slide.
const script = `
(function () {
  function fit() { document.body.style.zoom = Math.min(1, (window.innerWidth - 16) / 1920); }
  window.addEventListener('resize', fit); fit();
  var s = Array.prototype.slice.call(document.querySelectorAll('body > section'));
  function cur() { var y = window.scrollY + 10, i = 0; s.forEach(function (e, k) { if (e.offsetTop * (parseFloat(document.body.style.zoom) || 1) <= y) i = k; }); return i; }
  document.addEventListener('keydown', function (e) {
    var d = (e.key === 'ArrowRight' || e.key === 'ArrowDown' || e.key === 'PageDown' || e.key === ' ') ? 1 :
            (e.key === 'ArrowLeft' || e.key === 'ArrowUp' || e.key === 'PageUp') ? -1 : 0;
    if (!d) return; e.preventDefault();
    var n = s[Math.max(0, Math.min(s.length - 1, cur() + d))]; n.scrollIntoView({ block: 'start' });
  });
})();`;

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${deck.title}</title>
${fonts}
<style>${base}
${css}</style>
</head>
<body>
${slides}
<script>${script}</script>
</body>
</html>
`;
fs.writeFileSync(path.join(here, 'slides.html'), html);
console.log('wrote slides.html (' + deck.order.length + ' slides)');

(async () => {
  let chromium;
  try { ({ chromium } = require('playwright')); } catch (e) { console.log('playwright not found: skipped slides.pdf'); return; }
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto('file://' + path.join(here, 'slides.html'), { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({ path: path.join(here, 'slides.pdf'), width: '1920px', height: '1080px', printBackground: true });
  await browser.close();
  console.log('wrote slides.pdf');
})();
