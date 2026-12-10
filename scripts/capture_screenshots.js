const { chromium } = require('playwright');
// Usage: node scripts/capture_screenshots.js <outdir> <scale> <viewportHeight> [page ...]
// Requires a running app (streamlit run app/streamlit_app.py) and Playwright.
const [outdir, scale, h, ...pages] = process.argv.slice(2);
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: +h }, deviceScaleFactor: +scale });
  for (const path of pages) {
    await p.goto('http://localhost:8501/' + path, { waitUntil: 'networkidle' });
    await p.waitForTimeout(5000);
    for (let i = 0; i < 40; i++) {
      const busy = await p.$('[data-testid="stStatusWidget"]');
      const skel = await p.$$('[data-testid="stSkeleton"]');
      if (!busy && skel.length === 0) break;
      await p.waitForTimeout(1500);
    }
    await p.waitForTimeout(3000);
    const n = await p.$$eval('.js-plotly-plot', e => e.length);
    const ex = await p.$$eval('[data-testid="stException"]', els => els.map(e => e.innerText.slice(0, 1500)));
    console.log(`=== ${path}: plots=${n} exceptions=${ex.length}`);
    ex.forEach(e => console.log(e));
    await p.screenshot({ path: `${outdir}/s_${path || 'home'}.png` });
  }
  await b.close();
})();
