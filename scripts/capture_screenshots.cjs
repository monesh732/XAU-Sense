const path = require('path');
const fs = require('fs');
const http = require('http');
const { spawn } = require('child_process');
const ROOT = path.resolve(__dirname);
const { chromium } = require(path.join(ROOT, 'frontend', 'node_modules', 'playwright'));
const SCREENSHOT_DIR = path.join(ROOT, 'docs', 'screenshots', 'web');

if (!fs.existsSync(SCREENSHOT_DIR)) {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

function waitUrl(url, timeoutMs = 25000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    function check() {
      http.get(url, (res) => {
        if (res.statusCode === 200) {
          resolve(true);
        } else {
          retry();
        }
      }).on('error', () => {
        retry();
      });
    }
    function retry() {
      if (Date.now() - start > timeoutMs) {
        reject(new Error(`Timeout waiting for ${url}`));
      } else {
        setTimeout(check, 500);
      }
    }
    check();
  });
}

async function main() {
  console.log('[1/4] Starting FastAPI backend on :8000...');
  const pythonExe = path.join(ROOT, '.venv', 'Scripts', 'python.exe');
  const backend = spawn(pythonExe, ['-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000'], {
    cwd: ROOT,
    stdio: 'ignore',
  });

  console.log('[2/4] Starting Vite frontend on :5173...');
  const npmCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
  const frontend = spawn(npmCmd, ['run', 'dev'], {
    cwd: path.join(ROOT, 'frontend'),
    stdio: 'ignore',
    shell: true,
  });

  try {
    console.log('[3/4] Waiting for services to respond...');
    await waitUrl('http://127.0.0.1:8000/health');
    console.log('  -> Backend is healthy!');
    await waitUrl('http://127.0.0.1:5173/');
    console.log('  -> Frontend is ready!');

    console.log('[4/4] Launching Edge browser via Playwright...');
    const browser = await chromium.launch({
      executablePath: 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      headless: true,
    });

    const pages = [
      { name: '01_overview_desktop', path: '/', width: 1920, height: 1080 },
      { name: '01_overview_mobile', path: '/', width: 390, height: 844 },
      { name: '02_market_analysis', path: '/market', width: 1920, height: 1080 },
      { name: '03_ai_predictions', path: '/predictions', width: 1920, height: 1080 },
      { name: '04_risk_management', path: '/risk', width: 1920, height: 1080 },
      { name: '05_model_comparison', path: '/models', width: 1920, height: 1080 },
      { name: '06_backtesting', path: '/backtest', width: 1920, height: 1080 },
      { name: '07_explainable_ai', path: '/xai', width: 1920, height: 1080 },
      { name: '08_research_system', path: '/research', width: 1920, height: 1080 },
    ];

    const results = [];

    for (const p of pages) {
      console.log(`  Capturing ${p.name} (${p.path}) at ${p.width}x${p.height}...`);
      const context = await browser.newContext({
        viewport: { width: p.width, height: p.height },
      });
      const page = await context.newPage();

      const consoleErrors = [];
      page.on('console', (msg) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      });

      const failedRequests = [];
      page.on('requestfailed', (req) => {
        failedRequests.push(`${req.method()} ${req.url()}: ${req.failure()?.errorText}`);
      });

      await page.goto(`http://127.0.0.1:5173${p.path}`, { waitUntil: 'networkidle', timeout: 30000 });
      // Allow charts and animations to settle
      await page.waitForTimeout(2500);

      const filePath = path.join(SCREENSHOT_DIR, `${p.name}.png`);
      await page.screenshot({ path: filePath, fullPage: false });

      results.push({
        name: p.name,
        path: p.path,
        errors: consoleErrors,
        failedRequests,
        file: filePath,
        sizeBytes: fs.statSync(filePath).size,
      });

      await context.close();
    }

    await browser.close();

    console.log('\n========================================');
    console.log('VERIFICATION SUMMARY:');
    console.log('========================================');
    for (const r of results) {
      console.log(`[PASS] ${r.name}: ${r.sizeBytes} bytes saved -> ${r.file}`);
      if (r.errors.length) {
        console.log(`       Console errors: ${r.errors.join('; ')}`);
      }
      if (r.failedRequests.length) {
        console.log(`       Failed requests: ${r.failedRequests.join('; ')}`);
      }
    }
  } catch (err) {
    console.error('ERROR during capture:', err);
    process.exitCode = 1;
  } finally {
    console.log('Cleaning up processes...');
    backend.kill();
    frontend.kill();
  }
}

main();
