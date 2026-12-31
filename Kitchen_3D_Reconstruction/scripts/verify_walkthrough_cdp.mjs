#!/usr/bin/env node
/**
 * Headless Browser CDP Verification Script for Kitchen 3D Walkthrough.
 *
 * Uses Node 25 built-in modules (http, fs, path, os, child_process, WebSocket)
 * with zero external npm dependencies.
 *
 * Usage:
 *   node scripts/verify_walkthrough_cdp.mjs --out <screenshot_dir>
 *   node scripts/verify_walkthrough_cdp.mjs --web-dir <path> --out <dir> --browser <exe>
 *
 * Exits 0 on full PASS, non-zero (1) on any error or assertion failure.
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.wasm': 'application/wasm',
};

function parseArgs(argv) {
  const args = {
    webDir: path.resolve(__dirname, '..', 'web_walkthrough'),
    outDir: null,
    browser: null,
    timeoutMs: 35000,
  };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--web-dir' && argv[i + 1]) args.webDir = path.resolve(argv[++i]);
    else if (k === '--out' && argv[i + 1]) args.outDir = path.resolve(argv[++i]);
    else if (k === '--browser' && argv[i + 1]) args.browser = argv[++i];
    else if (k === '--timeout' && argv[i + 1]) args.timeoutMs = Number(argv[++i]) || 35000;
  }
  if (!args.outDir) {
    args.outDir = path.join(os.tmpdir(), `kitchen_cdp_qa_${Date.now()}`);
  }
  return args;
}

function findBrowserExecutable(explicitPath) {
  if (explicitPath) {
    if (!fs.existsSync(explicitPath)) {
      throw new Error(`Specified browser executable not found: ${explicitPath}`);
    }
    return explicitPath;
  }
  const localAppData = process.env.LOCALAPPDATA || '';
  const candidates = [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    path.join(localAppData, 'Google\\Chrome\\Application\\chrome.exe'),
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  throw new Error(
    `Could not locate chrome.exe or msedge.exe in standard locations: ${candidates.join(', ')}`
  );
}

function startStaticServer(rootDir) {
  if (!fs.existsSync(rootDir)) {
    throw new Error(`web_walkthrough directory does not exist: ${rootDir}`);
  }
  const serverHttpErrors = [];
  const server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
    const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
    const resolved = path.resolve(rootDir, rel);
    if (!resolved.startsWith(path.resolve(rootDir))) {
      res.writeHead(403);
      res.end('Forbidden');
      return;
    }
    if (!fs.existsSync(resolved) || fs.statSync(resolved).isDirectory()) {
      if (rel === 'favicon.ico') {
        res.writeHead(204);
        res.end();
        return;
      }
      serverHttpErrors.push({ url: req.url, status: 404 });
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const ext = path.extname(resolved).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(resolved).pipe(res);
  });

  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port, serverHttpErrors });
    });
  });
}

async function launchBrowserCdp(browserExe, userDataDir) {
  const proc = spawn(
    browserExe,
    [
      '--headless=new',
      '--enable-webgl',
      '--use-gl=angle',
      '--remote-debugging-port=0',
      `--user-data-dir=${userDataDir}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--window-size=1440,900',
      '--mute-audio',
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] }
  );

  let stderrBuf = '';
  const browserWsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`Timed out waiting for DevTools WebSocket. stderr=${stderrBuf}`));
    }, 15000);

    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Browser exited prematurely with code ${code}. stderr=${stderrBuf}`));
    });

    proc.stderr.on('data', (chunk) => {
      stderrBuf += chunk.toString('utf8');
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
  });

  const httpBase = browserWsUrl.replace('ws://', 'http://').replace(/\/devtools\/browser\/.*/, '');
  const targetsResp = await fetch(`${httpBase}/json/list`);
  const targets = await targetsResp.json();
  const pageTarget = targets.find((t) => t.type === 'page') || targets[0];
  if (!pageTarget?.webSocketDebuggerUrl) {
    throw new Error(`No inspectable page target found: ${JSON.stringify(targets)}`);
  }

  const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', (e) => reject(new Error(`CDP WebSocket error: ${e?.message || e}`)), {
      once: true,
    });
  });

  let nextId = 1;
  const pending = new Map();
  const listeners = new Map();

  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
      else resolve(msg.result);
    } else if (msg.method && listeners.has(msg.method)) {
      for (const fn of listeners.get(msg.method)) fn(msg.params);
    }
  });

  const cdp = {
    call(method, params = {}) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        ws.send(JSON.stringify({ id, method, params }));
      });
    },
    on(event, fn) {
      if (!listeners.has(event)) listeners.set(event, []);
      listeners.get(event).push(fn);
    },
    close() {
      try {
        ws.close();
      } catch {
        // ignore
      }
    },
  };

  return { proc, cdp };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function evalInPage(cdp, expression) {
  const res = await cdp.call('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise: true,
  });
  if (res.exceptionDetails) {
    throw new Error(`Page eval exception: ${JSON.stringify(res.exceptionDetails)}`);
  }
  return res.result?.value;
}

async function capturePng(cdp, filePath) {
  const { data } = await cdp.call('Page.captureScreenshot', { format: 'png' });
  const buf = Buffer.from(data, 'base64');
  fs.writeFileSync(filePath, buf);
  return buf;
}

async function clickCenter(cdp, rect) {
  const x = Math.round(rect.x + rect.width / 2);
  const y = Math.round(rect.y + rect.height / 2);
  await cdp.call('Input.dispatchMouseEvent', {
    type: 'mouseMoved',
    x,
    y,
    button: 'none',
  });
  await cdp.call('Input.dispatchMouseEvent', {
    type: 'mousePressed',
    x,
    y,
    button: 'left',
    clickCount: 1,
  });
  await cdp.call('Input.dispatchMouseEvent', {
    type: 'mouseReleased',
    x,
    y,
    button: 'left',
    clickCount: 1,
  });
}

async function sendKeyHold(cdp, key, code, keyCode, holdMs = 250) {
  await cdp.call('Input.dispatchKeyEvent', {
    type: 'keyDown',
    key,
    code,
    windowsVirtualKeyCode: keyCode,
    nativeVirtualKeyCode: keyCode,
  });
  await sleep(holdMs);
  await cdp.call('Input.dispatchKeyEvent', {
    type: 'keyUp',
    key,
    code,
    windowsVirtualKeyCode: keyCode,
    nativeVirtualKeyCode: keyCode,
  });
}

// Shared DOM/ShadowDOM inspection script injected during evaluation
const DOM_HELPERS_JS = `
(() => {
  function walkRoots(root, out = []) {
    out.push(root);
    const els = root.querySelectorAll ? root.querySelectorAll('*') : [];
    for (const el of els) {
      if (el.shadowRoot) walkRoots(el.shadowRoot, out);
    }
    return out;
  }
  function queryAllDeep(selector) {
    const res = [];
    for (const r of walkRoots(document)) {
      if (r.querySelectorAll) res.push(...r.querySelectorAll(selector));
    }
    return res;
  }
  function isVisible(el) {
    if (!el) return false;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }
  window.__qaDeep = { walkRoots, queryAllDeep, isVisible };
})()
`;

async function main() {
  const args = parseArgs(process.argv.slice(2));
  fs.mkdirSync(args.outDir, { recursive: true });
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kitchen_cdp_profile_'));

  const browserExe = findBrowserExecutable(args.browser);
  const { server, port, serverHttpErrors } = await startStaticServer(args.webDir);
  const baseUrl = `http://127.0.0.1:${port}/index.html`;

  let proc = null;
  let cdp = null;

  const consoleErrors = [];
  const runtimeExceptions = [];
  const failedRequests = [];
  const networkRequests = new Map();
  let glbRequestOk = false;

  const report = {
    passed: false,
    url: baseUrl,
    webDir: args.webDir,
    outDir: args.outDir,
    browser: browserExe,
    checks: {},
    consoleErrors,
    runtimeExceptions,
    failedRequests,
    screenshots: [],
  };

  try {
    const launched = await launchBrowserCdp(browserExe, userDataDir);
    proc = launched.proc;
    cdp = launched.cdp;

    await cdp.call('Page.enable');
    await cdp.call('Runtime.enable');
    await cdp.call('Log.enable');
    await cdp.call('Network.enable');
    await cdp.call('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });

    cdp.on('Runtime.exceptionThrown', (params) => {
      const desc =
        params.exceptionDetails?.exception?.description ||
        params.exceptionDetails?.text ||
        JSON.stringify(params.exceptionDetails);
      runtimeExceptions.push(desc);
    });

    cdp.on('Runtime.consoleAPICalled', (params) => {
      if (params.type === 'error') {
        const text = (params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        consoleErrors.push(text);
      }
    });

    cdp.on('Log.entryAdded', (params) => {
      if (params.entry?.level === 'error') {
        consoleErrors.push(`${params.entry.source}: ${params.entry.text}`);
      }
    });

    cdp.on('Network.requestWillBeSent', (params) => {
      networkRequests.set(params.requestId, params.request.url);
    });

    cdp.on('Network.loadingFailed', (params) => {
      const url = networkRequests.get(params.requestId) || params.requestId;
      failedRequests.push({ url, reason: params.errorText, canceled: params.canceled });
    });

    cdp.on('Network.responseReceived', (params) => {
      const { url, status } = params.response;
      if (status >= 400) {
        failedRequests.push({ url, status });
      }
      if (url.toLowerCase().endsWith('kitchen_walkthrough.glb') && status === 200) {
        glbRequestOk = true;
      }
    });

    await cdp.call('Page.navigate', { url: baseUrl });

    // Wait for <kitchen-walkthrough>, canvas, and GLB readiness
    const deadline = Date.now() + args.timeoutMs;
    let readyInfo = null;
    while (Date.now() < deadline) {
      const glbFailed = failedRequests.find((r) =>
        String(r.url || '').toLowerCase().endsWith('.glb')
      );
      if (glbFailed) {
        throw new Error(`GLB asset request failed: ${JSON.stringify(glbFailed)}`);
      }
      await evalInPage(cdp, DOM_HELPERS_JS);
      readyInfo = await evalInPage(
        cdp,
        `(() => {
          const kw = document.querySelector('kitchen-walkthrough');
          const canvases = window.__qaDeep.queryAllDeep('canvas');
          const canvas = canvases.find(c => c.width > 0 && c.height > 0);
          const loadingEls = window.__qaDeep.queryAllDeep('[data-loading], .loading, .loader, [aria-busy="true"], [data-role="status"]');
          const stillLoading = loadingEls.some(el => {
            if (el.getAttribute('data-loading') === 'false' || el.getAttribute('aria-busy') === 'false') return false;
            if (el.classList.contains('is-hidden')) return false;
            return window.__qaDeep.isVisible(el);
          });
          const readyAttr = kw ? (kw.hasAttribute('ready') || kw.dataset.ready === 'true' || kw.dataset.state === 'ready') : false;
          const bodyText = document.body ? document.body.innerText : '';
          return {
            hasComponent: Boolean(kw),
            hasCanvas: Boolean(canvas),
            canvasSize: canvas ? [canvas.width, canvas.height] : null,
            stillLoading,
            readyAttr,
            hasTitle: bodyText.length > 0
          };
        })()`
      );

      if (readyInfo?.hasCanvas && !readyInfo.stillLoading && (glbRequestOk || readyInfo.readyAttr)) {
        // Give Three.js a few animation frames to draw after GLB parse
        await sleep(800);
        break;
      }
      await sleep(250);
    }

    if (!readyInfo?.hasCanvas || readyInfo.stillLoading || !glbRequestOk) {
      throw new Error(
        `Walkthrough failed to become ready within ${args.timeoutMs}ms: ${JSON.stringify({
          readyInfo,
          glbRequestOk,
        })}`
      );
    }

    report.checks.load_and_webgl = {
      passed: true,
      hasComponent: readyInfo.hasComponent,
      canvasSize: readyInfo.canvasSize,
      glbRequestOk,
    };

    const initialShotPath = path.join(args.outDir, '00_initial.png');
    await capturePng(cdp, initialShotPath);
    report.screenshots.push(initialShotPath);

    // 1. Test 5 camera tour presets
    const presetButtons = await evalInPage(
      cdp,
      `(() => {
        const btns = window.__qaDeep.queryAllDeep('button, [role="button"]');
        const presetRe = /entrance|hero|washer|sink|hob|hood|cook|produce|fridge|rear|window/i;
        const found = [];
        for (const b of btns) {
          if (!window.__qaDeep.isVisible(b)) continue;
          const hasAttr = b.hasAttribute('data-preset') || b.hasAttribute('data-camera-preset');
          const txt = (b.textContent || b.getAttribute('aria-label') || '').trim();
          if (hasAttr || presetRe.test(txt)) {
            const r = b.getBoundingClientRect();
            found.push({
              id: b.getAttribute('data-preset') || b.getAttribute('data-camera-preset') || txt,
              text: txt,
              rect: { x: r.x, y: r.y, width: r.width, height: r.height }
            });
          }
        }
        return found;
      })()`
    );

    if (!Array.isArray(presetButtons) || presetButtons.length < 5) {
      throw new Error(
        `Expected >= 5 visible camera preset buttons, found ${presetButtons?.length || 0}: ${JSON.stringify(presetButtons)}`
      );
    }

    const presetResults = [];
    let prevPresetBuf = null;
    for (let idx = 0; idx < 5; idx++) {
      const pBtn = presetButtons[idx];
      await clickCenter(cdp, pBtn.rect);
      await sleep(750);

      const stateAfter = await evalInPage(
        cdp,
        `(() => {
          const kw = document.querySelector('kitchen-walkthrough');
          const active = window.__qaDeep.queryAllDeep('[data-preset].is-active, [data-preset].active, [data-preset][aria-pressed="true"], [data-camera-preset].is-active, [data-camera-preset].active, [aria-current="true"]');
          const camState = kw && typeof kw.getCameraState === 'function' ? kw.getCameraState() : (window.__walkthroughState || null);
          return {
            activeIds: active.map(a => a.getAttribute('data-preset') || a.getAttribute('data-camera-preset') || a.textContent.trim()),
            camState
          };
        })()`
      );

      const slug = pBtn.id.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
      const shotPath = path.join(args.outDir, `01_preset_${idx + 1}_${slug}.png`);
      const buf = await capturePng(cdp, shotPath);
      report.screenshots.push(shotPath);

      const frameChanged = prevPresetBuf ? !buf.equals(prevPresetBuf) : true;
      if (!frameChanged) {
        throw new Error(`Preset ${idx + 1} (${pBtn.text}) produced an identical frame to previous preset.`);
      }
      prevPresetBuf = buf;
      presetResults.push({ preset: pBtn.text, ...stateAfter, shotPath });
    }
    report.checks.camera_presets = { passed: true, count: presetResults.length, presets: presetResults };

    // 2. Test toggling Orbit / Walkthrough mode
    const modeControls = await evalInPage(
      cdp,
      `(() => {
        const btns = window.__qaDeep.queryAllDeep('button, [role="button"]');
        const out = {};
        for (const b of btns) {
          if (!window.__qaDeep.isVisible(b)) continue;
          const m = b.getAttribute('data-mode') || b.getAttribute('data-nav-mode') || '';
          const txt = (b.textContent || b.getAttribute('aria-label') || '').trim();
          const r = b.getBoundingClientRect();
          const entry = { text: txt, mode: m, rect: { x: r.x, y: r.y, width: r.width, height: r.height } };
          if (/orbit/i.test(m) || /orbit/i.test(txt)) out.orbit = entry;
          if (/walk/i.test(m) || /walkthrough/i.test(txt)) out.walkthrough = entry;
          if (/mode/i.test(b.getAttribute('data-action') || '') || /orbit.*walk|walk.*orbit/i.test(txt)) out.toggle = entry;
        }
        return out;
      })()`
    );

    const orbitBtn = modeControls.orbit || modeControls.toggle;
    const walkBtn = modeControls.walkthrough || modeControls.toggle;
    if (!orbitBtn || !walkBtn) {
      throw new Error(`Could not locate Orbit/Walkthrough mode controls: ${JSON.stringify(modeControls)}`);
    }

    await clickCenter(cdp, orbitBtn.rect);
    await sleep(600);
    const orbitShot = path.join(args.outDir, '02_mode_orbit.png');
    const orbitBuf = await capturePng(cdp, orbitShot);
    report.screenshots.push(orbitShot);

    await clickCenter(cdp, walkBtn.rect);
    await sleep(600);
    const walkShot = path.join(args.outDir, '03_mode_walkthrough.png');
    const walkBuf = await capturePng(cdp, walkShot);
    report.screenshots.push(walkShot);

    if (orbitBuf.equals(walkBuf)) {
      throw new Error('Toggling between Orbit and Walkthrough mode produced identical frames.');
    }
    report.checks.mode_toggle = { passed: true, controls: Object.keys(modeControls) };

    // 3. Test WASD Input.dispatchKeyEvent in Walkthrough mode
    const canvasRect = await evalInPage(
      cdp,
      `(() => {
        const c = window.__qaDeep.queryAllDeep('canvas').find(el => el.width > 0 && el.height > 0);
        const r = c.getBoundingClientRect();
        return { x: r.x, y: r.y, width: r.width, height: r.height };
      })()`
    );
    await clickCenter(cdp, canvasRect);
    await sleep(150);
    const beforeWasdBuf = await capturePng(cdp, path.join(args.outDir, '04a_before_wasd.png'));
    const beforeState = await evalInPage(
      cdp,
      `(() => {
        const kw = document.querySelector('kitchen-walkthrough');
        return kw && typeof kw.getCameraState === 'function' ? kw.getCameraState() : null;
      })()`
    );

    await sendKeyHold(cdp, 'w', 'KeyW', 87, 300);
    await sendKeyHold(cdp, 'a', 'KeyA', 65, 200);
    await sendKeyHold(cdp, 's', 'KeyS', 83, 200);
    await sendKeyHold(cdp, 'd', 'KeyD', 68, 250);
    await sleep(300);

    const afterWasdPath = path.join(args.outDir, '04b_after_wasd.png');
    const afterWasdBuf = await capturePng(cdp, afterWasdPath);
    report.screenshots.push(afterWasdPath);
    const afterState = await evalInPage(
      cdp,
      `(() => {
        const kw = document.querySelector('kitchen-walkthrough');
        return kw && typeof kw.getCameraState === 'function' ? kw.getCameraState() : null;
      })()`
    );

    if (beforeWasdBuf.equals(afterWasdBuf)) {
      throw new Error('WASD Input.dispatchKeyEvent produced zero visual camera change.');
    }
    report.checks.wasd_navigation = {
      passed: true,
      beforeState,
      afterState,
    };

    // 4. Test R7 Confirmed / Estimated Dimension overlay toggle
    const dimBtn = await evalInPage(
      cdp,
      `(() => {
        const btns = window.__qaDeep.queryAllDeep('button, [role="button"], input[type="checkbox"]');
        for (const b of btns) {
          if (!window.__qaDeep.isVisible(b)) continue;
          const attr = (b.getAttribute('data-action') || b.getAttribute('data-overlay') || b.getAttribute('aria-label') || '').toLowerCase();
          const txt = (b.textContent || '').toLowerCase();
          if (attr.includes('dimension') || attr.includes('r7') || attr.includes('specs') || txt.includes('dimension') || txt.includes('measure') || txt.includes('r7') || txt.includes('specs')) {
            const r = b.getBoundingClientRect();
            return { text: b.textContent.trim(), rect: { x: r.x, y: r.y, width: r.width, height: r.height } };
          }
        }
        return null;
      })()`
    );

    if (!dimBtn) {
      throw new Error('Could not locate R7 Dimension overlay toggle button.');
    }

    await clickCenter(cdp, dimBtn.rect);
    await sleep(450);

    const overlayState = await evalInPage(
      cdp,
      `(() => {
        const roots = window.__qaDeep.walkRoots(document);
        const text = roots.map(r => (r.body ? r.body.innerText : r.textContent) || '').join('\\n');
        const drawers = window.__qaDeep.queryAllDeep('aside, [data-role="specs-drawer"], [data-overlay="dimensions"]');
        const drawerVisible = drawers.some(d => {
          const r = d.getBoundingClientRect();
          const st = getComputedStyle(d);
          return r.width > 50 && r.right > 50 && r.left < window.innerWidth && st.visibility !== 'hidden' && st.display !== 'none';
        });
        return { text, drawerVisible };
      })()`
    );
    const hasConfirmed = /confirmed/i.test(overlayState.text) && /1\.45/.test(overlayState.text);
    const hasEstimated = /estimated/i.test(overlayState.text);
    if (!hasConfirmed || !hasEstimated || !overlayState.drawerVisible) {
      throw new Error(
        `R7 Dimension overlay check failed: hasConfirmed=${hasConfirmed}, hasEstimated=${hasEstimated}, drawerVisible=${overlayState.drawerVisible}`
      );
    }

    const dimShot = path.join(args.outDir, '05_overlay_dimensions_r7.png');
    await capturePng(cdp, dimShot);
    report.screenshots.push(dimShot);
    report.checks.r7_dimension_overlay = {
      passed: true,
      hasConfirmed,
      hasEstimated,
      drawerVisible: overlayState.drawerVisible,
      shotPath: dimShot,
    };

    // 4b. Test 3D Pins toggle button ([data-action="toggle-pins"])
    const pinsBtn = await evalInPage(
      cdp,
      `(() => {
        const btns = window.__qaDeep.queryAllDeep('button, [role="button"]');
        for (const b of btns) {
          if (!window.__qaDeep.isVisible(b)) continue;
          const action = (b.getAttribute('data-action') || '').toLowerCase();
          const txt = (b.textContent || '').trim().toLowerCase();
          if (b.id === 'toggle-pins' || action === 'toggle-pins' || action === 'pins' || /3d\\s*pins/i.test(txt)) {
            const r = b.getBoundingClientRect();
            return { text: b.textContent.trim(), rect: { x: r.x, y: r.y, width: r.width, height: r.height } };
          }
        }
        return null;
      })()`
    );

    if (!pinsBtn) {
      throw new Error('Could not locate 3D Pins toggle button.');
    }

    await clickCenter(cdp, pinsBtn.rect);
    await sleep(350);

    const pinsOnState = await evalInPage(
      cdp,
      `(() => {
        const btn = window.__qaDeep.queryAllDeep('button[data-action="toggle-pins"], button[data-action="pins"], #toggle-pins')[0];
        const layer = window.__qaDeep.queryAllDeep('[data-role="pins-layer"], .kw-pins-layer')[0];
        const pins = window.__qaDeep.queryAllDeep('.kw-pin');
        const visiblePins = pins.filter(p => {
          const st = getComputedStyle(p);
          const r = p.getBoundingClientRect();
          return st.display !== 'none' && parseFloat(st.opacity) > 0.5 && r.width > 0 && r.height > 0;
        });
        const layerDisplay = layer ? getComputedStyle(layer).display : null;
        return {
          ariaPressed: btn ? btn.getAttribute('aria-pressed') : null,
          btnActive: btn ? btn.classList.contains('is-active') : false,
          layerHidden: layer ? layer.classList.contains('is-hidden') : true,
          layerDisplay,
          totalPinCount: pins.length,
          visiblePinCount: visiblePins.length,
          pinLabels: visiblePins.map(p => p.textContent.trim()),
        };
      })()`
    );

    if (
      pinsOnState.ariaPressed !== 'true' ||
      !pinsOnState.btnActive ||
      pinsOnState.layerHidden ||
      pinsOnState.layerDisplay === 'none' ||
      pinsOnState.visiblePinCount < 1
    ) {
      throw new Error(`3D Pins toggle ON check failed: ${JSON.stringify(pinsOnState)}`);
    }

    const pinsShot = path.join(args.outDir, '05b_overlay_3d_pins.png');
    await capturePng(cdp, pinsShot);
    report.screenshots.push(pinsShot);

    // Toggle 3D Pins back OFF and verify clean hide
    await clickCenter(cdp, pinsBtn.rect);
    await sleep(150);

    const pinsOffState = await evalInPage(
      cdp,
      `(() => {
        const btn = window.__qaDeep.queryAllDeep('button[data-action="toggle-pins"], button[data-action="pins"], #toggle-pins')[0];
        const layer = window.__qaDeep.queryAllDeep('[data-role="pins-layer"], .kw-pins-layer')[0];
        return {
          ariaPressed: btn ? btn.getAttribute('aria-pressed') : null,
          btnActive: btn ? btn.classList.contains('is-active') : true,
          layerHidden: layer ? layer.classList.contains('is-hidden') : false,
        };
      })()`
    );

    if (pinsOffState.ariaPressed !== 'false' || pinsOffState.btnActive || !pinsOffState.layerHidden) {
      throw new Error(`3D Pins toggle OFF check failed: ${JSON.stringify(pinsOffState)}`);
    }

    report.checks.pins_3d_toggle = {
      passed: true,
      totalPinCount: pinsOnState.totalPinCount,
      visiblePinCount: pinsOnState.visiblePinCount,
      pinLabels: pinsOnState.pinLabels,
      toggledOffCleanly: true,
      shotPath: pinsShot,
    };

    // 5. Zero errors assertion
    if (serverHttpErrors.length > 0) {
      failedRequests.push(...serverHttpErrors);
    }
    if (consoleErrors.length > 0 || runtimeExceptions.length > 0 || failedRequests.length > 0) {
      throw new Error(
        `Runtime errors detected: consoleErrors=${consoleErrors.length}, runtimeExceptions=${runtimeExceptions.length}, failedRequests=${failedRequests.length}`
      );
    }

    report.passed = true;
  } finally {
    if (cdp) cdp.close();
    if (proc) {
      try {
        proc.kill();
      } catch {
        // ignore
      }
    }
    await new Promise((r) => server.close(() => r()));
    await sleep(250);
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // ignore Windows handle release delay
    }
    const reportPath = path.join(args.outDir, 'cdp_report.json');
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), 'utf8');
    console.log(JSON.stringify(report, null, 2));
  }

  process.exit(report.passed ? 0 : 1);
}

main().catch((err) => {
  console.error('CDP VERIFICATION FAILED:', err?.stack || err);
  process.exit(1);
});
