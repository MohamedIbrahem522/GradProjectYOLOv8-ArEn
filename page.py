HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YOLOv8 Object Detection Demo</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
         background: #0f172a; color: #e6edf7; }
  .wrap { max-width: 880px; margin: 0 auto; padding: 40px 20px 64px; }
  h1 { font-size: 30px; margin: 0 0 8px; letter-spacing: -0.4px; }
  p.lead { color: #9fb0c9; margin: 0 0 28px; line-height: 1.6; font-size: 15px; }
  .card { background: #16203a; border: 1px solid #24314f; border-radius: 14px; padding: 22px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  input[type=file] { color: #c8d5ea; font-size: 14px; }
  button { background: #2f6df6; color: #fff; border: 0; border-radius: 9px; padding: 11px 18px;
           font-size: 14px; font-weight: 600; cursor: pointer; }
  button.secondary { background: #24314f; }
  button:disabled { opacity: .55; cursor: default; }
  select { background: #0f172a; color: #e6edf7; border: 1px solid #24314f; border-radius: 9px; padding: 10px; }
  #status { color: #9fb0c9; font-size: 14px; min-height: 20px; margin-top: 14px; }
  #out { margin-top: 20px; display: none; }
  #out img { width: 100%; border-radius: 12px; border: 1px solid #24314f; display: block; }
  .tags { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .tag { background: #1d2b48; border: 1px solid #2c3d61; border-radius: 999px; padding: 6px 12px; font-size: 13px; }
  .stats { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; font-size: 13px; color: #9fb0c9; }
  .stats span { background: #1d2b48; border: 1px solid #2c3d61; border-radius: 999px; padding: 5px 11px; }
  .stats b { color: #e6edf7; font-weight: 600; }
  .stats[hidden] { display: none; }
  footer { margin-top: 30px; color: #7d8ea8; font-size: 13px; line-height: 1.7; }
  a { color: #7fb0ff; }
  code { background: #16203a; padding: 2px 6px; border-radius: 6px; font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>YOLOv8 Object Detection</h1>
  <p class="lead">Upload a photo and YOLOv8 draws a box around every object it finds, then lists what it saw.
  This is the API behind my graduation project (real-time object detection with YOLOv8, FastAPI and OpenCV).</p>

  <div class="card">
    <div class="row">
      <input type="file" id="file" accept="image/*">
      <button id="run">Detect objects</button>
      <button id="sampleBtn" class="secondary">Try the sample photo</button>
      <button id="liveBtn" class="secondary">Live camera</button>
      <select id="lang">
        <option value="en">English labels</option>
        <option value="ar">Arabic labels</option>
      </select>
    </div>
    <div id="status"></div>
    <div id="out">
      <img id="annotated" alt="Annotated detection result">
      <div class="stats" id="stats" hidden>
        <span>Inference <b id="ms">-</b></span>
        <span>Engine <b id="ep">-</b></span>
        <span>Input <b id="size">-</b></span>
        <span>Objects <b id="objs">0</b></span>
      </div>
      <div class="tags" id="tags"></div>
    </div>
  </div>

  <footer>
    Model: YOLOv8n pretrained on COCO (80 classes), confidence 0.35, IoU 0.45.
    The photo is detected inside your browser with onnxruntime-web, so it never leaves the tab
    and the result comes back in a fraction of a second. The server model
    (<code>POST /predict</code>, confidence 0.5) is only used when the browser model cannot load;
    it runs on Render's free instance, which sleeps after 15 minutes idle.<br>
    API: <code>POST /predict</code> with <code>{"image_data": "&lt;base64&gt;"}</code>, optional
    <code>accept-language: ar</code> header &middot; <a href="__API_BASE__/docs">/docs</a> &middot;
    <a href="https://github.com/MohamedIbrahem522/GradProjectYOLOv8-ArEn">source on GitHub</a> &middot;
    <a href="https://my-portfolio-gamma-five-35.vercel.app/">portfolio</a>
  </footer>
</div>
<script src="/static/detector.js"></script>
<script>
const API_BASE = '__API_BASE__';   // empty when the page is served by the API itself
const COCO_NAMES = __COCO_NAMES__;
const ARABIC = __AR_LABELS__;
const fileEl = document.getElementById('file');
const statusEl = document.getElementById('status');
const outEl = document.getElementById('out');
const imgEl = document.getElementById('annotated');
const tagsEl = document.getElementById('tags');
const langEl = document.getElementById('lang');

const statsEl = document.getElementById('stats');
const msEl = document.getElementById('ms');
const epEl = document.getElementById('ep');
const sizeEl = document.getElementById('size');
const objsEl = document.getElementById('objs');
const runEl = document.getElementById('run');
const sampleEl = document.getElementById('sampleBtn');

let modelPromise = null, modelError = null, busy = false, lastSource = null;

function setStatus(text) { statusEl.textContent = text; }

function setBusy(on) {
  runEl.disabled = on;
  sampleEl.disabled = on;
}

function setStats(msText, engine, size, count) {
  statsEl.hidden = false;
  msEl.textContent = msText;
  epEl.textContent = engine;
  sizeEl.textContent = size ? size + ' px' : '-';
  objsEl.textContent = String(count);
}

function showImage(src) {
  imgEl.src = src;
  outEl.style.display = 'block';
}

function showCanvas(canvas) {
  canvas.toBlob(function (blob) {
    if (imgEl.dataset.url) URL.revokeObjectURL(imgEl.dataset.url);
    const url = URL.createObjectURL(blob);
    imgEl.dataset.url = url;
    showImage(url);
  }, 'image/jpeg', 0.92);
}

function showTags(labels) {
  tagsEl.innerHTML = '';
  labels.forEach(t => {
    const s = document.createElement('span');
    s.className = 'tag';
    s.textContent = t;
    tagsEl.appendChild(s);
  });
}

/* Download the runtime and the model as soon as the page is up, so the first photo
   is detected without waiting. About 13 MB, cached by the browser afterwards. */
function startModel() {
  if (modelPromise) return modelPromise;
  if (!busy) setStatus('Preparing the in-browser model...');
  modelPromise = PhotoDetect.init({
    names: COCO_NAMES,
    arabic: ARABIC,
    onProgress: function (got, total) {
      if (busy) return;
      const mb = (got / 1048576).toFixed(1);
      setStatus('Preparing the in-browser model: ' + mb
        + (total ? ' of ' + (total / 1048576).toFixed(1) : '') + ' MB...');
    }
  }).then(function () {
    if (!busy) setStatus('Ready. The model runs in your browser, so a photo is detected in a fraction of a second.');
  }).catch(function (err) {
    modelError = err;
    if (!busy) setStatus('The in-browser model did not load (' + err.message
      + '). A photo will be sent to the server instead, which can be slow.');
  });
  return modelPromise;
}

window.addEventListener('load', function () { setTimeout(startModel, 0); });

/* Photo in the browser: same model, labels and confidence as the live page. */
async function detect(source) {
  busy = true;
  setBusy(true);
  lastSource = source;
  try {
    if (!PhotoDetect.ready()) {
      setStatus('Loading the model into your browser...');
      await startModel();
    }
    if (!PhotoDetect.ready()) throw modelError || new Error('the model is not loaded');
    setStatus('Running YOLOv8n in your browser...');
    const started = performance.now();
    const r = await PhotoDetect.detect(source, { lang: langEl.value });
    const total = Math.round(performance.now() - started);
    showCanvas(r.canvas);
    showTags(r.labels);
    setStats(Math.round(r.ms) + ' ms', r.engine, r.inputSize, r.dets.length);
    setStatus('Detected ' + r.dets.length + ' label(s) in ' + Math.round(r.ms)
      + ' ms in your browser (' + r.engine + ', ' + total + ' ms end to end).');
  } catch (err) {
    await detectOnServer(source, err);
  } finally {
    busy = false;
    setBusy(false);
  }
}

function readBase64(blob) {
  return new Promise(function (resolve, reject) {
    const reader = new FileReader();
    reader.onload = function () { resolve(String(reader.result).split(',')[1]); };
    reader.onerror = function () { reject(reader.error || new Error('could not read the file')); };
    reader.readAsDataURL(blob);
  });
}

/* Fallback only: the free Render instance sleeps after 15 minutes idle. */
async function detectOnServer(source, cause) {
  try {
    setStatus('The in-browser model is not available (' + (cause ? cause.message : 'unknown error')
      + '), so the photo is going to the server. The free instance sleeps, so this can take up to a minute...');
    const blob = source instanceof Blob ? source : await (await fetch(source)).blob();
    const payload = await readBase64(blob);
    const started = performance.now();
    const res = await fetch(API_BASE + '/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'accept-language': langEl.value},
      body: JSON.stringify({image_data: payload})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || data.detail || 'Request failed');
    const secs = (performance.now() - started) / 1000;
    showImage('data:image/jpeg;base64,' + data.image_data);
    showTags(data.class_names);
    setStats(secs.toFixed(1) + ' s', 'server', null, data.class_names.length);
    setStatus('Detected ' + data.class_names.length + ' label(s) in ' + secs.toFixed(1)
      + ' s on the server (fallback, because the browser model did not load).');
  } catch (err) {
    setStatus('Error: ' + err.message);
  }
}

document.getElementById('liveBtn').addEventListener('click', () => { window.location.href = '/live'; });

runEl.addEventListener('click', () => {
  const f = fileEl.files[0];
  if (!f) { setStatus('Pick an image first, or try the sample photo.'); return; }
  detect(f);
});

sampleEl.addEventListener('click', async () => {
  setStatus('Loading the sample photo...');
  try {
    const res = await fetch('/sample.jpg');
    if (!res.ok) throw new Error('the sample photo did not load (' + res.status + ')');
    detect(await res.blob());
  } catch (err) {
    setStatus('Error: ' + err.message);
  }
});

/* Re-run the last photo when the label language changes, so the boxes match the choice. */
langEl.addEventListener('change', () => { if (lastSource) detect(lastSource); });
</script>
</body>
</html>
"""
