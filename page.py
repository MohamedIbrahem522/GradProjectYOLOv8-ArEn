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
      <div class="tags" id="tags"></div>
    </div>
  </div>

  <footer>
    Model: YOLOv8n pretrained on COCO (80 classes), confidence 0.5, image size 640.
    Runs on Render's free instance, which sleeps after 15 minutes idle, so the first request
    after a nap can take about a minute.<br>
    API: <code>POST /predict</code> with <code>{"image_data": "&lt;base64&gt;"}</code>, optional
    <code>accept-language: ar</code> header &middot; <a href="/docs">/docs</a> &middot;
    <a href="https://github.com/MohamedIbrahem522/GradProjectYOLOv8-ArEn">source on GitHub</a> &middot;
    <a href="https://my-portfolio-gamma-five-35.vercel.app/">portfolio</a>
  </footer>
</div>
<script>
const fileEl = document.getElementById('file');
const statusEl = document.getElementById('status');
const outEl = document.getElementById('out');
const imgEl = document.getElementById('annotated');
const tagsEl = document.getElementById('tags');
const langEl = document.getElementById('lang');

function show(labels, b64) {
  imgEl.src = 'data:image/jpeg;base64,' + b64;
  tagsEl.innerHTML = '';
  labels.forEach(t => {
    const s = document.createElement('span');
    s.className = 'tag';
    s.textContent = t;
    tagsEl.appendChild(s);
  });
  outEl.style.display = 'block';
}

async function detect(payload, label) {
  statusEl.textContent = label;
  document.getElementById('run').disabled = true;
  document.getElementById('sampleBtn').disabled = true;
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'accept-language': langEl.value},
      body: JSON.stringify({image_data: payload})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || data.detail || 'Request failed');
    show(data.class_names, data.image_data);
    statusEl.textContent = 'Detected ' + data.class_names.length + ' label(s).';
  } catch (err) {
    statusEl.textContent = 'Error: ' + err.message;
  } finally {
    document.getElementById('run').disabled = false;
    document.getElementById('sampleBtn').disabled = false;
  }
}

document.getElementById('liveBtn').addEventListener('click', () => { window.location.href = '/live'; });

document.getElementById('run').addEventListener('click', () => {
  const f = fileEl.files[0];
  if (!f) { statusEl.textContent = 'Pick an image first, or try the sample photo.'; return; }
  const reader = new FileReader();
  reader.onload = () => detect(String(reader.result).split(',')[1], 'Running the model...');
  reader.readAsDataURL(f);
});

document.getElementById('sampleBtn').addEventListener('click', async () => {
  statusEl.textContent = 'Loading the sample photo...';
  const res = await fetch('/sample.jpg');
  const blob = await res.blob();
  const reader = new FileReader();
  reader.onload = () => detect(String(reader.result).split(',')[1], 'Running the model...');
  reader.readAsDataURL(blob);
});
</script>
</body>
</html>
"""
