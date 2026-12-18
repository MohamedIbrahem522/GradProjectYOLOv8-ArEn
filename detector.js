/* YOLOv8n photo detection that runs inside the browser.
 *
 * The upload page (/) and the photo card on the live page (/live) both use this, so a
 * photo is detected by the same model, with the same labels and the same confidence
 * settings as the live camera view. Nothing is uploaded: the photo never leaves the
 * tab. The server (/predict) is only a fallback for when the browser model cannot load.
 */
(function (global) {
  'use strict';

  var ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  var MODEL_URL = '/static/yolov8n.onnx';
  var CONF = 0.45;             // only boxes the model is actually sure about
  var IOU = 0.45;              // NMS threshold
  var MAX_BOXES = 12;          // never draw more than this, however busy the frame
  var INPUT_WASM = 416;        // camera frames: keeps the loop responsive on a phone
  var INPUT_PHOTO = 640;       // stills: one shot, so spend the time on accuracy

  var names = [], arabic = {}, onProgress = null;
  var session = null, engine = null, inputSize = INPUT_WASM, modelBuf = null;
  var ortLoaded = false, booting = null, work = null;

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = src;
      s.crossOrigin = 'anonymous';
      s.onload = resolve;
      s.onerror = function () { reject(new Error('Could not load ' + src)); };
      document.head.appendChild(s);
    });
  }

  async function gpuAdapter() {
    if (!navigator.gpu || !navigator.gpu.requestAdapter) return null;
    try { return await navigator.gpu.requestAdapter(); } catch (e) { return null; }
  }

  async function fetchModel(url, report) {
    var res = await fetch(url);
    if (!res.ok) throw new Error('model download failed (' + res.status + ')');
    var total = Number(res.headers.get('content-length') || 0);
    if (!res.body || !res.body.getReader) return await res.arrayBuffer();
    var reader = res.body.getReader();
    var chunks = [], got = 0;
    for (;;) {
      var step = await reader.read();
      if (step.done) break;
      chunks.push(step.value);
      got += step.value.length;
      if (report) report(got, total);
    }
    var out = new Uint8Array(got), off = 0;
    for (var i = 0; i < chunks.length; i++) { out.set(chunks[i], off); off += chunks[i].length; }
    return out.buffer;
  }

  async function boot() {
    if (!ortLoaded) {
      await loadScript(ORT_BASE + 'ort.wasm.min.js');
      ort.env.wasm.wasmPaths = ORT_BASE;
      // Shared memory needs a cross-origin isolated page; without it the runtime stays on one thread.
      ort.env.wasm.numThreads = global.crossOriginIsolated
        ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;
      ort.env.logLevel = 'error';
      ortLoaded = true;
    }
    modelBuf = await fetchModel(MODEL_URL, onProgress);
    // WASM only. onnxruntime-web's WebGPU backend answers with an all-zero tensor on
    // some phone GPUs: every anchor comes back at sigmoid(0) = 0.50, which draws a
    // dozen boxes all labelled the same class at exactly 50%. It was also slower than
    // WASM on the phones we measured, so it buys nothing.
    session = await ort.InferenceSession.create(modelBuf, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    engine = 'WASM';
    inputSize = INPUT_WASM;
  }

  /* A backend that hands back an all-zero output has not seen the picture at all:
   * sigmoid(0) is 0.50 for every anchor and every class. Detect that instead of
   * drawing its guesses as if they were detections. */
  function blind(data) {
    var mn = Infinity, mx = -Infinity;
    for (var i = 0; i < data.length; i += 97) { var v = data[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    return !(mx - mn > 1e-4);
  }

  function dims(src) {
    return {
      w: src.videoWidth || src.naturalWidth || src.width || 0,
      h: src.videoHeight || src.naturalHeight || src.height || 0
    };
  }

  function preprocess(bitmap) {
    var S = inputSize;
    var size = dims(bitmap);
    // A video element reports 0 until it has real frames. Feeding that through would
    // letterbox nothing and hand the model a flat grey square, which it answers with
    // hundreds of 50% boxes. Skip the frame instead.
    if (!size.w || !size.h) return null;
    if (!work) work = document.createElement('canvas');
    if (work.width !== S) { work.width = S; work.height = S; }
    var ctx = work.getContext('2d', { willReadFrequently: true });
    var s = Math.min(S / size.w, S / size.h);
    var nw = Math.round(size.w * s), nh = Math.round(size.h * s);
    var dx = Math.floor((S - nw) / 2), dy = Math.floor((S - nh) / 2);
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, S, S);
    ctx.drawImage(bitmap, dx, dy, nw, nh);
    var px = ctx.getImageData(0, 0, S, S).data;
    var plane = S * S;
    var f = new Float32Array(3 * plane);
    for (var i = 0, p = 0; i < plane; i++, p += 4) {
      f[i] = px[p] / 255;
      f[plane + i] = px[p + 1] / 255;
      f[2 * plane + i] = px[p + 2] / 255;
    }
    var mn = 1, mx = 0;
    for (var k = 0; k < f.length; k += 37) { var v = f[k]; if (v < mn) mn = v; if (v > mx) mx = v; }
    return {
      tensor: new ort.Tensor('float32', f, [1, 3, S, S]),
      s: s, dx: dx, dy: dy, w: size.w, h: size.h,
      flat: (mx - mn) < 0.02
    };
  }

  function iou(a, b) {
    var x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    var x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    var w = Math.max(0, x2 - x1), h = Math.max(0, y2 - y1);
    var inter = w * h;
    var union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return union > 0 ? inter / union : 0;
  }

  function postprocess(out, pre) {
    var dims = out.dims;
    var n = dims[2], rows = dims[1], classes = rows - 4;
    var data = out.data;
    var boxes = [];
    for (var i = 0; i < n; i++) {
      var best = -1, bestScore = 0;
      for (var c = 0; c < classes; c++) {
        var v = data[(4 + c) * n + i];
        if (v > bestScore) { bestScore = v; best = c; }
      }
      if (bestScore < CONF) continue;
      var cx = data[i], cy = data[n + i], bw = data[2 * n + i], bh = data[3 * n + i];
      boxes.push({
        cls: best,
        score: bestScore,
        xyxy: [
          (cx - bw / 2 - pre.dx) / pre.s,
          (cy - bh / 2 - pre.dy) / pre.s,
          (cx + bw / 2 - pre.dx) / pre.s,
          (cy + bh / 2 - pre.dy) / pre.s
        ]
      });
    }
    boxes.sort(function (a, b) { return b.score - a.score; });
    var kept = [];
    for (var j = 0; j < boxes.length; j++) {
      var box = boxes[j], drop = false;
      for (var k = 0; k < kept.length; k++) {
        if (kept[k].cls === box.cls && iou(kept[k].xyxy, box.xyxy) > IOU) { drop = true; break; }
      }
      if (!drop) kept.push(box);
      if (kept.length >= MAX_BOXES) break;
    }
    return kept;
  }

  function label(name, lang) {
    if (lang === 'ar') return arabic[name] || name;
    return name;
  }

  function draw(bitmap, dets, lang) {
    var w = bitmap.width, h = bitmap.height;
    var canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0, w, h);

    var long = Math.max(w, h);
    var lw = Math.max(2, Math.round(long / 320));
    var fs = Math.max(12, Math.round(long / 48));
    var pad = Math.round(fs * 0.45);
    var chipH = Math.round(fs * 1.55);
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#0f7a4d';
    ctx.font = '600 ' + fs + 'px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, "Noto Sans Arabic", Tahoma, sans-serif';
    ctx.direction = lang === 'ar' ? 'rtl' : 'ltr';
    ctx.textAlign = lang === 'ar' ? 'right' : 'left';

    var chips = [];
    for (var i = 0; i < dets.length; i++) {
      var d = dets[i];
      var x1 = d.xyxy[0], y1 = d.xyxy[1];
      var bw = Math.max(1, d.xyxy[2] - x1), bh = Math.max(1, d.xyxy[3] - y1);
      ctx.strokeRect(x1, y1, bw, bh);

      var text = label(names[d.cls], lang) + ' ' + Math.round(d.score * 100) + '%';
      var tw = Math.min(w, ctx.measureText(text).width + pad * 2);
      var tx = Math.max(0, Math.min(x1, w - tw));
      var ty = y1 > chipH ? y1 - chipH : y1;
      var guard = 0, clash = true;
      while (clash && guard++ < 12) {
        clash = false;
        for (var c = 0; c < chips.length; c++) {
          var r = chips[c];
          if (tx < r.x + r.w && tx + tw > r.x && ty < r.y + chipH && ty + chipH > r.y) {
            clash = true;
            ty += chipH;
            break;
          }
        }
      }
      if (ty + chipH > h) ty = Math.max(0, h - chipH);
      chips.push({ x: tx, y: ty, w: tw });
      ctx.fillStyle = 'rgba(15,122,77,0.94)';
      ctx.fillRect(tx, ty, tw, chipH);
      ctx.fillStyle = '#fff';
      ctx.fillText(text, lang === 'ar' ? tx + tw - pad : tx + pad, ty + Math.round(chipH * 0.72));
    }
    return canvas;
  }

  function loadImage(src) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = function () { reject(new Error('the image could not be read')); };
      img.src = src;
    });
  }

  async function toBitmap(source) {
    if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) return source;
    // A phone photo is stored sideways with an EXIF orientation tag. An <img> is the
    // one decoder every browser applies that tag to, so the model sees exactly the
    // picture the page shows. createImageBitmap ignored the tag here and the model was
    // reading the scene on its side.
    if (source instanceof Blob || typeof source === 'string') {
      var url = typeof source === 'string' ? source : URL.createObjectURL(source);
      try {
        return await loadImage(url);
      } finally {
        if (typeof source !== 'string') setTimeout(function () { URL.revokeObjectURL(url); }, 0);
      }
    }
    return await createImageBitmap(source);
  }

  global.PhotoDetect = {
    ready: function () { return !!session; },
    engine: function () { return engine; },
    inputSize: function () { return inputSize; },

    /* Download the runtime and the model once, then keep the session for the page. */
    init: function (opts) {
      opts = opts || {};
      if (opts.names) names = opts.names;
      if (opts.arabic) arabic = opts.arabic;
      if (opts.onProgress) onProgress = opts.onProgress;
      if (!booting) booting = boot();
      return booting;
    },

    /* Take over the session the live page already built for its camera. */
    adopt: function (opts) {
      opts = opts || {};
      if (opts.names) names = opts.names;
      if (opts.arabic) arabic = opts.arabic;
      session = opts.session || null;
      engine = opts.engine || 'WASM';
      inputSize = opts.inputSize || INPUT_WASM;
      booting = Promise.resolve();
      return booting;
    },

    /* Detect one video frame: boxes in source pixels, no drawing. */
    detectFrame: async function (source) {
      if (!session) await (booting || (booting = boot()));
      if (!session) throw new Error('the model is not loaded');
      var pre = preprocess(source);
      if (!pre || pre.flat) {
        return { dets: [], ms: 0, width: pre ? pre.w : 0, height: pre ? pre.h : 0,
                 skipped: true, engine: engine, inputSize: inputSize };
      }
      var feeds = {};
      feeds[session.inputNames[0]] = pre.tensor;
      var t0 = performance.now();
      var results = await session.run(feeds);
      var ms = performance.now() - t0;
      var out = results[session.outputNames[0]];
      if (blind(out.data)) {
        return { dets: [], ms: ms, width: pre.w, height: pre.h, skipped: true,
                 engine: engine, inputSize: inputSize, blind: true };
      }
      return {
        dets: postprocess(out, pre),
        ms: ms,
        width: pre.w,
        height: pre.h,
        engine: engine,
        inputSize: inputSize
      };
    },

    /* Detect one photo. Returns the annotated canvas plus the boxes and the inference time. */
    detect: async function (source, opts) {
      if (!session) await (booting || (booting = boot()));
      if (!session) throw new Error('the model is not loaded');
      var bitmap = await toBitmap(source);
      var was = inputSize;
      inputSize = INPUT_PHOTO;                 // a still is worth the extra time
      var pre;
      try { pre = preprocess(bitmap); } finally { inputSize = was; }
      if (!pre) throw new Error('the image could not be read');
      var feeds = {};
      feeds[session.inputNames[0]] = pre.tensor;
      var t0 = performance.now();
      var results = await session.run(feeds);
      var ms = performance.now() - t0;
      var out = results[session.outputNames[0]];
      if (blind(out.data)) throw new Error('the model returned no usable output');
      var dets = postprocess(out, pre);
      var lang = (opts && opts.lang) || 'en';
      return {
        canvas: draw(bitmap, dets, lang),
        dets: dets,
        ms: ms,
        engine: engine,
        inputSize: INPUT_PHOTO,
        labels: dets.map(function (d) { return label(names[d.cls], lang); })
      };
    }
  };
})(window);
