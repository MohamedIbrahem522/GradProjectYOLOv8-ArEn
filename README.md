# Graduation Project - YOLOv8 Object Detection

Real-time object detection with YOLOv8, FastAPI and OpenCV, from my CS graduation project at HTI.

**Live demo:** https://gradprojectyolov8-aren.onrender.com

Free Render hosting, so the service sleeps when idle: the first load can take about a minute while it wakes up.

Open the demo, upload a photo (or press "Try the sample photo") and the model draws a box around every
object it finds and lists the class names. The language selector switches the labels between English
and Arabic.

**Live camera:** [/live](https://gradprojectyolov8-aren.onrender.com/live) opens the camera and draws the
boxes on the video as things move, on a laptop or a phone (front/back camera switch). There the model runs
inside the browser with onnxruntime-web (640x640 on WebGPU, 416x416 on the CPU runtime), so the frames
never leave the device and nothing is sent to the server while it runs; the page only fetches the model
file once. If the camera is refused or missing, the page falls back to the same upload flow.

## Endpoints

- `GET /` - the upload page
- `GET /live` - the live camera page (YOLOv8n runs in the browser)
- `GET /static/yolov8n.onnx` - the browser model, exported from `yolov8n.pt`
- `POST /predict` - body `{ "image_data": "<base64 image>" }`, optional header `accept-language: ar`.
  Returns `{ "class_names": [...], "image_data": "<base64 JPEG of the annotated image>" }`.
- `GET /sample` - run the model on the bundled sample photo
- `GET /health` - status and model name
- `GET /docs` - the generated Swagger UI

```bash
curl -X POST https://gradprojectyolov8-aren.onrender.com/predict \
  -H "Content-Type: application/json" \
  -H "accept-language: en" \
  -d "{\"image_data\":\"$(base64 -w0 bus.jpg)\"}"
```

A real response for a bus photo: `class_names: ["bus", "person", "person", "person"]`, plus the same
image back with the boxes drawn.

## Stack

Python, FastAPI, Uvicorn, Ultralytics YOLOv8 (`yolov8n.pt`), Pillow, NumPy, PyTorch (CPU).
Arabic labels come from a built-in COCO class translation, so no external translation service is called.
The live page runs the same model in the browser through onnxruntime-web (WASM or WebGPU), loaded from a
CDN; `yolov8n.onnx` is exported with `yolo export model=yolov8n.pt format=onnx imgsz=640 dynamic=True`.

## Run it locally

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

## Deploy

`render.yaml` describes the free Render web service: CPU-only torch wheels, weights downloaded during
the build, then `uvicorn` on `$PORT`. The free instance has 512MB of RAM, which is enough for YOLOv8n
(about 340MB peak) but the service sleeps after 15 minutes idle, so the first request after a sleep
takes around a minute.

Author: Mohamed Ibrahem - [GitHub](https://github.com/MohamedIbrahem522) - [Portfolio](https://my-portfolio-gamma-five-35.vercel.app/)
