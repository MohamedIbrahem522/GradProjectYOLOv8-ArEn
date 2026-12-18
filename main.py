"""YOLOv8 object detection demo (graduation project, Mohamed Ibrahem).

POST /predict takes a base64 image and returns the annotated image plus the
detected class names. Pass `accept-language: ar` for Arabic class names.
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

from page import HTML_PAGE

MODEL_PATH = "yolov8n.pt"
ONNX_PATH = Path(__file__).with_name("yolov8n.onnx")
LIVE_PATH = Path(__file__).with_name("live.html")
DETECTOR_PATH = Path(__file__).with_name("detector.js")

app = FastAPI(title="YOLOv8 Object Detection API", version="1.0.0")

# The two pages are also served from Cloudflare Pages (no cold start). They call
# /predict cross-origin only on the fallback path, so the API allows those origins.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://[a-z0-9-]+\.pages\.dev",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "accept-language"],
)

model = YOLO(MODEL_PATH)

ARABIC = {
    "person": "شخص", "bicycle": "دراجة هوائية", "car": "سيارة", "motorcycle": "دراجة نارية",
    "airplane": "طائرة", "bus": "أتوبيس", "train": "قطار", "truck": "شاحنة", "boat": "قارب",
    "traffic light": "إشارة مرور", "fire hydrant": "صنبور حريق", "stop sign": "علامة توقف",
    "parking meter": "عداد انتظار", "bench": "مقعد", "bird": "طائر", "cat": "قطة",
    "dog": "كلب", "horse": "حصان", "sheep": "خروف", "cow": "بقرة", "elephant": "فيل",
    "bear": "دب", "zebra": "حمار وحشي", "giraffe": "زرافة", "backpack": "حقيبة ظهر",
    "umbrella": "شمسية", "handbag": "شنطة يد", "tie": "ربطة عنق", "suitcase": "حقيبة سفر",
    "frisbee": "قرص طائر", "skis": "تزلج", "snowboard": "لوح تزلج", "sports ball": "كرة",
    "kite": "طائرة ورقية", "baseball bat": "مضرب بيسبول", "baseball glove": "قفاز بيسبول",
    "skateboard": "لوح تزلج", "surfboard": "لوح ركوب الأمواج", "tennis racket": "مضرب تنس",
    "bottle": "زجاجة", "wine glass": "كوب نبيذ", "cup": "كوب", "fork": "شوكة",
    "knife": "سكينة", "spoon": "ملعقة", "bowl": "طبق", "banana": "موزة", "apple": "تفاحة",
    "sandwich": "ساندوتش", "orange": "برتقالة", "broccoli": "بروكلي", "carrot": "جزر",
    "hot dog": "هوت دوج", "pizza": "بيتزا", "donut": "دونات", "cake": "تورتة",
    "chair": "كرسي", "couch": "كنبة", "potted plant": "نبات", "bed": "سرير",
    "dining table": "طربيزة", "toilet": "حمام", "tv": "تليفزيون", "laptop": "لابتوب",
    "mouse": "ماوس", "remote": "ريموت", "keyboard": "كيبورد", "cell phone": "موبايل",
    "microwave": "ميكروويف", "oven": "فرن", "toaster": "محمصة", "sink": "حوض",
    "refrigerator": "ثلاجة", "book": "كتاب", "clock": "ساعة", "vase": "فازة",
    "scissors": "مقص", "teddy bear": "دبدوب", "hair drier": "سيشوار", "toothbrush": "فرشاة أسنان",
}


class ImagePayload(BaseModel):
    image_data: str


def decode_image(image_data: str) -> Image.Image:
    raw = image_data.split(",", 1)[-1] if image_data.startswith("data:") else image_data
    try:
        img = Image.open(io.BytesIO(base64.b64decode(raw)))
        return img.convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image: unsupported format or empty data")


def encode_image(array: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_detection(img: Image.Image, arabic: bool):
    result = model.predict(np.array(img), imgsz=640, conf=0.5, save=False, verbose=False)[0]
    annotated = encode_image(result.plot()[:, :, ::-1])
    names = result.names
    labels = []
    for cls in result.boxes.cls.tolist():
        name = names[int(cls)]
        labels.append(ARABIC.get(name, name) if arabic else name)
    if not labels:
        labels = ["لم يتم العثور على أجسام" if arabic else "No objects detected"]
    return labels, annotated


def wants_arabic(accept_language, lang):
    if lang:
        return lang.lower().startswith("ar")
    return bool(accept_language) and accept_language.lower().startswith("ar")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "classes": len(model.names)}


@app.post("/predict")
def predict(payload: ImagePayload = Body(embed=False), accept_language: str = Header(None), lang: str = None):
    img = decode_image(payload.image_data)
    labels, annotated = run_detection(img, wants_arabic(accept_language, lang))
    return JSONResponse(status_code=200, content={"class_names": labels, "image_data": annotated})


@app.get("/sample")
def sample(lang: str = None):
    """Run the model on the bundled sample photo (a bus at a stop)."""
    with open("sample.jpg", "rb") as fh:
        img = Image.open(io.BytesIO(fh.read())).convert("RGB")
    labels, annotated = run_detection(img, wants_arabic(None, lang))
    return JSONResponse(status_code=200, content={"class_names": labels, "image_data": annotated})


@app.get("/sample.jpg", include_in_schema=False)
def sample_image():
    return FileResponse("sample.jpg", media_type="image/jpeg")


@app.get("/", response_class=HTMLResponse)
def index():
    """Upload page. Photos are detected in the browser with the same model the live
    page uses, so the page only needs the class names and the Arabic labels from here."""
    names = [model.names[i] for i in range(len(model.names))]
    html = HTML_PAGE.replace("__COCO_NAMES__", json.dumps(names, ensure_ascii=False))
    html = html.replace("__AR_LABELS__", json.dumps(ARABIC, ensure_ascii=False))
    # Served from this app, so the API is same-origin: the static build fills in its own host.
    html = html.replace("__API_BASE__", "")
    # Same cross-origin isolation as /live, so the browser model can use several WASM threads.
    return HTMLResponse(
        html,
        headers={
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Embedder-Policy": "require-corp",
        },
    )


@app.get("/live", response_class=HTMLResponse)
def live():
    """Live camera page. YOLOv8n runs in the browser, so the page only needs the
    class names and the Arabic labels from here."""
    names = [model.names[i] for i in range(len(model.names))]
    html = LIVE_PATH.read_text(encoding="utf-8")
    html = html.replace("__COCO_NAMES__", json.dumps(names, ensure_ascii=False))
    html = html.replace("__AR_LABELS__", json.dumps(ARABIC, ensure_ascii=False))
    html = html.replace("__API_BASE__", "")
    # Cross-origin isolation lets onnxruntime-web use several WASM threads, which is the
    # difference between a slideshow and a live view on machines without WebGPU.
    return HTMLResponse(
        html,
        headers={
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Embedder-Policy": "require-corp",
        },
    )


@app.get("/static/detector.js", include_in_schema=False)
def detector_js():
    return FileResponse(
        DETECTOR_PATH,
        media_type="application/javascript",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/static/yolov8n.onnx", include_in_schema=False)
def onnx_model():
    return FileResponse(
        ONNX_PATH,
        media_type="application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"},
    )
