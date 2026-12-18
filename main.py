"""YOLOv8 object detection demo (graduation project, Mohamed Ibrahem).

POST /predict takes a base64 image and returns the annotated image plus the
detected class names. Pass `accept-language: ar` for Arabic class names.
"""
import base64
import io

import numpy as np
from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

from page import HTML_PAGE

MODEL_PATH = "yolov8n.pt"

app = FastAPI(title="YOLOv8 Object Detection API", version="1.0.0")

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
    return HTML_PAGE
