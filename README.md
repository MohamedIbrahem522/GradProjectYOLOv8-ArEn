# Graduation Project - YOLOv8 Object Detection API

A FastAPI service that runs YOLOv8 object detection on an image sent to it, and can return the detected class names in Arabic. This is the backend of my graduation project; there is no web UI in this repo.

## Endpoints

- `POST /predict` - body `{ "image_data": "<base64 image>" }`, optional header `accept-language: ar`. Returns `{ "class_names": [...], "image_data": "<base64 JPEG of the annotated image>" }`.
- `GET /docs` - the generated Swagger UI, which is the only way to use the API without writing a client.

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "accept-language: en" \
  -d "{\"image_data\":\"$(base64 -w0 bus.jpg)\"}"
```

A real response from a bus photo: `class_names: ["bus", "person", "person", "person"]`, plus the same image back with the boxes drawn.

## Stack

Python, FastAPI, Uvicorn, Ultralytics YOLOv8 (`yolov8n.pt`, downloaded on first use), Pillow, NumPy, PyTorch, googletrans (used only when `accept-language` is `ar`).

## Run it locally

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/docs
```

## Notes

- The model weights are fetched at runtime on the first prediction, so the first call is slow.
- Arabic class names depend on googletrans, which calls Google Translate; if that is blocked, the English path still works.
- `render.yaml` in the repo is a leftover Render blueprint. The service is not deployed anywhere public.

Author: Mohamed Ibrahem - [GitHub](https://github.com/MohamedIbrahem522) - [Portfolio](https://my-portfolio-gamma-five-35.vercel.app/)
