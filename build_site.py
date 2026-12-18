"""Build the static copy of the two pages for Cloudflare Pages.

The app on Render serves / and /live itself, filling in the class names and the Arabic
labels from the loaded model. Cloudflare Pages cannot run that, so this script bakes
the same two pages, the in-browser detector and the sample photo into site/, with the
API base pointing at the Render app. Run it after changing page.py, live.html or
detector.js:  python3 build_site.py
"""
import ast
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
SITE = ROOT / "site"
API_BASE = "https://gradprojectyolov8-aren.onrender.com"

# Same order as the model's names (yolov8n, COCO). Mirrored here because the build has
# no ultralytics installed; build_site.py checks it against the Arabic label map.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def arabic_map() -> dict:
    src = (ROOT / "main.py").read_text(encoding="utf-8")
    start = src.index("ARABIC = {") + len("ARABIC = ")
    end = src.index("\n}\n", start) + 2
    return ast.literal_eval(src[start:end])


def fill(html: str, arabic: dict) -> str:
    html = html.replace("__COCO_NAMES__", json.dumps(COCO_NAMES, ensure_ascii=False))
    html = html.replace("__AR_LABELS__", json.dumps(arabic, ensure_ascii=False))
    html = html.replace("__API_BASE__", API_BASE)
    for placeholder in ("__COCO_NAMES__", "__AR_LABELS__", "__API_BASE__"):
        if placeholder in html:
            raise SystemExit(f"{placeholder} was left in the output")
    return html


def main() -> None:
    arabic = arabic_map()
    assert len(COCO_NAMES) == 80, len(COCO_NAMES)
    missing = [n for n in COCO_NAMES if n not in arabic]
    if missing:
        raise SystemExit(f"missing Arabic labels for: {missing}")

    (SITE / "static").mkdir(parents=True, exist_ok=True)

    page = (ROOT / "page.py").read_text(encoding="utf-8")
    page = page[page.index('HTML_PAGE = """') + len('HTML_PAGE = """'): page.rindex('"""')]
    (SITE / "index.html").write_text(fill(page, arabic), encoding="utf-8")

    live = (ROOT / "live.html").read_text(encoding="utf-8")
    (SITE / "live.html").write_text(fill(live, arabic), encoding="utf-8")

    shutil.copyfile(ROOT / "detector.js", SITE / "static" / "detector.js")
    shutil.copyfile(ROOT / "sample.jpg", SITE / "sample.jpg")
    shutil.copyfile(ROOT / "yolov8n.onnx", SITE / "static" / "yolov8n.onnx")

    # Cross-origin isolation is what lets onnxruntime-web use several WASM threads,
    # the same headers the FastAPI app sends for / and /live.
    (SITE / "_headers").write_text(
        "/*\n"
        "  Cross-Origin-Opener-Policy: same-origin\n"
        "  Cross-Origin-Embedder-Policy: require-corp\n"
        "\n"
        "/static/yolov8n.onnx\n"
        "  Cache-Control: public, max-age=86400\n",
        encoding="utf-8",
    )
    print("site/ built:", sorted(p.name for p in SITE.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
