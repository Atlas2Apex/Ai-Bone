"""
Bone Fracture Detection — REST API (زميلك يبعت منها الصور)
-----------------------------------------------------------
بيفضح endpoints:
  GET  /api/health      → فحص سريع ان السيرفر شغال
  GET  /api/info        → اسماء الكلاسات وإعدادات الموديل
  POST /api/predict     → ترفع صورة وترجع الصورة المعالجة + النتايج
"""

import base64
import os
import time
import uuid

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# ─────────────────────────── إعدادات ────────────────────────────
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER     = os.path.join(BASE_DIR, "static", "uploads")
RESULTS_FOLDER    = os.path.join(BASE_DIR, "static", "results")
MODEL_PATH        = os.path.join(BASE_DIR, "best.pt")
ALLOWED_EXT       = {"png", "jpg", "jpeg", "bmp", "webp"}
CONF_THRESHOLD    = 0.05   # lowered from 0.25 — model outputs low confidence scores

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# ──────────────────────── تشغيل الـ Flask ───────────────────────
app = Flask(__name__)

# CORS: بيخلي أي موقع يقدر يكلم الـ API
# لو عايز تقيّده لموقع بعينه غيّر "*" بـ "https://your-site.com"
CORS(app, resources={r"/api/*": {"origins": "*"}})

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB

# ──────────────────────── تحميل الموديل ─────────────────────────
print(f"[startup] جاري تحميل الموديل من: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"ملف الموديل '{MODEL_PATH}' مش موجود. "
        "حط best.pt جنب api.py وشغّل تاني."
    )

model = YOLO(MODEL_PATH)
print("[startup] ✅ الموديل اتحمل بنجاح")
print(f"[startup] الكلاسات: {model.names}")

# Fix class names — model has bad labels from training
CLASS_MAP = {
    "Bone fracture detection - v1 2023-03-05 5-51pm": "fracture",
    "bone": "normal",
}
print(f"[startup] Fixed class names: {CLASS_MAP}")

# ──────────────────────── Helper functions ───────────────────────
def allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def image_to_base64(path: str) -> str:
    """بيرجع الصورة base64 عشان الـ frontend يعرضها مباشرة من غير URL"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ──────────────────────── Endpoints ─────────────────────────────

# ── 1. Health Check ──────────────────────────────────────────────
@app.get("/api/health")
def health():
    """
    GET /api/health
    زميلك يستخدمها يتأكد ان السيرفر شغال قبل ما يبعت صور.
    """
    return jsonify({
        "status":  "ok",
        "model":   os.path.basename(MODEL_PATH),
        "classes": len(model.names),
    }), 200


# ── 2. Model Info ────────────────────────────────────────────────
@app.get("/api/info")
def info():
    """
    GET /api/info
    بيرجع اسماء الكلاسات والـ confidence threshold.
    """
    return jsonify({
        "model_file":         os.path.basename(MODEL_PATH),
        "classes":            model.names,          # dict  {0: "fracture", ...}
        "confidence_threshold": CONF_THRESHOLD,
        "accepted_formats":   list(ALLOWED_EXT),
        "max_upload_mb":      16,
    }), 200


# ── 3. Predict ───────────────────────────────────────────────────
@app.post("/api/predict")
def predict():
    """
    POST /api/predict
    Content-Type: multipart/form-data
    Field: "image"  (اسم الـ field في الـ form)

    Response JSON:
    {
      "success":         true,
      "request_id":      "abc123...",
      "detection_count": 2,
      "detections": [
        { "label": "fracture", "confidence": 0.91,
          "box": { "x1": 100, "y1": 80, "x2": 250, "y2": 300 } },
        ...
      ],
      "annotated_image": {
        "url":    "/static/results/<id>/file.jpg",
        "base64": "data:image/jpeg;base64,..."
      },
      "processing_time_ms": 340
    }
    """
    # ── validation ─────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"success": False,
                        "error": "Field 'image' is missing from the request."}), 400

    file = request.files["image"]

    if not file or file.filename == "":
        return jsonify({"success": False,
                        "error": "No file was selected."}), 400

    if not allowed(file.filename):
        return jsonify({"success": False,
                        "error": f"Unsupported format. Accepted: {', '.join(ALLOWED_EXT)}"}), 415

    # ── حفظ الصورة الأصلية ────────────────────────────────────
    request_id   = uuid.uuid4().hex
    ext          = os.path.splitext(secure_filename(file.filename))[1].lower()
    saved_name   = f"{request_id}{ext}"
    upload_path  = os.path.join(UPLOAD_FOLDER, saved_name)
    file.save(upload_path)

    # ── تشغيل الموديل ─────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        conf_param = request.args.get("conf", CONF_THRESHOLD, type=float)
        results = model.predict(
            source    = upload_path,
            save      = True,
            project   = RESULTS_FOLDER,
            name      = request_id,
            exist_ok  = True,
            conf      = conf_param,
        )
    except Exception as exc:
        return jsonify({"success": False,
                        "error": f"Model inference failed: {exc}"}), 500
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    # ── صورة النتيجة ──────────────────────────────────────────
    result_dir  = os.path.join(RESULTS_FOLDER, request_id)
    result_path = os.path.join(result_dir, saved_name)

    if not os.path.exists(result_path):
        candidates = os.listdir(result_dir) if os.path.isdir(result_dir) else []
        if not candidates:
            return jsonify({"success": False,
                            "error": "Annotated image not found after inference."}), 500
        saved_name  = candidates[0]
        result_path = os.path.join(result_dir, saved_name)

    image_url    = f"/static/results/{request_id}/{saved_name}"
    image_base64 = f"data:image/jpeg;base64,{image_to_base64(result_path)}"

    # ── تجميع الـ detections ───────────────────────────────────
    detections = []
    if results:
        for box in (results[0].boxes or []):
            cls_id = int(box.cls[0])
            raw_name = model.names.get(cls_id, str(cls_id))
            label = CLASS_MAP.get(raw_name, raw_name)
            x1, y1, x2, y2 = [round(float(v)) for v in box.xyxy[0]]
            detections.append({
                "label":      label,
                "confidence": round(float(box.conf[0]), 4),
                "box":        {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })

    return jsonify({
        "success":           True,
        "request_id":        request_id,
        "detection_count":   len(detections),
        "detections":        detections,
        "annotated_image": {
            "url":    image_url,
            "base64": image_base64,
        },
        "processing_time_ms": elapsed_ms,
    }), 200


# ── Error handlers ───────────────────────────────────────────────
@app.errorhandler(413)
def too_large(_e):
    return jsonify({"success": False, "error": "File exceeds 16 MB limit."}), 413

@app.errorhandler(404)
def not_found(_e):
    return jsonify({"success": False, "error": "Endpoint not found."}), 404

@app.errorhandler(405)
def method_not_allowed(_e):
    return jsonify({"success": False, "error": "HTTP method not allowed."}), 405


# ──────────────────────── تشغيل ─────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5001)
