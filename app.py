"""
Bone Fracture Detection — Flask backend
----------------------------------------
Loads a trained YOLOv8 model (best.pt) once at startup and exposes a
/predict endpoint that accepts an uploaded X-ray image, runs inference,
and returns the annotated image (with bounding boxes) plus a list of
detections.
"""

import os
import uuid

from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULTS_FOLDER = os.path.join(BASE_DIR, "static", "results")
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
CONFIDENCE_THRESHOLD = 0.25  # tune this to your model

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

# --------------------------------------------------------------------------
# Load the YOLOv8 model once, at process startup (NOT per-request)
# --------------------------------------------------------------------------
print(f"[startup] Loading YOLOv8 model from: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find '{MODEL_PATH}'. Place your trained best.pt file "
        "in the project root (next to app.py) before starting the server."
    )

model = YOLO(MODEL_PATH)
print("[startup] Model loaded successfully.")
print(f"[startup] Class names: {model.names}")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file was sent in the request."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"success": False, "error": "No file was selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Unsupported file type. Please upload a PNG, JPG, JPEG, BMP, or WEBP image."
        }), 400

    # Give every request a unique id so concurrent uploads never collide
    # and so each result is saved into its own folder.
    unique_id = uuid.uuid4().hex
    ext = os.path.splitext(secure_filename(file.filename))[1].lower()
    saved_filename = f"{unique_id}{ext}"
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)
    file.save(upload_path)

    try:
        results = model.predict(
            source=upload_path,
            save=True,
            project=RESULTS_FOLDER,   # static/results
            name=unique_id,           # static/results/<unique_id>/
            exist_ok=True,
            conf=CONFIDENCE_THRESHOLD,
        )
    except Exception as exc:  # noqa: BLE001 - surface any inference error to the client
        return jsonify({"success": False, "error": f"Model inference failed: {exc}"}), 500

    # Ultralytics saves the annotated image using the same filename as the
    # source, inside static/results/<unique_id>/
    result_dir = os.path.join(RESULTS_FOLDER, unique_id)
    result_image_path = os.path.join(result_dir, saved_filename)

    if not os.path.exists(result_image_path):
        # Fallback: pick up whatever image landed in that folder
        candidates = [f for f in os.listdir(result_dir)] if os.path.isdir(result_dir) else []
        if not candidates:
            return jsonify({"success": False, "error": "Processed image was not found."}), 500
        saved_filename = candidates[0]

    image_url = f"/static/results/{unique_id}/{saved_filename}"

    # Build a clean list of detections for the frontend
    detections = []
    if results:
        result = results[0]
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                detections.append({
                    "class": model.names.get(class_id, str(class_id)),
                    "confidence": round(float(box.conf[0]), 3),
                })

    return jsonify({
        "success": True,
        "image_url": image_url,
        "detections": detections,
        "detection_count": len(detections),
    })


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"success": False, "error": "File is too large. Maximum size is 16 MB."}), 413


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
