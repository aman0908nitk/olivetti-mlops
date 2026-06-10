"""
app.py
------
Flask web application that:
  1. Serves an HTML upload form at GET  /
  2. Accepts a face image via POST /predict
  3. Pre-processes the image to match the model's expected input (4096 pixels)
  4. Returns the predicted person ID (0-39) to the browser

The Olivetti dataset images are 64×64 grayscale pixels, each value in [0, 1].
We must replicate that exact pre-processing for any uploaded image.
"""

import io
import os
import joblib
import numpy as np
from flask import Flask, request, render_template, jsonify
from PIL import Image

# ── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)

# Maximum upload size: 5 MB  (protects against huge files)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# ── Load model once at startup ───────────────────────────────────────────────
# We load the model when the app starts (not on every request) so predictions
# are fast. MODEL_PATH env-var lets Docker/K8s override the path if needed.
MODEL_PATH = os.environ.get("MODEL_PATH", "savedmodel.pth")

try:
    model = joblib.load(MODEL_PATH)
    print(f"[INFO] Model loaded from '{MODEL_PATH}'")
except FileNotFoundError:
    model = None
    print(f"[WARNING] Model file '{MODEL_PATH}' not found. Predictions will fail.")


# ── Helper: pre-process uploaded image ───────────────────────────────────────
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """
    Convert raw image bytes into the 1-D float array the model expects.

    Steps:
      1. Open image with Pillow (handles jpg, png, bmp, …)
      2. Convert to grayscale ('L' mode) — Olivetti images are grayscale
      3. Resize to 64×64 — exact size used during training
      4. Normalise pixel values from [0, 255] → [0.0, 1.0]
      5. Flatten (64, 64) → (4096,) — model expects a 1-D feature vector
      6. Reshape to (1, 4096) — sklearn predict() expects 2-D array
    """
    img = Image.open(io.BytesIO(file_bytes))
    img = img.convert("L")                         # grayscale
    img = img.resize((64, 64), Image.LANCZOS)      # 64×64 pixels
    arr = np.array(img, dtype=np.float32) / 255.0  # normalise to [0, 1]
    arr = arr.flatten().reshape(1, -1)             # (1, 4096)
    return arr


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    """Serve the upload form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept an uploaded image, run the model, return the predicted class.
    Returns JSON so the page can update without a full reload.
    """
    if model is None:
        return jsonify({"error": "Model not loaded. Check server logs."}), 500

    # Validate that a file was actually sent
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Allowed image types
    allowed = {"image/jpeg", "image/png", "image/bmp", "image/gif", "image/webp"}
    if file.content_type not in allowed:
        return jsonify({"error": f"Unsupported file type: {file.content_type}"}), 400

    try:
        file_bytes = file.read()
        features   = preprocess_image(file_bytes)
        prediction = int(model.predict(features)[0])

        # Optionally get probability/confidence if the model supports it
        confidence = None
        if hasattr(model, "predict_proba"):
            proba      = model.predict_proba(features)[0]
            confidence = round(float(proba[prediction]) * 100, 2)

        return jsonify({
            "predicted_class": prediction,
            "confidence":       confidence,
            "message":          f"Predicted person ID: {prediction}"
                                + (f" (confidence: {confidence}%)" if confidence else "")
        })

    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    """
    Health-check endpoint used by Kubernetes liveness/readiness probes.
    Returns 200 OK when the app is running and the model is loaded.
    """
    status = "ok" if model is not None else "model_missing"
    return jsonify({"status": status}), 200 if model else 503


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # debug=False for anything beyond local testing
    # host="0.0.0.0" makes the server reachable inside Docker / Kubernetes
    app.run(host="0.0.0.0", port=5001, debug=False)
