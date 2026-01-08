# app.py
"""
Flask backend for SignatureAuthNet verification.

- Registers custom layers used in the saved model (L2Normalize, CastToFloat32).
- Finds and loads a .keras/.h5 model (MODEL_PATH in model_config.py or env var).
- Provides /api/verify, /api/upload_reference, /api/verify_by_ref_id endpoints.
- Serves frontend build from ../frontend/dist if present.
"""

import os
import io
import uuid
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf

# ------------------------
# Configuration: model path
# ------------------------
try:
    from model_config import MODEL_PATH as CONFIG_MODEL_PATH, THRESHOLD_FILE, USE_MIXED_PRECISION
except Exception:
    CONFIG_MODEL_PATH = None
    THRESHOLD_FILE = None
    USE_MIXED_PRECISION = True

ENV_MODEL_PATH = os.environ.get("MODEL_PATH")
MODEL_PATH_CANDIDATE = ENV_MODEL_PATH or CONFIG_MODEL_PATH

LOCAL_GUESSES = [
    MODEL_PATH_CANDIDATE,
    os.path.join(os.getcwd(), "encoder_safe_with_weights.keras"),
    os.path.join(os.getcwd(), "encoder_safe_with_weights.h5"),
    os.path.join(os.getcwd(), "encoder_best.h5"),
    os.path.join(os.getcwd(), "models", "encoder_safe_with_weights.keras"),
    os.path.join(os.getcwd(), "models", "encoder_best.h5"),
    os.path.join(os.getcwd(), "encoder_safe.keras"),
]

# Filter out None duplicates
candidates = []
for p in LOCAL_GUESSES:
    if p and p not in candidates:
        candidates.append(p)

# ------------------------
# Mixed precision (optional)
# ------------------------
if USE_MIXED_PRECISION:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        print("Mixed precision policy set to mixed_float16")
    except Exception as e:
        print("Warning: could not set mixed precision:", e)

# ------------------------
# Flask app
# ------------------------
app = Flask(__name__, static_folder="../frontend/dist", static_url_path="/")
# Allow dev frontend to call /api (adjust in production)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ------------------------
# Register custom layers that the saved model uses
# ------------------------
@tf.keras.utils.register_keras_serializable(package="Custom", name="L2Normalize")
class L2Normalize(tf.keras.layers.Layer):
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=self.axis)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"axis": self.axis})
        return cfg

@tf.keras.utils.register_keras_serializable(package="Custom", name="CastToFloat32")
class CastToFloat32(tf.keras.layers.Layer):
    """Used to cast mixed_float16 embeddings back to float32 in saved model."""
    def call(self, inputs):
        return tf.cast(inputs, tf.float32)

    def get_config(self):
        return super().get_config()

# ------------------------
# Helpers: find model path & load
# ------------------------
def find_model_path():
    """Return first existing candidate path, or None."""
    for p in candidates:
        try:
            if p and os.path.exists(p):
                return p
        except Exception:
            continue
    # fallback: scan current directory for .keras/.h5
    for fn in os.listdir(os.getcwd()):
        if fn.endswith(".keras") or fn.endswith(".h5"):
            return os.path.join(os.getcwd(), fn)
    return None

MODEL_PATH = find_model_path()
if MODEL_PATH:
    print("Model candidate selected:", MODEL_PATH)
else:
    print("No model candidate found. Please set MODEL_PATH in model_config.py or environment variable MODEL_PATH.")

# Threshold file
THRESH_PATH = THRESHOLD_FILE or (os.path.join(os.path.dirname(MODEL_PATH), "threshold_info.npz") if MODEL_PATH else None)
threshold = 0.312744140625
if THRESH_PATH and os.path.exists(THRESH_PATH):
    try:
        dat = np.load(THRESH_PATH)
        threshold = float(dat["threshold"])
        print("Loaded threshold:", threshold)
    except Exception as e:
        print("Warning: could not load threshold file:", e)
else:
    print("Threshold file not found; using default threshold =", threshold)

def load_encoder(model_path):
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    print("Loading encoder from:", model_path)
    enc = tf.keras.models.load_model(model_path, compile=False, custom_objects={
        "L2Normalize": L2Normalize,
        "CastToFloat32": CastToFloat32
    })
    print("Model loaded. Output shape:", enc.output_shape)
    return enc

# Try to load encoder now
encoder = None
if MODEL_PATH:
    try:
        encoder = load_encoder(MODEL_PATH)
    except Exception as e:
        print("Failed to load model:", type(e), e)
        encoder = None

# ------------------------
# Preprocessing & embedding helpers
# ------------------------
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_mn
TARGET_SIZE = (224, 224)

def preprocess_image_bytes(file_bytes):
    """Load bytes -> PIL -> np.array -> preprocess with mobilenet_v2 preprocessing"""
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize(TARGET_SIZE)
    except Exception as e:
        raise ValueError("Could not parse image: " + str(e))
    arr = np.array(img).astype(np.float32)
    arr = preprocess_mn(arr.copy())
    return arr

def get_embedding_from_array(arr):
    if encoder is None:
        raise RuntimeError("Encoder model not loaded.")
    emb = encoder.predict(np.expand_dims(arr, 0), verbose=0)[0]
    return emb.astype(np.float32)

# ------------------------
# Optional in-memory cache for reference embeddings
# ------------------------
REF_CACHE = {}

# ------------------------
# API endpoints
# ------------------------
@app.route("/api/verify", methods=["POST"])
def api_verify():
    if encoder is None:
        return jsonify({"error": "Model not loaded on server. Check backend logs for MODEL_PATH."}), 500

    if "ref" not in request.files or "query" not in request.files:
        return jsonify({"error": "Send files with keys 'ref' and 'query'"}), 400

    try:
        ref_bytes = request.files["ref"].read()
        qry_bytes = request.files["query"].read()
        ref_arr = preprocess_image_bytes(ref_bytes)
        qry_arr = preprocess_image_bytes(qry_bytes)
    except Exception as e:
        return jsonify({"error": "Invalid image or preprocess error: " + str(e)}), 400

    try:
        r_emb = get_embedding_from_array(ref_arr)
        q_emb = get_embedding_from_array(qry_arr)
        dist = float(np.linalg.norm(r_emb - q_emb))
        label = "REAL" if dist <= threshold else "FAKE"
        return jsonify({"distance": dist, "threshold": float(threshold), "label": label})
    except Exception as e:
        return jsonify({"error": "Prediction error: " + str(e)}), 500

@app.route("/api/upload_reference", methods=["POST"])
def api_upload_reference():
    if encoder is None:
        return jsonify({"error": "Model not loaded on server."}), 500
    if "ref" not in request.files:
        return jsonify({"error": "Send 'ref' file"}), 400
    try:
        ref_bytes = request.files["ref"].read()
        ref_arr = preprocess_image_bytes(ref_bytes)
        emb = get_embedding_from_array(ref_arr)
        rid = uuid.uuid4().hex[:8]
        REF_CACHE[rid] = emb
        return jsonify({"ref_id": rid})
    except Exception as e:
        return jsonify({"error": "Failed to process reference: " + str(e)}), 400

@app.route("/api/verify_by_ref_id", methods=["POST"])
def api_verify_by_ref_id():
    if encoder is None:
        return jsonify({"error": "Model not loaded on server."}), 500

    # read ref_id from form or json payload
    ref_id = None
    if request.content_type and "application/json" in request.content_type:
        try:
            body = request.get_json() or {}
            ref_id = body.get("ref_id")
        except Exception:
            ref_id = None
    else:
        ref_id = request.form.get("ref_id") or request.values.get("ref_id")

    if not ref_id or ref_id not in REF_CACHE:
        return jsonify({"error": "Unknown or missing ref_id. Upload reference via /api/upload_reference."}), 400

    if "query" not in request.files:
        return jsonify({"error": "Send 'query' file"}), 400

    try:
        qry_bytes = request.files["query"].read()
        qry_arr = preprocess_image_bytes(qry_bytes)
        qry_emb = get_embedding_from_array(qry_arr)
        ref_emb = REF_CACHE[ref_id]
        dist = float(np.linalg.norm(ref_emb - qry_emb))
        label = "REAL" if dist <= threshold else "FAKE"
        return jsonify({"distance": dist, "threshold": float(threshold), "label": label})
    except Exception as e:
        return jsonify({"error": "verify_by_ref_id error: " + str(e)}), 500

# ------------------------
# Serve frontend build if present
# ------------------------
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    dist_dir = app.static_folder
    if dist_dir and os.path.isdir(dist_dir):
        if path and os.path.exists(os.path.join(dist_dir, path)):
            return send_from_directory(dist_dir, path)
        return send_from_directory(dist_dir, "index.html")
    # friendly message if no build present
    return (
        "<h3>SignatureAuthNet backend running.</h3>"
        "<p>No frontend build found at <code>../frontend/dist</code>. Start the React dev server or build the frontend into that folder.</p>"
    )

# ------------------------
# Main
# ------------------------
if __name__ == "__main__":
    print("Starting Flask server...")
    print("Model path candidates (checked):")
    for c in candidates:
        print(" ", c, "->", os.path.exists(c) if c else "None")
    if MODEL_PATH:
        print("Selected model path:", MODEL_PATH)
    else:
        print("No model path selected. Set MODEL_PATH in model_config.py or environment variable MODEL_PATH")

    # Run with debug=False to avoid double-loading model via reloader
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)