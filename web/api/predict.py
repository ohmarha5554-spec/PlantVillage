"""
web/api/predict.py
Vercel function of the public demo. POST the bytes of a leaf photo, get the top 5 classes as JSON.

TensorFlow is too large for a Vercel function, so the model runs as TFLite. The image goes through the
same steps as src.data.preprocess_pil_image (RGB, bilinear resize, pixels / 255); a unit test compares both.
"""
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "model.tflite"
MAX_BYTES = 4_400_000  # Vercel refuses request bodies above 4.5 MB
Image.MAX_IMAGE_PIXELS = 50_000_000

_lock = threading.Lock()
_loaded = None


def _load():
    """Loads the interpreter and the class names once per process."""
    global _loaded
    if _loaded is None:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # local run in the project environment
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter
        interpreter = Interpreter(model_path=str(MODEL_PATH), num_threads=2)
        interpreter.allocate_tensors()
        names = json.loads((ROOT / "model" / "class_names.json").read_text(encoding="utf-8"))
        _loaded = interpreter, names
    return _loaded


def preprocess(image: Image.Image, height: int = 224, width: int = 224) -> np.ndarray:
    """RGB, bilinear resize, [0, 1], batch of one."""
    resized = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    return (np.asarray(resized, dtype=np.float32) / 255.0)[None]


def predict(data: bytes, top_k: int = 5) -> dict:
    """Diagnosis for the bytes of one image file."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    with _lock:  # the interpreter handles one image at a time
        interpreter, names = _load()
        model_in, model_out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        tensor = preprocess(image, int(model_in["shape"][1]), int(model_in["shape"][2]))
        start = time.perf_counter()
        interpreter.set_tensor(model_in["index"], tensor)
        interpreter.invoke()
        probs = interpreter.get_tensor(model_out["index"])[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    order = np.argsort(probs)[::-1][:top_k]
    return {
        "top": [{"class_name": names[i], "confidence": float(probs[i])} for i in order],
        "inference_time_ms": round(elapsed_ms, 1),
    }


class handler(BaseHTTPRequestHandler):  # noqa: N801 - the name Vercel looks for
    """POST /api/predict"""

    def _reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            return self._reply(413 if length > MAX_BYTES else 400, {"error": "Send one image of at most 4 MB."})
        data = self.rfile.read(length)
        try:
            result = predict(data)
        except (OSError, SyntaxError, Image.DecompressionBombError):
            return self._reply(400, {"error": "This file could not be read as an image."})
        self._reply(200, result)
