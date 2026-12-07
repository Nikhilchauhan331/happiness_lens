"""Optional FER-based facial emotion detector."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import EMOTIONS, EMOTION_INPUT_SIZE, EMOTION_MODEL_PATH, HAAR_CASCADE_PATH


class EmotionDetector:
    """Optional FER detector. Works when TensorFlow/Keras model weights exist."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or EMOTION_MODEL_PATH)
        self.model = None
        self.load_error: Optional[str] = None

        cascade_path = str(HAAR_CASCADE_PATH)
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            self.load_error = f"Could not load Haar cascade: {HAAR_CASCADE_PATH}"
            return

        if self.model_path.exists():
            try:
                from tensorflow.keras.models import load_model  # type: ignore
                try:
                    self.model = load_model(self.model_path, compile=False)
                except ValueError as exc:
                    # The supplied Doggomaniacs model is an HDF5 weights-only
                    # bundle. Reconstruct its documented architecture rather
                    # than treating it as a corrupt complete Keras model.
                    if "No model config found" not in str(exc):
                        raise
                    from emotion.doggomaniacs import build_doggomaniacs_model, build_legacy_fer_cnn
                    self.model = build_doggomaniacs_model()
                    try:
                        self.model.load_weights(self.model_path)
                    except ValueError as weights_error:
                        # Some distributions alongside the archive use the
                        # compact legacy CNN, not the notebook architecture.
                        self.model = build_legacy_fer_cnn()
                        self.model.load_weights(self.model_path)
                self._validate_model_contract()
            except Exception as exc:
                self.model = None
                self.load_error = f"Could not load emotion model: {exc}"
        else:
            self.load_error = (
                f"Emotion model not found at {self.model_path}. "
                "Copy the trained FER .h5 file there to enable facial prediction."
            )

    @property
    def available(self) -> bool:
        return self.model is not None

    def _validate_model_contract(self) -> None:
        """Reject incompatible weights before a camera image is processed."""
        input_shape = tuple(self.model.input_shape)
        output_shape = tuple(self.model.output_shape)
        expected_input = (None, EMOTION_INPUT_SIZE[1], EMOTION_INPUT_SIZE[0], 1)
        if input_shape != expected_input:
            raise ValueError(f"Model input shape {input_shape}, expected {expected_input}")
        if output_shape[-1] != len(EMOTIONS):
            raise ValueError(f"Model outputs {output_shape[-1]} classes, expected {len(EMOTIONS)}")

    def _prepare_face(self, gray: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        pad = int(0.15 * max(w, h))
        x1, y1 = max(x - pad, 0), max(y - pad, 0)
        x2 = min(x + w + pad, gray.shape[1])
        y2 = min(y + h + pad, gray.shape[0])
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            raise ValueError("Detected face ROI is empty")
        W, H = EMOTION_INPUT_SIZE
        roi = cv2.resize(roi, (W, H), interpolation=cv2.INTER_AREA)
        roi = roi.astype(np.float32) / 255.0
        return roi.reshape(1, H, W, 1)

    def predict(self, frame_bgr: np.ndarray) -> Dict[str, object]:
        if not self.available:
            raise RuntimeError(self.load_error or "Emotion model is unavailable")
        if frame_bgr is None or frame_bgr.size == 0:
            return {"face_found": False, "message": "Empty or invalid image"}

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return {"face_found": False, "message": "No face detected"}

        box = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        roi = self._prepare_face(gray, tuple(map(int, box)))
        preds = np.asarray(self.model.predict(roi, verbose=0)[0], dtype=np.float32)
        if preds.size != len(EMOTIONS):
            raise ValueError(f"Model returned {preds.size} outputs, expected {len(EMOTIONS)}")
        preds = np.clip(preds, 0, None)
        total = float(preds.sum())
        if total <= 0:
            preds = np.full(len(EMOTIONS), 1.0 / len(EMOTIONS), dtype=np.float32)
        else:
            preds = preds / total

        idx = int(np.argmax(preds))
        probabilities = {e: float(preds[i]) for i, e in enumerate(EMOTIONS)}
        return {
            "face_found": True, "emotion": EMOTIONS[idx],
            "confidence": float(preds[idx]), "probabilities": probabilities,
            "box": tuple(map(int, box)),
        }
