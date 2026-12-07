"""Real-time webcam emotion overlay.

Requires TensorFlow and the FER .h5 model weights.

Usage:
    python -m emotion.realtime
    python run_realtime_emotion.py

Press 'q' to exit.
"""
from __future__ import annotations

import cv2

from config import CAMERA_INDEX
from emotion.detector import EmotionDetector


def run_realtime() -> None:
    detector = EmotionDetector()
    if not detector.available:
        raise RuntimeError(detector.load_error)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {CAMERA_INDEX}). "
            "Check camera permissions or change CAMERA_INDEX in config.py."
        )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read webcam frame.")
                break

            result = detector.predict(frame)
            if result.get("face_found"):
                x, y, w, h = result["box"]
                label = f"{result['emotion']} {result['confidence'] * 100:.1f}%"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(
                    frame, label, (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

            cv2.imshow("Happiness Lens — Emotion", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime()
