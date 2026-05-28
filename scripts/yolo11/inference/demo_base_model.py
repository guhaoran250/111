from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "yolo11" / "yolo11n.pt"

# Quick smoke test with the base model on a public sample image.
model = YOLO(str(MODEL_PATH))
results = model("https://ultralytics.com/images/bus.jpg", show=True, conf=0.5)

# Keep the preview window open until a key is pressed.
cv2.waitKey(0)
