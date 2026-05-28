from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = ROOT / "results" / "tableware_detect" / "yolo11n_tableware" / "weights" / "best.pt"

BACKEND_MAP = {
    "any": cv2.CAP_ANY,
}
if hasattr(cv2, "CAP_DSHOW"):
    BACKEND_MAP["dshow"] = cv2.CAP_DSHOW
if hasattr(cv2, "CAP_MSMF"):
    BACKEND_MAP["msmf"] = cv2.CAP_MSMF


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run real-time YOLO11 tableware detection from a webcam."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained YOLO11 weights.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index, for example 0 or 1.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--device",
        default="0",
        help='Inference device, for example "0" or "cpu".',
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested camera capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested camera capture height.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "any", "dshow", "msmf"),
        default="auto",
        help="OpenCV camera backend. Use auto on most systems, or force dshow/msmf on Windows.",
    )
    return parser


def iter_backend_candidates(backend_name: str) -> list[tuple[str, int | None]]:
    if backend_name != "auto":
        backend = BACKEND_MAP.get(backend_name)
        if backend is None:
            raise ValueError(f"Unsupported backend: {backend_name}")
        return [(backend_name, backend)]

    candidates: list[tuple[str, int | None]] = []
    for name in ("dshow", "any", "msmf"):
        backend = BACKEND_MAP.get(name)
        if backend is not None:
            candidates.append((name, backend))
    return candidates or [("default", None)]


def open_camera(
    camera_index: int,
    width: int,
    height: int,
    backend_name: str,
) -> tuple[cv2.VideoCapture, object]:
    errors: list[str] = []

    for label, backend in iter_backend_candidates(backend_name):
        cap = cv2.VideoCapture(camera_index) if backend is None else cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            errors.append(f"{label}: open failed")
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        for _ in range(10):
            success, frame = cap.read()
            if success and frame is not None:
                print(f"Opened camera {camera_index} with backend: {label}")
                return cap, frame
            time.sleep(0.05)

        errors.append(f"{label}: opened but could not read frames")
        cap.release()

    joined_errors = "; ".join(errors) if errors else "no camera backends available"
    raise RuntimeError(f"Unable to read from camera index {camera_index}. Tried: {joined_errors}")


def main() -> None:
    args = build_parser().parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Model: {model_path}")
    print(f"Camera index: {args.camera}")
    print(f"Device: {args.device}")
    print("Press 'q' to quit.")

    model = YOLO(str(model_path))
    cap, frame = open_camera(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        backend_name=args.backend,
    )

    previous_time = time.time()

    try:
        while True:
            if frame is None:
                success, frame = cap.read()
                if not success:
                    print("Failed to read frame from camera.")
                    break

            results = model.predict(
                source=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )

            annotated_frame = results[0].plot()

            current_time = time.time()
            fps = 1.0 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("YOLO11 Tableware Realtime Detection", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            success, frame = cap.read()
            if not success:
                print("Failed to read frame from camera.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
