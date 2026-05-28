from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = ROOT / "results" / "tableware_detect" / "yolo11n_tableware" / "weights" / "best.pt"
DEFAULT_SOURCE = ROOT / "datasets" / "tableware" / "data" / "test" / "images"
DEFAULT_PROJECT = ROOT / "results" / "tableware_detect"
DEFAULT_NAME = "predict"
SUPPORTED_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def validate_source(source: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    if source.is_dir():
        image_files = [
            path for path in source.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not image_files:
            raise FileNotFoundError(f"No supported images found in directory: {source}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run inference with a trained YOLO11 tableware detection model."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained YOLO11 weights.",
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help="Image, directory, or video source for inference.",
    )
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--project",
        default=str(DEFAULT_PROJECT),
        help="Directory to store prediction outputs.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help="Prediction run name.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help='Inference device, for example "0" or "cpu".',
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_path = Path(args.model)
    source_path = Path(args.source)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    validate_source(source_path)

    print(f"Model: {model_path}")
    print(f"Source: {source_path}")
    print(f"Output run: {Path(args.project) / args.name}")

    model = YOLO(str(model_path))
    model.predict(
        source=str(source_path),
        conf=args.conf,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        device=args.device,
        save=True,
        exist_ok=True,
        show=False,
    )


if __name__ == "__main__":
    main()
