from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
DATA_YAML = ROOT / "datasets" / "tableware" / "data" / "data.yaml"
MODEL_PATH = ROOT / "models" / "yolo11" / "yolo11n.pt"
DEFAULT_PROJECT = ROOT / "results" / "tableware_detect"
DEFAULT_RUN_NAME = "yolo11n_tableware"
RESOLVED_CONFIG_DIR = ROOT / "results" / "_resolved_dataset_configs"


def load_dataset_info(data_yaml: Path) -> dict:
    with data_yaml.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def validate_required_paths(data_yaml: Path, model_path: Path) -> None:
    dataset_info = load_dataset_info(data_yaml)
    dataset_root = data_yaml.parent
    required_paths = [data_yaml, model_path]

    for split_name in ("train", "val", "test"):
        split_path = dataset_info.get(split_name)
        if isinstance(split_path, str):
            required_paths.append(dataset_root / split_path)

    missing = [path for path in required_paths if not path.exists()]
    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing required paths:\n{missing_text}")


def build_resolved_data_config(data_yaml: Path) -> Path:
    dataset_info = load_dataset_info(data_yaml)
    dataset_info["path"] = data_yaml.parent.as_posix()

    RESOLVED_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    resolved_yaml = RESOLVED_CONFIG_DIR / f"{data_yaml.stem}_resolved.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(dataset_info, file, sort_keys=False, allow_unicode=True)

    return resolved_yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a YOLO11 tableware detection model with the local dataset."
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size. Use -1 for AutoBatch.",
    )
    parser.add_argument(
        "--device",
        default="0" if torch.cuda.is_available() else "cpu",
        help='Training device, for example "0", "0,1", or "cpu".',
    )
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    parser.add_argument(
        "--project",
        default=str(DEFAULT_PROJECT),
        help="Output project directory.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_RUN_NAME,
        help="Training run name.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping patience.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache images in memory/disk during training.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint in the target run directory.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    validate_required_paths(DATA_YAML, MODEL_PATH)

    dataset_info = load_dataset_info(DATA_YAML)
    resolved_data_yaml = build_resolved_data_config(DATA_YAML)
    class_names = dataset_info.get("names", [])

    print(f"Dataset config: {DATA_YAML}")
    print(f"Resolved dataset config: {resolved_data_yaml}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Base model: {MODEL_PATH}")
    print(f"Device: {args.device}")
    print(f"Output run: {Path(args.project) / args.name}")

    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(resolved_data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        cache=args.cache,
        exist_ok=True,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
