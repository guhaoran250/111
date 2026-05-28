from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
DATA_YAML = ROOT / "datasets" / "stain" / "messy_food_yolo" / "data.yaml"
MODEL_PATH = ROOT / "models" / "yolo11" / "yolo11n.pt"
EPOCHS = 80
IMAGE_SIZE = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"
PROJECT_DIR = ROOT / "results" / "stain_detect"
RUN_NAME = "train"
RESOLVED_CONFIG_DIR = ROOT / "results" / "_resolved_dataset_configs"


def load_dataset_info(data_yaml: Path) -> dict:
    with data_yaml.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_resolved_data_config(data_yaml: Path) -> Path:
    dataset_info = load_dataset_info(data_yaml)
    dataset_info["path"] = data_yaml.parent.as_posix()

    RESOLVED_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    resolved_yaml = RESOLVED_CONFIG_DIR / f"{data_yaml.stem}_resolved.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(dataset_info, file, sort_keys=False, allow_unicode=True)

    return resolved_yaml


def validate_required_paths():
    dataset_info = load_dataset_info(DATA_YAML)
    dataset_root = DATA_YAML.parent
    required_paths = [DATA_YAML, MODEL_PATH]

    for split_name in ("train", "val", "test"):
        split_path = dataset_info.get(split_name)
        if isinstance(split_path, str):
            required_paths.append(dataset_root / split_path)

    missing = [path for path in required_paths if not path.exists()]
    if missing:
        print("Missing required paths:")
        for path in missing:
            print(f"  - {path}")
        print("Run `python scripts/yolo11/dataset_tools/convert_stain_coco_to_yolo.py` first.")
        return False
    return True


def main():
    if not validate_required_paths():
        return

    resolved_data_yaml = build_resolved_data_config(DATA_YAML)

    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    print(f"Training with dataset config: {DATA_YAML}")
    print(f"Resolved dataset config: {resolved_data_yaml}")
    print(f"Using device: {DEVICE}")
    model.train(
        data=str(resolved_data_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,
    )

    print("Training finished.")
    print(f"Results saved to: {PROJECT_DIR / RUN_NAME}")


if __name__ == "__main__":
    main()
