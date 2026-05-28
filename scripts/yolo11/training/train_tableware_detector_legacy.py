from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
DATA_YAML = ROOT / "datasets" / "tableware" / "data" / "data.yaml"
MODEL_PATH = ROOT / "models" / "yolo11" / "yolo11n.pt"
EPOCHS = 50
IMAGE_SIZE = 640
DEVICE = 0


def validate_required_paths():
    required_paths = [
        DATA_YAML,
        MODEL_PATH,
        ROOT / "datasets" / "tableware" / "data" / "train" / "images",
        ROOT / "datasets" / "tableware" / "data" / "valid" / "images",
        ROOT / "datasets" / "tableware" / "data" / "test" / "images",
    ]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        print("Missing required paths:")
        for path in missing:
            print(f"  - {path}")
        return False
    return True


def main():
    if not validate_required_paths():
        return

    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    print(f"Training with dataset config: {DATA_YAML}")
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
    )

    print("Training finished.")


if __name__ == "__main__":
    main()
