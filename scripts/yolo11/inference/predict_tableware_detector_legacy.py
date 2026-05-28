from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "results" / "runs" / "detect" / "train" / "weights" / "best.pt"
TEST_IMAGE_DIR = ROOT / "datasets" / "tableware" / "data" / "test" / "images"
OUTPUT_DIR = ROOT / "results" / "runs" / "detect"
OUTPUT_NAME = "predict"
CONFIDENCE = 0.4
SUPPORTED_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def find_test_images():
    if not TEST_IMAGE_DIR.exists():
        return []

    return [
        path
        for path in sorted(TEST_IMAGE_DIR.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def run_test():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    test_images = find_test_images()
    if not test_images:
        print(f"No test image found in: {TEST_IMAGE_DIR}")
        return

    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    print(f"Running inference on {len(test_images)} images from: {TEST_IMAGE_DIR}")
    model(
        str(TEST_IMAGE_DIR),
        save=True,
        show=False,
        conf=CONFIDENCE,
        project=str(OUTPUT_DIR),
        name=OUTPUT_NAME,
        exist_ok=True,
    )

    print("Inference finished.")
    print(f"Results saved to: {OUTPUT_DIR / OUTPUT_NAME}")


if __name__ == "__main__":
    run_test()
