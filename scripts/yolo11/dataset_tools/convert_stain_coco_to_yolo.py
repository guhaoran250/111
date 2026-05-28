import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ZIP_PATH = ROOT / "datasets" / "stain" / "messy-food.coco.zip"
OUTPUT_ROOT = ROOT / "datasets" / "stain" / "messy_food_yolo"
ANNOTATION_PATH_IN_ZIP = "train/_annotations.coco.json"
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
RANDOM_SEED = 42
CLASS_NAMES = ["stain"]


def yolo_bbox_from_coco(bbox, width, height):
    x, y, w, h = (float(value) for value in bbox)
    x_center = (x + w / 2) / width
    y_center = (y + h / 2) / height
    w_norm = w / width
    h_norm = h / height
    return x_center, y_center, w_norm, h_norm


def choose_split(rng_value):
    if rng_value < SPLIT_RATIOS["train"]:
        return "train"
    if rng_value < SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"]:
        return "val"
    return "test"


def write_yaml(output_root):
    yaml_path = output_root / "data.yaml"
    yaml_lines = [
        f"path: {output_root.as_posix()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    yaml_lines.extend(f"  - {name}" for name in CLASS_NAMES)
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset zip not found: {ZIP_PATH}")

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)

    for split in SPLIT_RATIOS:
        (OUTPUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH) as zip_file:
        coco = json.loads(zip_file.read(ANNOTATION_PATH_IN_ZIP).decode("utf-8"))
        image_records = coco["images"]
        annotations = coco["annotations"]

        anns_by_image_id = defaultdict(list)
        for ann in annotations:
            if ann.get("iscrowd", 0):
                continue
            anns_by_image_id[ann["image_id"]].append(ann)

        rng = random.Random(RANDOM_SEED)
        split_by_image_name = {}

        for image in image_records:
            split = choose_split(rng.random())
            split_by_image_name[image["file_name"]] = split

        for image in image_records:
            split = split_by_image_name[image["file_name"]]
            image_path_in_zip = f"train/{image['file_name']}"
            image_out_path = OUTPUT_ROOT / split / "images" / image["file_name"]
            label_out_path = OUTPUT_ROOT / split / "labels" / f"{Path(image['file_name']).stem}.txt"

            with zip_file.open(image_path_in_zip) as source, image_out_path.open("wb") as target:
                shutil.copyfileobj(source, target)

            label_lines = []
            for ann in anns_by_image_id.get(image["id"], []):
                # The zip contains a single effective labeled class with category_id == 1.
                if ann["category_id"] != 1:
                    continue
                x_center, y_center, w_norm, h_norm = yolo_bbox_from_coco(
                    ann["bbox"], image["width"], image["height"]
                )
                label_lines.append(
                    f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
                )

            label_out_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

    write_yaml(OUTPUT_ROOT)

    split_counts = {}
    for split in SPLIT_RATIOS:
        image_count = len(list((OUTPUT_ROOT / split / "images").glob("*")))
        label_count = len(list((OUTPUT_ROOT / split / "labels").glob("*.txt")))
        split_counts[split] = {"images": image_count, "labels": label_count}

    print(f"Converted dataset written to: {OUTPUT_ROOT}")
    print(json.dumps(split_counts, indent=2))
    print("Detected class mapping: 0 -> stain")
    print(
        "Note: the source COCO annotations only contain one effective labeled class "
        "(category_id=1, name='Messy'). Plate annotations are not present."
    )


if __name__ == "__main__":
    main()
