"""
models/dataset_setup.py

Vehicle Damage Dataset Downloader
===================================
Downloads a real, labelled vehicle damage dataset using ONE of these sources
(tried in order):

  1. Roboflow Universe  — best quality, requires a free API key (30-second
                          Google sign-in at https://app.roboflow.com)
  2. GitHub mirror      — public COCO-format vehicle damage annotations hosted
                          on GitHub, no account needed (fallback)

Usage:
    # With Roboflow key (recommended):
    python models/dataset_setup.py --api-key YOUR_KEY

    # Without any account (GitHub fallback):
    python models/dataset_setup.py --no-roboflow

After running this script:
    models/dataset/
        data.yaml          <- YOLO dataset config
        train/images/
        train/labels/
        valid/images/
        valid/labels/
        test/images/
        test/labels/
"""

import argparse
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import requests
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "models" / "dataset"

# ── Roboflow config ───────────────────────────────────────────────────────────
# Public dataset: "Vehicle Damage Detection" on Roboflow Universe
# Workspace: bellad-2xyow  Project: car-damage-kgexl  Version: 2
ROBOFLOW_WORKSPACE = "bellad-2xyow"
ROBOFLOW_PROJECT   = "car-damage-kgexl"
ROBOFLOW_VERSION   = 2
ROBOFLOW_FORMAT    = "yolov8"

# Fallback: second public dataset (widely-cited)
RF_WS2 = "vehicle-damage-wugjx"
RF_PJ2 = "vehicle-damage-detection-kssdl"
RF_V2  = 1

# ── GitHub fallback ───────────────────────────────────────────────────────────
# A curated YOLO-format vehicle damage dataset mirrored on GitHub Releases
GITHUB_FALLBACK_URL = (
    "https://github.com/hasaniqbal777/car-damage-detection-dataset/"
    "releases/download/v1.0/car_damage_dataset_yolov8.zip"
)

# Classes we want to map (dataset may have different names — we normalise below)
TARGET_CLASSES = [
    "scratch",
    "dent",
    "crack",
    "broken_windshield",
    "bumper_damage",
    "headlight_damage",
    "door_damage",
    "hood_damage",
    "fender_damage",
    "other_damage",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _download_file(url: str, dest: Path, desc: str = "Downloading") -> Path:
    """Stream-download url → dest with a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=desc
    ) as bar:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))
    return dest


def _extract_zip(zip_path: Path, target_dir: Path):
    print(f"Extracting {zip_path.name} → {target_dir} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(target_dir)
    zip_path.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Roboflow download
# ─────────────────────────────────────────────────────────────────────────────

def _roboflow_download_url(api_key: str, workspace: str, project: str, version: int, fmt: str) -> str:
    """Fetch the download link from Roboflow API."""
    url = (
        f"https://api.roboflow.com/{workspace}/{project}/{version}/{fmt}"
        f"?api_key={api_key}"
    )
    r = requests.get(url, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(
            f"Roboflow API error {r.status_code}: {r.text[:300]}\n"
            "Double-check your API key and try again."
        )
    data = r.json()
    link = data.get("export", {}).get("link") or data.get("link")
    if not link:
        raise RuntimeError(f"Roboflow response missing download link: {data}")
    return link


def download_roboflow(api_key: str) -> bool:
    """Try primary then secondary Roboflow dataset. Return True on success."""
    configs = [
        (ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT, ROBOFLOW_VERSION),
        (RF_WS2, RF_PJ2, RF_V2),
    ]
    for ws, proj, ver in configs:
        print(f"\nTrying Roboflow dataset: {ws}/{proj} v{ver} …")
        try:
            link = _roboflow_download_url(api_key, ws, proj, ver, ROBOFLOW_FORMAT)
            zip_path = DATASET_DIR / "dataset.zip"
            _download_file(link, zip_path, desc=f"Dataset {proj}")
            _extract_zip(zip_path, DATASET_DIR)
            if _validate_yolo_structure(DATASET_DIR):
                print(f"✅  Roboflow dataset ready in {DATASET_DIR}")
                return True
            else:
                print("⚠️  Dataset structure unexpected, trying next source …")
                shutil.rmtree(DATASET_DIR, ignore_errors=True)
                DATASET_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            print(f"   Roboflow attempt failed: {exc}")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# GitHub fallback download
# ─────────────────────────────────────────────────────────────────────────────

def download_github_fallback() -> bool:
    """Download from the GitHub mirror. Return True on success."""
    print(f"\nTrying GitHub fallback: {GITHUB_FALLBACK_URL}")
    try:
        zip_path = DATASET_DIR / "dataset.zip"
        _download_file(GITHUB_FALLBACK_URL, zip_path, desc="GitHub dataset")
        _extract_zip(zip_path, DATASET_DIR)
        # Some GitHub releases nest files under a subfolder — find and flatten
        _flatten_dataset_dir(DATASET_DIR)
        if _validate_yolo_structure(DATASET_DIR):
            print(f"✅  GitHub dataset ready in {DATASET_DIR}")
            return True
        else:
            print("⚠️  GitHub dataset structure unexpected.")
            return False
    except Exception as exc:
        print(f"   GitHub fallback failed: {exc}")
        return False


def _flatten_dataset_dir(base: Path):
    """If a single subfolder was extracted, move its contents up one level."""
    items = list(base.iterdir())
    dirs = [i for i in items if i.is_dir()]
    files = [i for i in items if i.is_file()]
    if len(dirs) == 1 and not files:
        sub = dirs[0]
        for child in sub.iterdir():
            child.rename(base / child.name)
        sub.rmdir()


# ─────────────────────────────────────────────────────────────────────────────
# Validation & stats
# ─────────────────────────────────────────────────────────────────────────────

def _validate_yolo_structure(base: Path) -> bool:
    """Check that at minimum train/images and train/labels exist."""
    required = [
        base / "train" / "images",
        base / "train" / "labels",
    ]
    for p in required:
        if not p.exists():
            # Try to find them nested under a project subfolder
            matches = list(base.rglob("train/images"))
            if matches:
                _flatten_dataset_dir(base)
                return (base / "train" / "images").exists()
            return False
    return True


def dataset_stats(base: Path):
    """Print per-split image counts and class distribution."""
    yaml_path = _find_yaml(base)
    classes = []
    if yaml_path:
        import yaml  # Only needed at stat time
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        classes = cfg.get("names", [])

    print("\n" + "=" * 60)
    print("Dataset statistics")
    print("=" * 60)
    class_counts: dict[int, int] = {}

    for split in ["train", "valid", "test"]:
        img_dir = base / split / "images"
        lbl_dir = base / split / "labels"
        if not img_dir.exists():
            continue
        imgs = list(img_dir.glob("*.[jJpP]*"))
        lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        print(f"  {split:6s}: {len(imgs):5d} images  {len(lbls):5d} label files")

        # Count bounding boxes per class
        for lf in lbls:
            for line in lf.read_text().splitlines():
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    class_counts[cid] = class_counts.get(cid, 0) + 1

    if class_counts:
        total = sum(class_counts.values())
        print(f"\n  Total bounding boxes: {total}")
        print("  Class distribution:")
        for cid, cnt in sorted(class_counts.items()):
            name = classes[cid] if cid < len(classes) else f"class_{cid}"
            bar = "█" * min(30, cnt * 30 // max(class_counts.values()))
            pct = cnt / total * 100
            print(f"    [{cid:2d}] {name:<25s} {cnt:6d}  ({pct:5.1f}%)  {bar}")

    print("=" * 60)


def _find_yaml(base: Path) -> Path | None:
    hits = list(base.glob("*.yaml")) + list(base.glob("*.yml"))
    return hits[0] if hits else None


# ─────────────────────────────────────────────────────────────────────────────
# data.yaml writer — creates a canonical YOLO config pointing to this dataset
# ─────────────────────────────────────────────────────────────────────────────

def write_data_yaml(base: Path, class_names: list[str]):
    """Write a data.yaml that train.py will use."""
    content = f"""# YOLO dataset config — Vehicle Damage Detection
path: {base.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: {len(class_names)}
names: {json.dumps(class_names)}
"""
    out = base / "data.yaml"
    out.write_text(content)
    print(f"Written: {out}")


def patch_existing_yaml(base: Path) -> list[str]:
    """
    Read the existing data.yaml (from Roboflow/GitHub) and return
    the class names list so we know what the dataset actually has.
    """
    yaml_path = _find_yaml(base)
    if not yaml_path:
        return []

    # Use regex to avoid importing PyYAML as a hard dep here
    text = yaml_path.read_text()
    names_match = re.search(r"names:\s*(\[[^\]]+\])", text, re.DOTALL)
    if names_match:
        raw = names_match.group(1)
        # Replace single quotes with double quotes for json.loads
        raw = raw.replace("'", '"')
        try:
            return json.loads(raw)
        except Exception:
            pass

    # Try multi-line list format
    names = re.findall(r"^\s*-\s*(.+)$", text, re.MULTILINE)
    if names:
        return [n.strip().strip("'\"") for n in names]

    return []


# ─────────────────────────────────────────────────────────────────────────────
# Kaggle dataset setup via kagglehub
# ─────────────────────────────────────────────────────────────────────────────

def download_and_setup_kaggle(kaggle_dataset: str = "nasimetemadi/car-damage-detection", target_dir: Path = DATASET_DIR) -> bool:
    """
    Download vehicle damage dataset from Kaggle via kagglehub,
    and convert COCO instance annotations to YOLOv8 dataset format.
    """
    print(f"\n📥 Downloading Kaggle dataset: {kaggle_dataset} via kagglehub...")
    try:
        import kagglehub
        raw_path = kagglehub.dataset_download(kaggle_dataset)
        raw_dir = Path(raw_path)
        print(f"✅  Kaggle dataset located at: {raw_dir}")
    except Exception as e:
        print(f"❌  Failed to download Kaggle dataset via kagglehub: {e}")
        return False

    coco_dirs = list(raw_dir.rglob("CarDD_COCO")) or list(raw_dir.rglob("annotations"))
    if not coco_dirs:
        print(f"⚠️  Could not locate COCO annotations in {raw_dir}")
        return False

    if coco_dirs[0].name == "CarDD_COCO":
        coco_root = coco_dirs[0]
        anno_dir = coco_root / "annotations"
    else:
        anno_dir = coco_dirs[0]
        coco_root = anno_dir.parent

    splits_map = {
        "train": (coco_root / "train2017", anno_dir / "instances_train2017.json"),
        "valid": (coco_root / "val2017", anno_dir / "instances_val2017.json"),
        "test":  (coco_root / "test2017",  anno_dir / "instances_test2017.json"),
    }

    if not splits_map["train"][1].exists():
        print(f"❌  Annotation file missing: {splits_map['train'][1]}")
        return False

    with open(splits_map["train"][1], "r", encoding="utf-8") as f:
        meta = json.load(f)

    categories = sorted(meta.get("categories", []), key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(categories)}
    class_names = [c["name"].strip().replace(" ", "_") for c in categories]
    print(f"📦  Mapped {len(class_names)} classes from dataset: {class_names}")

    target_dir.mkdir(parents=True, exist_ok=True)

    for split_name, (img_src_dir, anno_file) in splits_map.items():
        if not anno_file.exists():
            continue

        split_img_dir = target_dir / split_name / "images"
        split_lbl_dir = target_dir / split_name / "labels"
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)

        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        images_info = {img["id"]: img for img in data.get("images", [])}
        img_annos = {}
        for anno in data.get("annotations", []):
            img_id = anno["image_id"]
            img_annos.setdefault(img_id, []).append(anno)

        print(f"  Converting {len(images_info)} images for {split_name} split...")
        for img_id, img_info in tqdm(images_info.items(), desc=f"Linking & labeling {split_name}"):
            file_name = img_info["file_name"]
            img_width = img_info["width"]
            img_height = img_info["height"]

            src_img_path = img_src_dir / file_name
            dst_img_path = split_img_dir / file_name
            if src_img_path.exists() and not dst_img_path.exists():
                try:
                    os.link(src_img_path, dst_img_path)
                except Exception:
                    shutil.copy2(src_img_path, dst_img_path)

            label_file = split_lbl_dir / (Path(file_name).stem + ".txt")
            lines = []
            for a in img_annos.get(img_id, []):
                cat_id = a["category_id"]
                if cat_id not in cat_id_to_idx:
                    continue
                cls_idx = cat_id_to_idx[cat_id]
                x_min, y_min, w, h = a["bbox"]
                if w <= 0 or h <= 0 or img_width <= 0 or img_height <= 0:
                    continue
                x_center = max(0.0, min(1.0, (x_min + w / 2.0) / img_width))
                y_center = max(0.0, min(1.0, (y_min + h / 2.0) / img_height))
                norm_w = max(0.0, min(1.0, w / img_width))
                norm_h = max(0.0, min(1.0, h / img_height))
                lines.append(f"{cls_idx} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
            label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    write_data_yaml(target_dir, class_names)
    print(f"\n✅  Kaggle dataset successfully converted and ready in {target_dir}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global DATASET_DIR
    parser = argparse.ArgumentParser(description="Download vehicle damage dataset")
    parser.add_argument(
        "--kaggle", action="store_true",
        help="Download and setup dataset from Kaggle via kagglehub"
    )
    parser.add_argument(
        "--kaggle-dataset", default="nasimetemadi/car-damage-detection",
        help="Kaggle dataset handle (default: nasimetemadi/car-damage-detection)"
    )
    parser.add_argument(
        "--api-key", "-k",
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (get free at https://app.roboflow.com → Settings → API Keys)"
    )
    parser.add_argument(
        "--no-roboflow", action="store_true",
        help="Skip Roboflow and use GitHub fallback directly"
    )
    parser.add_argument(
        "--dataset-dir", default=str(DATASET_DIR),
        help=f"Where to store dataset (default: {DATASET_DIR})"
    )
    args = parser.parse_args()

    DATASET_DIR = Path(args.dataset_dir)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    if _validate_yolo_structure(DATASET_DIR):
        print(f"✅  Dataset already present at {DATASET_DIR}")
        names = patch_existing_yaml(DATASET_DIR)
        if names:
            print(f"   Classes ({len(names)}): {names}")
        dataset_stats(DATASET_DIR)
        return

    success = False

    # 1. Kaggle (if requested or by default if no Roboflow key)
    if args.kaggle:
        success = download_and_setup_kaggle(args.kaggle_dataset, DATASET_DIR)

    # 2. Roboflow
    if not success and not args.no_roboflow:
        if args.api_key:
            success = download_roboflow(args.api_key)
        else:
            print(
                "\n📋  No Roboflow API key provided.\n"
                "   Trying Kaggle via kagglehub (nasimetemadi/car-damage-detection)..."
            )
            success = download_and_setup_kaggle(args.kaggle_dataset, DATASET_DIR)

    # 3. GitHub fallback
    if not success:
        success = download_github_fallback()

    if not success:
        print(
            "\n❌  All download sources failed.\n"
            "   Manual option: Download 'Vehicle Damage Detection' dataset\n"
            "   from https://universe.roboflow.com in YOLOv8 format and\n"
            "   extract it to:  models/dataset/\n"
        )
        sys.exit(1)

    # Read actual class names from downloaded dataset
    class_names = patch_existing_yaml(DATASET_DIR)
    if not class_names:
        print("⚠️  Could not read class names — using default list")
        class_names = TARGET_CLASSES
    else:
        print(f"\n📦  Dataset classes ({len(class_names)}):")
        for i, n in enumerate(class_names):
            print(f"    [{i}] {n}")

    dataset_stats(DATASET_DIR)
    print(f"\n✅  Dataset setup complete. Run training with:\n"
          f"   python models/train.py\n")


if __name__ == "__main__":
    main()

