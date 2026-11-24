"""
models/train_yolo26.py

YOLO26n Training Script — Vehicle Damage Detection
====================================================
Trains YOLO26 (Ultralytics 8.4.202) on the CarDD Kaggle dataset.

Architecture: YOLO26n (nano) — YOLO26 architecture, lightest variant.
              Upgraded from YOLOv8s. Same Ultralytics API, better accuracy.

Usage:
    # Basic:
    python models/train_yolo26.py

    # Custom settings:
    python models/train_yolo26.py --epochs 50 --imgsz 640

    # Resume:
    python models/train_yolo26.py --resume

Output:
    runs/detect/vehicle_damage_yolo26/weights/best.pt   <- best checkpoint
    runs/detect/vehicle_damage_yolo26/weights/last.pt   <- last checkpoint
    models/weights/best.pt                              <- copied here for inference
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

# UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch

REPO_ROOT    = Path(__file__).resolve().parent.parent
DATASET_DIR  = REPO_ROOT / "models" / "dataset"
WEIGHTS_DIR  = REPO_ROOT / "models" / "weights"
DEFAULT_YAML = DATASET_DIR / "data.yaml"
RUN_NAME     = "vehicle_damage_yolo26"
PROJECT_DIR  = REPO_ROOT / "runs" / "detect"
PRETRAINED   = "yolo26n.pt"


def get_train_config(data_yaml: Path, epochs: int, imgsz: int, resume: bool) -> dict:
    """Return Ultralytics training kwargs, CPU/GPU adaptive."""
    if torch.cuda.is_available():
        device = "0"
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        batch = 8 if gpu_mem_gb < 7 else 16
        workers = 4
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)} ({gpu_mem_gb:.1f} GB), batch={batch}")
    else:
        device = "cpu"
        batch = 4
        workers = 0          # 0 avoids Windows multi-process issues with DataLoader on CPU
        print("[WARN] No CUDA GPU detected — training on CPU. This will be slow.")
        print("       Recommendation: use Google Colab or a GPU machine for full training.")
        print(f"       Running {epochs} epochs; expect ~5-10 min/epoch on CPU.")

    return dict(
        data        = str(data_yaml),
        epochs      = epochs,
        imgsz       = imgsz,
        batch       = batch,
        device      = device,
        workers     = workers,
        project     = str(PROJECT_DIR),
        name        = RUN_NAME,
        exist_ok    = True,
        resume      = resume,
        # Optimizer
        optimizer   = "AdamW",
        lr0         = 0.001,
        lrf         = 0.01,
        momentum    = 0.937,
        weight_decay= 0.0005,
        # Early stopping
        patience    = 15,
        # Augmentation (robust for damage detection)
        hsv_h       = 0.015,
        hsv_s       = 0.7,
        hsv_v       = 0.4,
        degrees     = 5.0,
        translate   = 0.1,
        scale       = 0.5,
        fliplr      = 0.5,
        mosaic      = 1.0,
        mixup       = 0.1,
        # Output
        plots       = True,
        save        = True,
        save_period = 5,
        val         = True,
        verbose     = True,
        conf        = 0.001,
        iou         = 0.6,
    )


def preflight(data_yaml: Path, resume: bool) -> bool:
    if not data_yaml.exists():
        print(f"[ERROR] Dataset YAML not found: {data_yaml}")
        sys.exit(1)
    train_img_dir = data_yaml.parent / "train" / "images"
    if not train_img_dir.exists() or not any(train_img_dir.iterdir()):
        print(f"[ERROR] No training images found in {train_img_dir}")
        sys.exit(1)
    img_count = len(list(train_img_dir.glob("*.[jJpP]*")))
    print(f"[INFO] Training images: {img_count}")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    last_pt = PROJECT_DIR / RUN_NAME / "weights" / "last.pt"
    if resume and not last_pt.exists():
        print(f"[WARN] Resume requested but no checkpoint at {last_pt}. Starting fresh.")
        return False
    return True


def train(data_yaml: Path, epochs: int, imgsz: int, resume: bool):
    from ultralytics import YOLO

    preflight(data_yaml, resume)

    if resume:
        last_pt = PROJECT_DIR / RUN_NAME / "weights" / "last.pt"
        print(f"\n[INFO] Resuming from: {last_pt}")
        model = YOLO(str(last_pt))
    else:
        print(f"\n[INFO] Loading pretrained YOLO26n weights: {PRETRAINED}")
        model = YOLO(PRETRAINED)

    cfg = get_train_config(data_yaml, epochs, imgsz, resume)
    print("\n" + "=" * 60)
    print("YOLO26 Training Configuration")
    print("=" * 60)
    for k, v in cfg.items():
        print(f"  {k:<20s}: {v}")
    print("=" * 60 + "\n")

    results = model.train(**cfg)

    best_src = PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / "best.pt"
    if best_src.exists():
        shutil.copy(best_src, best_dst)
        print(f"\n[OK] Best weights copied to: {best_dst}")
    else:
        print(f"\n[WARN] best.pt not found at {best_src}")

    _print_metrics(results)
    return results


def _print_metrics(results):
    print("\n" + "=" * 60)
    print("Training Complete — Final Metrics (val set)")
    print("=" * 60)
    try:
        box = results.results_dict
        print(f"  Precision (B) : {box.get('metrics/precision(B)', 'N/A')}")
        print(f"  Recall    (B) : {box.get('metrics/recall(B)', 'N/A')}")
        print(f"  mAP@50    (B) : {box.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  mAP@50-95 (B) : {box.get('metrics/mAP50-95(B)', 'N/A')}")
    except Exception:
        pass
    print("=" * 60)
    print(f"\n  Weights : models/weights/best.pt")
    print(f"  Runs    : runs/detect/{RUN_NAME}/")


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26n for vehicle damage detection")
    parser.add_argument("--data",    default=str(DEFAULT_YAML))
    parser.add_argument("--epochs",  type=int, default=20,
                        help="Epochs (default 20 for CPU; use 50+ on GPU)")
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--resume",  action="store_true")
    args = parser.parse_args()
    train(Path(args.data), args.epochs, args.imgsz, args.resume)


if __name__ == "__main__":
    main()

