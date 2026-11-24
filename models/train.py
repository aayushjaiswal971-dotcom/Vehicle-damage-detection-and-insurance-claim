"""
models/train.py

YOLO26n Training Script — Vehicle Damage Detection
====================================================

Architecture: YOLO26n (small) — best balance of accuracy and speed for RTX 3050 6GB.

Usage:
    # Basic (uses models/dataset/data.yaml):
    python models/train.py

    # Custom dataset or epochs:
    python models/train.py --data models/dataset/data.yaml --epochs 100

    # Resume from checkpoint:
    python models/train.py --resume

Prerequisites:
    1. Run: python models/dataset_setup.py --api-key YOUR_ROBOFLOW_KEY
    2. Ensure CUDA-enabled PyTorch is installed (torch.cuda.is_available() == True)

Output:
    runs/detect/vehicle_damage_yolo26/weights/best.pt    ← best checkpoint
    runs/detect/vehicle_damage_yolo26/weights/last.pt    ← last checkpoint
    models/weights/best.pt                           ← copied here for inference
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR  = REPO_ROOT / "models" / "dataset"
WEIGHTS_DIR  = REPO_ROOT / "models" / "weights"
DEFAULT_YAML = DATASET_DIR / "data.yaml"
RUN_NAME     = "vehicle_damage_yolo26"
PROJECT_DIR  = REPO_ROOT / "runs" / "detect"


# ─────────────────────────────────────────────────────────────────────────────
# Training config — tuned for RTX 3050 6GB
# ─────────────────────────────────────────────────────────────────────────────

def get_train_config(data_yaml: Path, epochs: int, resume: bool) -> dict:
    """Return ultralytics training kwargs optimised for RTX 3050 6GB."""

    device = "0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("⚠️  CUDA not available — training on CPU (will be slow).")
        print("   Install CUDA PyTorch: pip install torch --index-url "
              "https://download.pytorch.org/whl/cu124")
        batch = 4
    else:
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"✅  GPU: {torch.cuda.get_device_name(0)} ({gpu_mem_gb:.1f} GB)")
        # RTX 3050 6 GB → batch 8 is safe; 16 may OOM with yolov8s
        batch = 8 if gpu_mem_gb < 7 else 16

    return dict(
        data       = str(data_yaml),
        epochs     = epochs,
        imgsz      = 640,
        batch      = batch,
        device     = device,
        workers    = 4,
        project    = str(PROJECT_DIR),
        name       = RUN_NAME,
        exist_ok   = True,
        resume     = resume,
        # Optimiser & LR
        optimizer  = "AdamW",
        lr0        = 0.001,
        lrf        = 0.01,
        momentum   = 0.937,
        weight_decay = 0.0005,
        # Early stopping
        patience   = 20,
        # Augmentation (robust for damage detection)
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        degrees    = 5.0,
        translate  = 0.1,
        scale      = 0.5,
        shear      = 2.0,
        flipud     = 0.0,
        fliplr     = 0.5,
        mosaic     = 1.0,
        mixup      = 0.1,
        copy_paste = 0.1,
        # Logging
        plots      = True,
        save       = True,
        save_period= 10,
        val        = True,
        verbose    = True,
        # Confidence / IoU thresholds for validation
        conf       = 0.001,
        iou        = 0.6,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pre-flight checks
# ─────────────────────────────────────────────────────────────────────────────

def preflight(data_yaml: Path, resume: bool):
    """Verify dataset and weights exist before launching training."""
    if not data_yaml.exists():
        print(f"❌  Dataset config not found: {data_yaml}")
        print("   Run first: python models/dataset_setup.py [--api-key KEY]")
        sys.exit(1)

    # Verify at least one training image exists
    train_img_dir = data_yaml.parent / "train" / "images"
    if not train_img_dir.exists() or not any(train_img_dir.iterdir()):
        print(f"❌  No training images found in {train_img_dir}")
        print("   Re-run: python models/dataset_setup.py")
        sys.exit(1)

    img_count = len(list(train_img_dir.glob("*.[jJpP]*")))
    print(f"📦  Training images: {img_count}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # Check for resume checkpoint
    last_pt = PROJECT_DIR / RUN_NAME / "weights" / "last.pt"
    if resume and not last_pt.exists():
        print(f"⚠️  Resume requested but no checkpoint found at {last_pt}.")
        print("   Starting fresh training instead.")
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train(data_yaml: Path, epochs: int, resume: bool):
    """Run YOLO26n training."""
    from ultralytics import YOLO

    preflight(data_yaml, resume)

    if resume:
        last_pt = PROJECT_DIR / RUN_NAME / "weights" / "last.pt"
        print(f"\n🔁  Resuming from: {last_pt}")
        model = YOLO(str(last_pt))
    else:
        print("\n🚀  Loading YOLO26n pretrained weights (COCO) …")
        model = YOLO("yolo26n.pt")   # will auto-download if missing

    cfg = get_train_config(data_yaml, epochs, resume)
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    for k, v in cfg.items():
        print(f"  {k:<20s}: {v}")
    print("=" * 60 + "\n")

    # ── Train ─────────────────────────────────────────────────────────────────
    results = model.train(**cfg)

    # ── Copy best weights to models/weights/ ───────────────────────────────────
    best_src = PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / "best.pt"

    if best_src.exists():
        shutil.copy(best_src, best_dst)
        print(f"\n✅  Best weights copied to: {best_dst}")
    else:
        print(f"\n⚠️  best.pt not found at {best_src}")

    # ── Print final metrics ────────────────────────────────────────────────────
    _print_metrics(results)

    return results


def _print_metrics(results):
    """Print a clean summary of training results."""
    print("\n" + "=" * 60)
    print("Training Complete — Final Metrics (val set)")
    print("=" * 60)
    try:
        box = results.results_dict
        print(f"  Precision (B) : {box.get('metrics/precision(B)', 'N/A'):.4f}")
        print(f"  Recall    (B) : {box.get('metrics/recall(B)', 'N/A'):.4f}")
        print(f"  mAP@50    (B) : {box.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"  mAP@50-95 (B) : {box.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    except Exception:
        print("  (Metrics available in runs/detect/vehicle_damage_yolo26/results.csv)")
    print("=" * 60)
    print(f"\n  Weights  : models/weights/best.pt")
    print(f"  Training : runs/detect/vehicle_damage_yolo26/")
    print(f"  Plots    : runs/detect/vehicle_damage_yolo26/*.png")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train YOLO26n for vehicle damage detection")
    parser.add_argument(
        "--data", default=str(DEFAULT_YAML),
        help=f"Path to data.yaml (default: {DEFAULT_YAML})"
    )
    parser.add_argument(
        "--epochs", type=int, default=80,
        help="Training epochs (default: 80 — ~30-45 min on RTX 3050)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last checkpoint"
    )
    args = parser.parse_args()

    train(
        data_yaml=Path(args.data),
        epochs=args.epochs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

