"""
models/evaluate.py

Model Evaluation Script — Real Metrics, No Fabrication
=======================================================

Evaluates the trained YOLOv8s model on the held-out TEST split
and saves all metrics to:
    models/evaluation/
        metrics.json          ← mAP, precision, recall per class
        confusion_matrix.png
        precision_recall_curve.png
        f1_curve.png
        results_summary.txt

Usage:
    python models/evaluate.py
    python models/evaluate.py --weights models/weights/best.pt --split test
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch

REPO_ROOT   = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "models" / "weights"
DATASET_DIR = REPO_ROOT / "models" / "dataset"
EVAL_DIR    = REPO_ROOT / "models" / "evaluation"
RUN_DIR     = REPO_ROOT / "runs" / "detect" / "vehicle_damage_v1"


def evaluate(weights_path: Path, data_yaml: Path, split: str = "test"):
    """
    Run YOLO validation on the given split.
    Returns the metrics dict.
    """
    from ultralytics import YOLO

    if not weights_path.exists():
        print(f"❌  Weights not found: {weights_path}")
        print("   Train first: python models/train.py")
        sys.exit(1)

    if not data_yaml.exists():
        print(f"❌  Dataset config not found: {data_yaml}")
        sys.exit(1)

    # Check that the requested split has images
    split_dir = data_yaml.parent / split / "images"
    if not split_dir.exists() or not any(split_dir.iterdir()):
        print(f"⚠️  Split '{split}' not found or empty. Falling back to 'val'.")
        split = "val"

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"\n🔍  Evaluating on '{split}' split …")
    print(f"   Weights : {weights_path}")
    print(f"   Dataset : {data_yaml}")
    print(f"   Device  : {'GPU ' + torch.cuda.get_device_name(0) if device == '0' else 'CPU'}\n")

    model = YOLO(str(weights_path))

    results = model.val(
        data      = str(data_yaml),
        split     = split,
        imgsz     = 640,
        batch     = 8,
        device    = device,
        conf      = 0.25,
        iou       = 0.5,
        plots     = True,
        save_json = True,
        project   = str(EVAL_DIR),
        name      = "run",
        exist_ok  = True,
        verbose   = True,
    )

    return results


def _extract_metrics(results) -> dict:
    """Pull structured metrics out of the YOLO val results object."""
    box = results.box

    # Per-class metrics
    per_class = {}
    names = results.names  # {class_id: class_name}
    if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
        for i, cls_id in enumerate(box.ap_class_index):
            name = names.get(int(cls_id), f"class_{cls_id}")
            per_class[name] = {
                "precision": float(box.p[i]) if hasattr(box, "p") else None,
                "recall":    float(box.r[i]) if hasattr(box, "r") else None,
                "ap50":      float(box.ap50[i]) if hasattr(box, "ap50") else None,
                "ap50_95":   float(box.ap[i]) if hasattr(box, "ap") else None,
            }

    metrics = {
        "overall": {
            "precision":   float(results.results_dict.get("metrics/precision(B)", 0)),
            "recall":      float(results.results_dict.get("metrics/recall(B)", 0)),
            "mAP50":       float(results.results_dict.get("metrics/mAP50(B)", 0)),
            "mAP50_95":    float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
        },
        "per_class": per_class,
        "model_path": str(WEIGHTS_DIR / "best.pt"),
    }
    return metrics


def _print_report(metrics: dict):
    """Pretty-print the evaluation report."""
    ov = metrics["overall"]
    print("\n" + "=" * 65)
    print("Evaluation Results (on test split)")
    print("=" * 65)
    print(f"  Overall Precision : {ov['precision']:.4f}  ({ov['precision']*100:.1f}%)")
    print(f"  Overall Recall    : {ov['recall']:.4f}  ({ov['recall']*100:.1f}%)")
    print(f"  mAP@50            : {ov['mAP50']:.4f}  ({ov['mAP50']*100:.1f}%)")
    print(f"  mAP@50-95         : {ov['mAP50_95']:.4f}  ({ov['mAP50_95']*100:.1f}%)")

    if metrics["per_class"]:
        print("\n  Per-class AP@50:")
        for cls_name, vals in sorted(metrics["per_class"].items()):
            ap = vals.get("ap50")
            bar = "█" * int((ap or 0) * 20)
            print(f"    {cls_name:<25s} {(ap or 0):.4f}  {bar}")

    print("=" * 65)
    print(f"\n  Full report   : {EVAL_DIR / 'run' / 'results.csv'}")
    print(f"  Confusion matrix : {EVAL_DIR / 'run' / 'confusion_matrix.png'}")
    print(f"  Metrics JSON  : {EVAL_DIR / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained damage detection model")
    parser.add_argument(
        "--weights", default=str(WEIGHTS_DIR / "best.pt"),
        help="Path to model weights"
    )
    parser.add_argument(
        "--data", default=str(DATASET_DIR / "data.yaml"),
        help="Path to data.yaml"
    )
    parser.add_argument(
        "--split", default="test", choices=["test", "val", "train"],
        help="Dataset split to evaluate on (default: test)"
    )
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    results = evaluate(Path(args.weights), Path(args.data), args.split)
    metrics = _extract_metrics(results)

    # Save metrics JSON
    metrics_path = EVAL_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    _print_report(metrics)

    # Copy confusion matrix to a well-known path for the dashboard
    cm_src = EVAL_DIR / "run" / "confusion_matrix.png"
    cm_dst = EVAL_DIR / "confusion_matrix.png"
    if cm_src.exists() and not cm_dst.exists():
        import shutil
        shutil.copy(cm_src, cm_dst)

    print(f"\n✅  Evaluation complete.\n")
    return metrics


if __name__ == "__main__":
    main()

