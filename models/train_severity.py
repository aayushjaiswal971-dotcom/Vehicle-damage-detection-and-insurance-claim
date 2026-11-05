"""
models/train_severity.py

Train LightGBM severity classifier on REAL YOLOv8 detection features
======================================================================

Runs the trained YOLOv8 model over the training dataset, collects detection
features for each labelled image, maps YOLO class severity → label, and
trains a proper LightGBM classifier.

This script must be run AFTER train.py has produced models/weights/best.pt.

Usage:
    python models/train_severity.py

Output:
    models/weights/severity_lgb.pkl
    models/evaluation/severity_report.txt
"""

import pickle
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

REPO_ROOT   = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "models" / "weights"
DATASET_DIR = REPO_ROOT / "models" / "dataset"
EVAL_DIR    = REPO_ROOT / "models" / "evaluation"

# Severity label from class name (ground truth for training)
CLASS_TO_SEVERITY = {
    "scratch":           "minor",
    "dent":              "moderate",
    "crack":             "moderate",
    "broken_windshield": "severe",
    "bumper_damage":     "moderate",
    "headlight_damage":  "moderate",
    "door_damage":       "moderate",
    "hood_damage":       "severe",
    "fender_damage":     "moderate",
    "other_damage":      "minor",
}
CLASS_WEIGHTS = {
    "broken_windshield": 3.0, "crack": 2.5, "hood_damage": 2.0,
    "fender_damage": 1.8, "door_damage": 1.8, "bumper_damage": 1.5,
    "headlight_damage": 1.5, "dent": 1.2, "scratch": 0.8, "other_damage": 1.0,
}
SEVERITY_CLASSES = ["minor", "moderate", "severe"]
SEVERITY_TO_IDX  = {s: i for i, s in enumerate(SEVERITY_CLASSES)}


def _extract_features(detections: list, image_shape: tuple) -> list:
    """12-dim feature vector from YOLO detections (mirrors severity_estimator.py)."""
    h, w = image_shape[:2]
    image_area = max(h * w, 1)
    if not detections:
        return [0.0] * 12
    total_area = sum(d["area"] for d in detections)
    max_area   = max(d["area"] for d in detections)
    num_det    = len(detections)
    avg_conf   = float(np.mean([d["confidence"] for d in detections]))
    max_conf   = max(d["confidence"] for d in detections)
    coverage   = total_area / image_area
    cls_names  = [d["class_name"].lower() for d in detections]
    weights    = [CLASS_WEIGHTS.get(c, 1.0) for c in cls_names]
    confs      = [d["confidence"] for d in detections]
    wscore     = float(np.dot(confs, weights) / max(num_det, 1))
    unique_cls = len(set(cls_names))
    structural = 1.0 if any(c in {"broken_windshield","crack","hood_damage","fender_damage"} for c in cls_names) else 0.0
    max_weight = max(weights)
    widths  = [(d["bbox"][2] - d["bbox"][0]) / w for d in detections]
    heights = [(d["bbox"][3] - d["bbox"][1]) / h for d in detections]
    return [total_area, max_area, num_det, avg_conf, max_conf, coverage,
            wscore, unique_cls, structural, max_weight,
            float(np.mean(widths)), float(np.mean(heights))]


def _severity_from_detections(detections: list) -> str:
    """Derive ground-truth severity label from detection classes."""
    if not detections:
        return "minor"
    class_sevs = [CLASS_TO_SEVERITY.get(d["class_name"].lower(), "minor") for d in detections]
    # Take the most severe class
    sev_rank = {"minor": 0, "moderate": 1, "severe": 2}
    return max(class_sevs, key=lambda s: sev_rank[s])


def collect_features_from_dataset(yolo_model, dataset_dir: Path, split: str = "train") -> tuple:
    """
    Run YOLO inference on all images in the given split.
    Returns (X, y) numpy arrays for LightGBM training.
    """
    import cv2

    img_dir = dataset_dir / split / "images"
    if not img_dir.exists():
        print(f"⚠️  {img_dir} not found — skipping {split} split")
        return np.array([]), np.array([])

    images = list(img_dir.glob("*.[jJpP]*"))
    print(f"  Processing {len(images)} {split} images …")

    X, y = [], []
    for i, img_path in enumerate(images):
        if i % 100 == 0:
            print(f"    [{i}/{len(images)}] …")
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        results = yolo_model(img, conf=0.25, verbose=False)
        detections = []
        h, w = img.shape[:2]
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                cls_name = yolo_model.names.get(cls_id, f"class_{cls_id}")
                area = int((x2 - x1) * (y2 - y1))
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(box.conf[0]),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "area": area,
                })
        feats = _extract_features(detections, img.shape)
        label = SEVERITY_TO_IDX[_severity_from_detections(detections)]
        X.append(feats)
        y.append(label)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def train_severity_model():
    from ultralytics import YOLO
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score

    weights_path = WEIGHTS_DIR / "best.pt"
    if not weights_path.exists():
        print(f"❌  Trained YOLO weights not found at {weights_path}")
        print("   Train first: python models/train.py")
        sys.exit(1)

    print("Loading trained YOLO model …")
    model = YOLO(str(weights_path))

    print("\nCollecting features from training data …")
    X_tr, y_tr = collect_features_from_dataset(model, DATASET_DIR, "train")
    X_val, y_val = collect_features_from_dataset(model, DATASET_DIR, "valid")

    X = np.vstack([X_tr, X_val]) if X_val.shape[0] else X_tr
    y = np.concatenate([y_tr, y_val]) if y_val.shape[0] else y_tr

    if len(X) < 20:
        print(f"❌  Only {len(X)} samples collected — not enough to train severity model.")
        print("   Ensure the dataset has labelled images and the YOLO model detects them.")
        sys.exit(1)

    print(f"\nTotal samples: {len(X)}")
    for i, sev in enumerate(SEVERITY_CLASSES):
        cnt = int(np.sum(y == i))
        print(f"  {sev:10s}: {cnt}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTraining LightGBM severity classifier …")
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    clf.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)],
    )

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=SEVERITY_CLASSES)

    print(f"\nSeverity classifier accuracy: {acc:.4f}")
    print(report)

    # Save
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = WEIGHTS_DIR / "severity_lgb.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(clf, f)
    print(f"✅  Severity model saved to {out_path}")

    # Save report
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = EVAL_DIR / "severity_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Severity Classification Report\n{'='*50}\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"✅  Evaluation report saved to {report_path}")


if __name__ == "__main__":
    train_severity_model()

