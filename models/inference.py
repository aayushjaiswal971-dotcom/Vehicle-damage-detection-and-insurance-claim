"""
models/inference.py

YOLO26 Inference Wrapper — Vehicle Damage Detection
====================================================

Provides a clean `DamageDetector` class used by:
  - The Django service layer (core/services/detector_service.py)
  - Standalone testing (run as __main__)

Model is loaded ONCE (class attribute) and reused across requests.

Usage (standalone):
    python models/inference.py --image path/to/car.jpg
    python models/inference.py --image path/to/car.jpg --save-viz
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "models" / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "best.pt"
FALLBACK_WEIGHTS = REPO_ROOT / "yolo26n.pt"   # only for testing pipeline

# ── Confidence thresholds ─────────────────────────────────────────────────────
DEFAULT_CONF  = 0.25
DEFAULT_IOU   = 0.45
MAX_DETECTIONS = 30

# ── Severity thresholds (based on detection evidence, not bbox area alone) ────
# These are heuristic rules used when the model is not yet trained on severity labels.
# They combine: number of detections, total bbox coverage, and per-class severity weights.
CLASS_SEVERITY_WEIGHTS = {
    # Higher weight → more severe damage contribution
    "broken_windshield": 3.0,
    "crack":             2.5,
    "hood_damage":       2.0,
    "fender_damage":     1.8,
    "door_damage":       1.8,
    "bumper_damage":     1.5,
    "headlight_damage":  1.5,
    "dent":              1.2,
    "scratch":           0.8,
    "other_damage":      1.0,
    # COCO fallback classes (when using untrained yolo26n)
    "car":               0.5,
}


class DamageDetector:
    """
    Singleton-style YOLO26 damage detector.

    Loads the model once on first instantiation and caches it.
    Falls back gracefully if custom weights are not yet available.
    """

    _instance: Optional["DamageDetector"] = None
    _model = None
    _weights_path: Optional[Path] = None
    _class_names: list[str] = []
    _is_trained_model: bool = False

    def __new__(cls, weights_path: Optional[Path] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, weights_path: Optional[Path] = None):
        # Only load if not already loaded or if a new weights path is given
        target = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        if self._model is not None and self._weights_path == target:
            return
        self._load(target)

    def _load(self, weights_path: Path):
        from ultralytics import YOLO

        if weights_path.exists():
            print(f"[DamageDetector] Loading weights: {weights_path}")
            self.__class__._model = YOLO(str(weights_path))
            self.__class__._weights_path = weights_path
            self.__class__._is_trained_model = True
        else:
            print(
                f"[DamageDetector] Custom weights not found at {weights_path}.\n"
                f"  → Loading generic YOLO26n as placeholder (results will NOT reflect damage-specific training).\n"
                f"  → Train first: python models/train.py"
            )
            self.__class__._model = YOLO(str(FALLBACK_WEIGHTS) if FALLBACK_WEIGHTS.exists() else "yolo26n.pt")
            self.__class__._weights_path = weights_path  # expected path
            self.__class__._is_trained_model = False

        # Cache class names
        if self._model is not None:
            self.__class__._class_names = list(self._model.names.values())

    @property
    def model(self):
        return self.__class__._model

    @property
    def class_names(self) -> list[str]:
        return self.__class__._class_names

    @property
    def is_trained(self) -> bool:
        return self.__class__._is_trained_model

    def detect(
        self,
        image: np.ndarray,
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
    ) -> list[dict]:
        """
        Run inference on a BGR numpy image (as from cv2.imread).

        Returns a list of detections, each dict:
        {
            'bbox':       [x1, y1, x2, y2],   int pixels
            'confidence': float,               0.0–1.0
            'class_id':   int,
            'class_name': str,
            'area':       int,                 bbox pixel area
            'area_ratio': float,               fraction of image area
            'cx':         int,                 bbox centre x
            'cy':         int,                 bbox centre y
        }
        Sorted by confidence (highest first).
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call DamageDetector() first.")

        h, w = image.shape[:2]
        image_area = h * w if h * w > 0 else 1

        t0 = time.perf_counter()
        results = self.model(
            image,
            conf=conf,
            iou=iou,
            max_det=MAX_DETECTIONS,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf_val = float(box.conf[0])
                cls_id   = int(box.cls[0])
                cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
                area = int((x2 - x1) * (y2 - y1))

                detections.append({
                    "bbox":       [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(round(conf_val, 4)),
                    "class_id":   int(cls_id),
                    "class_name": str(cls_name),
                    "area":       int(area),
                    "area_ratio": float(round(area / image_area, 5)),
                    "cx":         int((x1 + x2) // 2),
                    "cy":         int((y1 + y2) // 2),
                })

        # Sort by confidence
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        print(
            f"[DamageDetector] {len(detections)} detection(s) in {latency_ms:.1f} ms "
            f"({'trained' if self.is_trained else 'FALLBACK weights'})"
        )
        return detections

    def detect_from_path(self, image_path: str | Path, **kwargs) -> tuple[np.ndarray, list[dict]]:
        """Load image from path, run detection, return (image, detections)."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return img, self.detect(img, **kwargs)

    def detect_from_bytes(self, image_bytes: bytes, **kwargs) -> tuple[np.ndarray, list[dict]]:
        """Decode image from bytes (e.g. from Django request), run detection."""
        import numpy as np
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode image bytes")
        return img, self.detect(img, **kwargs)

    # ── Visualisation ─────────────────────────────────────────────────────────

    def draw_detections(
        self,
        image: np.ndarray,
        detections: list[dict],
        color_map: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on the image.
        Returns a copy of the image with annotations.
        """
        if not detections:
            return image.copy()

        palette = [
            (0,   200, 100),  # green
            (0,   120, 255),  # blue
            (255, 80,   0),   # orange
            (180, 0,   255),  # purple
            (255, 200,  0),   # yellow
            (0,   200, 200),  # teal
            (255, 0,   120),  # pink
        ]

        annotated = image.copy()
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            color = palette[det["class_id"] % len(palette)]
            label = f"{det['class_name']}  {det['confidence']:.0%}"

            # Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(y1 - 5, th + 5)
            cv2.rectangle(annotated, (x1, ly - th - baseline - 4), (x1 + tw + 4, ly + 2), color, -1)

            # Label text
            cv2.putText(
                annotated, label,
                (x1 + 2, ly - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                cv2.LINE_AA,
            )

        return annotated

    # ── Severity estimation from detections ──────────────────────────────────

    def estimate_severity(self, detections: list[dict], image_shape: tuple) -> dict:
        """
        Compute a severity estimate from detection evidence.

        Returns:
        {
            'severity':       str,    'minor' | 'moderate' | 'severe'
            'severity_score': float,  0.0–1.0
            'damage_coverage': float, fraction of image covered by damage
            'primary_damage': str,    most confident detection class
            'num_detections': int,
            'is_trained_model': bool,
        }
        """
        if not detections:
            return {
                "severity": "none",
                "severity_score": 0.0,
                "damage_coverage": 0.0,
                "primary_damage": "none",
                "num_detections": 0,
                "is_trained_model": self.is_trained,
            }

        h, w = image_shape[:2]
        image_area = h * w if h * w > 0 else 1

        # Total damage coverage (union approximation — sum of areas capped at 80%)
        total_area = min(sum(d["area"] for d in detections), int(image_area * 0.8))
        damage_coverage = total_area / image_area

        # Weighted severity score
        severity_sum = 0.0
        weight_sum   = 0.0
        for det in detections:
            w_class = CLASS_SEVERITY_WEIGHTS.get(det["class_name"].lower(), 1.0)
            severity_sum += det["confidence"] * w_class
            weight_sum   += 1.0

        raw_score = (severity_sum / max(weight_sum, 1.0))
        # Normalise: 0–1, also factor in coverage
        score = min(1.0, raw_score * 0.6 + damage_coverage * 0.4)

        if score < 0.35 and damage_coverage < 0.06:
            severity = "minor"
        elif score < 0.65 and damage_coverage < 0.18:
            severity = "moderate"
        else:
            severity = "severe"

        primary = detections[0]["class_name"] if detections else "unknown"

        return {
            "severity":         severity,
            "severity_score":   round(score, 4),
            "damage_coverage":  round(damage_coverage, 4),
            "primary_damage":   primary,
            "num_detections":   len(detections),
            "is_trained_model": self.is_trained,
        }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run inference on a vehicle image")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Model weights path")
    parser.add_argument("--conf",    default=DEFAULT_CONF, type=float, help="Confidence threshold")
    parser.add_argument("--save-viz", action="store_true", help="Save annotated image alongside input")
    args = parser.parse_args()

    detector = DamageDetector(Path(args.weights))
    img, detections = detector.detect_from_path(args.image, conf=args.conf)

    print("\nDetections:")
    print(json.dumps(detections, indent=2))

    severity_info = detector.estimate_severity(detections, img.shape)
    print("\nSeverity Assessment:")
    print(json.dumps(severity_info, indent=2))

    if args.save_viz:
        annotated = detector.draw_detections(img, detections)
        p = Path(args.image)
        out_path = p.with_name(f"{p.stem}_detected.jpg")
        cv2.imwrite(str(out_path), annotated)
        print(f"\nAnnotated image saved: {out_path}")

    return detections, severity_info


if __name__ == "__main__":
    main()

