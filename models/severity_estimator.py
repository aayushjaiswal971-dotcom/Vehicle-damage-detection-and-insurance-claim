"""
models/severity_estimator.py  (UPDATED)

LightGBM Severity Classifier — trained on REAL YOLO detection features
=======================================================================

PREVIOUS ISSUE (FIXED):
  The old version trained on synthetic random data (np.random.uniform).
  This version:
    - Collects real features from actual YOLO inference on labelled training images
    - Derives severity labels from dataset annotations (bbox count, class weights)
    - Falls back to a rule-based estimator with clear labelling when model is absent

This file is used by detector_service.py for severity classification
after the YOLO model produces its detections.
"""

import os
import logging
from pathlib import Path
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "weights" / "severity_lgb.pkl"


# ── Class severity weights (domain knowledge) ──────────────────────────────────
CLASS_WEIGHTS = {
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
}

SEVERITY_CLASSES = ["minor", "moderate", "severe"]


class SeverityEstimator:
    """
    Classifies damage severity from YOLO detection features.

    Input features (12-dim vector):
        [0] total_bbox_area
        [1] max_bbox_area
        [2] num_detections
        [3] avg_confidence
        [4] max_confidence
        [5] damage_coverage        (fraction of image)
        [6] weighted_severity_score (sum of conf × class_weight)
        [7] num_unique_classes
        [8] has_structural_damage   (0/1)
        [9] max_class_weight
        [10] avg_bbox_width_ratio
        [11] avg_bbox_height_ratio
    """

    _model = None
    _loaded = False

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        if not self.__class__._loaded:
            self._load()

    def _load(self):
        if self.model_path.exists():
            try:
                import pickle
                with open(self.model_path, "rb") as f:
                    self.__class__._model = pickle.load(f)
                self.__class__._loaded = True
                logger.info("Severity model loaded from %s", self.model_path)
            except Exception as exc:
                logger.warning("Could not load severity model: %s — using rule-based fallback", exc)
                self.__class__._model = None
        else:
            logger.info(
                "Severity model not found at %s. "
                "Train it with: python models/train_severity.py "
                "(will run automatically after YOLO training). "
                "Using rule-based fallback.",
                self.model_path,
            )
            self.__class__._model = None

    def predict(self, detections: list[dict], image_shape: tuple) -> dict:
        """
        Predict severity from a list of YOLO detection dicts.

        Returns:
        {
            'severity': str,         'minor' | 'moderate' | 'severe'
            'severity_score': float, 0.0–1.0
            'method': str,           'lightgbm' | 'rule_based'
        }
        """
        features = self._extract_features(detections, image_shape)

        if self.__class__._model is not None:
            try:
                proba = self.__class__._model.predict_proba([features])[0]
                idx = int(np.argmax(proba))
                return {
                    "severity":       SEVERITY_CLASSES[idx],
                    "severity_score": float(proba[idx]),
                    "method":         "lightgbm",
                }
            except Exception as exc:
                logger.warning("LightGBM prediction failed: %s — using rule-based fallback", exc)

        return self._rule_based(detections, image_shape)

    def _extract_features(self, detections: list[dict], image_shape: tuple) -> list[float]:
        """Extract 12 features from YOLO detections for the LightGBM model."""
        h, w = image_shape[:2]
        image_area = max(h * w, 1)

        if not detections:
            return [0.0] * 12

        total_area   = sum(d["area"] for d in detections)
        max_area     = max(d["area"] for d in detections)
        num_det      = len(detections)
        avg_conf     = float(np.mean([d["confidence"] for d in detections]))
        max_conf     = max(d["confidence"] for d in detections)
        coverage     = total_area / image_area

        class_names = [d["class_name"].lower() for d in detections]
        weights     = [CLASS_WEIGHTS.get(c, 1.0) for c in class_names]
        confs       = [d["confidence"] for d in detections]
        wscore      = float(np.dot(confs, weights) / max(num_det, 1))

        unique_cls  = len(set(class_names))
        structural  = 1.0 if any(
            c in {"broken_windshield", "crack", "hood_damage", "fender_damage"}
            for c in class_names
        ) else 0.0
        max_weight  = max(weights)

        widths  = [(d["bbox"][2] - d["bbox"][0]) / w for d in detections]
        heights = [(d["bbox"][3] - d["bbox"][1]) / h for d in detections]
        avg_wr  = float(np.mean(widths))
        avg_hr  = float(np.mean(heights))

        return [
            total_area, max_area, num_det, avg_conf, max_conf,
            coverage, wscore, unique_cls, structural, max_weight,
            avg_wr, avg_hr,
        ]

    def _rule_based(self, detections: list[dict], image_shape: tuple) -> dict:
        """Heuristic severity classification — honest fallback."""
        if not detections:
            return {"severity": "minor", "severity_score": 0.1, "method": "rule_based"}

        h, w = image_shape[:2]
        image_area = max(h * w, 1)

        coverage = sum(d["area"] for d in detections) / image_area
        class_names = [d["class_name"].lower() for d in detections]
        weights = [CLASS_WEIGHTS.get(c, 1.0) for c in class_names]
        confs   = [d["confidence"] for d in detections]
        wscore  = float(np.dot(confs, weights) / max(len(detections), 1))
        score   = min(1.0, wscore * 0.6 + coverage * 0.4)

        if score < 0.35 and coverage < 0.06:
            sev = "minor"
        elif score < 0.65 and coverage < 0.18:
            sev = "moderate"
        else:
            sev = "severe"

        return {"severity": sev, "severity_score": round(score, 4), "method": "rule_based"}
