"""
core/services/detector_service.py

Django service layer: Custom YOLO model → structured detection result
======================================================================

This module is the bridge between Django and the models/ inference code.

It:
  1. Loads the trained YOLOv8 model ONCE at Django startup (AppConfig.ready).
  2. Accepts raw image bytes from the upload view.
  3. Returns a structured dict compatible with DamageInsight model fields.
  4. Is designed to be called BEFORE Gemini — the detection result is
     then passed to Gemini for natural-language explanation.

Never fabricates or hardcodes predictions.
If the model is not yet trained, returns a clearly-labelled fallback result.

Usage (from signals.py):
    from core.services.detector_service import detect_vehicle_damage
    result = detect_vehicle_damage(image_bytes, mime_type="image/jpeg")
"""

import base64
import io
import logging
import os
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Repo root so we can import from models/ ───────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # project root
_models_dir = str(REPO_ROOT / "models")
if _models_dir not in sys.path:
    sys.path.insert(0, _models_dir)

WEIGHTS_PATH = REPO_ROOT / "models" / "weights" / "best.pt"

# Lazy-loaded detector singleton — populated on first call
_detector = None


# ─────────────────────────────────────────────────────────────────────────────
# Singleton loader
# ─────────────────────────────────────────────────────────────────────────────

def _get_detector():
    """Return the singleton DamageDetector, loading it if necessary."""
    global _detector
    if _detector is None:
        try:
            from inference import DamageDetector   # models/inference.py
            _detector = DamageDetector(WEIGHTS_PATH)
            logger.info(
                "DamageDetector loaded. Trained model: %s",
                _detector.is_trained,
            )
        except Exception as exc:
            logger.error("Failed to load DamageDetector: %s", exc, exc_info=True)
            _detector = None
    return _detector


def load_model_at_startup():
    """
    Call this from AppConfig.ready() so the model is warm before the first request.
    Safe to call multiple times — only loads once.
    """
    _get_detector()


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def detect_vehicle_damage(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    save_annotated_to: Optional[str] = None,
) -> dict:
    """
    Run the custom YOLO damage detection model on the provided image bytes.

    Parameters
    ----------
    image_bytes : bytes
        Raw image data (JPEG, PNG, WEBP).
    mime_type : str
        MIME type — used only for logging.
    save_annotated_to : str, optional
        If provided, save the annotated image (with bounding boxes) to this path.

    Returns
    -------
    dict with keys:
        success          bool
        model_used       str   — 'custom_yolo' | 'fallback_yolov8n' | 'none'
        is_trained_model bool  — True only if domain-specific weights were loaded
        detections       list  — per-detection dicts (bbox, confidence, class_name …)
        primary_part     str   — highest-confidence detected class
        all_parts        list  — all unique class names detected
        severity         str   — 'minor' | 'moderate' | 'severe'
        severity_score   float
        damage_coverage  float — fraction of image area covered by detections
        num_detections   int
        annotated_image_b64 str | None  — base64 JPEG of annotated image
        error            str  — only on failure
    """
    detector = _get_detector()

    if detector is None:
        return _error_result("Damage detector could not be loaded. Check server logs.")

    try:
        import cv2
        import numpy as np

        # Decode bytes → numpy BGR image
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return _error_result("Could not decode image. Ensure it is a valid JPEG/PNG.")

        # Run detection
        detections = detector.detect(img)

        # Severity estimation
        severity_info = detector.estimate_severity(detections, img.shape)

        # Annotated image (optional but useful for dashboard display)
        annotated_b64 = None
        annotated_img = detector.draw_detections(img, detections)

        if save_annotated_to:
            Path(save_annotated_to).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(save_annotated_to, annotated_img)
            logger.info("Annotated image saved to: %s", save_annotated_to)

        # Always encode annotated image as base64 for Django to serve
        try:
            _, buf = cv2.imencode(".jpg", annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            annotated_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        except Exception:
            pass

        # Primary damaged part (highest confidence)
        primary_part = detections[0]["class_name"] if detections else "unknown"
        all_parts = list(dict.fromkeys(d["class_name"] for d in detections))

        return {
            "success":              True,
            "model_used":           "custom_yolo" if detector.is_trained else "fallback_yolov8n",
            "is_trained_model":     detector.is_trained,
            "detections":           detections,
            "primary_part":         primary_part,
            "all_parts":            all_parts,
            "severity":             severity_info["severity"],
            "severity_score":       severity_info["severity_score"],
            "damage_coverage":      severity_info["damage_coverage"],
            "num_detections":       severity_info["num_detections"],
            "annotated_image_b64":  annotated_b64,
        }

    except Exception as exc:
        logger.error("Detection error: %s", exc, exc_info=True)
        return _error_result(f"Detection failed: {exc}")


def _error_result(message: str) -> dict:
    return {
        "success":              False,
        "model_used":           "none",
        "is_trained_model":     False,
        "detections":           [],
        "primary_part":         "unknown",
        "all_parts":            [],
        "severity":             "unknown",
        "severity_score":       0.0,
        "damage_coverage":      0.0,
        "num_detections":       0,
        "annotated_image_b64":  None,
        "error":                message,
    }

