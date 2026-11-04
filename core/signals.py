"""
core/signals.py

Two signal handlers:
1. allauth social_account_updated / social_account_added
   → Populate User.google_uid, User.name, User.avatar_url from the Google profile.

2. post_save on VehicleImage (status=PENDING)
   → PIPELINE:
       a) Custom YOLOv8 model detects damage regions (bboxes, classes, confidence)
       b) Severity & damage coverage computed from detections
       c) Gemini receives structured detection result → generates damage report
       d) Results saved to DamageInsight + ClaimEstimate

   If custom model weights not yet trained, falls back to Gemini-only analysis
   and clearly marks the result as 'gemini_only'.
"""

import logging
from decimal import Decimal

from django.db.models.signals import post_save
from django.dispatch import receiver

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Google OAuth profile sync
# ──────────────────────────────────────────────────────────────────────────────

def _populate_user_from_google(sociallogin, **kwargs):
    """
    Called after allauth creates or updates a social account.
    Copies name, avatar_url, google_uid from the Google profile to User.
    """
    user = sociallogin.user
    account = sociallogin.account  # SocialAccount instance

    extra = account.extra_data or {}
    changed = False

    if not user.google_uid and account.uid:
        user.google_uid = account.uid
        changed = True

    google_name = extra.get("name") or extra.get("given_name", "")
    if google_name and not user.name:
        user.name = google_name
        changed = True

    picture = extra.get("picture", "")
    if picture and not user.avatar_url:
        user.avatar_url = picture
        changed = True

    if changed:
        user.save(update_fields=["google_uid", "name", "avatar_url"])
        logger.info("Updated Google profile fields for user %s", user.email)


def connect_allauth_signals():
    """
    Connect to allauth signals.  Called from AppConfig.ready() so that allauth
    has already registered its own signals by the time we hook in.
    """
    try:
        from allauth.socialaccount.signals import (
            social_account_added,
            social_account_updated,
        )

        social_account_added.connect(_populate_user_from_google)
        social_account_updated.connect(_populate_user_from_google)
        logger.debug("allauth Google profile signals connected.")
    except ImportError:
        logger.warning("allauth not installed — Google profile sync signal not connected.")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Post-save → Custom YOLO + Gemini analysis pipeline
# ──────────────────────────────────────────────────────────────────────────────

@receiver(post_save, sender="core.VehicleImage")
def trigger_analysis_pipeline(sender, instance, created, **kwargs):
    """
    After a new VehicleImage is saved with status=PENDING, run the full pipeline:

    Step 1: Custom YOLOv8 model → bounding boxes, classes, confidence scores
    Step 2: Gemini → damage report, repair recommendations, claim narrative
    Step 3: Save DamageInsight + ClaimEstimate

    If custom model is unavailable → fall back to Gemini-only analysis.
    """
    if not created:
        return
    if instance.status != "pending":
        return

    # Import here to avoid circular imports at module load time
    from core.models import ClaimEstimate, DamageInsight, VehicleImage

    logger.info("Starting analysis pipeline for VehicleImage #%s", instance.pk)
    VehicleImage.objects.filter(pk=instance.pk).update(status="analyzing")

    # ── Read image bytes ───────────────────────────────────────────────────────
    try:
        image_file = instance.image
        image_file.open("rb")
        image_bytes = image_file.read()
        image_file.close()

        name = instance.image.name.lower()
        if name.endswith(".png"):
            mime = "image/png"
        elif name.endswith(".webp"):
            mime = "image/webp"
        else:
            mime = "image/jpeg"

    except Exception as exc:
        logger.error("Cannot read image for VehicleImage #%s: %s", instance.pk, exc)
        VehicleImage.objects.filter(pk=instance.pk).update(status="failed")
        return

    # ── Step 1: Custom YOLO Detection ─────────────────────────────────────────
    detection_result = None
    use_custom_model = True

    try:
        from core.services.detector_service import detect_vehicle_damage

        detection_result = detect_vehicle_damage(
            image_bytes=image_bytes,
            mime_type=mime,
        )

        if not detection_result.get("success"):
            logger.warning(
                "YOLO detection failed for VehicleImage #%s: %s — falling back to Gemini-only",
                instance.pk,
                detection_result.get("error"),
            )
            use_custom_model = False
            detection_result = None

    except Exception as exc:
        logger.error(
            "YOLO detector error for VehicleImage #%s: %s — falling back to Gemini-only",
            instance.pk, exc
        )
        use_custom_model = False
        detection_result = None

    # ── Step 2a: Gemini report from YOLO results ───────────────────────────────
    if use_custom_model and detection_result:
        try:
            from core.services.gemini_report_service import generate_damage_report
            from core.services.gemini_service import estimate_claim_breakdown

            report = generate_damage_report(
                detection_result=detection_result,
                image_bytes=image_bytes,
                vehicle_info={},
            )

            # Map severity: model uses 'severe', DamageInsight uses 'major'
            severity_raw = detection_result.get("severity", "unknown")
            severity_map = {"minor": "minor", "moderate": "moderate", "severe": "major", "none": "minor"}
            severity = severity_map.get(severity_raw, "unknown")

            primary_part = detection_result.get("primary_part", "unknown")
            # Infer damage type from primary detection class
            damage_type = _infer_damage_type(primary_part)

            # Confidence: mean of top-3 detections (or 0 if none)
            dets = detection_result.get("detections", [])
            confidence = round(
                sum(d["confidence"] for d in dets[:3]) / max(len(dets[:3]), 1), 4
            ) if dets else 0.0

            notes = report.get("damage_summary", "")

            # Build raw_response to store in DamageInsight.raw_gemini_response
            raw_response = {
                "source":              "custom_yolo + gemini",
                "is_trained_model":    detection_result.get("is_trained_model", False),
                "detections":          dets,
                "num_detections":      detection_result.get("num_detections", 0),
                "damage_coverage":     detection_result.get("damage_coverage", 0.0),
                "all_parts":           detection_result.get("all_parts", []),
                "severity_score":      detection_result.get("severity_score", 0.0),
                "repair_recommendation": report.get("repair_recommendation", ""),
                "component_analysis":  report.get("component_analysis", ""),
                "severity_explanation": report.get("severity_explanation", ""),
                "claim_notes":         report.get("claim_notes", ""),
                "urgency":             report.get("urgency", "routine"),
                "estimated_repair_time": report.get("estimated_repair_time", ""),
                "annotated_image_b64": detection_result.get("annotated_image_b64"),
            }

            # Cost estimation
            cost_breakdown = estimate_claim_breakdown(
                damaged_part=primary_part.replace("_damage", "").replace("_", " "),
                damage_type=damage_type,
                severity=severity,
            )
            cost_midpoint = Decimal(str(
                (cost_breakdown["min_estimated"] + cost_breakdown["max_estimated"]) // 2
            ))
            cost_notes = (
                f"Estimated range: ₹{cost_breakdown['min_estimated']:,} – "
                f"₹{cost_breakdown['max_estimated']:,}. "
                f"Detected {detection_result.get('num_detections', 0)} damage region(s). "
                f"Damage coverage: {detection_result.get('damage_coverage', 0):.1%}. "
                f"Model: {'trained custom YOLO' if detection_result.get('is_trained_model') else 'generic fallback'}."
            )

            # ── Save results ───────────────────────────────────────────────────
            insight = DamageInsight.objects.create(
                vehicle_image     = instance,
                detected_part     = primary_part,
                damage_type       = damage_type,
                severity          = severity,
                confidence        = confidence,
                notes             = notes,
                raw_gemini_response = raw_response,
            )
            ClaimEstimate.objects.create(
                damage_insight      = insight,
                estimated_cost      = cost_midpoint,
                currency            = "INR",
                calculation_notes   = cost_notes,
            )
            VehicleImage.objects.filter(pk=instance.pk).update(status="analyzed")

            logger.info(
                "Pipeline complete for VehicleImage #%s: %s / %s / %s  (%d detections, YOLO model: %s)",
                instance.pk,
                primary_part,
                damage_type,
                severity,
                len(dets),
                "trained" if detection_result.get("is_trained_model") else "fallback",
            )
            return

        except Exception as exc:
            logger.error(
                "Report generation failed for VehicleImage #%s: %s — trying Gemini-only",
                instance.pk, exc, exc_info=True
            )
            # Fall through to Gemini-only path

    # ── Step 2b: Gemini-only fallback (no custom YOLO result) ─────────────────
    logger.info("Running Gemini-only analysis for VehicleImage #%s", instance.pk)

    try:
        from core.services.gemini_service import analyze_vehicle_image, estimate_claim_breakdown

        result = analyze_vehicle_image(image_bytes=image_bytes, mime_type=mime)

    except Exception as exc:
        logger.error("Could not import Gemini service for VehicleImage #%s: %s", instance.pk, exc)
        VehicleImage.objects.filter(pk=instance.pk).update(status="failed")
        return

    if not result["success"]:
        logger.error(
            "Gemini analysis failed for VehicleImage #%s: %s",
            instance.pk, result.get("error"),
        )
        VehicleImage.objects.filter(pk=instance.pk).update(status="failed")
        return

    # Save DamageInsight (Gemini-only)
    raw_response_gemini = result["raw_response"]
    raw_response_gemini["source"] = "gemini_only (custom model not available)"

    insight = DamageInsight.objects.create(
        vehicle_image       = instance,
        detected_part       = result["part"],
        damage_type         = result["damage_type"],
        severity            = result["severity"],
        confidence          = result["confidence"],
        notes               = result["notes"],
        raw_gemini_response = raw_response_gemini,
    )

    low  = result["estimated_cost_low"]
    high = result["estimated_cost_high"]
    midpoint = Decimal(str((low + high) // 2))

    ClaimEstimate.objects.create(
        damage_insight    = insight,
        estimated_cost    = midpoint,
        currency          = "INR",
        calculation_notes = (
            f"Gemini-only estimate: ₹{low:,} – ₹{high:,}. "
            f"Custom YOLO model was not available for this analysis."
        ),
    )
    VehicleImage.objects.filter(pk=instance.pk).update(status="analyzed")
    logger.info(
        "Gemini-only analysis complete for VehicleImage #%s: %s / %s / %s",
        instance.pk, result["part"], result["damage_type"], result["severity"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _infer_damage_type(class_name: str) -> str:
    """
    Map YOLO class name → a canonical damage_type for DamageInsight.
    The YOLO class already IS the damage type in our dataset.
    """
    name = class_name.lower().strip()
    mapping = {
        "scratch":            "scratch",
        "dent":               "dent",
        "crack":              "crack",
        "broken_windshield":  "shatter",
        "bumper_damage":      "deformation",
        "headlight_damage":   "crack",
        "door_damage":        "dent",
        "hood_damage":        "deformation",
        "fender_damage":      "deformation",
        "other_damage":       "unknown",
        # COCO fallback
        "car":                "unknown",
    }
    return mapping.get(name, "unknown")
