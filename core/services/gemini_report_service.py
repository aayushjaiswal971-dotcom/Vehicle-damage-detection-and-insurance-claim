"""
core/services/gemini_report_service.py

Gemini Explanation Layer — takes YOLO detection results and generates
natural-language damage reports, insurance summaries, and repair recommendations.

The custom YOLO model detects damage.
Gemini explains and narrates what was detected.
Gemini does NOT independently detect damage — it only receives structured data.

Usage:
    from core.services.gemini_report_service import generate_damage_report
    report = generate_damage_report(
        detection_result=yolo_result_dict,
        image_bytes=raw_bytes,
        vehicle_info={'make': 'Honda', 'model': 'City', 'year': 2019}
    )
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Report generation prompt ──────────────────────────────────────────────────

def _build_report_prompt(detection_result: dict, vehicle_info: dict) -> str:
    """
    Build a structured prompt for Gemini that describes what the YOLO model found.
    Gemini's job is to write a clear, professional damage report — not to detect damage.
    """
    detections = detection_result.get("detections", [])
    severity = detection_result.get("severity", "unknown")
    coverage = detection_result.get("damage_coverage", 0.0)
    parts = detection_result.get("all_parts", [])
    num_det = detection_result.get("num_detections", 0)
    is_trained = detection_result.get("is_trained_model", False)

    make  = vehicle_info.get("make", "Unknown")
    model = vehicle_info.get("model", "Unknown")
    year  = vehicle_info.get("year", "Unknown")

    # Format detections for the prompt
    det_summary = []
    for d in detections[:10]:   # cap at 10 to stay within token budget
        det_summary.append(
            f"  - {d['class_name'].replace('_', ' ').title()} "
            f"(confidence: {d['confidence']:.0%}, "
            f"coverage: {d['area_ratio']:.1%} of image)"
        )

    detection_text = "\n".join(det_summary) if det_summary else "  - No damage detected"

    model_note = (
        "These detections were made by a TRAINED vehicle damage detection model (YOLOv8)."
        if is_trained else
        "NOTE: The custom damage model is not yet trained. These detections are from a generic "
        "object detector and may not accurately represent damage. Treat with caution."
    )

    return f"""You are an expert vehicle damage assessment consultant writing a professional insurance claim report.

A computer vision model has already analyzed the vehicle image and detected the following damage.
Your job is to write a clear, professional report based on these findings — NOT to re-analyse the image.

---
VEHICLE INFORMATION:
  Make/Model: {make} {model}
  Year: {year}

DETECTION RESULTS (from AI damage detection model):
  Severity: {severity.upper()}
  Damage coverage: {coverage:.1%} of visible vehicle surface
  Number of damage regions detected: {num_det}
  Damaged components:
{detection_text}

MODEL NOTE: {model_note}
---

Write a JSON response with EXACTLY these fields (no extra keys, no markdown):
{{
  "damage_summary": "<2-3 sentence professional summary of the damage for an insurance adjuster>",
  "component_analysis": "<bullet-point breakdown of each damaged component and its condition>",
  "severity_explanation": "<explain why the damage is classified as {severity} in plain language>",
  "repair_recommendation": "<recommended repair approach: PDR, panel replacement, glass repair, etc.>",
  "claim_notes": "<additional notes relevant to filing an insurance claim — deductibles, surveyor inspection, NCB impact>",
  "urgency": "<one of: routine | important | urgent — how quickly repairs should be done for safety>",
  "estimated_repair_time": "<realistic repair time estimate e.g. '1-2 days' or '3-5 days'>"
}}

Keep language professional but accessible. Be specific about detected components.
If no damage was detected, state that clearly and recommend re-inspection.
Do NOT invent damage that was not listed above."""


def _build_cost_context_prompt(
    detection_result: dict,
    vehicle_type: str,
    part_source: str,
    region_tier: str,
) -> str:
    """Prompt for Gemini to provide cost explanation (supplementing rule-based estimate)."""
    parts = detection_result.get("all_parts", ["unknown"])
    severity = detection_result.get("severity", "moderate")

    return f"""A vehicle damage assessment system has estimated repair costs.
Provide a brief, factual explanation of repair cost factors in JSON:
{{
  "cost_factors": "<key factors affecting this repair cost: parts availability, labor, paint, etc.>",
  "cost_saving_tips": "<practical tips to reduce repair cost e.g. get multiple quotes, consider PDR>",
  "insurance_process": "<brief 2-step guide: what to do next for an insurance claim>"
}}

Damage detected: {', '.join(parts)}
Severity: {severity}
Vehicle category: {vehicle_type}
Parts source preference: {part_source}
Region: India, {region_tier} city

No markdown. Only valid JSON."""


# ─────────────────────────────────────────────────────────────────────────────
# Main report generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_damage_report(
    detection_result: dict,
    image_bytes: Optional[bytes] = None,
    vehicle_info: Optional[dict] = None,
) -> dict:
    """
    Generate a Gemini-powered damage report from YOLO detection results.

    Parameters
    ----------
    detection_result : dict
        Output from detector_service.detect_vehicle_damage()
    image_bytes : bytes, optional
        Raw image bytes — sent to Gemini for visual context only if available
    vehicle_info : dict, optional
        {'make': str, 'model': str, 'year': str/int}

    Returns
    -------
    dict:
        success            bool
        damage_summary     str
        component_analysis str
        severity_explanation str
        repair_recommendation str
        claim_notes        str
        urgency            str
        estimated_repair_time str
        error              str (only on failure)
    """
    from .gemini_client import gemini_client, GeminiError, GeminiServiceUnavailableError

    vehicle_info = vehicle_info or {}
    prompt = _build_report_prompt(detection_result, vehicle_info)

    try:
        if image_bytes:
            raw_text = gemini_client.generate_with_image(
                prompt=prompt,
                image_bytes=image_bytes,
                mime_type="image/jpeg",
                temperature=0.1,
                max_output_tokens=2048,
            )
        else:
            raw_text = gemini_client.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_output_tokens=2048,
            )

        parsed = _parse_json(raw_text)

        return {
            "success":                True,
            "damage_summary":         parsed.get("damage_summary", ""),
            "component_analysis":     parsed.get("component_analysis", ""),
            "severity_explanation":   parsed.get("severity_explanation", ""),
            "repair_recommendation":  parsed.get("repair_recommendation", ""),
            "claim_notes":            parsed.get("claim_notes", ""),
            "urgency":                parsed.get("urgency", "routine"),
            "estimated_repair_time":  parsed.get("estimated_repair_time", ""),
        }

    except GeminiServiceUnavailableError as exc:
        logger.warning("Gemini unavailable for report generation: %s", exc)
        return _fallback_report(detection_result)
    except Exception as exc:
        logger.error("Gemini report generation error: %s", exc, exc_info=True)
        return _fallback_report(detection_result)


def _fallback_report(detection_result: dict) -> dict:
    """
    Rule-based fallback report when Gemini is unavailable.
    Clearly labelled as estimated, not AI-generated.
    """
    parts = detection_result.get("all_parts", ["unknown"])
    severity = detection_result.get("severity", "unknown")
    num = detection_result.get("num_detections", 0)

    parts_str = ", ".join(p.replace("_", " ").title() for p in parts) or "Unknown"

    severity_map = {
        "minor":    "Cosmetic damage — repairable without structural work.",
        "moderate": "Structural damage requiring professional repair.",
        "severe":   "Significant structural damage. Immediate repair recommended.",
        "unknown":  "Severity could not be determined. Manual inspection required.",
    }

    return {
        "success":                True,
        "damage_summary":         (
            f"AI model detected {num} damage region(s) affecting: {parts_str}. "
            f"Overall severity: {severity.upper()}. "
            "(Gemini explanation unavailable — rule-based summary provided.)"
        ),
        "component_analysis":     f"Affected components: {parts_str}",
        "severity_explanation":   severity_map.get(severity, "Unknown severity."),
        "repair_recommendation":  (
            "Please take the vehicle to a certified body shop for a detailed estimate. "
            "For minor scratches or dents, Paintless Dent Repair (PDR) may be cost-effective."
        ),
        "claim_notes":            (
            "File your claim with photos and this AI assessment report. "
            "Your insurer will arrange a surveyor inspection."
        ),
        "urgency":                "important" if severity in ("moderate", "severe") else "routine",
        "estimated_repair_time":  "2-5 days (estimate — verify with repair shop)",
    }


def _parse_json(text: str) -> dict:
    import json, re

    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    # 1. Try direct JSON load
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2. Extract balanced or greedily matched {...}
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass

    # 3. If truncated before closing brace, attempt to close trailing strings/braces
    if "{" in cleaned:
        start_idx = cleaned.find("{")
        sub = cleaned[start_idx:].strip()
        sub = re.sub(r",\s*$", "", sub)
        if not sub.endswith("}"):
            if sub.count('"') % 2 == 1:
                sub += '"'
            sub = re.sub(r",\s*$", "", sub) + "\n}"
        try:
            return json.loads(sub)
        except Exception:
            pass

    # 4. Fallback: extract individual keys with regex
    res = {}
    for key in [
        "damage_summary",
        "component_analysis",
        "severity_explanation",
        "repair_recommendation",
        "claim_notes",
        "urgency",
        "estimated_repair_time",
    ]:
        m = re.search(rf'"{key}"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', cleaned)
        if m:
            res[key] = m.group(1).replace(r"\"", '"').replace(r"\n", "\n")
    if res:
        return res

    raise ValueError(f"No JSON in Gemini response: {text!r}")

