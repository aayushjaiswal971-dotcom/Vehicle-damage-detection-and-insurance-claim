"""
test_system.py — Comprehensive End-to-End System Test Suite
============================================================

Tests:
  1. Dependencies & GPU/Torch runtime
  2. Custom YOLOv8 Vehicle Damage Detection Model (weights, classes, inference)
  3. Severity Classification & Damage Coverage Computation
  4. Insurance Claim Repair Cost Estimation (breakdown, itemized calculation)
  5. Multi-Key Gemini API Service & Failover configuration
  6. Django ORM, Database Models, and App Integrity
  7. End-to-End Image Processing Pipeline

Usage:
    python test_system.py
"""

import os
import sys
from pathlib import Path

# Setup Django environment
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "django_app.settings")
try:
    import django
    django.setup()
    django_ready = True
except Exception as e:
    django_ready = False
    django_err = e

def test_environment():
    print("\n[1/7] Testing Environment & Runtime...")
    import torch
    print(f"  PyTorch Version: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_avail}")
    if cuda_avail:
        print(f"  GPU Device: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  VRAM: {mem_gb:.2f} GB")
    else:
        print("  Running on CPU (GPU acceleration ready once CUDA PyTorch wheel is configured)")
    return True

def test_yolo_model():
    print("\n[2/7] Testing Custom YOLOv8 Vehicle Damage Model...")
    weights_path = Path("models/weights/best.pt")
    if not weights_path.exists():
        print(f"  FAILED: Model weights not found at {weights_path}")
        return False
    
    print(f"  Weights file present: {weights_path} ({weights_path.stat().st_size / (1024*1024):.1f} MB)")
    
    from models.inference import DamageDetector
    detector = DamageDetector(weights_path)
    print(f"  Model Loaded: {detector.model is not None}")
    print(f"  Is Trained Domain Model: {detector.is_trained}")
    print(f"  Classes ({len(detector.class_names)}): {detector.class_names}")
    
    # Test on existing sample image
    sample_img = "static/uploads/1_20260924_234803_auto-accident-attorneys-damaged-car-11562983054hssgmz4sqv.png"
    if os.path.exists(sample_img):
        img, detections = detector.detect_from_path(sample_img)
        print(f"  Inference Test: Detected {len(detections)} damage region(s)")
        for i, det in enumerate(detections):
            print(f"    Region {i+1}: {det['class_name']} (conf: {det['confidence']*100:.1f}%, bbox: {det['bbox']})")
        return len(detections) > 0
    else:
        print("  Sample image not found, skipping inference test")
        return True

def test_severity_module():
    print("\n[3/7] Testing Damage Severity Estimation...")
    from models.inference import DamageDetector
    detector = DamageDetector()
    
    sample_detections = [
        {"bbox": [10, 20, 100, 150], "confidence": 0.85, "class_name": "dent", "area": 11700},
        {"bbox": [200, 300, 250, 350], "confidence": 0.72, "class_name": "scratch", "area": 2500}
    ]
    img_shape = (720, 1280, 3)
    sev = detector.estimate_severity(sample_detections, img_shape)
    
    print(f"  Severity: {sev['severity']}")
    print(f"  Severity Score: {sev['severity_score']}")
    print(f"  Damage Coverage: {sev['damage_coverage']*100:.2f}%")
    print(f"  Primary Damage: {sev['primary_damage']}")
    return sev['severity'] in ['minor', 'moderate', 'severe']

def test_cost_module():
    print("\n[4/7] Testing Insurance Cost Estimation...")
    from core.services.gemini_service import estimate_claim_breakdown
    
    breakdown = estimate_claim_breakdown(
        vehicle_type="sedan",
        damaged_part="bumper",
        damage_type="dent",
        severity="moderate",
        part_source="oem",
        region_tier="tier1"
    )
    
    print(f"  Total Estimated: INR {breakdown['total_estimated']:,}")
    print(f"  Range: INR {breakdown['min_estimated']:,} - {breakdown['max_estimated']:,}")
    print(f"  Parts Cost: INR {breakdown['parts_cost']:,}")
    print(f"  Labor Cost ({breakdown['labor_hours']} hrs @ INR {breakdown['hourly_rate']}/hr): INR {breakdown['labor_cost']:,}")
    print(f"  Paint Cost: INR {breakdown['paint_cost']:,}")
    print(f"  Taxes (GST 18%): INR {breakdown['taxes']:,}")
    print(f"  Market Benchmark Comparison: {breakdown['diff_pct']}% vs Market Average (Within benchmark: {breakdown['is_within_benchmark']})")
    return breakdown['total_estimated'] > 0

def test_gemini_integration():
    print("\n[5/7] Testing Gemini Client & Multi-Key Failover...")
    from core.services.gemini_client import gemini_client
    
    configured_keys = gemini_client.configured_keys
    print(f"  Configured Gemini Keys: {len(configured_keys)}")
    for idx, _ in configured_keys:
        avail = gemini_client.is_key_available(idx)
        print(f"    Key #{idx}: {'ACTIVE' if avail else 'COOLDOWN'}")
    
    if not configured_keys:
        print("  WARNING: No Gemini API keys configured in .env")
        return False
    return True

def test_django_stack():
    print("\n[6/7] Testing Django Models & Database...")
    if not django_ready:
        print(f"  FAILED: Django initialization error: {django_err}")
        return False
    
    from core.models import User, VehicleImage, DamageInsight, ClaimEstimate
    user_count = User.objects.count()
    img_count = VehicleImage.objects.count()
    print(f"  Users in DB: {user_count}")
    print(f"  Vehicle Images in DB: {img_count}")
    print(f"  Damage Insights in DB: {DamageInsight.objects.count()}")
    print(f"  Claim Estimates in DB: {ClaimEstimate.objects.count()}")
    return True

def test_detector_service():
    print("\n[7/7] Testing Detector Service Layer...")
    from core.services.detector_service import detect_vehicle_damage
    
    sample_img = "static/uploads/1_20260924_234803_auto-accident-attorneys-damaged-car-11562983054hssgmz4sqv.png"
    if os.path.exists(sample_img):
        with open(sample_img, "rb") as f:
            img_bytes = f.read()
        res = detect_vehicle_damage(img_bytes, mime_type="image/png")
        print(f"  Service Result Success: {res['success']}")
        print(f"  Model Used: {res['model_used']} (is_trained: {res['is_trained_model']})")
        print(f"  Primary Part: {res['primary_part']}")
        print(f"  Severity: {res['severity']}")
        print(f"  Detections Count: {res['num_detections']}")
        print(f"  Annotated Image B64 Generated: {bool(res['annotated_image_b64'])}")
        return res['success'] and res['num_detections'] > 0
    else:
        print("  Sample image not found, skipping service detection test")
        return True

def main():
    print("=" * 65)
    print("  CLAIM-SENSE AI — END-TO-END SYSTEM TEST SUITE")
    print("=" * 65)
    
    results = [
        ("Environment & Torch", test_environment()),
        ("YOLOv8 Model & Weights", test_yolo_model()),
        ("Severity Module", test_severity_module()),
        ("Insurance Cost Module", test_cost_module()),
        ("Gemini Failover Setup", test_gemini_integration()),
        ("Django ORM Stack", test_django_stack()),
        ("Detector Service Integration", test_detector_service()),
    ]
    
    print("\n" + "=" * 65)
    print("  TEST SUMMARY")
    print("=" * 65)
    all_passed = True
    for name, passed in results:
        status = "PASSED [OK]" if passed else "FAILED [X]"
        print(f"  {name:<32}: {status}")
        if not passed:
            all_passed = False
    print("=" * 65)
    
    if all_passed:
        print("  ALL TESTS PASSED! System is fully functional and ready.")
        return 0
    else:
        print("  Some tests had warnings or failed. Review output above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
