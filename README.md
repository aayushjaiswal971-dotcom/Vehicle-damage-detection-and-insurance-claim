# ClaimSense AI — Vehicle Damage Detection & Insurance Claim Platform

An AI-powered vehicle damage assessment and insurance claim estimation platform that pairs a **custom-trained YOLOv8 deep learning model** with **Google Gemini AI** for multimodal damage explanation and claim reporting.

---

## 🚀 Key Capabilities

- **Custom YOLOv8 Deep Learning Model:** Real-time damage detection (`dent`, `scratch`, `crack`, `glass_shatter`, `lamp_broken`, `tire_flat`) trained on the CarDD vehicle damage benchmark.
- **Bounding Box & Mask Visualizer:** Visual bounding boxes with class confidence chips drawn dynamically on the dashboard.
- **Damage Severity Assessment:** Evaluates damage surface coverage, count, and structural risk (`minor`, `moderate`, `severe`).
- **Insurance Claim Breakdown & Benchmarking:** Itemized cost calculation covering parts, labor hours, paint respray, consumables, and 18% GST with industry benchmark comparisons.
- **Google Gemini Multimodal Explanation Layer:** Structured damage analysis, claim narratives, repair recommendations, and multi-turn conversational AI consultant with multi-key failover rotation.
- **Full-Stack Django Architecture:** Django 4.2+ backend with email & Google OAuth login, async-style polling upload, SQLite/PostgreSQL support, and S3 media storage.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    User["Vehicle Image (File / Live Camera)"] --> Upload["Django Upload API (/upload/)"]
    Upload --> Signal["post_save Signal Pipeline (signals.py)"]
    Signal --> YOLO["Custom YOLOv8 Deep Learning Model (best.pt)"]
    YOLO --> Boxes["Bounding Boxes, Classes & Confidences"]
    Boxes --> Severity["Severity & Coverage Analysis"]
    Boxes --> Cost["Insurance Cost Breakdown Engine"]
    Boxes & Severity & Cost --> Gemini["Gemini AI Multimodal Consultant"]
    Gemini --> Report["Damage Narrative & Repair Recommendation"]
    Report & Boxes --> DB[("Django Database (DamageInsight + ClaimEstimate)")]
    DB --> Dashboard["Interactive Dashboard & Claim Estimator"]
```

---

## 📁 Project Directory Structure

```
.
├── manage.py                          # Django management entry point
├── django_app/                        # Django configuration & settings
│   ├── settings.py                    # Multi-key Gemini, DB, S3, Cache
│   └── urls.py                        # Root URL routing
├── core/                              # Core Django Application
│   ├── models.py                      # User, VehicleImage, DamageInsight, ClaimEstimate
│   ├── views.py                       # Dashboard, Upload, Result polling, Estimator, Chat
│   ├── signals.py                     # Post-save trigger: YOLO -> Gemini pipeline
│   ├── forms.py                       # Image upload form
│   └── services/
│       ├── detector_service.py        # Django bridge to custom YOLOv8 model
│       ├── gemini_client.py           # Multi-key failover manager with cooldown rotation
│       ├── gemini_service.py          # Claim breakdown calculations
│       └── gemini_report_service.py   # Gemini report generator from YOLO detections
├── models/                            # Custom Deep Learning Modules
│   ├── weights/                       # Model checkpoints
│   │   └── best.pt                    # Custom trained YOLOv8s weights (CarDD benchmark)
│   ├── evaluation/                    # Real evaluation metrics & curves
│   │   ├── metrics.json               # Official test set benchmark metrics
│   │   ├── confusion_matrix.png       # Normalized confusion matrix
│   │   ├── precision_recall_curve.png # Precision-recall curves
│   │   └── f1_curve.png               # F1 confidence curve
│   ├── inference.py                   # Singleton YOLO damage detector & visualizer
│   ├── dataset_setup.py               # Dataset acquisition utility (Roboflow / Hugging Face)
│   ├── train.py                       # YOLOv8s training script
│   ├── train_severity.py              # LightGBM severity classifier
│   └── evaluate.py                    # Metric calculation script
├── templates/                         # HTML UI Templates
│   ├── dashboard.html                 # Vehicle image upload, bounding boxes & results
│   ├── claim_estimator.html           # ROI benchmark & interactive repair calculator
│   ├── login.html                     # Auth login (Email / Google OAuth)
│   └── base.html                      # Layout shell & AI Assistant chat drawer
├── static/                            # CSS stylesheets & uploaded media
├── test_system.py                     # 7-step end-to-end integration test suite
├── DATASET_SETUP.md                   # Complete dataset guide
├── MODEL_TRAINING.md                  # Model training and fine-tuning instructions
├── MODEL_EVALUATION.md                # Authentic model evaluation metrics
└── requirements.txt                   # Project Python dependencies
```

---

## ⚡ Quickstart Guide

### 1. Prerequisites & Environment Setup

Clone and install dependencies in your virtual environment:

```bash
git clone https://github.com/aayushjaiswal971-dotcom/Vehicle-damage-detection-and-insurance-claim.git
cd Vehicle-damage-detection-and-insurance-claim

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

A `.env` file should be present in the project root:
```env
SECRET_KEY=django-insecure-vehicle-damage-dev-key-!#2026-local
DEBUG=True
ALLOWED_HOSTS=localhost,127.0.0.1,*

# Google Gemini API Keys (Automatic 3-Key Failover Rotation)
GEMINI_API_KEY_1=your_gemini_api_key_1
GEMINI_API_KEY_2=your_gemini_api_key_2
GEMINI_API_KEY_3=your_gemini_api_key_3
```

### 3. Verify System Health

Run the complete 7-step test suite:
```bash
python test_system.py
```
Expected output:
```
=================================================================
  TEST SUMMARY
=================================================================
  Environment & Torch             : PASSED [OK]
  YOLOv8 Model & Weights          : PASSED [OK]
  Severity Module                 : PASSED [OK]
  Insurance Cost Module           : PASSED [OK]
  Gemini Failover Setup           : PASSED [OK]
  Django ORM Stack                : PASSED [OK]
  Detector Service Integration    : PASSED [OK]
=================================================================
  ALL TESTS PASSED! System is fully functional and ready.
```

### 4. Run the Application

Apply migrations and launch the development server:

```bash
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Open your browser to:
[http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## 🎯 Model Benchmark Summary

| Metric | Bounding Box Detection | Instance Mask Segmentation |
|---|---|---|
| **mAP@50** | **75.84%** | **75.90%** |
| **mAP@50-95** | **58.93%** | **57.00%** |
| **Precision** | **76.84%** | **77.40%** |
| **Recall** | **68.27%** | **68.70%** |
| **Inference Latency** | **7.7 ms** (RTX 3050 GPU) | ~60 ms |

Detailed documentation:
- [DATASET_SETUP.md](DATASET_SETUP.md) — Dataset classes, preparation, and download
- [MODEL_TRAINING.md](MODEL_TRAINING.md) — GPU acceleration, training hyperparameters, and commands
- [MODEL_EVALUATION.md](MODEL_EVALUATION.md) — Full per-class curves and baseline comparisons
