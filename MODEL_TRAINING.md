# Custom Model Training Guide — Vehicle Damage Detection

This document provides complete instructions for fine-tuning and retraining the custom YOLOv8 deep learning model, severity classification model, and insurance cost engine.

---

## 1. Hardware Requirements & GPU Acceleration

- **Target Architecture:** YOLOv8s (Small) or YOLO11s
- **Recommended GPU:** NVIDIA GeForce RTX 3050 (6GB VRAM) or higher
- **Batch Size:** `8` (recommended for 6GB VRAM to avoid CUDA OOM)
- **Input Resolution:** `640 x 640`

### CUDA PyTorch Setup for Windows

If running on Windows with an RTX GPU:
```cmd
# Run our automated batch installer
install_cuda_torch.bat

# Or run via pip:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --force-reinstall
```
Verify GPU availability:
```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

---

## 2. Training the YOLOv8 Damage Detection Model

The training script [`models/train.py`](models/train.py) implements the full fine-tuning workflow:
- Pre-trained backbone initialization (COCO weights)
- Mosaic, MixUp, and Albumentations augmentations
- AdamW optimizer with cosine learning rate scheduling
- Early stopping with patience = 20 epochs
- Automatic checkpointing to `runs/detect/vehicle_damage_v1/weights/best.pt`

### Command:

```bash
# Standard training (80 epochs, ~30-40 min on RTX 3050):
python models/train.py --epochs 80 --batch 8

# Resume interrupted training from last checkpoint:
python models/train.py --resume
```

### Key Training Hyperparameters:

| Parameter | Value | Description |
|---|---|---|
| `model` | `yolov8s.pt` | Small variant (22.5M params), high accuracy/speed balance |
| `epochs` | `80` | Sufficient for convergence on vehicle damage features |
| `imgsz` | `640` | Standard YOLO resolution |
| `batch` | `8` | Tailored for 6GB VRAM |
| `optimizer` | `AdamW` | Robust weight decay handling |
| `lr0` | `0.001` | Initial learning rate |
| `patience` | `20` | Early stopping rounds |
| `mosaic` | `1.0` | 4-image mosaic augmentation for scale invariance |

Upon completion, `models/train.py` automatically copies the top checkpoint to:
`models/weights/best.pt`

---

## 3. Training the Severity Classification Pipeline

Unlike legacy implementations that trained on synthetic random arrays, [`models/train_severity.py`](models/train_severity.py) extracts **12 genuine computer vision features** from real YOLO inference across the vehicle dataset:

1. `total_bbox_area` (cumulative damaged surface area)
2. `max_bbox_area` (largest individual damage patch)
3. `num_detections` (damage count)
4. `avg_confidence` (detector certainty)
5. `max_confidence` (peak detector certainty)
6. `damage_coverage` (damage area / total vehicle projection area)
7. `weighted_severity_score` (sum of confidence x structural weights)
8. `num_unique_classes` (multi-modal damage indicator)
9. `has_structural_damage` (flags safety risks: windshield shatter, frame cracks)
10. `max_class_weight` (highest severity damage detected)
11. `avg_bbox_width_ratio` (spatial horizontal spread)
12. `avg_bbox_height_ratio` (spatial vertical spread)

### Command:

```bash
python models/train_severity.py
```

Output:
`models/weights/severity_lgb.pkl`

---

## 4. Standalone Inference Test

Verify your trained model weights without running the web server:

```bash
python models/inference.py --image path/to/vehicle.jpg --save-viz
```

This prints:
- Detected damage classes
- Bounding box coordinates `[x1, y1, x2, y2]`
- Detection confidence percentages
- Calculated damage severity (`minor`, `moderate`, `severe`)
- Saves the annotated image with drawn bounding boxes

