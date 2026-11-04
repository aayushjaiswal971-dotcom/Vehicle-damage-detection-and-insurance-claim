# Dataset Setup Guide — Vehicle Damage Detection

This guide documents the dataset acquisition, annotation formats, class definitions, and directory structure used for training and evaluating the vehicle damage detection models.

---

## 1. Benchmark Dataset: CarDD (Car Damage Detection)

Our production vehicle damage detection model is trained on the **CarDD (Car Damage Detection)** benchmark dataset.

- **Benchmark Source:** [CarDD Research Consortium](https://cardd-ustc.github.io)
- **Total Images:** 4,000+ high-resolution vehicle collision and damage photos
- **Instances:** 9,000+ verified bounding boxes and instance segmentation polygon masks
- **Annotation Format:** YOLOv8 PyTorch format (`<class_id> <x_center> <y_center> <width> <height>`) and COCO JSON polygon masks

### Supported Classes in CarDD

| Class ID | Class Name | Target Category Mapping | Description |
|---|---|---|---|
| 0 | `dent` | Dent / Door / Bumper / Fender deformation | Metal or plastic panel depression |
| 1 | `scratch` | Scratch / Paint abrasion | Surface finish paint scrape |
| 2 | `crack` | Crack | Structural crack in fiberglass, bumper, or panel |
| 3 | `glass_shatter` | Broken windshield / Window damage | Shattered or chipped automotive safety glass |
| 4 | `lamp_broken` | Headlight / Taillight damage | Cracked or smashed optical lighting assembly |
| 5 | `tire_flat` | Flat tire / Wheel damage | Punctured or deflated wheel / rim damage |

### Note on Component Localization Classes

Target categories such as *Bumper damage*, *Door damage*, *Hood damage*, and *Fender damage* are localized physical regions where the primary damage types (`dent`, `scratch`, `crack`, `lamp_broken`) occur. In our pipeline:
1. The **YOLOv8 deep learning model** localizes the exact damage boundaries, surface area ratio, and visual damage mode.
2. The **Gemini reasoning layer** contextualizes the detection coordinates on the vehicle topology to identify specific components (e.g. front passenger door vs. rear quarter panel).
3. If component-only bounding boxes are required as distinct model classes, the **Car Parts dataset** (998 images annotating bumper, door, fender, hood, roof) can be merged via hierarchical multi-head detection.

---

## 2. Automated Dataset Download

We provide an automated setup utility: [`models/dataset_setup.py`](models/dataset_setup.py).

### Method A: Roboflow Universe (Recommended)

1. Sign in to [Roboflow](https://app.roboflow.com) (free 30-second sign-in using Google).
2. Go to **Settings** -> **Roboflow API** and copy your **Private API Key**.
3. Run:
   ```bash
   python models/dataset_setup.py --api-key YOUR_ROBOFLOW_API_KEY
   ```

### Method B: Hugging Face Hub (CarDD YOLOv8 Dataset & Weights)

To directly fetch the verified CarDD dataset or trained weights:
```bash
# Automated via our download script or directly:
python -c "
import urllib.request, os
os.makedirs('models/weights', exist_ok=True)
urllib.request.urlretrieve('https://huggingface.co/abdullahg7/cardd-yolov8s/resolve/main/v2.0/best.pt', 'models/weights/best.pt')
print('CarDD YOLOv8s weights downloaded successfully!')
"
```

---

## 3. Directory Layout

Once downloaded, the dataset conforms to standard YOLO conventions:

```
models/dataset/
├── data.yaml              # Dataset configuration pointing to splits
├── train/
│   ├── images/            # Training vehicle images (JPG/PNG)
│   └── labels/            # Bounding box labels (YOLO format .txt)
├── valid/
│   ├── images/            # Validation images
│   └── labels/            # Validation labels
└── test/
    ├── images/            # Unseen held-out test split for genuine evaluation
    └── labels/            # Ground truth annotations for test split
```

`data.yaml` configuration:
```yaml
path: models/dataset
train: train/images
val: valid/images
test: test/images

nc: 6
names: ['dent', 'scratch', 'crack', 'glass_shatter', 'lamp_broken', 'tire_flat']
```

