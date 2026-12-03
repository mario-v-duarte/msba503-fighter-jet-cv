import json
from pathlib import Path

def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }

def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }

cells = [
    md_cell("""# MSBA 503 Take-Home Assignment: Computer Vision Object Detection & Feature Extraction

**Dataset:** 12 public-domain U.S. military fighter jet images (4 carrier deck, 4 flight line including 2 edge-case stress tests, 4 in-flight formations) sourced from Wikimedia Commons.

**Part A (i) — Object Detection Benchmark:**
- **YOLO26 Nano (`yolo26n.pt`)**: One-stage, NMS-free detector prioritizing inference speed.
- **Faster R-CNN (`FasterRCNN_ResNet50_FPN`)**: Two-stage detector with a Region Proposal Network (RPN) prioritizing accuracy.
- **Optional 3rd Model (`INCLUDE_SSD`)**: Lightweight `SSDLite320-MobileNetV3` toggleable for 3-way comparison.

**Part A (ii) — Additional Feature Extraction:**
- **Non-DL (OpenCV + Pillow):** EXIF camera metadata, mean brightness, Laplacian sharpness variance, and Canny edge density.
- **Deep Learning (`yolo26n-seg.pt`):** Pixel-level instance segmentation measuring exact aircraft frame coverage (%)."""),

    code_cell("""# 1. Imports & Configuration
import time
from pathlib import Path
import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.models.detection as detection
import torchvision.transforms.functional as F
from PIL import ExifTags, Image
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.ssdlite import SSDLite320_MobileNet_V3_Large_Weights
from ultralytics import YOLO

# --- Experiment Settings ---
BASE_DIR = Path.cwd()
IMG_DIR = BASE_DIR / "data" / "raw_images"
MANIFEST_PATH = BASE_DIR / "data" / "image_manifest.csv"
OUT_DIR = BASE_DIR / "outputs"
ANNOT_DIR = OUT_DIR / "annotated"
ANNOT_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESHOLD = 0.50   # Standardized probability threshold across all detectors
DEVICE = "cpu"          # Standardized hardware backend for fair latency comparison
INCLUDE_SSD = False     # Flip to True to include SSDLite320-MobileNetV3 as a 3rd model

# Load image manifest
manifest_df = pd.read_csv(MANIFEST_PATH)
print(f"Loaded manifest with {len(manifest_df)} images from {IMG_DIR}")
display(manifest_df[["image_id", "filename", "category", "width", "height", "size_kb", "has_exif"]])"""),

    md_cell("""## 2. Load Pre-Trained Models & Warm-Up Pass
Deviation from course Faster R-CNN notebook: replaces deprecated `pretrained=True` with `weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT` and runs a 1-image warm-up pass so model initialization overhead does not skew per-image latency."""),

    code_cell("""# Load YOLO26 Nano (COCO pre-trained, 80 classes)
yolo_model = YOLO("yolo26n.pt")

# Load Faster R-CNN ResNet50 FPN (COCO pre-trained)
frcnn_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
FRCNN_CLASSES = frcnn_weights.meta["categories"]
frcnn_model = detection.fasterrcnn_resnet50_fpn(weights=frcnn_weights).to(DEVICE)
frcnn_model.eval()

# Optional 3rd Model: SSDLite320 MobileNetV3 Large
if INCLUDE_SSD:
    ssd_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    SSD_CLASSES = ssd_weights.meta["categories"]
    ssd_model = detection.ssdlite320_mobilenet_v3_large(weights=ssd_weights).to(DEVICE)
    ssd_model.eval()

# Warm-up pass on the first image to stabilize CPU timing
warmup_path = IMG_DIR / manifest_df.iloc[0]["filename"]
warmup_pil = Image.open(warmup_path).convert("RGB")
warmup_tensor = F.to_tensor(warmup_pil).unsqueeze(0).to(DEVICE)

_ = yolo_model.predict(str(warmup_path), conf=CONF_THRESHOLD, device=DEVICE, verbose=False)
with torch.no_grad():
    _ = frcnn_model(warmup_tensor)
    if INCLUDE_SSD:
        _ = ssd_model(warmup_tensor)

print("All models loaded and warmed up on CPU.")"""),

    md_cell("""## 3. Part A (i) — Run Object Detection Benchmark Across All 12 Images
For each image, we record inference time (seconds), total objects detected, top detected class breakdown, mean/max/min probabilities, and save side-by-side annotated visual outputs."""),

    code_cell("""def summarize_detections(labels: list[str], scores: list[float]) -> dict:
    \"\"\"Format object counts, label summary, and probability statistics.\"\"\"
    n = len(labels)
    if n == 0:
        return {
            "count": 0,
            "airplanes": 0,
            "objects": "None",
            "mean_prob": np.nan,
            "max_prob": np.nan,
        }
    counts = pd.Series(labels).value_counts()
    summary_str = ", ".join(f"{k} ({v})" for k, v in counts.items())
    return {
        "count": n,
        "airplanes": int(counts.get("airplane", 0)),
        "objects": summary_str,
        "mean_prob": round(float(np.mean(scores)), 3),
        "max_prob": round(float(np.max(scores)), 3),
    }

def run_torchvision_detector(model, class_names, pil_img):
    \"\"\"Run Faster R-CNN or SSD and return timing + filtered boxes/labels/scores.\"\"\"
    img_tensor = F.to_tensor(pil_img).unsqueeze(0).to(DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(img_tensor)[0]
    elapsed = time.perf_counter() - t0

    keep = out["scores"] >= CONF_THRESHOLD
    boxes = out["boxes"][keep].cpu().numpy()
    scores = out["scores"][keep].cpu().numpy().tolist()
    labels = [class_names[i] for i in out["labels"][keep].cpu().numpy()]
    return elapsed, boxes, labels, scores

def save_comparison_figure(img_id, pil_img, yolo_res, frcnn_boxes, frcnn_labels, frcnn_scores):
    \"\"\"Save side-by-side YOLO26 vs Faster R-CNN annotated visual output.\"\"\"
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: YOLO26 annotated plot (convert BGR -> RGB)
    yolo_bgr = yolo_res.plot()
    axes[0].imshow(cv2.cvtColor(yolo_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"{img_id} — YOLO26n (n={len(yolo_res.boxes)})")
    axes[0].axis("off")

    # Right: Faster R-CNN annotated plot
    axes[1].imshow(pil_img)
    for box, label, score in zip(frcnn_boxes, frcnn_labels, frcnn_scores):
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="lime", facecolor="none")
        axes[1].add_patch(rect)
        axes[1].text(
            x1, max(y1 - 6, 10), f"{label} {score:.2f}",
            color="black", fontsize=9, weight="bold",
            bbox=dict(facecolor="lime", alpha=0.75, edgecolor="none", pad=1.5),
        )
    axes[1].set_title(f"{img_id} — Faster R-CNN (n={len(frcnn_labels)})")
    axes[1].axis("off")

    plt.tight_layout()
    fig.savefig(ANNOT_DIR / f"{img_id}_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

benchmark_rows = []

for _, row in manifest_df.iterrows():
    img_id = row["image_id"]
    img_path = IMG_DIR / row["filename"]
    pil_img = Image.open(img_path).convert("RGB")

    # --- 1. YOLO26n ---
    t0 = time.perf_counter()
    yolo_res = yolo_model.predict(str(img_path), conf=CONF_THRESHOLD, device=DEVICE, verbose=False)[0]
    yolo_time = time.perf_counter() - t0
    yolo_labels = [yolo_res.names[int(c)] for c in yolo_res.boxes.cls.cpu().numpy()]
    yolo_scores = yolo_res.boxes.conf.cpu().numpy().tolist()
    y_stats = summarize_detections(yolo_labels, yolo_scores)

    # --- 2. Faster R-CNN ---
    frcnn_time, frcnn_boxes, frcnn_labels, frcnn_scores = run_torchvision_detector(
        frcnn_model, FRCNN_CLASSES, pil_img
    )
    f_stats = summarize_detections(frcnn_labels, frcnn_scores)

    # Save side-by-side visual output
    save_comparison_figure(img_id, pil_img, yolo_res, frcnn_boxes, frcnn_labels, frcnn_scores)

    record = {
        "image_id": img_id,
        "category": row["category"],
        "yolo_time_s": round(yolo_time, 3),
        "yolo_count": y_stats["count"],
        "yolo_airplanes": y_stats["airplanes"],
        "yolo_objects": y_stats["objects"],
        "yolo_mean_prob": y_stats["mean_prob"],
        "yolo_max_prob": y_stats["max_prob"],
        "frcnn_time_s": round(frcnn_time, 3),
        "frcnn_count": f_stats["count"],
        "frcnn_airplanes": f_stats["airplanes"],
        "frcnn_objects": f_stats["objects"],
        "frcnn_mean_prob": f_stats["mean_prob"],
        "frcnn_max_prob": f_stats["max_prob"],
    }

    # --- Optional 3. SSDLite320 ---
    if INCLUDE_SSD:
        ssd_time, _, ssd_labels, ssd_scores = run_torchvision_detector(ssd_model, SSD_CLASSES, pil_img)
        s_stats = summarize_detections(ssd_labels, ssd_scores)
        record.update({
            "ssd_time_s": round(ssd_time, 3),
            "ssd_count": s_stats["count"],
            "ssd_airplanes": s_stats["airplanes"],
            "ssd_objects": s_stats["objects"],
            "ssd_mean_prob": s_stats["mean_prob"],
        })

    benchmark_rows.append(record)
    print(f"[{img_id} | {row['category']}] YOLO26n: {yolo_time:.3f}s ({y_stats['count']} obj) | Faster R-CNN: {frcnn_time:.3f}s ({f_stats['count']} obj)")

part_a1_df = pd.DataFrame(benchmark_rows)
part_a1_df.to_csv(OUT_DIR / "part_a1_comparison.csv", index=False)
print("\\nSaved per-image comparison table to outputs/part_a1_comparison.csv")
display(part_a1_df)"""),

    code_cell("""# Aggregate Model Performance Summary
summary_rows = [
    {
        "Model": "YOLO26n (One-Stage)",
        "Avg_Time_s": round(part_a1_df["yolo_time_s"].mean(), 3),
        "Total_Time_s": round(part_a1_df["yolo_time_s"].sum(), 3),
        "Total_Objects": int(part_a1_df["yolo_count"].sum()),
        "Total_Airplanes": int(part_a1_df["yolo_airplanes"].sum()),
        "Mean_Prob_Detected": round(part_a1_df["yolo_mean_prob"].mean(), 3),
        "Images_With_0_Detections": int((part_a1_df["yolo_count"] == 0).sum()),
    },
    {
        "Model": "Faster R-CNN ResNet50-FPN (Two-Stage)",
        "Avg_Time_s": round(part_a1_df["frcnn_time_s"].mean(), 3),
        "Total_Time_s": round(part_a1_df["frcnn_time_s"].sum(), 3),
        "Total_Objects": int(part_a1_df["frcnn_count"].sum()),
        "Total_Airplanes": int(part_a1_df["frcnn_airplanes"].sum()),
        "Mean_Prob_Detected": round(part_a1_df["frcnn_mean_prob"].mean(), 3),
        "Images_With_0_Detections": int((part_a1_df["frcnn_count"] == 0).sum()),
    },
]

if INCLUDE_SSD:
    summary_rows.append({
        "Model": "SSDLite320-MobileNetV3 (Lightweight One-Stage)",
        "Avg_Time_s": round(part_a1_df["ssd_time_s"].mean(), 3),
        "Total_Time_s": round(part_a1_df["ssd_time_s"].sum(), 3),
        "Total_Objects": int(part_a1_df["ssd_count"].sum()),
        "Total_Airplanes": int(part_a1_df["ssd_airplanes"].sum()),
        "Mean_Prob_Detected": round(part_a1_df["ssd_mean_prob"].mean(), 3),
        "Images_With_0_Detections": int((part_a1_df["ssd_count"] == 0).sum()),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_DIR / "part_a1_summary.csv", index=False)
speedup = summary_df.loc[1, "Avg_Time_s"] / max(summary_df.loc[0, "Avg_Time_s"], 1e-6)
print(f"YOLO26n speed advantage over Faster R-CNN: {speedup:.1f}x faster on CPU")
display(summary_df)"""),

    md_cell("""## 4. Visual Spot-Check (Sample Annotated Outputs)
Display 4 representative comparisons inline (1 carrier deck, 1 in-flight formation, and 2 flight-line images including edge cases) so GitHub renders visual proof directly in the notebook."""),

    code_cell("""sample_ids = ["img_01", "img_06", "img_10", "img_12"]
for sid in sample_ids:
    fig_path = ANNOT_DIR / f"{sid}_comparison.png"
    if fig_path.exists():
        plt.figure(figsize=(14, 5.5))
        plt.imshow(Image.open(fig_path))
        plt.axis("off")
        plt.show()"""),

    md_cell("""## 5. Part A (ii) — Additional Feature Extraction (Non-DL + Deep Learning)
1. **Without Deep Learning (OpenCV + Pillow):**
   - **EXIF Metadata:** Camera make/model and capture timestamp (useful for sensor auditing and provenance).
   - **Mean Brightness (0–255):** Flags under/over-exposed scenes.
   - **Sharpness (Laplacian Variance):** Quantifies focus vs. motion blur (higher = sharper).
   - **Edge Density (% Canny Edge Pixels):** Measures scene clutter (busy carrier deck vs. open sky).
2. **With Deep Learning (`yolo26n-seg.pt` Instance Segmentation):**
   - Extracts pixel-accurate masks to compute exact **Total Object Area (%)** and **Aircraft Pixel Area (%)**, avoiding the background-pixel inflation of rectangular bounding boxes."""),

    code_cell("""# Load YOLO26 Nano Instance Segmentation model (COCO pre-trained)
seg_model = YOLO("yolo26n-seg.pt")

def extract_exif_camera(pil_img) -> tuple[str, str]:
    exif = pil_img.getexif()
    if not exif:
        return "None", "None"
    decoded = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    make = str(decoded.get("Make", "")).strip()
    model = str(decoded.get("Model", "")).strip()
    camera = f"{make} {model}".strip() if (make or model) else "Present (No Model)"
    dt = str(decoded.get("DateTime", "None")).strip()
    return camera, dt

feature_rows = []

for _, row in manifest_df.iterrows():
    img_id = row["image_id"]
    img_path = IMG_DIR / row["filename"]

    # --- Non-DL Features (Pillow + OpenCV) ---
    pil_img = Image.open(img_path)
    camera_str, exif_dt = extract_exif_camera(pil_img)

    bgr = cv2.imread(str(img_path))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = round(float(np.mean(gray)), 1)
    sharpness_lap = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
    edges = cv2.Canny(gray, 100, 200)
    edge_density_pct = round(float(np.mean(edges > 0) * 100), 2)

    # --- DL Feature: YOLO26 Instance Segmentation Pixel Area ---
    seg_res = seg_model.predict(str(img_path), conf=CONF_THRESHOLD, device=DEVICE, verbose=False)[0]
    total_mask_pct = 0.0
    airplane_mask_pct = 0.0

    if seg_res.masks is not None and len(seg_res.masks.data) > 0:
        masks_bool = seg_res.masks.data.cpu().numpy() > 0.5  # shape: (N, H, W)
        cls_ids = [seg_res.names[int(c)] for c in seg_res.boxes.cls.cpu().numpy()]

        # Union mask across all detected objects (prevents double-counting overlapping pixels)
        union_all = np.any(masks_bool, axis=0)
        total_mask_pct = round(float(union_all.mean() * 100), 2)

        # Union mask specifically for detected airplanes
        plane_idx = [i for i, name in enumerate(cls_ids) if name == "airplane"]
        if plane_idx:
            union_planes = np.any(masks_bool[plane_idx], axis=0)
            airplane_mask_pct = round(float(union_planes.mean() * 100), 2)

    feature_rows.append({
        "image_id": img_id,
        "category": row["category"],
        "exif_camera": camera_str,
        "brightness_0_255": mean_brightness,
        "sharpness_laplacian": sharpness_lap,
        "edge_density_pct": edge_density_pct,
        "seg_all_objects_area_pct": total_mask_pct,
        "seg_airplane_area_pct": airplane_mask_pct,
    })

part_a2_df = pd.DataFrame(feature_rows)
part_a2_df.to_csv(OUT_DIR / "part_a2_features.csv", index=False)
print("Saved Part A (ii) feature table to outputs/part_a2_features.csv")
display(part_a2_df)"""),

    code_cell("""# Correlation Check: Does image clutter (edge density) or sharpness relate to detector confidence?
merged_df = part_a1_df.merge(part_a2_df, on=["image_id", "category"])
corr_cols = ["brightness_0_255", "sharpness_laplacian", "edge_density_pct", "seg_airplane_area_pct", "yolo_mean_prob", "frcnn_mean_prob"]
print("Feature vs. Confidence Correlation Matrix (Pearson):")
display(merged_df[corr_cols].corr().round(3))"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (msba503_tf)",
            "language": "python",
            "name": "msba503_tf",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_nb = Path("02_object_detection.ipynb")
out_nb.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Created {out_nb.resolve()} with {len(cells)} cells.")
