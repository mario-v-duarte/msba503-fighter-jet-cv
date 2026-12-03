# MSBA 503 Take-Home Assignment: Military Fighter Jet Object Detection & Feature Extraction

This repository compares two pre-trained deep learning object detection architectures—**YOLO26 Nano (`yolo26n.pt`)** and **Faster R-CNN (`FasterRCNN_ResNet50_FPN`)**—on 12 public-domain military aviation images, and extends the pipeline with both classical (non-DL) and deep learning feature extraction.

## Repository Structure

```text
msba503-fighter-jet-cv/
├── 01_download_images.py       # Wikimedia Commons API image acquisition script
├── 01b_topup_flight_line.py    # Supplementary flight-line image download script
├── 02_object_detection.ipynb   # Main analysis notebook (code + printed outputs & visuals)
├── data/
│   └── image_manifest.csv      # Source URLs, dimensions, categories, and license metadata
├── outputs/
│   ├── part_a1_comparison.csv  # Per-image detection benchmark (time, counts, probabilities)
│   ├── part_a1_summary.csv     # Aggregate model comparison table
│   ├── part_a2_features.csv    # Non-DL quality metrics + DL segmentation area (%)
│   └── annotated/              # Side-by-side YOLO26n vs. Faster R-CNN visual comparisons
└── README.md
```

## Dataset Instructions (Image Types & Count)

Per assignment instructions, raw images are not uploaded to this repository. To reproduce the analysis, collect **12 high-resolution JPEG images** (minimum `800 x 500` pixels, recommended `1280 px` wide) from public-domain sources such as Wikimedia Commons, organized into three categories inside `data/raw_images/`:

1. **Carrier Deck (`img_01`–`img_04`, 4 images):** Fighter jets (e.g., F/A-18 Hornet / Super Hornet) on aircraft carrier flight decks with flight-deck personnel and support gear.
2. **In-Flight Formations (`img_06`–`img_09`, 4 images):** Solo and multi-aircraft aerial formations (e.g., Blue Angels delta/diamond passes) against open sky.
3. **Flight Line & Edge Cases (`img_05`, `img_10`–`img_12`, 4 images):** Tarmac/runway jets plus 2 out-of-distribution stress-test images (aviation ground equipment / close-up components without full aircraft) to evaluate false-positive specificity.

Exact source URLs for all 12 images are logged in `data/image_manifest.csv`, or you can recreate the dataset automatically by running:

```bash
python 01_download_images.py
python 01b_topup_flight_line.py
```

## Environment Setup & Execution

Tested on macOS (Apple Silicon) using Python 3.12 with `torch`, `torchvision`, `ultralytics >= 8.4`, `opencv-python`, `pillow`, `pandas`, and `matplotlib`.

```bash
conda activate msba503_tf
jupyter lab 02_object_detection.ipynb
```

*Note: On macOS Anaconda environments, Cell 1 sets `KMP_DUPLICATE_LIB_OK=TRUE` and single-thread OpenMP/OpenCV guards to prevent `libomp.dylib` runtime collisions.*

## Key Results Summary

### Part A (i): Object Detection Benchmark (`conf >= 0.50`, CPU)

| Model | Avg Time / Image | Total Time (12 imgs) | Total Objects | Airplanes Detected | Mean Probability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n (One-Stage)** | 0.026 s | 0.309 s | 22 | 16 | 0.768 |
| **Faster R-CNN ResNet50-FPN (Two-Stage)** | 0.418 s | 5.021 s | 60 | 23 | 0.870 |

- **Speed vs. Recall:** YOLO26n ran **16.3x faster** on CPU, while Faster R-CNN detected **2.7x more total objects** (60 vs. 22) and **43.8% more aircraft** (23 vs. 16) with higher average confidence (0.870 vs. 0.768).
- **Methodological Notes:** Replaces deprecated `pretrained=True` with `FasterRCNN_ResNet50_FPN_Weights.DEFAULT`, standardizes confidence at `0.50` across both models, and includes a warm-up pass prior to CPU timing. An optional `INCLUDE_SSD = True` flag is available in Cell 1 to benchmark `SSDLite320-MobileNetV3`.

### Part A (ii): Additional Feature Extraction

- **Non-DL Features (OpenCV + Pillow):** EXIF metadata presence, mean brightness (`75.2–160.4`), Laplacian sharpness variance (`210.7–1604.3`), and Canny edge density (`0.81%–6.55%`).
- **DL Feature (`yolo26n-seg.pt`):** Pixel-accurate instance segmentation masks measuring exact aircraft frame coverage (`0.00%–24.80%`).
- **Outcome:** Visual clutter (edge density) negatively correlated with confidence for both YOLO26n (`r = -0.354`) and Faster R-CNN (`r = -0.489`), while larger segmented aircraft area correlated positively with YOLO26n confidence (`r = +0.507`).
