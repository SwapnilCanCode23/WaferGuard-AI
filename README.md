# Industrial Anomaly Detection using PatchCore

## Overview

This project implements a high-performance industrial visual inspection system using the PatchCore anomaly detection algorithm and the Anomalib framework.

The objective is to automatically identify manufacturing defects without requiring large amounts of labeled defect data. The model learns the distribution of normal products and detects deviations as anomalies, making it highly suitable for industrial quality assurance applications.

The system was trained and evaluated on the MVTec AD benchmark dataset using GPU acceleration on an NVIDIA RTX 3050 Laptop GPU.

---

## Problem Statement

Traditional defect detection systems often require extensive labeled datasets containing all possible defect categories. In real manufacturing environments, defect samples are rare, expensive to collect, and continuously evolving.

This project explores anomaly detection as an alternative approach by training only on normal samples and identifying abnormal patterns during inference.

Applications include:

* Semiconductor wafer inspection
* PCB defect detection
* Fabric defect inspection
* Surface quality monitoring
* Automated production-line quality control

---

## Methodology

The project uses the PatchCore algorithm, a state-of-the-art anomaly detection method designed for industrial inspection tasks.

### Workflow

1. Input image acquisition
2. Feature extraction using a pretrained ResNet backbone
3. Patch-level embedding generation
4. Memory bank construction from normal samples
5. Nearest-neighbor retrieval during inference
6. Anomaly score computation
7. Defect localization using anomaly heatmaps
8. Pixel-level segmentation mask generation

---

## System Architecture

```text
Input Image
      │
      ▼
ResNet Feature Extractor
      │
      ▼
Patch Embeddings
      │
      ▼
Memory Bank Construction
      │
      ▼
Nearest Neighbor Search
      │
      ▼
Anomaly Scoring
      │
      ▼
Heatmap Generation
      │
      ▼
Defect Localization
```

---

## Dataset

### MVTec Anomaly Detection Dataset

Category Used:

* Capsule

Defect Classes:

* Crack
* Scratch
* Faulty Imprint
* Poke
* Squeeze

The dataset provides both image-level and pixel-level annotations, enabling evaluation of classification and localization performance.

---

## Experimental Setup

### Hardware

* NVIDIA RTX 3050 Laptop GPU (6 GB VRAM)

### Software

* Python 3.11
* PyTorch
* Anomalib
* CUDA
* PatchCore

### Environment

* WSL Ubuntu
* Conda Environment

---

## Results

### Quantitative Performance

| Metric         | Score  |
| -------------- | ------ |
| Image AUROC    | 0.9898 |
| Image F1 Score | 0.9277 |
| Pixel AUROC    | 0.9912 |
| Pixel F1 Score | 0.5144 |

### Key Observations

* Excellent image-level defect detection capability
* High localization accuracy through anomaly heatmaps
* Strong performance despite training exclusively on normal samples
* Demonstrates suitability for industrial inspection workflows

---

## Sample Outputs

The model generates:

* Anomaly heatmaps
* Pixel-level segmentation masks
* Defect localization maps
* Image-level anomaly scores

Example outputs are available in:

```text
docs/images/
```

---

## Project Structure

```text
wafer_project/
│
├── datasets/
├── docs/
│   └── images/
├── checkpoints/
├── results/
├── src/
├── train_patchcore.py
├── train_patchcore_folder.py
└── README.md
```

---

## Future Development

This repository represents Version 1 of a broader industrial inspection platform.

Planned extensions include:

* Semiconductor wafer defect detection
* Fabric defect inspection
* Real-time inference pipeline
* Edge AI deployment
* Streamlit-based monitoring dashboard
* Multi-model benchmarking (PatchCore, PaDiM, EfficientAD)
* Production-line integration

---

## Skills Demonstrated

* Computer Vision
* Deep Learning
* Industrial AI
* Anomaly Detection
* GPU Computing
* PyTorch
* Model Evaluation
* MLOps Fundamentals

---

## Author

**Swapnil Deb**

Electronics and Communication Engineering

VIT Vellore

---

*Version 1.0 – Industrial Anomaly Detection Pipeline*
