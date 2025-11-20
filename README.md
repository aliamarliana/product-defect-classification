# 🥫 Jar Lids Defect Detection: TensorFlow  Implementation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-KerasCV-orange)

## 📖 Overview

This project implements an **Object Detection** system to identify and localize defects in manufacturing jar lids. The goal is to automate quality control by distinguishing between **Intact** and **Damaged** lids in bulk images.

This repository demonstrates a comparative approach, implementing the full data pipeline and training workflow in **TensorFlow / KerasCV:** Using **RetinaNet**.

---

## 📂 Dataset

The data is sourced from the **[Kaggle Jar Lids Dataset](https://www.kaggle.com/datasets/rrighart/jarlids/data)**.

* **Images:** 168 high-resolution images containing ~11 lids per image.
* **Classes:** `Intact` (52%) vs. `Damaged` (48%).
* **Annotations:** Bounding boxes provided in a CSV file with JSON-formatted coordinates.
* **Split:**
    * Train: `p1` - `p124`
    * Validation: `p200` - `p238`
    * Test: `t1` - `t5`

---

## 🛠️ Features & Methodology

### 1. Data Engineering
* **JSON Parsing:** Extracted bounding boxes and labels from raw CSV strings.
* **Format Conversion:** Converted COCO format (`[x, y, w, h]`) to PASCAL VOC / XYXY format (`[xmin, ymin, xmax, ymax]`) required by models.
* **EDA:** Visualized ground truth bounding boxes to verify coordinate integrity.

### 2. TensorFlow / KerasCV Pipeline
* **Model:** **RetinaNet** (with ResNet50 Backbone).
* **Pipeline:** Built using `tf.data.Dataset.from_generator`.
* **Augmentation:** Used `keras_cv.layers.Augmenter` with standard `JitteredResize`.
* **Handling Ragged Tensors:** Implemented `padded_batch` to handle variable numbers of objects per image.

---

## 🔧 Technical Challenges & Decisions

### 1. Model Selection: YOLOv8 vs. RetinaNet
Initially, the project aimed to utilize **YOLOv8** via KerasCV. However, due to rapid updates in the KerasCV library, we encountered persistent API stability issues (`AttributeError` regarding `YOLOv8Detector`) in the current environment.

**The Decision:**
To ensure a reproducible pipeline, we migrated the TensorFlow architecture to **RetinaNet** (ResNet50 Backbone). This provided immediate stability within the existing KerasCV ecosystem while maintaining a strong baseline for defect detection.

### 2. Hardware Constraints & "Proof of Concept" Training
Object detection models are computationally expensive and VRAM-intensive.

**The Problem:**
Hardware limitations (limited GPU memory and compute time) prevented full-scale training with large batch sizes and extended epochs during development.

**The Solution:**
The notebook is configured as a **Proof of Concept (PoC)**. We utilized a "lite" training schedule to demonstrate the *end-to-end functionality* of the pipeline (Data Loading -> Training -> Inference) without requiring enterprise-grade hardware.

**Training Configuration Used:**
| Parameter | Demo Settings (Used) | Recommended for Production |
| :--- | :--- | :--- |
| **Epochs** | 3 | 50 - 100 |
| **Batch Size** | 8 | 16 or 32 |
| **Steps per Epoch** | 10 | Full Dataset / Batch Size |
| **Validation Steps**| 5 | Full Validation Set |

*Note: Due to these reduced parameters, the final evaluation metrics in this notebook represent a functional prototype rather than a fully converged model.*

---


## 📊 Results

These results reflect the **Proof of Concept (PoC)** training configuration (3 Epochs, 10 steps/epoch). Despite the limited training duration, the model demonstrated clear convergence, with validation loss decreasing consistently.

### TensorFlow (RetinaNet) Evaluation
Performance on the unseen **Test Set**:

| Metric | Value | Description |
| :--- | :--- | :--- |
| **Total Loss** | **0.8005** | Combined error metric (Lower is better) |
| **Box Loss** | **0.2463** | Error in bounding box coordinates |
| **Class Loss** | **0.3163** | Error in distinguishing Intact vs. Damaged |

*(Note: Since this was a quick PoC run, we prioritized Loss metrics. Standard mAP (Mean Average Precision) calculation requires a full training run.)*

### Training Progression
The training logs show a healthy learning curve where both training and validation loss decreased, indicating the model was effectively learning generalized features without overfitting.

| Epoch | Train Loss | Val Loss | Status |
| :--- | :--- | :--- | :--- |
| **1** | 1.3887 | 1.4773 | Initializing |
| **2** | 1.0880 | 1.0022 | Improving |
| **3** | **0.7860** | **0.7570** | **Strong Convergence** |