# Facial Expression Recognition (FER) Tests

This repository contains the core codebase, experimental frameworks, and model architectures developed for my Master's Project on **Facial Expression Recognition (FER)**. The project evaluates multiple deep learning strategies, custom convolutional neural networks (CNNs), and benchmarking datasets to accurately classify human emotions from facial imagery.

---

## 🚀 Notebooks & Architecture Overview

The repository is organized by specialized tasks across the FER pipeline:

### 1. Custom Core Architectures
*   **`fer_cnn.ipynb`**
    *   **Focus:** Core Convolutional Neural Network (CNN) design.
    *   **Details:** Contains the baseline and optimized custom CNN architectures built from scratch to perform multi-class emotion classification. Covers localized feature extraction, pooling, and dropout regularizations.

### 2. Dataset Benchmarking & Testing
*   **`CK++_new.ipynb`**
    *   **Focus:** Evaluation on the Extended Cohn-Kanade (CK+) dataset.
    *   **Details:** Preprocessing pipeline and training simulations tailored specifically to the CK+ dataset structure, isolating performance on posed and highly controlled facial expressions.
*   **`facial_recog_proj.ipynb`**
    *   **Focus:** End-to-end facial detection and localized landmark mapping.
    *   **Details:** Integrates face detection cascading/landmark localization tools to isolate the regions of interest (ROI) before passing bounding boxes into the classifier.

### 3. Thesis Synthesis
*   **`new_thesis.ipynb`**
    *   **Focus:** Final consolidated experiments and comparative analysis.
    *   **Details:** The primary notebook aggregating performance metrics, confusion matrices, precision/recall curves, and definitive training runs referenced throughout the Master's thesis document.

---

## 📊 Core Workflow

1.  **Image Preprocessing:** Grayscale conversion, histogram equalization (CLAHE), and image resizing ($48 \times 48$ or $96 \times 96$ pixels).
2.  **Data Augmentation:** Real-time geometric transformations (rotation, horizontal flips, zooming) to counter overfitting.
3.  **Feature Extraction:** Sequential convolutional blocks utilizing ReLU activations and Batch Normalization.
4.  **Classification:** Softmax output layer yielding probability distributions across standard target emotions (e.g., Anger, Disgust, Fear, Happiness, Sadness, Surprise, Neutral).

---

## 🛠️ Setup & Requirements

To replicate these experiments locally, ensure you have the following dependencies configured:

```bash
pip install tensorflow keras opencv-python scikit-learn matplotlib numpy
