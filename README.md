# 🌿 Multi-Class Spice Image Classification (HOG + Color Histogram Feature Fusion)

An end-to-end **Computer Vision** classification pipeline designed to identify **8 culinary spice classes** using handcrafted feature fusion (**Histogram of Oriented Gradients + Color Histogram**), **Principal Component Analysis (PCA)** dimensionality reduction, and supervised machine learning classifiers (**SVM, XGBoost, and KNN**).

---

## 📖 Overview

Automated spice sorting and quality inspection in agricultural supply chains face visual challenges due to overlapping textures, irregular shapes, and color variations under different lighting conditions. Relying solely on shape descriptors or color distributions often leads to misclassification between visually similar spices.

To address this, this project implements a multi-stage feature engineering and classification pipeline:

1. **Image Preprocessing & Augmentation:** Standardizes image dimensions and applies custom data augmentation to improve generalization across varying orientations and illumination.

2. **Dual-Descriptor Feature Fusion:** Extracts structural edge and gradient features via **Histogram of Oriented Gradients (HOG)** and concatenates them with **Color Histogram** descriptors to capture both texture and color profiles.

3. **Standardization & Dimensionality Reduction:** Applies `StandardScaler` followed by **Principal Component Analysis (PCA)** to compress high-dimensional fused vectors into **600 principal components** while retaining discriminative variance.

4. **Supervised Classification & Validation:** Evaluates **Support Vector Machine (SVM)**, **XGBoost**, and **K-Nearest Neighbors (KNN)** using **5-fold cross-validation** and statistical significance testing.

---

## 🏗️ Pipeline Architecture

```text
Raw Spice Images (8 Classes, 4,134 Images)
                    │
                    ▼
   Preprocessing & Custom Image Augmentation
                    │
        ┌───────────┴───────────┐
        │                       │
        ▼                       ▼
  HOG Feature             Color Histogram
  Extraction                 Extraction
 (Shape/Texture)         (Color Distribution)
        │                       │
        └───────────┬───────────┘
                    │
                    ▼
      Feature Vector Concatenation
                    │
                    ▼
   StandardScaler + PCA (600 Components)
                    │
                    ▼
   Model Training & 5-Fold Cross-Validation
         (SVM • XGBoost • KNN)
                    │
                    ▼
   Serialized Artifacts & Test Predictions
 (`scaler.pkl`, `pca.pkl`, `svm_model.pkl`)
```

---

## 📂 Repository Structure

```text
spice-image-classification/
├── models/
│   ├── pca.pkl                    # Fitted PCA transformer (600 components)
│   ├── scaler.pkl                 # Fitted StandardScaler for fused features
│   └── svm_model.pkl              # Trained SVM classifier (Best Model)
├── notebooks/
│   ├── 01_hog_baseline.ipynb      # Baseline experiments using HOG features only
│   └── 02_hog_color_fusion.ipynb  # Feature fusion, PCA, tuning & confusion matrices
├── sample_images/                 # Representative images for each of the 8 spice classes
├── test_predictions.csv            # Out-of-sample test set predictions
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## 🛠️ Tech Stack

- **Language:** Python
- **Computer Vision & Image Processing:** OpenCV (`cv2`), Scikit-Image
- **Machine Learning & Dimensionality Reduction:** Scikit-Learn (`SVC`, `KNeighborsClassifier`, `PCA`, `StandardScaler`), XGBoost
- **Scientific Computing & Visualization:** NumPy, Pandas, SciPy, Matplotlib, Seaborn, Joblib

---

## 📊 Dataset & Experimental Setup

### Dataset Source

[Mendeley Data — Spice Image Dataset (`h9pphm522g/2`)](https://data.mendeley.com/datasets/h9pphm522g/2)

The dataset comprises **4,134 images** across **8 distinct spice categories**:

- `Black Cardamom`
- `Black Pepper`
- `Cinnamomum Tamala`
- `Cinnamon`
- `Clove`
- `Fenugreek`
- `Garlic`
- `Red Chili`

### Feature Engineering

Combined HOG gradient descriptors with multi-channel color histograms, normalized via zero-mean unit-variance scaling (`StandardScaler`), and reduced to **600 principal components** via PCA.

### Validation Strategy

Evaluated via 5-fold cross-validation and held-out test evaluation, with full confusion matrices and per-class precision, recall, and F1-score breakdowns rendered inside `notebooks/02_hog_color_fusion.ipynb`.

---

## 📈 Model Evaluation & Comparison

Fusing color distributions with HOG texture descriptors substantially outperformed single-feature HOG baselines, with **Support Vector Machine (SVM)** achieving the highest generalization accuracy across the 8 spice classes.

| Classifier | Feature Representation | Dimensionality Reduction | Test Accuracy |
|------------|------------------------|--------------------------|--------------:|
| **Support Vector Machine (SVM)** | **HOG + Color Histogram** | **PCA (600 components)** | **87.06%** |
| XGBoost Classifier | HOG + Color Histogram | PCA (600 components) | 81.00% |
| K-Nearest Neighbors (KNN) | HOG + Color Histogram | PCA (600 components) | 71.00% |

*Detailed confusion matrices, learning curves, and statistical test results are included directly within `notebooks/02_hog_color_fusion.ipynb`.*

---

## 🚀 How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/apriliaaamelani/spice-image-classification.git
cd spice-image-classification
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Full Dataset (Optional for Full Retraining)

- Download the dataset from [Mendeley Data (`h9pphm522g/2`)](https://data.mendeley.com/datasets/h9pphm522g/2) and extract the class folders into a local `Spice Classification/` directory.
- Alternatively, use the pre-trained artifacts inside `models/` (`scaler.pkl`, `pca.pkl`, `svm_model.pkl`) alongside images in `sample_images/` for direct inference.

### 4. Explore the Notebooks

```bash
jupyter notebook notebooks/02_hog_color_fusion.ipynb
```

---

## 👩‍💻 Author

**Aprilia Melani** — AI & Machine Learning Engineer