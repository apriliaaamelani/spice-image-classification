# 🌿 Klasifikasi Citra Rempah Multi-Kelas (Fusi Fitur HOG + Color Histogram)

Pipeline klasifikasi **Computer Vision end-to-end** yang dirancang untuk mengidentifikasi **8 kelas rempah kuliner** menggunakan kombinasi fitur buatan tangan (*handcrafted features*), yaitu **Histogram of Oriented Gradients (HOG) dan Color Histogram**, reduksi dimensi menggunakan **Principal Component Analysis (PCA)**, serta algoritma klasifikasi supervised machine learning (**SVM, XGBoost, dan KNN**).

---

## 📖 Gambaran Umum

Proses penyortiran rempah dan pemeriksaan kualitas secara otomatis dalam rantai pasok pertanian menghadapi berbagai tantangan visual, seperti kemiripan tekstur, bentuk yang tidak beraturan, serta variasi warna akibat perbedaan kondisi pencahayaan. Penggunaan deskriptor bentuk atau distribusi warna secara terpisah sering kali menyebabkan kesalahan klasifikasi pada rempah yang memiliki karakteristik visual serupa.

Untuk mengatasi permasalahan tersebut, proyek ini menerapkan pipeline rekayasa fitur dan klasifikasi yang terdiri dari beberapa tahapan:

1. **Preprocessing & Augmentasi Citra:** Menyeragamkan dimensi citra dan menerapkan augmentasi data khusus untuk meningkatkan kemampuan generalisasi model terhadap variasi orientasi dan pencahayaan.

2. **Fusi Dua Deskriptor Fitur:** Mengekstraksi fitur struktural berupa tepi dan gradien menggunakan **Histogram of Oriented Gradients (HOG)**, kemudian menggabungkannya dengan deskriptor **Color Histogram** untuk menangkap karakteristik tekstur dan distribusi warna.

3. **Standardisasi & Reduksi Dimensi:** Menerapkan `StandardScaler` yang dilanjutkan dengan **Principal Component Analysis (PCA)** untuk mengurangi vektor fitur berdimensi tinggi menjadi **600 komponen utama** dengan tetap mempertahankan variansi yang mendukung proses klasifikasi.

4. **Klasifikasi Supervised & Validasi:** Mengevaluasi algoritma **Support Vector Machine (SVM)**, **XGBoost**, dan **K-Nearest Neighbors (KNN)** menggunakan **5-fold cross-validation** dan pengujian signifikansi statistik.

---

## 🏗️ Arsitektur Pipeline

```text
Citra Rempah Mentah (8 Kelas, 4.134 Citra)
                    │
                    ▼
   Preprocessing & Augmentasi Citra Khusus
                    │
        ┌───────────┴───────────┐
        │                       │
        ▼                       ▼
  Ekstraksi Fitur HOG     Ekstraksi Color Histogram
  (Bentuk/Tekstur)        (Distribusi Warna)
        │                       │
        └───────────┬───────────┘
                    │
                    ▼
         Penggabungan Vektor Fitur
                    │
                    ▼
   StandardScaler + PCA (600 Komponen)
                    │
                    ▼
   Pelatihan Model & 5-Fold Cross-Validation
         (SVM • XGBoost • KNN)
                    │
                    ▼
   Artefak Model Terserialisasi & Prediksi Data Uji
   (`scaler.pkl`, `pca.pkl`, `svm_model.pkl`)
```

---

## 📂 Struktur Repository

```text
spice-image-classification/
├── models/
│   ├── pca.pkl                    # Transformer PCA terlatih (600 komponen)
│   ├── scaler.pkl                 # StandardScaler terlatih untuk fitur gabungan
│   └── svm_model.pkl              # Model klasifikasi SVM terbaik
├── notebooks/
│   ├── 01_hog_baseline.ipynb      # Eksperimen baseline menggunakan fitur HOG
│   └── 02_hog_color_fusion.ipynb  # Fusi fitur HOG + Color Histogram, PCA, tuning & confusion matrix
├── sample_images/                 # Sampel citra dari masing-masing 8 kelas rempah
├── test_predictions.csv           # Hasil prediksi pada data uji di luar data pelatihan
├── requirements.txt               # Dependensi Python
└── README.md                      # Dokumentasi proyek
```

---

## 🛠️ Teknologi yang Digunakan

- **Bahasa Pemrograman:** Python
- **Computer Vision & Pengolahan Citra:** OpenCV (`cv2`), Scikit-Image
- **Machine Learning & Reduksi Dimensi:** Scikit-Learn (`SVC`, `KNeighborsClassifier`, `PCA`, `StandardScaler`), XGBoost
- **Komputasi Ilmiah & Visualisasi:** NumPy, Pandas, SciPy, Matplotlib, Seaborn, Joblib

---

## 📊 Dataset & Konfigurasi Eksperimen

- **Sumber Dataset:** [Mendeley Data — Spice Image Dataset (`h9pphm522g/2`)](https://data.mendeley.com/datasets/h9pphm522g/2) yang terdiri dari **4.134 citra** dalam **8 kategori rempah**:
  - `Black Cardamom`
  - `Black Pepper`
  - `Cinnamomum Tamala`
  - `Cinnamon`
  - `Clove`
  - `Fenugreek`
  - `Garlic`
  - `Red Chili`

- **Rekayasa Fitur:** Menggabungkan deskriptor gradien HOG dengan histogram warna multi-channel, melakukan normalisasi menggunakan standardisasi dengan rata-rata nol dan variansi satu (`StandardScaler`), kemudian mereduksi dimensi fitur menjadi **600 komponen utama** menggunakan PCA.

- **Strategi Validasi:** Evaluasi menggunakan 5-fold cross-validation dan pengujian pada data uji terpisah (*held-out test set*), dengan confusion matrix lengkap serta rincian precision, recall, dan F1-score untuk setiap kelas yang tersedia dalam `notebooks/02_hog_color_fusion.ipynb`.

---

## 📈 Evaluasi & Perbandingan Model

Penggabungan distribusi warna dengan deskriptor tekstur HOG menghasilkan performa yang lebih baik dibandingkan baseline yang hanya menggunakan fitur HOG. **Support Vector Machine (SVM)** mencapai akurasi pengujian tertinggi dalam klasifikasi 8 kelas rempah.

| Klasifikator | Representasi Fitur | Reduksi Dimensi | Akurasi Pengujian |
|--------------|--------------------|-----------------|------------------:|
| **Support Vector Machine (SVM)** | **HOG + Color Histogram** | **PCA (600 komponen)** | **87.06%** |
| XGBoost Classifier | HOG + Color Histogram | PCA (600 komponen) | 81.00% |
| K-Nearest Neighbors (KNN) | HOG + Color Histogram | PCA (600 komponen) | 71.00% |

*Confusion matrix, kurva pembelajaran (learning curves), dan hasil pengujian statistik secara lengkap tersedia dalam `notebooks/02_hog_color_fusion.ipynb`.*

---

## 🚀 Cara Menjalankan Proyek Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com/apriliaaamelani/spice-image-classification.git
cd spice-image-classification
```

### 2. Instal Dependensi

```bash
pip install -r requirements.txt
```

### 3. Unduh Dataset Lengkap (Opsional untuk Pelatihan Ulang)

- Unduh dataset dari [Mendeley Data (`h9pphm522g/2`)](https://data.mendeley.com/datasets/h9pphm522g/2) dan ekstrak folder masing-masing kelas ke dalam direktori lokal `Spice Classification/`.
- Sebagai alternatif, gunakan artefak model yang telah dilatih dalam folder `models/` (`scaler.pkl`, `pca.pkl`, `svm_model.pkl`) bersama dengan citra dalam folder `sample_images/` untuk melakukan inferensi langsung.

### 4. Eksplorasi Notebook

```bash
jupyter notebook notebooks/02_hog_color_fusion.ipynb
```

---

## 👩‍💻 Penulis

**Aprilia Melani** — AI & Machine Learning Engineer