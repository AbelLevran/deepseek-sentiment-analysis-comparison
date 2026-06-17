# 🤖 DeepSeek App Sentiment Analysis: A Machine Learning Approach

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![NLTK](https://img.shields.io/badge/NLP-NLTK-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview / Business Understanding
Aplikasi berbasis kecerdasan buatan (AI) seperti **DeepSeek** mengalami lonjakan pengguna yang masif. Memahami opini dan keluhan pengguna melalui ulasan aplikasi sangat penting untuk perbaikan *UI/UX* dan performa mesin. Proyek ini dibangun secara *end-to-end* (mulai dari pengumpulan data hingga komparasi model ML) untuk mengklasifikasikan ulasan pengguna di **Google Play Store** menjadi sentimen **Positif** dan **Negatif**.

**Tujuan Utama:**
1. Mengidentifikasi kata kunci (pain points) yang sering dikeluhkan pengguna.
2. Mengembangkan model prediktif (SVM, K-NN, Naive Bayes) yang secara akurat memahami konteks ulasan aplikasi, termasuk menangani kalimat *mixed-sentiment* (pujian yang diikuti keluhan).

---

## 🛠️ Data Science Pipeline & Methodology

### 1. Data Collection & Exploratory Data Analysis (EDA)
- **Scraping**: Mengumpulkan puluhan ribu ulasan mentah dari Google Play Store menggunakan `google-play-scraper`.
- **Labeling Awal**: Menggunakan pendekatan *Lexicon-Based* (**VADER Sentiment Analysis**) untuk mengkalkulasi *compound scores* dan memberikan label dasar (*Ground Truth*). Sentimen netral dibuang untuk memfokuskan model pada polarisasi opini.

### 2. Advanced Text Preprocessing
Pipeline NLP dirancang agar tahan terhadap hilangnya konteks:
- **Regex Cleaning & Slang Normalization**: Membersihkan karakter non-alfabet dan memetakan kata-kata *slang* menjadi kata baku.
- **Context-Aware Stopwords Removal**: Pengecualian kata konjungsi kontras seperti `{'but', 'however', 'although', 'except'}` dari daftar *stopwords* NLTK. Hal ini memastikan model tidak buta terhadap transisi makna dalam satu kalimat.
- **Stemming**: Reduksi kata ke bentuk dasar menggunakan *SnowballStemmer*.

### 3. Data Balancing (Undersampling)
Data asli teridentifikasi memiliki **Class Imbalance** (Mayoritas Positif). Untuk mencegah model ML menjadi bias, teknik **Undersampling** diimplementasikan untuk menyamaratakan porsi fitur positif dan negatif secara presisi (50:50) sebelum masuk ke matriks TF-IDF.

### 4. Feature Engineering
Menggunakan algoritma **TF-IDF Vectorizer** dengan ekspansi parameter `ngram_range=(1, 3)`. Ini memungkinkan algoritma membaca *trigram* (frasa tiga kata sekaligus), memperkuat deteksi untuk frasa seperti *"but sometimes lags"*.

### 5. Modeling & Evaluation
Mengevaluasi tiga algoritma pengklasifikasi dalam berbagai rasio uji (10% hingga 40%):
- **Support Vector Machine (SVM)** dengan Kernel Linear dan hyperparameter tuning via GridSearchCV.
- **K-Nearest Neighbors (KNN)**.
- **Naive Bayes (MultinomialNB)**.

---

## 💡 Key Findings & Insights
- Fitur *Imbalanced Data* sangat memengaruhi *Recall* pada sentimen minoritas (Negatif). Dengan penerapan *Undersampling*, sensitivitas model terhadap keluhan (*bugs*, *lags*, *crashing*) meningkat drastis.
- Model **SVM Kernel Linear** terbukti menjadi model dengan performa klasifikasi paling stabil dan akurat (kombinasi F1-Score tertinggi) pada dataset berbasis teks dengan dimensi fitur tinggi (*TF-IDF Sparse Matrix*). SVM disarankan untuk digunakan pada tahapan *deployment/inference*.

---

## 📂 Repositori & Struktur Direktori

```text
📁 deepseek-sentiment-analysis-comparison
 ├── 📁 dataset            <-- Data ulasan hasil scraping & data bersih (.csv), file slang.txt
 ├── 📁 notebooks          <-- (MAIN) sentiment_analysis_improved.ipynb berisi seluruh pipeline dan visualisasi
 ├── 📁 models             <-- (Optional) Model dump untuk deployment (.joblib/.pkl)
 ├── 📁 src                <-- Kode sumber (training pipeline, preprocessing scripts)
 ├── 📄 requirements.txt   <-- Daftar environment dependencies
 └── 📄 README.md          <-- Dokumentasi Repositori
```

---

## 🚀 Cara Menjalankan Proyek (Reproduction)

### 1. Instalasi Environment
Pastikan Anda memiliki instalasi Python 3.8+ dan jalankan:
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Jupyter Notebook (Sangat Direkomendasikan)
Eksperimen penuh beserta grafik visualisasi (EDA, WordCloud, BarPlot, Confusion Matrix) dapat dilihat langsung dengan menjalankan Notebook yang telah dioptimalkan:
```bash
jupyter notebook notebooks/sentiment_analysis_improved.ipynb
```

### 3. Menjalankan Script Terminal (Training)
Jika Anda hanya ingin menjalankan pelatihan dari terminal:
```bash
cd src
python train.py
```
*(Pastikan dataset bersih tersedia di `/dataset`)*
