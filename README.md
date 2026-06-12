# DeepSeek Sentiment Analysis Comparison

Proyek ini bertujuan untuk membandingkan kinerja berbagai algoritma Machine Learning (SVM, K-Nearest Neighbors, dan Naive Bayes) dalam melakukan analisis sentimen terhadap ulasan aplikasi DeepSeek di Google Play Store.

## 📂 Struktur Proyek

```text
📁 deepseek-sentiment-analysis-comparison
 ├── 📁 dataset            <-- Tempat menyimpan ulasan mentah & bersih, serta daftar kata slang (CSV/TXT)
 ├── 📁 notebooks          <-- File Jupyter Notebook (.ipynb) untuk eksperimen, visualisasi, dan pelatihan
 ├── 📁 models             <-- Tempat menyimpan model yang sudah dilatih (.joblib)
 ├── 📁 src                <-- Source code Python (.py) untuk preprocessing & modeling
 ├── 📄 requirements.txt   <-- Daftar dependensi library Python
 └── 📄 README.md          <-- Dokumentasi proyek
```

## 🚀 Cara Menjalankan Proyek

### 1. Instalasi Dependensi
Pastikan Python sudah terinstal, lalu instal semua library yang dibutuhkan dengan menjalankan perintah berikut di terminal:
```bash
pip install -r requirements.txt
```

### 2. Pra-Pemrosesan (Preprocessing)
Proses pra-pemrosesan mencakup pembersihan teks, *case folding*, penghapusan kata stopwords, *stemming*, dan tokenisasi. Terdapat juga skrip untuk mengonversi kata tidak baku (slang) menjadi kata standar menggunakan file `dataset/slang.txt`. 

Kode fungsi pra-pemrosesan dapat ditemukan di `src/preprocessing.py`, atau Anda dapat menjalankan langsung eksplorasi lengkap di `notebooks/sentiment_analysis.ipynb`.

### 3. Pelatihan Model (Modeling)
Model dilatih menggunakan ekstraksi fitur **TF-IDF**. Algoritma yang digunakan meliputi:
- **Support Vector Machine (SVM)** dengan Kernel Linear
- **K-Nearest Neighbors (KNN)**
- **Naive Bayes (MultinomialNB)**

Untuk melatih ulang model, Anda bisa menjalankan eksperimen di notebook, atau menggunakan skrip Python di `src`:
```bash
cd src
python train.py
```
*(Catatan: pastikan file dataset yang sudah diproses ada di folder `dataset` untuk dieksekusi)*

### 4. Evaluasi dan Metrik Akurasi
Berdasarkan eksperimen di Notebook, performa masing-masing model dibandingkan berdasarkan variasi rasio pembagian data *Training* dan *Testing*. Anda dapat melihat ringkasan akurasi serta visualisasinya seperti matriks kebingungan (*confusion matrix*) dan *classification report* di dalam file Jupyter Notebook (`notebooks/sentiment_analysis.ipynb`).

## 📊 Ekstraksi Ulasan
Dataset ulasan diambil dari Google Play Store menggunakan library `google-play-scraper` pada rentang tanggal tertentu (contoh: awal 2025). Ulasan diklasifikasikan sentimennya menggunakan metode lexicon-based (VADER Sentiment) sebagai pelabelan awal sebelum dilakukan pelatihan dengan model *Supervised Learning*.
