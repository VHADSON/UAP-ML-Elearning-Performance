# Prediksi Hasil Belajar Mahasiswa di Platform E-Learning

Aplikasi Web AI berbasis **Streamlit** untuk memprediksi hasil akhir belajar mahasiswa (**Pass, Distinction, Fail, Withdrawn**) pada platform _e-learning_ menggunakan dataset **Open University Learning Analytics Dataset (OULAD)**, membandingkan performa **XGBoost** dan **Feedforward Neural Network (MLP)**, serta dilengkapi visualisasi **Explainable AI (SHAP)**.

---

## 1. Project Description

### Latar Belakang

Pembelajaran daring melalui platform _e-learning_ (Learning Management System) menghasilkan data interaksi, profil demografi, dan riwayat asesmen mahasiswa dalam jumlah besar. Memprediksi hasil belajar sejak dini penting untuk membantu institusi pendidikan mengidentifikasi mahasiswa yang berisiko gagal (_Fail_) atau mengundurkan diri (_Withdrawn_) sehingga intervensi dapat dilakukan lebih cepat.

### Tujuan

1. Membangun pipeline pemrosesan data dan melatih dua model berbeda pada data tabular berskala besar untuk mengklasifikasikan hasil akhir belajar mahasiswa (`final_result`).
2. Membandingkan performa **XGBoost** dan **Feedforward Neural Network (MLP)** menggunakan metrik evaluasi standar (_Accuracy, Precision, Recall, F1-Score,_ dan _Confusion Matrix_).
3. Menyediakan aplikasi Web AI interaktif yang dilengkapi **Explainable AI (SHAP)** untuk menampilkan kontribusi setiap fitur terhadap hasil prediksi.

### Dataset

- **Sumber Dataset:** Open University Learning Analytics Dataset (OULAD) — Kaggle
- **Tabel yang Digunakan:** `studentAssessment.csv`, `assessments.csv`, `studentInfo.csv`, dan `courses.csv`
- **Ukuran Data Gabungan:** **173.912 baris × 20 kolom** (memenuhi syarat minimal Tabular Data UAP: min. 50.000 baris dan 12 kolom)
- **Target (`final_result`):** 4 kelas — `Pass`, `Distinction`, `Fail`, `Withdrawn`
- **Pembagian Data:** 80% Data Latih (**139.129 baris**) : 20% Data Uji (**34.783 baris**) menggunakan _stratified split_
- **Preprocessing:** Imputasi _missing values_ pada `score` (median), `date` (median), dan `imd_band` (modus); `StandardScaler` untuk fitur numerik; serta `OneHotEncoder` untuk fitur kategorikal (menghasilkan **57 fitur** setelah encoding)

---

## 2. Installation Steps

Ikuti langkah berikut untuk menjalankan aplikasi secara lokal:

1. **Clone repositori ini:**
   ```bash
   git clone [https://github.com/VHADSON/UAP-ML-Elearning-Performance.git](https://github.com/VHADSON/UAP-ML-Elearning-Performance.git)
   cd UAP-ML-Elearning-Performance
   ```
