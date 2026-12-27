<div align="center">

# 🎓 ELearn Analytics

### Prediksi Hasil Belajar Mahasiswa di Platform E-Learning

Aplikasi Web AI interaktif untuk memprediksi hasil akhir belajar mahasiswa (**Pass**, **Distinction**, **Fail**, **Withdrawn**) pada platform _e-learning_ menggunakan perbandingan **XGBoost** & **Feedforward Neural Network (MLP)** yang dilengkapi **Explainable AI (SHAP)**.

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-1D3A2A?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-2F6649?style=for-the-badge&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-66.85%25-3A815C?style=for-the-badge&logo=xgboost&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MLP%2066.06%25-4A8B71?style=for-the-badge&logo=tensorflow&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-E2B463?style=for-the-badge&logoColor=white)

<br/>

[**🚀 Live Demo**](#-5-live-demo-link) • [**📖 Deskripsi Proyek**](#-1-project-description) • [**⚙️ Instalasi**](#-2-installation-steps) • [**🤖 Model**](#-3-model-description) • [**📊 Hasil & Analisis**](#-4-results-and-analysis)

</div>

---

## 📖 1. Project Description

### Latar Belakang

Pembelajaran daring melalui platform _e-learning_ (Learning Management System) menghasilkan data interaksi, profil demografi, dan riwayat asesmen mahasiswa dalam jumlah besar. Mendeteksi potensi kegagalan belajar sejak dini sangat penting bagi institusi pendidikan agar dapat memberikan intervensi tepat waktu kepada mahasiswa yang berisiko gagal (_Fail_) atau mengundurkan diri (_Withdrawn_).

### Tujuan Pengembangan

- Membangun _pipeline preprocessing_ dan melatih **2 model berbeda** pada data tabular berskala besar untuk mengklasifikasikan hasil akhir belajar mahasiswa (`final_result`).
- Membandingkan performa **XGBoost** dan **Feedforward Neural Network (MLP)** secara objektif menggunakan metrik _Accuracy, Precision, Recall, F1-Score,_ dan _Confusion Matrix_.
- Menghadirkan antarmuka Web AI modern berbasis **Streamlit** yang dilengkapi visualisasi interaktif serta **Explainable AI (SHAP)** untuk menjelaskan keputusan model secara transparan.

### Ringkasan Dataset

| Informasi          | Detail                                                                                          |
| :----------------- | :---------------------------------------------------------------------------------------------- |
| **Sumber Dataset** | Open University Learning Analytics Dataset (OULAD) — Kaggle                                     |
| **Tabel Gabungan** | `studentAssessment.csv`, `assessments.csv`, `studentInfo.csv`, `courses.csv`                    |
| **Ukuran Data**    | **173.912 baris × 20 kolom** _(memenuhi syarat UAP: min. 50.000 baris & 12 kolom)_              |
| **Kelas Target**   | `Pass`, `Distinction`, `Fail`, `Withdrawn` (4 kelas)                                            |
| **Split Data**     | 80% Training (**139.129 baris**) : 20% Testing (**34.783 baris**) — _Stratified_                |
| **Preprocessing**  | Imputasi median/modus, `StandardScaler` (numerik), `OneHotEncoder` (kategorikal) → **57 fitur** |

---

## ⚙️ 2. Installation Steps

Ikuti langkah berikut untuk menjalankan **ELearn Analytics** secara lokal di komputer Anda:

1. **Clone repositori ini:**
   ```bash
   git clone [https://github.com/VHADSON/UAP-ML-Elearning-Performance.git](https://github.com/VHADSON/UAP-ML-Elearning-Performance.git)
   cd UAP-ML-Elearning-Performance
   ```
