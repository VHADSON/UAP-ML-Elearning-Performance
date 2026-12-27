# ELearn Analytics — Prediksi Hasil Akhir Belajar Mahasiswa (OULAD)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://uap-ml-elearning-performance-3n4wyffygzs5evny6cxtv7.streamlit.app/)

**Live Demo:** [https://uap-ml-elearning-performance-3n4wyffygzs5evny6cxtv7.streamlit.app/](https://uap-ml-elearning-performance-3n4wyffygzs5evny6cxtv7.streamlit.app/)

Proyek **UAP Machine Learning** untuk memprediksi hasil akhir belajar mahasiswa pada platform e-learning (`Pass`, `Distinction`, `Fail`, `Withdrawn`) menggunakan **XGBoost** dan **Feedforward Neural Network (MLP)**, dilengkapi penjelasan **Explainable AI (SHAP)** serta dashboard interaktif berbasis **Streamlit**.

---

## Ringkasan Dataset & Preprocessing

- **Sumber Data:** Open University Learning Analytics Dataset (OULAD) — gabungan 4 tabel: `studentAssessment.csv`, `assessments.csv`, `studentInfo.csv`, dan `courses.csv`.
- **Ukuran Dataset Gabungan:** `173,912` baris × `20` kolom.
- **Fitur Akhir (Pasca-Preprocessing):** `57` fitur (`8` numerik dengan `SimpleImputer(median)` + `StandardScaler`, dan `9` kategorikal dengan `SimpleImputer(most_frequent)` + `OneHotEncoder`).
- **Pembagian Data:** `80:20` Stratified Split (`Train: 139,129` baris | `Test: 34,783` baris) untuk menjaga proporsi kelas identik di kedua set.

### Penanganan _Missing Values_

| Kolom      | Jumlah Kosong | Persentase (%) | Strategi Imputasi       |
| :--------- | :-----------: | :------------: | :---------------------- |
| `score`    |      173      |     0.10%      | Median                  |
| `date`     |     2,865     |     1.65%      | Median                  |
| `imd_band` |     7,697     |     4.43%      | Modus (`most_frequent`) |

> Catatan distribusi fitur waktu: `date` memiliki Median `129` (Mean `130.6`) dengan pola _multimodal_, sedangkan `date_submitted` memiliki Median `116` (Mean `116.0`) dengan _outlier_ ekor panjang hingga sekitar hari ke-600.

### Distribusi Kelas Target (`final_result`)

| Kelas           | Jumlah Total | Persentase (%) | Train Set | Test Set |
| :-------------- | :----------: | :------------: | :-------: | :------: |
| **Pass**        |   106,021    |     60.96%     |  84,816   |  21,205  |
| **Fail**        |    28,466    |     16.37%     |  22,773   |  5,693   |
| **Distinction** |    26,330    |     15.14%     |  21,064   |  5,266   |
| **Withdrawn**   |    13,095    |     7.53%      |  10,476   |  2,619   |

---

## Hasil Evaluasi Model (Test Set: 34,783 Baris)

| Model                    |  Accuracy  | Precision (Weighted) | Recall (Weighted) | F1-Weighted |  F1-Macro  |   Prediksi Benar    |
| :----------------------- | :--------: | :------------------: | :---------------: | :---------: | :--------: | :-----------------: |
| **XGBoost** _(Terbaik)_  | **66.85%** |      **65.45%**      |    **66.85%**     | **61.65%**  | **44.76%** | **23,251 / 34,783** |
| **Feedforward NN (MLP)** |   66.33%   |        64.37%        |      66.33%       |   61.14%    |   44.02%   |   23,072 / 34,783   |

- **Selisih Performa:** **XGBoost** unggul tipis di seluruh metrik dengan selisih akurasi **+0.52%** (**+179** prediksi benar dibanding MLP).
- **Pelatihan MLP:** Kurva _training_ dan _validation_ terus membaik hingga **Best Epoch 25/25**.
- **Performa Recall per Kelas (_Confusion Matrix_):**
  - **XGBoost:** `Pass` **93.9%** · `Fail` **26.5%** · `Distinction` **26.4%** · `Withdrawn` **16.8%**
  - **MLP (FNN):** `Pass` **93.5%** · `Distinction` **27.2%** · `Fail` **23.8%** · `Withdrawn` **17.1%**
- **Temuan Penting (_Class Imbalance_):** Tingginya selisih antara `F1-Weighted` (`61.65%`) dan `F1-Macro` (`44.76%`) menunjukkan kedua model mengalami bias ke kelas mayoritas (`Pass`), di mana sekitar **65%–73%** data aktual kelas minoritas masih salah diprediksi sebagai `Pass`.

---

## Explainable AI (SHAP Global — XGBoost)

Lima fitur paling berpengaruh secara keseluruhan berdasarkan `mean(|SHAP value|)`:

1. **`score`** — paling dominan membedakan kelas `Distinction` dan `Fail`.
2. **`date_submitted`** — indikator terkuat untuk memprediksi kelas `Withdrawn`.
3. **`date`** — tenggat waktu asesmen.
4. **`highest_education_Lower Than A Level`** — latar belakang pendidikan.
5. **`weight`** — bobot asesmen.

---

## Fitur Aplikasi Web (Streamlit)

Akses langsung aplikasi di: **[ELearn Analytics — Streamlit App](https://uap-ml-elearning-performance-3n4wyffygzs5evny6cxtv7.streamlit.app/)**

- **Dashboard:** KPI terbaru, grafik _spline_ interaktif perbandingan 5 metrik (termasuk `F1-Macro`), _donut chart_ distribusi kelas, tabel performa per kelas, dan catatan analisis utama.
- **Prediksi Mahasiswa:** Simulasi prediksi real-time menggunakan **XGBoost** atau **MLP**, lengkap dengan probabilitas dan grafik **SHAP lokal** per mahasiswa.
- **Evaluasi Model & Transparansi Data:** Tabel perbandingan model, **Confusion Matrix** dengan jumlah dan persentase per baris aktual, tabel _missing values_, verifikasi _stratified split_, serta ringkasan Top 5 fitur SHAP global.
- **Riwayat Simulasi:** Mencatat seluruh hasil prediksi selama sesi berlangsung.

---

## Cara Menjalankan di Lokal

```bash
# 1. Install dependensi
pip install -r requirements.txt

# 2. Jalankan aplikasi Streamlit
streamlit run app.py
```
