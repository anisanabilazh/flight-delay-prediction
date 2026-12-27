# Prediksi Keterlambatan Penerbangan (Flight Delay Analytics)

Aplikasi web berbasis **Flask** untuk memprediksi keterlambatan penerbangan (>15 menit) menggunakan dua arsitektur *deep learning* untuk data tabular: **Feedforward Neural Network (FNN)** berbasis PyTorch dan **TabNet** (`pytorch-tabnet`). Proyek ini dikembangkan untuk memenuhi **Ujian Akhir Praktikum (UAP) Praktikum Pembelajaran Mesin**, Laboratorium Informatika, **Universitas Muhammadiyah Malang (UMM)**.

---

## Identitas Pengembang

| Informasi | Detail |
| :--- | :--- |
| **Nama** | Anisa Nabila |
| **NIM** | `202310370311435` |
| **Kelas** | A |
| **Program Studi** | Teknik Informatika — Universitas Muhammadiyah Malang |
| **Mata Kuliah** | Praktikum Pembelajaran Mesin (UAP 2026) |
| **Repositori GitHub** | https://github.com/anisanabilazh/flight-delay-prediction |

---

## 1. Latar Belakang & Deskripsi Proyek

Keterlambatan penerbangan berdampak langsung pada operasional maskapai, pengelolaan jadwal bandara, serta kenyamanan penumpang. Proyek ini bertujuan membangun sistem prediksi berbasis web yang dapat mengestimasi risiko keterlambatan kedatangan (>15 menit) hanya berdasarkan informasi **jadwal pra-keberangkatan** (tanpa bergantung pada fitur *real-time* yang baru diketahui saat pesawat sudah beroperasi).

- **Sumber Dataset:** US DOT Flight Delays Dataset 2015 (Kaggle / U.S. Department of Transportation)
- **Ukuran Data Awal:** ~5.819.079 baris dengan 31 kolom tabular
- **Karakteristik Target:** Ketidakseimbangan kelas (*class imbalance*) dengan proporsi sekitar **17,92% penerbangan terlambat** dan **82,08% tepat waktu**.
- **Fitur Utama yang Digunakan:**
  - **Kategorikal:** `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`
  - **Numerikal:** `MONTH`, `DAY`, `DAY_OF_WEEK`, `FLIGHT_NUMBER`, `SCHEDULED_DEPARTURE`, `SCHEDULED_TIME`, `SCHEDULED_ARRIVAL`, `DISTANCE`, `DEP_HOUR`, `ARR_HOUR`, `IS_WEEKEND`

---

## 2. Alur Pengerjaan Proyek

Berikut tahapan pengerjaan mulai dari eksplorasi data hingga implementasi aplikasi web:

1. **Eksplorasi Data & Pengecekan Lingkungan (`cek_dataset.py`, `cek_library.py`, `eda_flight_delays.py`, `visualisasi_eda.py`)**
   - Memeriksa ukuran dataset, tipe data, *missing values*, serta distribusi kelas keterlambatan.
   - Menghasilkan visualisasi EDA statis yang disimpan di folder `results/`, meliputi:
     - `distribusi_keterlambatan.png` (distribusi waktu keterlambatan)
     - `persentase_keterlambatan.png` (proporsi kelas tepat waktu vs terlambat)
     - `missing_values_visualisasi.png` (10 kolom dengan nilai kosong tertinggi)
     - `missing_values.csv` (rekap jumlah nilai kosong)

2. **Preprocessing Data (`preprocessing_flights.py`)**
   - Membersihkan data dari fitur yang berpotensi menyebabkan *data leakage* (informasi yang baru muncul setelah keberangkatan/kedatangan).
   - Membentuk fitur turunan berbasis waktu (`DEP_HOUR`, `ARR_HOUR`, `IS_WEEKEND`) untuk membantu model menangkap pola jam sibuk dan akhir pekan.
   - Melakukan *encoding* pada fitur kategorikal serta *scaling* pada fitur numerikal, lalu menyimpan objek transformasinya ke `models/preprocessor.joblib` agar proses inferensi di aplikasi web menggunakan skala yang persis sama dengan saat pelatihan.
   - Membagi data secara temporal dengan menjadikan **bulan 11–12 sebagai data uji (*test set*)** agar evaluasi lebih realistis terhadap prediksi jadwal di masa mendatang.

3. **Pelatihan & Optimasi Threshold Model (`train_models.py`)**
   - Melatih dua arsitektur *deep learning* tabular secara paralel: **FNN (`models/fnn_model.pt`)** dan **TabNet (`models/tabnet_model.zip`)**.
   - Karena dataset mengalami *class imbalance*, penentuan label akhir (`Terlambat` / `Tidak Terlambat`) tidak menggunakan ambang bawaan `0.5`, melainkan **threshold keputusan yang dioptimalkan** berdasarkan evaluasi performa pada masing-masing model (`0.34` untuk FNN dan `0.20` untuk TabNet).
   - Menyimpan seluruh hasil perbandingan metrik ke `results/model_comparison.json`.

4. **Pengembangan Dashboard Web Flask (`web/flask_app.py`, `web/templates/index.html`)**
   - Membangun *backend* Flask yang memuat `fnn_model.pt`, `tabnet_model.zip`, `preprocessor.joblib`, serta daftar maskapai (`dataset/airlines.csv`) dan bandara (`dataset/airports.csv`) untuk mengisi *dropdown* input secara dinamis.
   - Menyediakan antarmuka interaktif berbasis HTML/CSS/JavaScript dengan fitur:
     - Form input jadwal penerbangan dengan *preset* rute cepat.
     - Prediksi paralel dari **FNN** dan **TabNet** lengkap dengan probabilitas, *badge* risiko, dan status konsensus antar-model.
     - Visualisasi grafik perbandingan probabilitas terhadap *threshold* menggunakan **Chart.js**.
     - Tab **EDA** yang menampilkan grafik analisis data dari folder `results/`.

5. **Dokumentasi & Pengujian Lokal**
   - Menguji seluruh *endpoint* aplikasi secara lokal di `http://127.0.0.1:5000` (memastikan status `200 OK` untuk halaman utama dan aset visualisasi EDA).
   - Menyusun `.gitignore` untuk mengecualikan file berukuran besar (`dataset/flights.csv`, `data_processed/`, `notebooks/`, `.venv/`, `__pycache__/`) sebelum repositori di-push ke GitHub.

---

## 3. Deskripsi Model

- **Feedforward Neural Network (FNN) — `models/fnn_model.pt`**
  - Arsitektur *Multi-Layer Perceptron* (MLP) berbasis **PyTorch** dengan susunan: `Linear(in, 256) → BatchNorm1d → ReLU → Dropout(0.3) → Linear(256, 128) → BatchNorm1d → ReLU → Dropout(0.2) → Linear(128, 1)`.
  - Menggunakan fungsi aktivasi *sigmoid* saat inferensi untuk mengeluarkan nilai probabilitas keterlambatan.
  - Menggunakan *threshold* keputusan optimal **`0.34`**.

- **TabNet — `models/tabnet_model.zip`**
  - Arsitektur *deep learning* khusus data tabular dari pustaka **`pytorch-tabnet`** yang memanfaatkan mekanisme *sequential attention* untuk memilih fitur paling relevan di setiap langkah keputusan.
  - Menggunakan *threshold* keputusan optimal **`0.20`**.

- **Preprocessor — `models/preprocessor.joblib`**
  - Menyimpan *pipeline* transformasi fitur kategorikal dan numerikal agar setiap input dari pengguna pada antarmuka web diproses dengan cara yang konsisten dengan data pelatihan.

---

## 4. Hasil Evaluasi dan Analisis

Evaluasi dilakukan pada data uji (**bulan 11–12**) dengan memprioritaskan metrik yang sesuai untuk data tidak seimbang: **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, dan **PR-AUC**.

| Model | Threshold | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Waktu Latih (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FNN** | 0.34 | 0.1983 | 0.7465 | 0.3133 | 0.5801 | 0.2079 | 196.81 |
| **TabNet** | 0.20 | 0.1856 | 0.0488 | 0.0772 | 0.5178 | 0.1795 | 215.20 |

### Analisis Hasil
- **Dampak Ketimpangan Kelas:** Dengan hanya ~17,92% penerbangan terlambat, metrik akurasi saja dapat menyesatkan. Oleh karena itu, perbandingan performa berfokus pada **F1-Score** dan **PR-AUC**.
- **Keunggulan FNN:** Pada *threshold* `0.34`, model **FNN** mengungguli TabNet di seluruh metrik evaluasi (F1-Score **0.3133** vs **0.0772**, PR-AUC **0.2079** vs **0.1795**, ROC-AUC **0.5801** vs **0.5178**) sekaligus memiliki waktu latih lebih cepat (**196,81 detik** vs **215,20 detik**).
- **Trade-off Precision & Recall:** FNN mampu menangkap sebagian besar kasus keterlambatan (*recall* `0.7465`) meskipun *precision* relatif rendah (`0.1983`). Sebaliknya, TabNet pada *threshold* `0.20` menghasilkan *recall* yang sangat rendah (`0.0488`), sehingga mayoritas penerbangan yang sebenarnya terlambat tidak terdeteksi.
- **Keterbatasan Fitur Pra-Keberangkatan:** Performa kedua model yang masih moderat merupakan hal yang wajar pada prediksi berbasis jadwal semata, karena belum menyertakan faktor eksternal *real-time* seperti cuaca ekstrem, kepadatan antrean landasan pacu, maupun efek domino keterlambatan pesawat sebelumnya.

---

## 5. Langkah Instalasi & Menjalankan Lokal

Pastikan **Python 3.10+** sudah terpasang di perangkat.

```powershell
git clone (https://github.com/anisanabilazh/flight-delay-prediction.git)
cd flight-delay-prediction
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m flask --app web.flask_app run --debug --host 127.0.0.1 --port 5000
```

Setelah server aktif, buka browser dan akses **`http://127.0.0.1:5000`**.

---

### Grafik & Artefak Evaluasi
- ![Distribusi Keterlambatan](results/distribusi_keterlambatan.png)
- ![Proporsi Kelas Target](results/persentase_keterlambatan.png)
- ![Visualisasi Missing Values](results/missing_values_visualisasi.png)


---

## 6. Live Demo & Repositori

- **Streamlit Cloud (Live Demo):** https://flight-delay-uap-anisa.streamlit.app
- **Local Flask Mirror (UAP Primary Demo):** `http://127.0.0.1:5000` (menjalankan antarmuka Flask penuh + inferensi FNN & TabNet secara lokal, dilengkapi rekaman layar sebagai cadangan)
- **Repository:** https://github.com/anisanabilazh/flight-delay-prediction

> **Catatan Hosting & Kompatibilitas:** Aplikasi inti dirancang dengan Flask + PyTorch (`FNN` & `TabNet`). Pada percobaan *deployment* gratis lintas *platform*:
> - **PythonAnywhere:** gagal saat instalasi/penyimpanan wheel `torch` (>512 MB, `[Errno 122]`).
> - **Render:** terhambat verifikasi metode pembayaran/kartu.
> - **Hugging Face Spaces:** alur *hosting* gratis lebih diarahkan ke Gradio/Docker berbayar untuk eksekusi Flask aktif.
> - **Streamlit Community Cloud:** berhasil jalan di Python 3.14 setelah *unpin* `torch`, namun tetap memakai *local Flask mirror* sebagai acuan utama saat sidang UAP.
---

## 7. Struktur Proyek

```text
flight-delay-prediction/
├── dataset/
│   ├── airlines.csv
│   └── airports.csv
├── models/
│   ├── fnn_model.pt
│   ├── preprocessor.joblib
│   └── tabnet_model.zip
├── results/
│   ├── distribusi_keterlambatan.png
│   ├── missing_values.csv
│   ├── missing_values_visualisasi.png
│   ├── model_comparison.json
│   └── persentase_keterlambatan.png
├── web/
│   ├── flask_app.py
│   └── templates/
│       └── index.html
├── .gitignore
├── cek_dataset.py
├── cek_library.py
├── eda_flight_delays.py
├── preprocessing_flights.py
├── Procfile
├── README.md
├── requirements.txt
├── train_models.py
└── visualisasi_eda.py
```
