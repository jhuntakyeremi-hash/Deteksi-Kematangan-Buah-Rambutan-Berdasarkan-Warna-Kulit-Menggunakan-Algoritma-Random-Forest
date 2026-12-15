# 🍈 Manual Book: Sistem Deteksi Kematangan Buah Rambutan

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web_Framework-black?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random_Forest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MobileNetV2-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image_Processing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

> **Judul Proyek:** Sistem Deteksi Kematangan Buah Rambutan Berdasarkan Warna Kulit Menggunakan Algoritma Random Forest Berbasis Web

---

## 📑 Daftar Isi
1. [Gambaran Umum Sistem](#-gambaran-umum-sistem)
2. [Arsitektur & Alur Kerja](#-arsitektur--alur-kerja)
3. [Spesifikasi Kebutuhan](#-spesifikasi-kebutuhan)
4. [Struktur Direktori Repositori](#-struktur-direktori-repositori)
5. [Panduan Instalasi (Clone & Setup)](#-panduan-instalasi-clone--setup)
6. [Pelatihan Model & Menjalankan Aplikasi](#-pelatihan-model--menjalankan-aplikasi)
7. [Akses Mobile (Smartphone PWA)](#-akses-mobile-smartphone-pwa)
8. [Panduan Penggunaan Fitur](#-panduan-penggunaan-fitur)
9. [Penanganan Kendala (Troubleshooting)](#-penanganan-kendala-troubleshooting)

---

## 📌 Gambaran Umum Sistem

Aplikasi ini merupakan sistem klasifikasi citra berbasis web (*Progressive Web App*) yang dirancang untuk menentukan tingkat kematangan buah rambutan secara otomatis ke dalam dua kategori: **Matang** dan **Mentah**.

Sistem menggunakan pendekatan **Two-Stage AI Pipeline**:
1. **Validasi Objek (*Object Gatekeeper*):** Menggunakan model *pre-trained* **MobileNetV2** (ImageNet) untuk memastikan citra yang dimasukkan adalah buah rambutan dan secara otomatis menolak objek asing (seperti durian, buah lain, wajah, atau benda mati).
2. **Klasifikasi Kematangan (*Maturity Classifier*):** Menggunakan algoritma **Random Forest Classifier** berdasarkan ekstraksi fitur statistik warna ruang **RGB** (*Red, Green, Blue*) dan **HSV** (*Hue, Saturation, Value*) pada area tengah citra (*Region of Interest / ROI*).

---

## ⚙️ Arsitektur & Alur Kerja

1. **Input Citra:** Pengguna mengunggah foto berformat `.jpg`/`.png` atau mengambil gambar langsung melalui *Live Webcam*.
2. **Validasi Objek:** MobileNetV2 memeriksa kelas visual objek. Jika terdeteksi bukan buah rambutan, sistem menghentikan proses dan menampilkan peringatan.
3. **Pra-pemrosesan (*Preprocessing*):** Citra diubah ukurannya menjadi $200 \times 200$ piksel dan dipotong **ROI 60% bagian tengah** untuk meminimalisir gangguan *background*.
4. **Ekstraksi Fitur Warna:** Menghitung nilai rata-rata ($\mu$) dan standar deviasi ($\sigma$) dari setiap kanal RGB dan HSV menjadi vektor numerik:
   $$X = [\mu_R, \mu_G, \mu_B, \sigma_R, \sigma_G, \sigma_B, \mu_H, \mu_S, \mu_V, \sigma_H, \sigma_S, \sigma_V]$$
5. **Klasifikasi Random Forest:** Model terlatih (`model_rf_rambutan.pkl`) memprediksi kelas kematangan beserta probabilitas keyakinan (*confidence score*).

---

## 💻 Spesifikasi Kebutuhan

* **Sistem Operasi:** Windows 10/11, Linux, atau macOS
* **Bahasa Pemrograman:** Python 3.8 – 3.11
* **Perangkat Keras:** Prosesor minimal Intel Core i3 / AMD Ryzen 3, RAM minimal 4 GB (disarankan 8 GB)
* **Browser:** Google Chrome, Microsoft Edge, atau Safari versi terbaru

---

## 📂 Struktur Direktori Repositori

```text
deteksi_rambutan/
├── dataset/                  # Dataset citra pelatihan (opsional diunggah ke GitHub)
│   ├── matang/               # Kumpulan foto rambutan matang (dominan merah)
│   └── mentah/               # Kumpulan foto rambutan mentah (dominan hijau)
├── static/
│   └── uploads/              # Folder penyimpanan sementara gambar yang diuji
├── templates/
│   └── index.html            # Antarmuka web responsif (HTML + Tailwind CSS + JS)
├── app.py                    # Server utama Flask & logika inferensi AI
├── train_model.py            # Skrip ekstraksi fitur & pelatihan Random Forest
├── model_rf_rambutan.pkl     # File bobot model Random Forest terlatih
└── MANUAL_BOOK.md            # Dokumentasi panduan penggunaan aplikasi
```

---

## 🚀 Panduan Instalasi (Clone & Setup)

### 1. Clone Repositori GitHub
Buka terminal / Command Prompt / Git Bash, lalu jalankan perintah berikut:
```bash
git clone https://github.com/username-anda/nama-repositori-anda.git
cd nama-repositori-anda
```
*(Sesuaikan URL dengan alamat repositori GitHub Anda).*

### 2. Membuat Virtual Environment (Opsional & Disarankan)
```bash
python -m venv venv
# Aktivasi di Windows:
venv\Scripts\activate
# Aktivasi di Linux/macOS:
source venv/bin/activate
```

### 3. Instalasi Dependensi Library
```bash
pip install flask opencv-python scikit-learn numpy joblib tensorflow
```

---

## 🛠️ Pelatihan Model & Menjalankan Aplikasi

### 1. Melatih Model Random Forest (`train_model.py`)
Jika Anda menambahkan atau memperbarui citra pada folder `dataset/matang` dan `dataset/mentah`, jalankan perintah pelatihan ulang:
```bash
python train_model.py
```
Perintah ini akan menghasilkan/memperbarui berkas **`model_rf_rambutan.pkl`**.

### 2. Menjalankan Server Web (`app.py`)
```bash
python app.py
```
Tunggu hingga terminal menampilkan pesan server aktif:
```text
* Running on http://127.0.0.1:5000
```
Buka browser pada komputer Anda dan akses alamat **`http://127.0.0.1:5000`**.

---

## 📱 Akses Mobile (Smartphone PWA)

Untuk mengakses aplikasi dan menggunakan kamera langsung melalui smartphone:
1. Pastikan `python app.py` sedang berjalan di **Visual Studio Code**.
2. Buka panel bawah VS Code, pindah ke tab **Ports** (di sebelah tab **Terminal**).
3. Klik **Forward a Port**, masukkan port **`5000`**, lalu tekan **Enter**.
4. Klik kanan pada kolom *Visibility* (`Private`) > pilih **Port Visibility > Public**.
5. Salin tautan HTTPS yang dihasilkan (`https://xxxxxxx-5000.asse.devtunnels.ms`) dan buka melalui **Google Chrome** di smartphone.
6. *(Opsional)* Ketuk menu **`⋮`** di Chrome HP > pilih **Instal dan buat pintasan** untuk memasangnya sebagai aplikasi layar utama (*PWA*).

---

## 📖 Panduan Penggunaan Fitur

### A. Unggah Gambar (`📁 Foto / Galeri HP`)
1. Pilih tab **📁 Foto / Galeri HP**.
2. Klik kotak area unggah dan pilih foto buah rambutan (`.jpg`, `.jpeg`, atau `.png`).
3. Pastikan buah berada di tengah bingkai dan pencahayaan memadai, lalu klik **"Analisis Tingkat Kematangan"**.

### B. Kamera Langsung (`📷 Live Webcam`)
1. Pilih tab **📷 Live Webcam** dan izinkan akses kamera pada browser.
2. Posisikan buah rambutan tepat di dalam **kotak panduan putus-putus** di tengah layar.
3. Klik **"📸 Ambil Foto & Analisis"**.

### C. Membaca Hasil Output
* **Valid (Buah Rambutan):** Menampilkan status **`MATANG`** (merah) atau **`MENTAH`** (hijau), persentase *Confidence Score*, grafik batang perbandingan probabilitas, serta nilai rata-rata **RGB** dan **HSV**.
* **Ditolak (Bukan Rambutan):** Menampilkan kotak peringatan merah jika objek bukan buah rambutan.

---

## 🔧 Penanganan Kendala (Troubleshooting)

| Kendala | Penyebab | Solusi |
| :--- | :--- | :--- |
| **Gagal terhubung di HP** | Server mati atau *Port Visibility* masih `Private`. | Pastikan `python app.py` aktif dan ubah visibilitas port `5000` menjadi **Public**. |
| **Webcam tidak terbuka di HP** | Koneksi menggunakan HTTP biasa (`http://`). | Gunakan tautan **`https://...devtunnels.ms`** dari VS Code Port Forwarding. |
| **Foto rambutan asli tertolak** | Buah terlalu kecil/jauh di pinggir frame (keluar dari ROI 60% tengah). | Ambil foto dengan jarak lebih dekat agar buah berada tepat di tengah bingkai. |
| **`FileNotFoundError: .pkl`** | Model belum dilatih sebelum menjalankan server. | Jalankan `python train_model.py` terlebih dahulu. |
