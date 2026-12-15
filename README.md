# PneumoLite

**Aplikasi klasifikasi pneumonia dari foto rontgen dada berbasis CNN ringan**
(Depthwise Separable Convolution dan Magnitude Pruning)

PneumoLite mengklasifikasikan foto rontgen dada ke dalam tiga kategori: **normal**, **pneumonia bakteri**, dan **pneumonia virus**. Aplikasi menggunakan model CNN yang telah dikompresi sehingga ringan disimpan dan dapat diakses melalui ponsel maupun komputer.

> ⚠️ **Prototipe penelitian (TKT 3).** Model dilatih pada foto rontgen dada anak (usia 1–5 tahun). Hasil aplikasi bukan diagnosis medis dan tidak menggantikan pemeriksaan dokter.

---

## Fitur

- **Pemeriksaan satu foto** melalui galeri atau kamera, dengan jendela pop-up dan tombol *Periksa Sekarang*.
- **Pemeriksaan banyak foto** yang berjalan di latar belakang; tab lain tetap dapat dibuka selama proses berlangsung.
- **Penolakan otomatis foto yang bukan rontgen dada** melalui dua lapis pemeriksaan:
  1. pemeriksaan warna, kontras, dan proporsi foto;
  2. pemeriksaan pola menggunakan jarak Mahalanobis pada fitur lapisan tersembunyi model terhadap data latih (ambang: persentil ke-99 data validasi).
- **Tingkat kemungkinan per kategori** beserta peringatan bila hasil kurang meyakinkan; hasil ditampilkan sebagai perkiraan model, bukan diagnosis.
- **Riwayat pemeriksaan** dan ekspor hasil ke CSV.
- **Ringkasan hasil penelitian** di dalam aplikasi.
- Tampilan responsif untuk ponsel dan komputer, dengan huruf besar dan bahasa yang mudah dipahami.

## Model

| Komponen | Keterangan |
|---|---|
| Arsitektur | CNN empat blok (32–64–128–256 filter) dengan Depthwise Separable Convolution |
| Kompresi | Magnitude pruning 50% dengan fine-tuning (mask dijaga selama fine-tuning) |
| Masukan | Citra grayscale 224 × 224 piksel, dinormalisasi ke [0, 1] |
| Jumlah parameter | 80.268 (81% lebih sedikit daripada CNN baseline) |
| Ukuran bobot terkompresi (gzip) | ± 178 KB |
| File model | `dsc_p50_s42.keras` (seed 42) |

### Hasil pengujian (810 citra uji)

| Model | Akurasi | Parameter |
|---|---|---|
| CNN baseline | 77,48% (rerata 5 seed) | 422.563 |
| CNN + DSC | 75,53% (rerata 5 seed) | 80.268 |
| **DSC + pruning 50%** (digunakan) | **73,38%** (rerata 5 seed); **76,4%** (seed 42) | 80.268 |
| DSC + pruning 70% | 69,28% (rerata 5 seed) | 80.268 |
| ResNet50 | 77,78% (seed 42) | 23.850.371 |
| MobileNetV2 | 77,53% (seed 42) | ± 2,42 juta |

Pneumonia virus merupakan kategori tersulit bagi seluruh model. Hasil berasal dari satu sumber data publik dan belum divalidasi secara eksternal maupun klinis.

## Data

Model dilatih menggunakan *Chest X-Ray Images (Pneumonia)* (Kaggle, Paul Mooney; diturunkan dari Kermany et al., 2018). Setelah penghapusan duplikat diperoleh 5.824 citra unik, yang dibagi berdasarkan kelompok identitas menjadi 4.121 data latih, 893 data validasi, dan 810 data uji. Citra tidak disertakan dalam repositori ini.

## Struktur repositori

```
app.py                  Aplikasi Streamlit
requirements.txt        Daftar pustaka
dsc_p50_s42.keras       Model DSC + pruning 50% (seed 42)
ood_stats.npz           Statistik penyaring foto bukan rontgen (lapis 2)
.streamlit/config.toml  Pengaturan tampilan
```

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Saat pertama kali dijalankan, server memuat TensorFlow ke memori. Proses ini hanya terjadi sekali; pemeriksaan selanjutnya berlangsung kurang dari satu detik per foto.

## Tim peneliti

**Tim pelaksana**

- Arisman — Universitas Mikroskil (ketua)
- Nuraina — Universitas Mikroskil
- Kelvin — Universitas Mikroskil

**Pendampingan akademik**

- Frans Mikael Sinaga — Universitas Pelita Harapan
- Nurhayati — Universitas Mikroskil

## Pendanaan

Penelitian Dosen Pemula (PDP) melalui platform BIMA, Kementerian Pendidikan Tinggi, Sains, dan Teknologi Republik Indonesia, Tahun 2026.

## Data dan kode penelitian

Kode eksperimen, bobot model, dan hasil per-run tersedia di Zenodo: https://doi.org/10.5281/zenodo.24900553
