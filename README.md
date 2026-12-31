# Sistem Deteksi dan Sortasi Kualitas Biji Kopi Robusta (OpenCV + Flask)

Aplikasi prototipe **Sistem Visual Cerdas (SVC)** berbasis pengolahan citra digital klasik (**OpenCV / `cv2`, NumPy, Pillow**) dengan antarmuka web **Flask**. Dirancang untuk memenuhi cakupan mata kuliah tanpa mewajibkan pelatihan model CNN/YOLO di tahap awal, namun tetap modular bila ingin dikembangkan lebih lanjut.

## Fitur Utama
- **Mode Unggah dari Galeri (`POST /api/analyze`):** Memproses foto nampan/baki biji kopi, menyimpan hasil beranotasi dan ringkasan JSON ke `outputs/uploads/`, serta menampilkan kotak deteksi di browser.
- **Mode Live Kamera (`GET /video_feed` & `/api/live_summary`):** Streaming MJPEG dari webcam dengan pembaruan ringkasan QC berkala.
- **Label Ramah Operator:** `Normal`, `Biji Hitam`, dan `Biji Pecah`, lengkap dengan status batch (`Lolos QC` / `Perlu Sortasi Ulang`).
- **Ekspor CSV (`POST /api/export-csv`):** Mengunduh ringkasan hasil (`ringkasan_qc_robusta.csv`).
- **Kalibrasi Collapsible:** Parameter `min_area`, `max_area`, dan `dark_v_thresh` disembunyikan di balik *Detail Teknis & Kalibrasi*.

## Struktur Folder
```text
241220064_asn_svc/
├── app.py
├── sortasi_kopi_mvp.py
├── requirements.txt
├── .gitignore
└── templates/
    └── index.html
