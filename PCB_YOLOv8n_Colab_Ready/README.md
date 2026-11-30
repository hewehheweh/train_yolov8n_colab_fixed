# PCB YOLOv8n Training

Proyek untuk menyiapkan dataset DeepPCB, melatih YOLOv8n, mengevaluasi model, dan mencadangkan `best.pt` menggunakan Google Colab.

## Struktur
- `notebooks/train_yolov8n_colab.ipynb`: notebook Colab bertahap.
- `scripts/prepare_deeppcb.py`: konversi anotasi DeepPCB ke format YOLO.
- `scripts/check_dataset.py`: validasi struktur dan label.
- `scripts/train.py`: training YOLOv8n.
- `scripts/evaluate.py`: evaluasi Precision, Recall, F1, mAP50, mAP50-95.
- `scripts/benchmark.py`: pengukuran waktu inferensi.
- `configs/deep_pcb.yaml`: contoh konfigurasi kelas.

## Kelas DeepPCB
ID YOLO 0-5: `open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`.

Pastikan urutan kelas sesuai dengan label pada salinan dataset yang digunakan. Script konversi mendukung label angka 1-6 maupun nama kelas, tetapi tetap periksa hasil label dan dokumentasi dataset sebelum training.

## Catatan
- Notebook tidak menggunakan string `\\n` sebagai pemisah perintah. Setiap instruksi dijalankan pada cell terpisah.
- Training menggunakan bobot awal `yolov8n.pt` (transfer learning), bukan melatih arsitektur dari bobot acak.
- Periksa lisensi dataset dan ketentuan penggunaan model sebelum publikasi.
- Jangan mengunggah dataset besar atau bobot model ke GitHub tanpa memeriksa lisensinya.
