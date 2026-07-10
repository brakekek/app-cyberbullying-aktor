# Pipeline Analisis Cyberbullying — Data Primer Instagram

**Penelitian:** Rekonstruksi Kronologi dan Analisis Relasi Aktor pada Bukti Digital
Cyberbullying Berdasarkan Standar Chain of Custody

## Urutan Eksekusi

| Skrip | Fungsi | Input | Output |
|---|---|---|---|
| `01_cleaning_flattening.py` | Flatten struktur reply bersarang dari 3 berkas JSON mentah Instagram, bersihkan teks (hapus emoji/URL/mention, normalisasi elongasi), konversi timestamp WIB/UTC, hitung hash SHA-256 | 3× `*_comments.json` | `cleaned_comments.csv` (10.338 baris) |
| `02_lexicon_labeling.py` | Beri label cyberbullying/non-cyberbullying via leksikon kata kunci bahasa Indonesia (6 kategori, 297 kata kunci berbobot) | `cleaned_comments.csv` | `labeled_comments.csv` |
| `03_actor_graph_construction.py` | Bangun graf relasi aktor dari struktur REPLY asli + MENTION ter-resolve, hitung sentralitas (degree/betweenness/closeness/clustering), deteksi komunitas (Louvain) | `labeled_comments.csv` | `actor_nodes.csv`, `actor_edges.csv` |
| `04a_baseline_models_svm_nb_rf_xgb.py` | Latih XGBoost (model utama berbasis teks, **dilaporkan di artikel**) + SVM, NB, RF sebagai base learner internal meta-learner Hybrid | `labeled_comments.csv` | `_checkpoint_results.json`, `_checkpoint_tfidf.pkl` |
| `04b_lstm_manual_numpy.py` | Latih LSTM (base learner internal untuk meta-learner Hybrid; **tidak dilaporkan** sebagai model perbandingan di artikel) | checkpoint dari 04a | update `_checkpoint_results.json` |
| `04c_gnn_manual_numpy.py` | Latih & evaluasi GNN berbasis relasi aktor saja (message-passing manual, 2-layer graph convolution) | `actor_nodes.csv`, `actor_edges.csv` | update `_checkpoint_results.json` |
| `04d_hybrid_ensemble_gnn.py` | Latih & evaluasi model usulan: stacking meta-learner (XGBoost) atas 5 prediksi model teks (out-of-fold) + fitur graf | semua checkpoint | update `_checkpoint_results.json` |
| `05_build_dataset_excel.py` | Konsolidasikan seluruh hasil ke satu workbook Excel | semua CSV + `_checkpoint_results.json` | `Dataset_Cyberbullying_Instagram_Primer.xlsx` |
| `06_build_visualizations.py` | Hasilkan 6 gambar untuk artikel: graf relasi aktor, timeline volume komentar, distribusi label & sub-tipe, perbandingan metrik 3 model (XGBoost, GNN, Hybrid), confusion matrix XGBoost vs Hybrid, feature importance meta-learner | `labeled_comments.csv`, `actor_nodes.csv`, `actor_edges.csv`, `_checkpoint_results.json` | 6× berkas `.png` |

## Cara Menjalankan

```bash
pip install xgboost imbalanced-learn networkx scikit-learn pandas numpy openpyxl matplotlib --break-system-packages

python3 01_cleaning_flattening.py
python3 02_lexicon_labeling.py
python3 03_actor_graph_construction.py
python3 04a_baseline_models_svm_nb_rf_xgb.py
python3 04b_lstm_manual_numpy.py
python3 04c_gnn_manual_numpy.py
python3 04d_hybrid_ensemble_gnn.py
python3 05_build_dataset_excel.py
python3 06_build_visualizations.py
```

**Catatan path**: skrip menggunakan path absolut `/home/claude/cb_pipeline/` dan
`/mnt/user-data/uploads/` yang spesifik untuk environment ini. Untuk menjalankan di
komputer lokal, sesuaikan variabel path (`BASE`, `SOURCE_FILES`, `UPLOAD_DIR`, `OUT_DIR`, dll.)
di awal masing-masing skrip.

## Daftar Gambar yang Dihasilkan (`06_build_visualizations.py`)

| Berkas Output | Digunakan sebagai | Isi |
|---|---|---|
| `chart_timeline_volume.png` | Gambar 2 | Volume komentar per bulan (bar chart bertumpuk CB/non-CB) berdasarkan timestamp WIB asli |
| `chart_distribusi_label.png` | Gambar 3 | Donut chart distribusi label + bar chart horizontal sub-tipe cyberbullying |
| `graf_relasi_aktor.png` | Gambar 4 (versi utama, dipakai di artikel) | Graf relasi aktor — **hanya 28 komponen berukuran ≥6 aktor** (377 dari 860 aktor terhubung), disusun sebagai grid cluster "bunga matahari" dengan Ring Leader di tengah; label username terbaca jelas karena populasi ditapis |
| `graf_relasi_aktor_grid_lengkap.png` | Lampiran/suplemen (opsional) | Graf relasi aktor — **seluruh 860 aktor & 230 komponen** ditata dua-zona: komponen ≥4 aktor (grid lebar) dan pasangan/triplet 2-3 aktor (grid padat); lebih lengkap namun label lebih kecil karena populasi penuh |
| `chart_perbandingan_model.png` | Gambar 5 | Bar chart Precision/Recall/F1/AUC-ROC untuk tiga model yang dilaporkan (XGBoost, GNN, Hybrid) |
| `chart_confusion_matrix.png` | Gambar 6 | Heatmap confusion matrix berdampingan: XGBoost vs Hybrid Ensemble+GNN |
| `chart_feature_importance.png` | Gambar 7 | Bar chart horizontal feature importance meta-learner Hybrid, dibedakan warna sinyal teks vs graf |

**Catatan tentang dua versi graf relasi aktor**: `graf_relasi_aktor.png` (komponen besar saja)
dipilih sebagai Gambar 4 utama di artikel karena lebih terbaca — populasi 860 aktor penuh
akan membuat label username tumpang-tindih jika dipaksa dalam satu kanvas. Versi
`graf_relasi_aktor_grid_lengkap.png` tersedia sebagai dokumentasi lengkap/lampiran bagi
pembaca yang ingin melihat seluruh 230 komponen termasuk pasangan-pasangan kecil yang
tidak ditampilkan pada versi utama.

## Keterbatasan Metodologis Utama (untuk diungkapkan di artikel)

1. **Pelabelan otomatis via leksikon** (bukan anotasi manual oleh ahli forensik/linguistik
   bersertifikat) — berpotensi miss-classify sarkasme implisit, ironi, atau konteks budaya
   yang tidak tertangkap kata kunci eksplisit.
2. **LSTM dan GNN diimplementasikan manual dengan NumPy**, bukan framework deep learning
   standar (PyTorch/TensorFlow), karena keterbatasan ruang penyimpanan pada environment
   komputasi yang digunakan. Implementasi tetap mengikuti prinsip matematis yang sama
   (backpropagation through time untuk LSTM, message-passing untuk GNN) namun tidak
   dioptimasi untuk skala produksi.
3. **GNN (relasi aktor saja) menghasilkan performa lemah** (F1=0.1684, AUC-ROC=0.478)
   karena 90,9% aktor terisolasi dalam graf relasi (komentar root tanpa reply/mention
   yang dapat di-resolve ke aktor lain dalam dataset). Ini adalah temuan substantif, bukan
   kegagalan implementasi — mengindikasikan bahwa pada korpus komentar Instagram acak,
   sinyal struktural murni tidak cukup tanpa didukung sinyal konten teks.
4. **Model Hybrid Ensemble+GNN menyamai (bukan mengungguli) XGBoost murni pada F1-score**
   (0.8969 XGBoost vs 0.8895 Hybridtimal), namun mencapai
   AUC-ROC tertinggi (0.9564) di antara ketiga model. Kontribusi fitur graf pada
   feature importance meta-learner tercatat 0.8% — nyata namun marginal dibandingkan
   dominasi sinyal konten teks (XGBoost: 45.5%).
