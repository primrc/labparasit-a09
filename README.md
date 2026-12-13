# Demo Streamlit: klasifikasi fase Plasmodium (Notebook A_09 v2)

Aplikasi ini menerima **gambar apusan darah penuh**, mencari parasit dengan YOLO11n-seg,
lalu mengklasifikasikan fase setiap parasit dengan SVM berbasis fitur morfologi.

## Isi folder
- `app.py`: antarmuka Streamlit (tiga tab: Analisis gambar, Evaluasi model, Tentang).
- `inferensi.py`: alur gambar -> YOLO -> fitur -> SVM.
- `morfologi.py`: enam fitur morfologi (sama dengan notebook).
- `penyeimbang.py`: pembatasan kelas mayoritas dan evaluasi per kelas (dipakai di notebook).
- `requirements.txt`, `.streamlit/config.toml`: dependensi dan tema.
- `models/`: tempat `best.pt`, `model_svm_seimbang.pkl`, dan `ringkasan_evaluasi.csv` (lihat `models/README.md`).

## Menjalankan di komputer sendiri
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Unggah folder ini ke repositori GitHub. Berkas `best.pt` berukuran beberapa MB, jadi bisa ikut diunggah
   atau diunduh dari Drive saat aplikasi dijalankan.
2. Di share.streamlit.io, pilih repositori dan `app.py` sebagai berkas utama.
3. **Samakan versi scikit-learn** di `requirements.txt` dengan versi yang tercetak di bagian E notebook.
   Model `.pkl` tidak bisa dibaca jika versinya berbeda.

## Batasan
- Hasil untuk penelitian, bukan alat diagnosis medis.
- Label fase diambil dari kode nama gambar, bukan anotasi per objek.
- Gametosit hanya berasal dari tiga gambar pada satu sumber, sehingga prediksinya tidak stabil.
- Model belum diuji pada laboratorium lain.
- Tampilan dan alur aplikasi belum diuji di browser, karena Streamlit dan YOLO tidak tersedia di lingkungan saat dibuat.
