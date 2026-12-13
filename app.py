import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from inferensi import muat_model, analisis_gambar, NAMA, WARNA_RGB, PATH_RINGKASAN

st.set_page_config(page_title="Lab Parasit · Fase Plasmodium (Notebook 9)", page_icon="🔬", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=DM+Mono:wght@500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color:#0f2e2f; }
.stApp { background: #eef6f5; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1180px; }

/* bilah atas */
.topbar { display:flex; justify-content:space-between; align-items:center; padding:6px 2px 14px 2px; }
.logo { font-weight:700; color:#0f3d3e; font-size:1.05rem; letter-spacing:-.2px; }
.logo em { font-style:normal; color:#e76f51; }
.status { font-size:.8rem; color:#2a6f68; background:#d9efec; padding:5px 12px; border-radius:6px; font-family:'DM Mono', monospace; }

/* hero: gelap dan tegas, berbeda dari gaya ungu-pink */
.hero {
  background: #0f3d3e; color:#e8f6f4; border-radius:6px; padding:34px 36px 30px 36px;
  border-left: 8px solid #f4a261; margin-bottom: 18px;
}
.hero .tag { font-family:'DM Mono', monospace; font-size:.78rem; color:#f4a261; letter-spacing:.08em; text-transform:uppercase; }
.hero h1 { color:#ffffff; font-size:2.1rem; font-weight:700; line-height:1.2; margin:10px 0 12px 0; letter-spacing:-.5px; }
.hero p { color:#cfe9e5; font-size:1rem; line-height:1.65; margin:0; max-width:760px; }

.flow { display:grid; grid-template-columns: repeat(4, 1fr); gap:0; margin: 0 0 22px 0; border:1px solid #c6e3df;
        border-radius:6px; overflow:hidden; background:#ffffff; }
.flow div { padding:14px 16px; border-right:1px solid #c6e3df; }
.flow div:last-child { border-right:none; }
.flow .n { font-family:'DM Mono', monospace; color:#e76f51; font-size:.8rem; }
.flow .t { font-weight:700; color:#0f3d3e; font-size:.95rem; margin-top:2px; }
.flow .d { color:#4c6b69; font-size:.84rem; line-height:1.45; margin-top:4px; }

.sec { font-weight:700; color:#0f3d3e; font-size:1.25rem; margin:28px 0 10px 0; letter-spacing:-.2px; }
.sec small { font-family:'DM Mono', monospace; color:#e76f51; font-size:.8rem; margin-right:8px; font-weight:500; }

/* kesimpulan: pita vonis */
.verdict {
  background:#ffffff; border:1px solid #c6e3df; border-radius:6px; padding:20px 24px;
  display:flex; gap:18px; align-items:flex-start; box-shadow: 0 2px 0 #c6e3df;
}
.verdict .bar { width:6px; align-self:stretch; background:#f4a261; border-radius:3px; }
.verdict .lbl { font-family:'DM Mono', monospace; font-size:.74rem; color:#2a6f68; text-transform:uppercase; letter-spacing:.08em; }
.verdict h3 { color:#0f3d3e; font-size:1.4rem; font-weight:700; margin:4px 0 6px 0; }
.verdict p { color:#35585a; margin:0; line-height:1.6; font-size:.98rem; }

.kartu {
  background:#ffffff; border:1px solid #c6e3df; border-radius:6px; padding:16px 18px; height:100%;
}
.kartu .lbl { font-family:'DM Mono', monospace; font-size:.74rem; color:#2a6f68; text-transform:uppercase; letter-spacing:.06em; }
.kartu .val { font-size:2rem; font-weight:700; color:#0f3d3e; line-height:1.1; margin-top:6px; }
.kartu .sub { font-size:.84rem; color:#4c6b69; margin-top:4px; }
.kartu h4 { color:#0f3d3e; margin:0 0 6px 0; font-size:1rem; font-weight:700; }
.kartu p, .kartu li { color:#35585a; font-size:.92rem; line-height:1.6; }

.fase { border-radius:6px; padding:16px 16px; color:#ffffff; height:100%; }
.fase h4 { color:#ffffff; margin:0 0 6px 0; font-size:1rem; font-weight:700; }
.fase p { color:#ffffff; margin:0; font-size:.86rem; line-height:1.5; }

.catatan {
  background:#fff6ec; border:1px solid #f4d3b3; border-left:5px solid #e76f51; border-radius:6px;
  padding:12px 16px; color:#6b3d1f; font-size:.9rem; line-height:1.6; margin-top:12px;
}
.legenda { display:inline-block; padding:4px 10px; border-radius:4px; color:#fff; font-weight:600; font-size:.84rem; margin:3px 4px 3px 0; }
.muted { color:#4c6b69; font-size:.9rem; }

div[data-testid="stFileUploader"] section { border:1.5px dashed #2a6f68; border-radius:6px; background:#f7fcfb; }
.stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:2px solid #c6e3df; }
.stTabs [data-baseweb="tab"] { padding:10px 18px; color:#2a6f68; font-weight:500; }
.stTabs [aria-selected="true"] { color:#0f3d3e !important; font-weight:700; }
.stTabs [data-baseweb="tab-highlight"] { background:#e76f51 !important; }
.stDownloadButton button { background:#0f3d3e; color:#fff; border:none; border-radius:6px; }
.footer { color:#6b8c8a; font-size:.82rem; text-align:center; margin-top:36px; padding-top:16px; border-top:1px solid #c6e3df; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def tampil(html):
    # satu baris agar markdown tidak menganggap indentasi sebagai blok kode
    st.markdown(" ".join(html.split()), unsafe_allow_html=True)


def simpulkan_dominasi(jumlah, total):
    """Mengembalikan (judul, kalimat, catatan) tentang fase yang mendominasi gambar."""
    if total == 0:
        return ("Tidak ada parasit terdeteksi",
                "Pada ambang keyakinan ini, sistem tidak menemukan objek parasit. Coba turunkan ambang di sidebar.",
                None)
    urut = sorted(jumlah.items(), key=lambda x: -x[1])
    nama_top, n_top = urut[0]
    persen = n_top / total * 100
    if persen >= 50:
        judul = f"Didominasi {nama_top}"
        kalimat = (f"{n_top} dari {total} objek ({persen:.0f}%) termasuk {nama_top}. "
                   f"Gambar ini didominasi fase {nama_top.lower()}.")
    else:
        judul = "Tidak ada satu fase yang dominan"
        kalimat = (f"{nama_top} adalah fase terbanyak, yaitu {n_top} dari {total} objek ({persen:.0f}%), "
                   f"tetapi belum mencapai setengah dari objek. Urutan berikutnya: {urut[1][0]} ({urut[1][1]} objek).")
    catatan = None
    if nama_top in ("Skizon", "Gametosit") and jumlah[nama_top] > 0:
        catatan = (f"{nama_top} sangat jarang di data latih, sehingga kesimpulan ini perlu diperiksa ulang "
                   f"secara manual sebelum dipakai.")
    elif nama_top == "Ring":
        catatan = ("Ring adalah tahap awal parasit. Di data latih, ring banyak dan sering sulit dibedakan "
                   "dari fase lain, jadi periksa beberapa objek secara langsung.")
    return judul, kalimat, catatan


@st.cache_resource(show_spinner="Memuat model...")
def muat():
    return muat_model()


# ---------- Bilah atas dan hero ----------
tampil("""
<div class="topbar">
  <div class="logo">Lab<em>Parasit</em> · Notebook 9</div>
  <div class="status">alat penelitian</div>
</div>
""")

tampil("""
<div class="hero">
  <div class="tag">Plasmodium falciparum · segmentasi + klasifikasi fase</div>
  <h1>Unggah gambar apusan, lalu lihat fase parasit yang paling sering muncul.</h1>
  <p>Sistem mencari setiap parasit pada gambar penuh dengan YOLO, menilai bentuknya dengan SVM,
  dan menyimpulkan fase mana yang mendominasi gambar tersebut. Hasil tetap perlu diperiksa manual.</p>
</div>
""")

tampil("""
<div class="flow">
  <div><div class="n">01</div><div class="t">Masukkan gambar</div><div class="d">Unggah JPG atau PNG, atau foto langsung dari kamera.</div></div>
  <div><div class="n">02</div><div class="t">Segmentasi</div><div class="d">YOLO menandai setiap parasit sebagai mask.</div></div>
  <div><div class="n">03</div><div class="t">Klasifikasi</div><div class="d">SVM menilai bentuk tiap objek dan memberi fasenya.</div></div>
  <div><div class="n">04</div><div class="t">Kesimpulan</div><div class="d">Fase terbanyak dirangkum menjadi satu kesimpulan gambar.</div></div>
</div>
""")

try:
    yolo, svm = muat()
    model_siap = True
except FileNotFoundError as e:
    model_siap = False
    st.error(
        "Model belum ditemukan. Letakkan `best.pt` dan `model_svm_seimbang.pkl` di folder `models/`. "
        f"Berkas yang hilang: `{e}`"
    )

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("#### Pengaturan")
    conf = st.slider("Ambang keyakinan segmentasi", 0.05, 0.90, 0.25, 0.05,
                     help="Objek dengan keyakinan YOLO di bawah nilai ini diabaikan.")
    st.caption("Ambang makin rendah, makin banyak objek yang dianggap parasit.")
    st.markdown("---")
    st.markdown("#### Warna fase")
    for kode, nama in NAMA.items():
        r, g, b = WARNA_RGB[kode]
        st.markdown(f'<span class="legenda" style="background:rgb({r},{g},{b})">{nama}</span>',
                    unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Alat penelitian. Bukan alat diagnosis dan tidak menggantikan pemeriksaan tenaga medis.")

tab_analisis, tab_evaluasi, tab_panduan = st.tabs(["Analisis gambar", "Evaluasi model", "Panduan"])

# ---------- Analisis ----------
with tab_analisis:
    tampil('<div class="sec"><small>01</small>Masukkan gambar</div>')
    tab_unggah, tab_kamera = st.tabs(["Unggah berkas", "Ambil foto"])
    with tab_unggah:
        berkas = st.file_uploader("Pilih gambar apusan darah (JPG atau PNG)", type=["jpg", "jpeg", "png"],
                                  label_visibility="collapsed")
    with tab_kamera:
        foto = st.camera_input("Arahkan kamera ke gambar apusan darah atau layar mikroskop",
                               label_visibility="collapsed")
        st.caption("Pastikan gambar tajam, cahaya merata, dan seluruh area apusan terlihat.")

    sumber = foto if foto is not None else berkas

    if sumber is None:
        tampil('<div class="kartu" style="margin-top:12px"><h4>Belum ada gambar</h4>'
               '<p>Unggah berkas atau ambil foto. Gambar penuh bisa langsung dipakai, tanpa perlu dipotong.</p></div>')
    elif model_siap:
        data = np.frombuffer(sumber.getvalue(), np.uint8)
        gambar = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if gambar is None:
            st.error("Gambar tidak bisa dibaca. Coba unggah ulang dalam format JPG atau PNG, atau ambil foto lagi.")
        else:
            with st.spinner("Menyegmentasi dan menentukan fase setiap parasit..."):
                objek, beranotasi = analisis_gambar(gambar, yolo, svm, conf=conf)

            jumlah = {nama: 0 for nama in NAMA.values()}
            for o in objek:
                jumlah[o["fase"]] += 1
            total = len(objek)

            judul_s, kalimat_s, catatan_s = simpulkan_dominasi(jumlah, total)
            tampil('<div class="sec"><small>02</small>Kesimpulan gambar</div>')
            tampil(f'<div class="verdict"><div class="bar"></div><div>'
                   f'<div class="lbl">Fase dominan</div><h3>{judul_s}</h3><p>{kalimat_s}</p></div></div>')
            if catatan_s:
                tampil(f'<div class="catatan"><b>Catatan.</b> {catatan_s}</div>')

            tampil('<div class="sec"><small>03</small>Ringkasan angka</div>')
            kpi = st.columns(5)
            kpi[0].markdown(
                f'<div class="kartu"><div class="lbl">Objek terdeteksi</div>'
                f'<div class="val">{total}</div><div class="sub">parasit pada gambar</div></div>',
                unsafe_allow_html=True)
            for col, nama in zip(kpi[1:], NAMA.values()):
                persen = (jumlah[nama] / total * 100) if total else 0.0
                col.markdown(
                    f'<div class="kartu"><div class="lbl">{nama}</div>'
                    f'<div class="val">{jumlah[nama]}</div><div class="sub">{persen:.0f}% dari objek</div></div>',
                    unsafe_allow_html=True)

            tampil('<div class="sec"><small>04</small>Hasil pada gambar</div>')
            kiri, kanan = st.columns([3, 2], gap="large")
            with kiri:
                st.image(beranotasi, use_container_width=True,
                         caption="Setiap warna menunjukkan fase yang ditentukan. Label di atas objek adalah singkatan fasenya.")
            with kanan:
                tampil('<div class="kartu"><div class="lbl">Jumlah per fase</div></div>')
                if total:
                    st.bar_chart(pd.Series(jumlah, name="Objek"), color="#e76f51")
                    st.caption("Jumlah objek per fase pada gambar ini.")
                else:
                    tampil('<p class="muted">Tidak ada parasit yang terdeteksi pada ambang ini.</p>')

            if objek:
                tampil('<div class="sec"><small>05</small>Arti setiap fase</div>')
                fase_info = {
                    "Ring": ("Ring", "Tahap awal parasit berbentuk cincin. Ukurannya kecil dan sering sulit dibedakan dari trofozoit muda."),
                    "Trofozoit": ("Trofozoit", "Parasit yang sudah tumbuh lebih besar, dengan bagian gelap yang lebih jelas."),
                    "Skizon": ("Skizon", "Parasit yang membelah menjadi banyak inti. Datanya sedikit, jadi hasilnya perlu dicek ulang."),
                    "Gametosit": ("Gametosit", "Bentuk seksual parasit. Datanya paling sedikit, jadi hasilnya paling kurang stabil."),
                }
                kolom_fase = st.columns(4)
                for col, (kode, nama) in zip(kolom_fase, NAMA.items()):
                    r, g, b = WARNA_RGB[kode]
                    judul, teks = fase_info[nama]
                    col.markdown(
                        f'<div class="fase" style="background:rgb({r},{g},{b})"><h4>{judul}</h4><p>{teks}</p></div>',
                        unsafe_allow_html=True)

                tampil('<div class="sec"><small>06</small>Detail per objek</div>')
                df = pd.DataFrame(objek).drop(columns=["kode"])
                df = df.rename(columns={
                    "fase": "Fase", "luas_px": "Luas (px)", "sirkularitas": "Sirkularitas",
                    "solidity": "Solidity", "eksentrisitas": "Eksentrisitas",
                    "rasio_aspek": "Rasio aspek", "skor_keputusan": "Skor keputusan"})
                st.dataframe(df, use_container_width=True, hide_index=True)
                with st.expander("Cara membaca kolom di tabel"):
                    st.markdown(
                        "- **Luas (px):** jumlah piksel di dalam mask objek.\n"
                        "- **Sirkularitas:** 1 berarti bulat sempurna. Makin kecil, makin tidak bulat.\n"
                        "- **Solidity:** mendekati 1 berarti tepinya tidak berlekuk.\n"
                        "- **Eksentrisitas:** 0 berarti bulat, makin mendekati 1 makin memanjang.\n"
                        "- **Rasio aspek:** lebar dibagi tinggi objek.\n"
                        "- **Skor keputusan:** nilai tertinggi fungsi keputusan SVM. Ini bukan probabilitas."
                    )
                st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_parasit.csv", mime="text/csv")

            tampil('<div class="catatan"><b>Perhatian.</b> Gametosit dan skizon sangat jarang di data latih, '
                   'sehingga prediksinya kurang stabil. Untuk keputusan klinis, pemeriksaan oleh tenaga medis tetap diperlukan.</div>')

# ---------- Evaluasi ----------
with tab_evaluasi:
    tampil('<div class="sec"><small>A</small>Seberapa baik modelnya?</div>')
    m = st.columns(4)
    for col, (judul, teks) in zip(m, [
        ("Akurasi", "Persen objek yang tebakannya benar. Bisa tampak tinggi hanya karena satu kelas mendominasi data."),
        ("Presisi", "Dari objek yang diberi label suatu fase, berapa persen yang memang fase itu."),
        ("Recall", "Dari objek yang seharusnya berfase tertentu, berapa persen yang berhasil ditemukan."),
        ("Macro-F1", "Rata-rata F1 semua kelas dengan bobot sama, sehingga kelas kecil ikut dihitung."),
    ]):
        col.markdown(f'<div class="kartu"><h4>{judul}</h4><p>{teks}</p></div>', unsafe_allow_html=True)

    tampil('<div class="sec"><small>B</small>Hasil validasi per kelas</div>')
    if os.path.exists(PATH_RINGKASAN):
        ring = pd.read_csv(PATH_RINGKASAN)
        st.dataframe(ring, use_container_width=True, hide_index=True)
        st.caption("Tabel dibuat oleh notebook. Precision, recall, dan F1 dirata-ratakan antar seed.")
    else:
        st.info("Berkas ringkasan_evaluasi.csv belum ada di folder models.")
    tampil('<div class="catatan">Angka diukur dengan validasi silang per gambar. Gametosit berasal dari tiga gambar '
           'pada satu sumber, sehingga angkanya belum stabil.</div>')

# ---------- Panduan ----------
with tab_panduan:
    tampil('<div class="sec"><small>A</small>Cara kerja</div>')
    c1, c2 = st.columns(2)
    c1.markdown(
        '<div class="kartu"><h4>1. Segmentasi parasit</h4>'
        '<p>YOLO11n-seg mencari dan menandai setiap parasit pada gambar penuh. Hasilnya berupa mask per objek.</p></div>',
        unsafe_allow_html=True)
    c2.markdown(
        '<div class="kartu"><h4>2. Fitur morfologi</h4>'
        '<p>Setiap mask dihitung enam fitur: luas, keliling, sirkularitas, eksentrisitas, solidity, dan rasio aspek.</p></div>',
        unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    c3.markdown(
        '<div class="kartu" style="margin-top:12px"><h4>3. Penentuan fase</h4>'
        '<p>SVM dengan kernel RBF memprediksi fase: Ring, Trofozoit, Skizon, atau Gametosit. Bobot kelas diseimbangkan saat latihan.</p></div>',
        unsafe_allow_html=True)
    c4.markdown(
        '<div class="kartu" style="margin-top:12px"><h4>4. Kesimpulan gambar</h4>'
        '<p>Fase dengan jumlah objek terbanyak menjadi fase dominan. Jika tidak mencapai setengah objek, sistem menyatakan tidak ada fase yang dominan.</p></div>',
        unsafe_allow_html=True)

    tampil('<div class="sec"><small>B</small>Data dan batasan</div>')
    d1, d2 = st.columns(2)
    d1.markdown(
        '<div class="kartu"><h4>Data</h4><ul>'
        '<li>Dataset Plasmodium falciparum dari notebook A_09.</li>'
        '<li>Label fase diambil dari kode nama gambar, bukan dari anotasi per objek.</li>'
        '<li>Ring jauh lebih banyak daripada fase lain. Kelas mayoritas dikurangi pada data latih.</li>'
        '</ul></div>', unsafe_allow_html=True)
    d2.markdown(
        '<div class="kartu"><h4>Batasan</h4><ul>'
        '<li>Gametosit berasal dari tiga gambar pada satu sumber, sehingga prediksinya tidak stabil.</li>'
        '<li>Model belum diuji pada laboratorium lain.</li>'
        '<li>Kesimpulan dominasi hanya berlaku untuk objek yang terdeteksi, bukan seluruh sel.</li>'
        '<li>Ini alat penelitian, bukan alat diagnosis.</li>'
        '</ul></div>', unsafe_allow_html=True)

    tampil('<div class="sec"><small>C</small>Istilah dan cara membaca</div>')
    with st.expander("Apa arti Recall, Presisi, dan F1?"):
        st.markdown(
            "- **Recall:** dari semua objek yang seharusnya ditemukan, berapa yang berhasil ditemukan.\n"
            "- **Presisi:** dari semua yang ditandai, berapa yang benar.\n"
            "- **F1:** rata-rata harmonis recall dan presisi.\n"
            "- **Macro-F1:** rata-rata F1 semua kelas dengan bobot sama."
        )
    with st.expander("Apa arti ambang keyakinan?"):
        st.markdown(
            "Ambang adalah batas minimum keyakinan YOLO agar sebuah objek dianggap parasit. "
            "Ambang rendah menangkap lebih banyak objek, tetapi bisa memasukkan objek yang bukan parasit. "
            "Ambang tinggi lebih ketat, tetapi bisa melewatkan parasit."
        )
    with st.expander("Mengapa kesimpulan dominasi bisa menyesatkan?"):
        st.markdown(
            "- Kesimpulan hanya menghitung objek yang terdeteksi pada ambang ini.\n"
            "- Jika jumlah objek sedikit, satu atau dua salah prediksi sudah mengubah kesimpulan.\n"
            "- Fase yang jarang di data latih bisa salah dibaca sebagai fase yang lebih umum.\n"
            "- Gunakan kesimpulan sebagai petunjuk awal, lalu periksa objek satu per satu."
        )

tampil('<div class="footer">Lab Parasit · Notebook 9 · alat bantu penelitian · bukan pengganti diagnosis medis</div>')
