"""Penyeimbangan kelas dengan mengurangi kelas mayoritas (undersampling) dan evaluasi per kelas.
Hanya data latih yang dikurangi; fold uji tetap utuh."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import precision_recall_fscore_support, balanced_accuracy_score, accuracy_score

KELAS = ["R", "T", "S", "G"]
NAMA = {"R": "Ring", "T": "Trofozoit", "S": "Skizon", "G": "Gametosit"}


def kurangi_mayoritas(df, cap, seed=42, kolom_label="fase_kandidat"):
    """Batasi jumlah objek per kelas menjadi `cap` (dipilih acak). cap=None berarti tidak dikurangi."""
    if cap is None:
        return df
    bagian = []
    for _, g in df.groupby(kolom_label):
        bagian.append(g.sample(n=cap, random_state=seed) if len(g) > cap else g)
    return pd.concat(bagian).sort_index()


def tabel_per_kelas(y_true, y_pred):
    """Precision, recall, F1, dan jumlah objek untuk setiap kelas (urutan KELAS)."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=KELAS, zero_division=0)
    return pd.DataFrame({"kelas": [NAMA[k] for k in KELAS], "precision": p, "recall": r,
                         "f1": f, "jumlah_uji": s}).round(3)


def evaluasi_cv(df, fitur, cap=None, seeds=(42, 7, 2024), n_splits=5, kolom_label="fase_kandidat"):
    """StratifiedGroupKFold per gambar. Undersampling hanya di data latih tiap fold.
    Mengembalikan (tabel per kelas dengan rata-rata antar seed, ringkasan macro-F1 dan balanced accuracy)."""
    hasil = []
    for seed in seeds:
        y_all, p_all = [], []
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr_idx, te_idx in sgkf.split(df, df[kolom_label], groups=df["nama_gambar"]):
            tr = kurangi_mayoritas(df.iloc[tr_idx], cap, seed=seed, kolom_label=kolom_label)
            te = df.iloc[te_idx]
            model = Pipeline([("scaler", StandardScaler()),
                              ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))])
            model.fit(tr[fitur], tr[kolom_label])
            y_all += list(te[kolom_label]); p_all += list(model.predict(te[fitur]))
        tabel = tabel_per_kelas(y_all, p_all)
        tabel["seed"] = seed
        hasil.append(tabel)
        ringkasan = {"seed": seed, "cap": cap,
                     "akurasi": accuracy_score(y_all, p_all),
                     "balanced_acc": balanced_accuracy_score(y_all, p_all),
                     "macro_f1": tabel["f1"].mean()}
        hasil[-1].attrs["ringkasan"] = ringkasan
    semua = pd.concat(hasil)
    rata = semua.groupby("kelas", sort=False)[["precision", "recall", "f1"]].mean().round(3)
    rata["jumlah_uji"] = hasil[0].set_index("kelas")["jumlah_uji"]
    ringkas = pd.DataFrame([h.attrs["ringkasan"] for h in hasil])
    return rata.reset_index(), ringkas
