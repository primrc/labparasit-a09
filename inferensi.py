"""Alur inferensi: gambar penuh -> segmentasi YOLO -> fitur morfologi -> klasifikasi SVM."""
import os
import numpy as np
import pandas as pd
import cv2
import joblib
from morfologi import fitur_dari_mask, FEATURE_COLUMNS

HERE = os.path.dirname(os.path.abspath(__file__))
PATH_YOLO = os.path.join(HERE, "models", "best.pt")
PATH_SVM = os.path.join(HERE, "models", "model_svm_seimbang.pkl")
PATH_RINGKASAN = os.path.join(HERE, "models", "ringkasan_evaluasi.csv")

NAMA = {"R": "Ring", "T": "Trofozoit", "S": "Skizon", "G": "Gametosit"}
WARNA_RGB = {"R": (42, 157, 143), "T": (231, 111, 81), "S": (155, 93, 229), "G": (244, 162, 97)}


def muat_model():
    """Memuat YOLO dan SVM. Mengembalikan (yolo, svm) atau melempar FileNotFoundError dengan pesan jelas."""
    from ultralytics import YOLO
    for p in (PATH_YOLO, PATH_SVM):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    return YOLO(PATH_YOLO), joblib.load(PATH_SVM)


def analisis_gambar(gambar_bgr, yolo, svm, conf=0.25, iou=0.7):
    """Mengembalikan (daftar objek, gambar beranotasi RGB). Setiap objek: fase, dan fitur morfologi."""
    hasil = yolo.predict(source=gambar_bgr, imgsz=640, conf=conf, iou=iou, verbose=False)[0]
    anotasi = gambar_bgr.copy()
    objek = []
    if hasil.masks is None:
        return objek, cv2.cvtColor(anotasi, cv2.COLOR_BGR2RGB)

    masks = hasil.masks.data.cpu().numpy()
    polygons = hasil.masks.xy          # koordinat pada ukuran gambar asli
    fitur_list, mask_ids = [], []
    for i, m in enumerate(masks):
        f = fitur_dari_mask(m)
        if f is None:
            continue
        fitur_list.append([f[c] for c in FEATURE_COLUMNS])
        mask_ids.append((i, f))

    if not fitur_list:
        return objek, cv2.cvtColor(anotasi, cv2.COLOR_BGR2RGB)

    X = pd.DataFrame(fitur_list, columns=FEATURE_COLUMNS)
    prediksi = svm.predict(X)
    skor = svm.decision_function(X)
    overlay = anotasi.copy()
    for (i, f), kode, s in zip(mask_ids, prediksi, np.atleast_2d(skor)):
        poly = np.array(polygons[i], dtype=np.int32)
        warna = WARNA_RGB.get(kode, (255, 255, 255))[::-1]          # RGB -> BGR
        if len(poly) >= 3:
            cv2.fillPoly(overlay, [poly], warna)
            cv2.polylines(anotasi, [poly], True, warna, 3)
        x, y, w, h = cv2.boundingRect(poly) if len(poly) >= 3 else (0, 0, 0, 0)
        cv2.putText(anotasi, NAMA.get(kode, kode)[:4], (x, max(y - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)
        objek.append({
            "fase": NAMA.get(kode, kode),
            "kode": kode,
            "luas_px": round(float(f["area"]), 1),
            "sirkularitas": round(float(f["circularity"]), 3),
            "solidity": round(float(f["solidity"]), 3),
            "eksentrisitas": round(float(f["eccentricity"]), 3),
            "rasio_aspek": round(float(f["aspect_ratio"]), 3),
            "skor_keputusan": round(float(np.max(s)), 3),
        })
    beranotasi = cv2.addWeighted(overlay, 0.35, anotasi, 0.65, 0)
    return objek, cv2.cvtColor(beranotasi, cv2.COLOR_BGR2RGB)
