"""
Melatih model prediksi gagal bayar pada dataset UCI Credit Card Default
dengan nama fitur bahasa Indonesia yang mudah dipahami.

Jalankan:  python train.py
Output  :  artifacts/model.pt  dan  artifacts/metrics.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from model import CreditMLP

warnings.filterwarnings("ignore")  # redam warning deprecation engine xlrd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARTIFACT = HERE / "artifacts"
DATA = ROOT / "data" / "taiwan" / "default of credit card clients.xls"
SEED = 42

# Pemetaan nama kolom asli dataset UCI -> nama fitur bahasa Indonesia
PETA_KOLOM = {
    "LIMIT_BAL": "limit_kredit",
    "SEX": "jenis_kelamin",
    "EDUCATION": "pendidikan",
    "MARRIAGE": "status_pernikahan",
    "AGE": "umur",
    "PAY_0": "status_bayar_bln_1",
    "PAY_2": "status_bayar_bln_2",
    "PAY_3": "status_bayar_bln_3",
    "PAY_4": "status_bayar_bln_4",
    "PAY_5": "status_bayar_bln_5",
    "PAY_6": "status_bayar_bln_6",
    "BILL_AMT1": "tagihan_bln_1",
    "BILL_AMT2": "tagihan_bln_2",
    "BILL_AMT3": "tagihan_bln_3",
    "BILL_AMT4": "tagihan_bln_4",
    "BILL_AMT5": "tagihan_bln_5",
    "BILL_AMT6": "tagihan_bln_6",
    "PAY_AMT1": "pembayaran_bln_1",
    "PAY_AMT2": "pembayaran_bln_2",
    "PAY_AMT3": "pembayaran_bln_3",
    "PAY_AMT4": "pembayaran_bln_4",
    "PAY_AMT5": "pembayaran_bln_5",
    "PAY_AMT6": "pembayaran_bln_6",
    "default payment next month": "gagal_bayar",
}

FITUR = [
    "limit_kredit", "jenis_kelamin", "pendidikan", "status_pernikahan", "umur",
    "status_bayar_bln_1", "status_bayar_bln_2", "status_bayar_bln_3",
    "status_bayar_bln_4", "status_bayar_bln_5", "status_bayar_bln_6",
    "tagihan_bln_1", "tagihan_bln_2", "tagihan_bln_3",
    "tagihan_bln_4", "tagihan_bln_5", "tagihan_bln_6",
    "pembayaran_bln_1", "pembayaran_bln_2", "pembayaran_bln_3",
    "pembayaran_bln_4", "pembayaran_bln_5", "pembayaran_bln_6",
]
TARGET = "gagal_bayar"


def muat_data():
    df = pd.read_excel(DATA, header=1).rename(columns=PETA_KOLOM)
    # Rapikan kode kategori yang tidak terdefinisi di dokumentasi dataset.
    df["pendidikan"] = df["pendidikan"].replace({0: 4, 5: 4, 6: 4})
    df["status_pernikahan"] = df["status_pernikahan"].replace({0: 3})
    return df


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ARTIFACT.mkdir(exist_ok=True)

    df = muat_data()
    print(f"Data: {len(df):,} nasabah | gagal bayar: {df[TARGET].mean():.2%}")

    y = df[TARGET].values.astype(np.float32)
    X = df[FITUR].values.astype(np.float32)

    # Split 80% data latih, 20% data uji (stratified agar proporsi kelas sama).
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    # Standardisasi (Z-score): rata-rata & std HANYA dari data latih.
    rata_rata = X_latih.mean(axis=0)
    standar_deviasi = X_latih.std(axis=0)
    standar_deviasi[standar_deviasi == 0] = 1.0
    X_latih = (X_latih - rata_rata) / standar_deviasi
    X_uji = (X_uji - rata_rata) / standar_deviasi

    Xt = torch.from_numpy(X_latih)
    yt = torch.from_numpy(y_latih)

    model = CreditMLP(len(FITUR))

    # Bobot kelas: kesalahan menebak nasabah gagal bayar dihukum lebih berat.
    jumlah_gagal = y_latih.sum()
    jumlah_lancar = len(y_latih) - jumlah_gagal
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(jumlah_lancar / jumlah_gagal, dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("\nMelatih model...")
    for epoch in range(1, 31):
        model.train()
        perm = torch.randperm(len(Xt))
        total_loss = 0.0
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            optimizer.zero_grad()
            loss = criterion(model(Xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        if epoch % 5 == 0:
            print(f"  epoch {epoch:2d} | loss {total_loss / len(Xt):.4f}")

    # Evaluasi pada data uji yang belum pernah dilihat model.
    model.eval()
    with torch.no_grad():
        probabilitas = torch.sigmoid(model(torch.from_numpy(X_uji))).numpy()

    auc = roc_auc_score(y_uji, probabilitas)
    akurasi = ((probabilitas >= 0.5).astype(int) == y_uji).mean()

    print(f"\nHasil pada data uji ({len(y_uji):,} nasabah):")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  Akurasi  : {akurasi:.4f}")

    torch.save(model.state_dict(), ARTIFACT / "model.pt")
    json.dump(
        {
            "auc": float(auc),
            "accuracy": float(akurasi),
            "n_train": int(len(y_latih)),
            "n_test": int(len(y_uji)),
            "base_rate": float(y.mean()),
            "features": FITUR,
            "mean": rata_rata.tolist(),
            "std": standar_deviasi.tolist(),
        },
        open(ARTIFACT / "metrics.json", "w", encoding="utf-8"),
        indent=2,
    )
    print(f"\nModel tersimpan: {ARTIFACT / 'model.pt'}")


if __name__ == "__main__":
    main()
