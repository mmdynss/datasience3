"""Regresi BPNN: prediksi daya listrik (PE, MW) pembangkit CCPP.

Dataset : Combined Cycle Power Plant (UCI, id 294), 9.568 data, 2006-2011.
Sumber  : Tufekci & Kaya (2014), https://doi.org/10.24432/C5002N
File    : letakkan Folds5x2_pp.xlsx (atau CSV-nya) di folder data/
Fitur   : AT (suhu, C), V (vakum buang, cm Hg), AP (tekanan, mbar), RH (kelembapan, %)
Target  : PE (daya listrik bersih per jam, MW)

Pakai:  python train_regresi.py [path_data]
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

import bpnn_common as C

FITUR = ["AT", "V", "AP", "RH"]
TARGET = "PE"

# Minimal 3 konfigurasi (di sini 4). Aktivasi hidden: ReLU / tanh, output: linear.
EKSPERIMEN = {
    "Model 1": dict(hidden=(8,), lr=0.01, epoch=200, batch=32, act="relu"),
    "Model 2": dict(hidden=(16, 8), lr=0.01, epoch=200, batch=32, act="relu"),
    "Model 3": dict(hidden=(32, 16, 8), lr=0.001, epoch=300, batch=32, act="relu"),
    "Model 4": dict(hidden=(16, 8), lr=0.005, epoch=200, batch=32, act="tanh"),
}


def cari_data():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for nama in ("Folds5x2_pp.xlsx", "Folds5x2_pp.csv", "ccpp.csv"):
        p = os.path.join(C.DATA_DIR, nama)
        if os.path.exists(p):
            return p
    sys.exit("Dataset CCPP tidak ditemukan di data/. Letakkan Folds5x2_pp.xlsx di sana.")


def main():
    C.ensure_dirs()
    df = C.load_table(cari_data())
    df = df.rename(columns={c: c.strip() for c in df.columns})
    print("Data awal:", df.shape)

    # Preprocessing: cleaning, missing value, duplikat
    n0 = len(df)
    df = df[FITUR + [TARGET]].apply(pd.to_numeric, errors="coerce")
    n_missing = int(df.isna().sum().sum())
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    print(f"Missing value: {n_missing}; baris dibuang (missing/duplikat): {n0 - len(df)}; sisa: {len(df)}")

    X, y = df[FITUR].values, df[TARGET].values
    X_tr, X_va, X_te, y_tr, y_va, y_te = C.split_70_15_15(X, y)
    sc_x, X_tr_s, X_va_s, X_te_s = C.scale_fit(X_tr, X_va, X_te)
    mu_y, sd_y = y_tr.mean(), y_tr.std()
    z = lambda v: (v - mu_y) / sd_y
    inv = lambda v: v * sd_y + mu_y
    print(f"Split: train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}")

    baris, models = [], {}
    for nama, cfg in EKSPERIMEN.items():
        m = MLPRegressor(
            hidden_layer_sizes=cfg["hidden"], activation=cfg["act"], solver="adam",
            learning_rate_init=cfg["lr"], max_iter=cfg["epoch"], batch_size=cfg["batch"],
            random_state=C.SEED, n_iter_no_change=cfg["epoch"], tol=0,
        )
        m.fit(X_tr_s, z(y_tr))
        models[nama] = m
        mv = C.reg_metrics(y_va, inv(m.predict(X_va_s)))
        mt = C.reg_metrics(y_te, inv(m.predict(X_te_s)))
        baris.append({
            "Eksperimen": nama,
            "Hidden layer": "-".join(map(str, cfg["hidden"])),
            "Jumlah layer": len(cfg["hidden"]),
            "Aktivasi": cfg["act"], "Learning rate": cfg["lr"],
            "Epoch": cfg["epoch"], "Batch size": cfg["batch"],
            "RMSE val": mv["RMSE"],
            "MAE test": mt["MAE"], "MSE test": mt["MSE"], "RMSE test": mt["RMSE"],
            "R2 test": mt["R2"], "MAPE test (%)": mt["MAPE_%"],
        })
        print(f"{nama}: RMSE val={mv['RMSE']:.3f} | test RMSE={mt['RMSE']:.3f} R2={mt['R2']:.4f}")

    hasil = pd.DataFrame(baris)
    hasil.to_csv(os.path.join(C.HASIL_DIR, "eksperimen_regresi.csv"), index=False)

    # Model terbaik dipilih dari RMSE VALIDASI (bukan test, agar tidak bocor)
    terbaik = hasil.loc[hasil["RMSE val"].idxmin(), "Eksperimen"]
    m = models[terbaik]
    pred_te = inv(m.predict(X_te_s))
    print("Model terbaik (RMSE validasi):", terbaik)

    C.save_loss_curves(models, "Loss training - regresi CCPP", os.path.join(C.HASIL_DIR, "loss_regresi.png"))
    C.save_pred_vs_actual(y_te, pred_te, f"{terbaik}: prediksi vs aktual", os.path.join(C.HASIL_DIR, "pred_vs_aktual.png"), "(MW)")

    cfg = EKSPERIMEN[terbaik]
    C.save_bundle(
        os.path.join(C.MODEL_DIR, "model_regresi.joblib"),
        model=m, scaler=sc_x, y_mean=float(mu_y), y_std=float(sd_y),
        fitur=FITUR, target=TARGET,
        rentang={f: [float(df[f].min()), float(df[f].max())] for f in FITUR},
        info=dict(nama=terbaik, hidden=list(cfg["hidden"]), aktivasi=cfg["act"],
                  lr=cfg["lr"], epoch=cfg["epoch"], batch=cfg["batch"], optimizer="Adam",
                  n_data=len(df), metrik_test=C.reg_metrics(y_te, pred_te)),
    )
    C.save_json({"model_terbaik": terbaik, "metrik_test": C.reg_metrics(y_te, pred_te)},
                os.path.join(C.HASIL_DIR, "ringkasan_regresi.json"))
    print(hasil.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
