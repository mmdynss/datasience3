"""Klasifikasi BPNN: stabilitas jaringan listrik (stable / unstable).

Dataset : Electrical Grid Stability Simulated Data (UCI, id 471), 10.000 data.
Sumber  : Arzamasov, Bohm & Jochem (2018), https://doi.org/10.24432/C5PG66
File    : letakkan Data_for_UCI_named.csv di folder data/
Fitur   : tau1-tau4 (waktu reaksi peserta), p1-p4 (daya nominal produksi/konsumsi),
          g1-g4 (koefisien elastisitas harga)
Target  : stabf (stable / unstable). Kolom 'stab' DIBUANG karena merupakan versi
          numerik dari target (kebocoran label).

Pakai:  python train_klasifikasi.py [path_data]
"""
import os
import sys

import pandas as pd
from sklearn.neural_network import MLPClassifier

import bpnn_common as C

FITUR = [f"tau{i}" for i in range(1, 5)] + [f"p{i}" for i in range(1, 5)] + [f"g{i}" for i in range(1, 5)]
TARGET = "stabf"
KELAS = ["unstable", "stable"]  # 0 = unstable, 1 = stable

EKSPERIMEN = {
    "Model 1": dict(hidden=(8,), lr=0.01, epoch=200, batch=32, act="relu"),
    "Model 2": dict(hidden=(16, 8), lr=0.01, epoch=200, batch=32, act="relu"),
    "Model 3": dict(hidden=(32, 16, 8), lr=0.001, epoch=300, batch=32, act="relu"),
    "Model 4": dict(hidden=(16, 8), lr=0.005, epoch=200, batch=32, act="tanh"),
}


def cari_data():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for nama in ("Data_for_UCI_named.csv", "smart_grid_stability.csv", "grid.csv"):
        p = os.path.join(C.DATA_DIR, nama)
        if os.path.exists(p):
            return p
    sys.exit("Dataset tidak ditemukan di data/. Letakkan Data_for_UCI_named.csv di sana.")


def main():
    C.ensure_dirs()
    df = C.load_table(cari_data())
    df = df.rename(columns={c: c.strip() for c in df.columns})
    print("Data awal:", df.shape)

    n0 = len(df)
    df = df[FITUR + [TARGET]].copy()
    n_missing = int(df.isna().sum().sum())
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().map({"unstable": 0, "stable": 1})
    df = df.dropna().reset_index(drop=True)
    print(f"Missing value: {n_missing}; baris dibuang: {n0 - len(df)}; sisa: {len(df)}")
    print("Distribusi kelas:", df[TARGET].map({0: "unstable", 1: "stable"}).value_counts().to_dict())

    X, y = df[FITUR].values, df[TARGET].astype(int).values
    X_tr, X_va, X_te, y_tr, y_va, y_te = C.split_70_15_15(X, y, stratify=y)
    sc, X_tr_s, X_va_s, X_te_s = C.scale_fit(X_tr, X_va, X_te)
    print(f"Split: train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}")

    baris, models = [], {}
    for nama, cfg in EKSPERIMEN.items():
        m = MLPClassifier(
            hidden_layer_sizes=cfg["hidden"], activation=cfg["act"], solver="adam",
            learning_rate_init=cfg["lr"], max_iter=cfg["epoch"], batch_size=cfg["batch"],
            random_state=C.SEED, n_iter_no_change=cfg["epoch"], tol=0,
        )
        m.fit(X_tr_s, y_tr)
        models[nama] = m
        mv = C.cls_metrics(y_va, m.predict(X_va_s))
        mt = C.cls_metrics(y_te, m.predict(X_te_s))
        baris.append({
            "Eksperimen": nama,
            "Hidden layer": "-".join(map(str, cfg["hidden"])),
            "Jumlah layer": len(cfg["hidden"]),
            "Aktivasi": cfg["act"], "Learning rate": cfg["lr"],
            "Epoch": cfg["epoch"], "Batch size": cfg["batch"],
            "F1 val": mv["f1"],
            "Akurasi test": mt["accuracy"], "Precision test": mt["precision"],
            "Recall test": mt["recall"], "F1 test": mt["f1"],
        })
        print(f"{nama}: F1 val={mv['f1']:.4f} | test acc={mt['accuracy']:.4f} F1={mt['f1']:.4f}")

    hasil = pd.DataFrame(baris)
    hasil.to_csv(os.path.join(C.HASIL_DIR, "eksperimen_klasifikasi.csv"), index=False)

    terbaik = hasil.loc[hasil["F1 val"].idxmax(), "Eksperimen"]  # dipilih dari validasi
    m = models[terbaik]
    pred_te = m.predict(X_te_s)
    print("Model terbaik (F1 validasi):", terbaik)

    C.save_loss_curves(models, "Loss training - klasifikasi grid", os.path.join(C.HASIL_DIR, "loss_klasifikasi.png"))
    C.save_confusion(y_te, pred_te, KELAS, f"Confusion matrix {terbaik} (test)", os.path.join(C.HASIL_DIR, "confusion_matrix.png"))

    cfg = EKSPERIMEN[terbaik]
    C.save_bundle(
        os.path.join(C.MODEL_DIR, "model_klasifikasi.joblib"),
        model=m, scaler=sc, fitur=FITUR, target=TARGET, kelas=KELAS,
        rentang={f: [float(df[f].min()), float(df[f].max())] for f in FITUR},
        info=dict(nama=terbaik, hidden=list(cfg["hidden"]), aktivasi=cfg["act"],
                  lr=cfg["lr"], epoch=cfg["epoch"], batch=cfg["batch"], optimizer="Adam",
                  n_data=len(df), metrik_test=C.cls_metrics(y_te, pred_te)),
    )
    C.save_json({"model_terbaik": terbaik, "metrik_test": C.cls_metrics(y_te, pred_te)},
                os.path.join(C.HASIL_DIR, "ringkasan_klasifikasi.json"))
    print(hasil.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
