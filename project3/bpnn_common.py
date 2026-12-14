"""Fungsi bersama untuk Project 3 Data Sains (BPNN).

Backpropagation Neural Network dibangun dengan scikit-learn MLP
(MLPClassifier / MLPRegressor), yang dilatih dengan backpropagation.
"""
import json
import os
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")
HASIL_DIR = os.path.join(BASE, "hasil")
SEED = 42

# Training sengaja dijalankan penuh sampai epoch terakhir; peringatan konvergensi tidak diperlukan.
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def ensure_dirs():
    for d in (DATA_DIR, MODEL_DIR, HASIL_DIR):
        os.makedirs(d, exist_ok=True)


def load_table(path):
    """Baca CSV atau XLSX."""
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def split_70_15_15(X, y, stratify=None):
    """70% training, 15% validation, 15% testing."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=stratify
    )
    strat2 = y_tmp if stratify is not None else None
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=strat2
    )
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def scale_fit(X_tr, X_va, X_te):
    """Standardisasi: scaler hanya di-fit pada data training."""
    sc = StandardScaler().fit(X_tr)
    return sc, sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)


def cls_metrics(y_true, y_pred, average="binary", pos_label=1):
    kw = dict(average=average, zero_division=0)
    if average == "binary":
        kw["pos_label"] = pos_label
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, **kw),
        "recall": recall_score(y_true, y_pred, **kw),
        "f1": f1_score(y_true, y_pred, **kw),
    }


def reg_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def save_loss_curves(models, title, path):
    plt.figure(figsize=(7, 4))
    for name, m in models.items():
        plt.plot(m.loss_curve_, label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Loss training")
    plt.yscale("log")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion(y_true, y_pred, labels, title, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, ax=ax, colorbar=False
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pred_vs_actual(y_true, y_pred, title, path, unit=""):
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, s=6, alpha=0.5)
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi], "r--", lw=1)
    plt.xlabel(f"Aktual {unit}")
    plt.ylabel(f"Prediksi {unit}")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def save_bundle(path, **kw):
    joblib.dump(kw, path)
