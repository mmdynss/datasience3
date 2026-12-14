"""Aplikasi Streamlit - Prediksi/Klasifikasi dengan Backpropagation Neural Network.

Jalankan:  streamlit run app.py
(Latih model dulu: python train_regresi.py dan python train_klasifikasi.py)
"""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
HASIL_DIR = os.path.join(BASE, "hasil")

st.set_page_config(page_title="Aplikasi BPNN", page_icon="⚡", layout="wide")
st.title("⚡ Aplikasi Backpropagation Neural Network")
st.caption("Project 3 Data Sains - klasifikasi stabilitas grid & prediksi daya pembangkit")

DESKRIPSI = {
    "AT": "Suhu ambien (°C)", "V": "Vakum buang (cm Hg)", "AP": "Tekanan ambien (mbar)", "RH": "Kelembapan relatif (%)",
    **{f"tau{i}": f"Waktu reaksi peserta {i} (s)" for i in range(1, 5)},
    **{f"p{i}": f"Daya nominal peserta {i} (p1 = produsen, p2-p4 = konsumen)" for i in range(1, 5)},
    **{f"g{i}": f"Koefisien elastisitas harga peserta {i}" for i in range(1, 5)},
}


@st.cache_resource
def muat(nama):
    path = os.path.join(MODEL_DIR, nama)
    return joblib.load(path) if os.path.exists(path) else None


def info_model(b, tugas):
    i = b["info"]
    st.subheader("Informasi model")
    st.write(
        f"**Metode:** Backpropagation Neural Network (MLP, optimizer {i['optimizer']})  \n"
        f"**Arsitektur:** {len(b['fitur'])} input → {' → '.join(map(str, i['hidden']))} → 1 output  \n"
        f"**Aktivasi hidden:** {i['aktivasi']} | **Aktivasi output:** "
        f"{'sigmoid (logistik)' if tugas == 'klas' else 'linear'}  \n"
        f"**Learning rate:** {i['lr']} | **Epoch:** {i['epoch']} | **Batch size:** {i['batch']}  \n"
        f"**Jumlah data:** {i['n_data']:,} | **Model terpilih:** {i['nama']}"
    )
    st.write("**Metrik pada data uji:**")
    st.dataframe(pd.DataFrame([i["metrik_test"]]).round(4), hide_index=True)


def form_input(b, kunci):
    nilai = {}
    cols = st.columns(2)
    for n, f in enumerate(b["fitur"]):
        lo, hi = b["rentang"][f]
        rata = (lo + hi) / 2
        with cols[n % 2]:
            nilai[f] = st.number_input(
                f"{f} - {DESKRIPSI.get(f, f)}", value=float(round(rata, 4)),
                help=f"Rentang data latih: {lo:.4g} s/d {hi:.4g}", key=f"{kunci}_{f}", format="%.4f",
            )
    luar = [f for f in b["fitur"] if not (b["rentang"][f][0] <= nilai[f] <= b["rentang"][f][1])]
    if luar:
        st.warning("Nilai di luar rentang data latih (" + ", ".join(luar) + "); hasil bisa kurang andal.")
    return nilai


tab_r, tab_k, tab_t = st.tabs(["Prediksi daya (Regresi)", "Stabilitas grid (Klasifikasi)", "Tentang"])

with tab_r:
    b = muat("model_regresi.joblib")
    if b is None:
        st.error("Model regresi belum ada. Jalankan: python train_regresi.py")
    else:
        st.write("Prediksi **daya listrik bersih per jam (MW)** pembangkit siklus gabungan dari kondisi ambien.")
        x = form_input(b, "r")
        if st.button("Prediksi daya", type="primary"):
            Z = b["scaler"].transform(pd.DataFrame([x])[b["fitur"]].values)
            hasil = float(b["model"].predict(Z)[0]) * b["y_std"] + b["y_mean"]
            st.metric("Prediksi daya listrik (PE)", f"{hasil:.2f} MW")
        info_model(b, "reg")
        p = os.path.join(HASIL_DIR, "pred_vs_aktual.png")
        if os.path.exists(p):
            st.image(p, caption="Prediksi vs aktual (data uji)", width=380)

with tab_k:
    b = muat("model_klasifikasi.joblib")
    if b is None:
        st.error("Model klasifikasi belum ada. Jalankan: python train_klasifikasi.py")
    else:
        st.write("Klasifikasi **stabil / tidak stabil** sebuah jaringan listrik 4 peserta (1 produsen, 3 konsumen).")
        x = form_input(b, "k")
        if st.button("Klasifikasikan", type="primary"):
            Z = b["scaler"].transform(pd.DataFrame([x])[b["fitur"]].values)
            proba = b["model"].predict_proba(Z)[0]
            idx = int(np.argmax(proba))
            kelas = b["kelas"][idx]
            (st.success if kelas == "stable" else st.error)(f"Hasil: **{kelas.upper()}** (keyakinan {proba[idx]*100:.1f}%)")
            st.progress(float(proba[1]), text=f"Probabilitas stable: {proba[1]*100:.1f}%")
        info_model(b, "klas")
        p = os.path.join(HASIL_DIR, "confusion_matrix.png")
        if os.path.exists(p):
            st.image(p, caption="Confusion matrix (data uji)", width=320)

with tab_t:
    st.markdown(
        """
**Dataset**
- Regresi: *Combined Cycle Power Plant*, UCI (Tüfekci & Kaya, 2014), https://doi.org/10.24432/C5002N
- Klasifikasi: *Electrical Grid Stability Simulated Data*, UCI (Arzamasov dkk., 2018), https://doi.org/10.24432/C5PG66

**Metode:** Backpropagation Neural Network (MLP) dengan standardisasi fitur, pembagian data
70% latih / 15% validasi / 15% uji, dan 4 konfigurasi eksperimen. Model terbaik dipilih dari metrik validasi.

Aplikasi ini untuk keperluan akademik, bukan untuk keputusan operasional pembangkit/jaringan listrik.
"""
    )
