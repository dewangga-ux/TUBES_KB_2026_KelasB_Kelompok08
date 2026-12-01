import os
import json
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Building Energy Efficiency AI - Kelompok 8", layout="wide")
st.title("🏢 Intelligent Building Energy Efficiency System")
st.caption("Hybrid AI: GA + PSO + Multi-Output MLP + Fuzzy Logic | Kelompok 8 - ITK")

tabs = st.tabs([
    "1. Overview",
    "2. Dataset Explorer",
    "3. GA Optimization",
    "4. PSO Optimization",
    "5. Neural Network",
    "6. Fuzzy Inference",
    "7. Prediction / Simulation",
    "8. Model Comparison"
])

with tabs[0]:
    st.subheader("Project Overview & Arsitektur Sistem")
    st.markdown("""
    - **Dataset:** Energy Efficiency (UCI ID 242) — 768 sampel bangunan, 8 fitur desain (`X1`–`X8`), 2 target (`Y1` Heating Load, `Y2` Cooling Load).
    - **Anggota Kelompok 8:** Muhammad Syahrul Nugroho, Silluet Sub'han Benjiro, Dewangga Esa Putra Adi H, Ismail.
    - **Alur Sistem:** `Data UCI -> Preprocessing -> GA (Feature Selection) -> PSO (MLP Tuning) -> Multi-Output MLP -> Fuzzy Inference -> Keputusan Efisiensi`.
    """)

with tabs[1]:
    st.subheader("Dataset Explorer (UCI ID 242)")
    try:
        df = pd.read_excel("data/ENB2012_data.xlsx").dropna(axis=1, how="all").dropna(axis=0, how="all")
        cols = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "Y1", "Y2"]
        df = df[cols]

        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Sampel", df.shape[0])
        c2.metric("Jumlah Fitur Input", 8)
        c3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.dataframe(df.head(10), width="stretch")
        st.write("**Statistik Deskriptif:**")
        st.dataframe(df.describe().round(3), width="stretch")

        st.write("**Heatmap Korelasi:**")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)
    except FileNotFoundError:
        st.warning("File `data/ENB2012_data.xlsx` belum ditemukan di repository.")

with tabs[2]:
    st.subheader("Genetic Algorithm (GA) — Feature Selection")
    res_dir = "results" if os.path.exists("results/ga_results.json") else "result"
    json_path = f"{res_dir}/ga_results.json"
    img_path = f"{res_dir}/ga_convergence.png"

    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            ga = json.load(f)

        sel_count = len(ga["selected_features"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fitur Terpilih", f"{sel_count} / 8 Fitur")
        m2.metric("Baseline Val RMSE (8 Fitur)", f"{ga['baseline_val_rmse']:.4f}")
        m3.metric("GA Val RMSE", f"{ga['ga_val_rmse']:.4f}", delta=f"{ga['ga_val_rmse'] - ga['baseline_val_rmse']:.4f}", delta_color="inverse")
        m4.metric("GA Test RMSE", f"{ga['ga_test_rmse']:.4f}", delta=f"{ga['ga_test_rmse'] - ga['baseline_test_rmse']:.4f}", delta_color="inverse")

        col_left, col_right = st.columns([1.1, 1.3])
        with col_left:
            st.write("**Status Seleksi Fitur:**")
            feat_df = pd.DataFrame(ga["all_features"])
            feat_df["Status"] = feat_df["selected"].map({True: "Terpilih ✅", False: "Dieliminasi ❌"})
            feat_df = feat_df[["code", "name", "Status"]].rename(columns={"code": "Kode", "name": "Parameter Bangunan"})
            st.dataframe(feat_df, width="stretch", hide_index=True)

        with col_right:
            st.write("**Kurva Konvergensi GA:**")
            if os.path.exists(img_path):
                st.image(img_path, width="stretch")
    else:
        st.info("Unggah `ga_results.json` dan `ga_convergence.png` ke folder `result/` atau `results/` di repository.")

for idx, name in enumerate([
    "PSO Hyperparameter Optimization (Minggu 14)",
    "Multi-Output MLP Architecture & Curves (Minggu 14)",
    "Fuzzy Inference System (Minggu 15)",
    "Simulasi Prediksi & Keputusan Efisiensi (Minggu 14–15)",
    "Perbandingan 4 Model Eksperimen (Minggu 14)"
], start=3):
    with tabs[idx]:
        st.info(f"Modul **{name}** sedang dalam tahap pengembangan sesuai jadwal milestone.")
