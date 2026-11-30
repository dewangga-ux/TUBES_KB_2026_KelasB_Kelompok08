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

for idx, name in enumerate([
    "GA Feature Selection (Minggu 13)",
    "PSO Hyperparameter Optimization (Minggu 14)",
    "Multi-Output MLP Architecture & Curves (Minggu 14)",
    "Fuzzy Inference System (Minggu 15)",
    "Simulasi Prediksi & Keputusan Efisiensi (Minggu 14–15)",
    "Perbandingan 4 Model Eksperimen (Minggu 14)"
], start=2):
    with tabs[idx]:
        st.info(f"Modul **{name}** sedang dalam tahap pengembangan sesuai jadwal milestone.")
