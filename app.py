import os
import json
import joblib
import numpy as np
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

try:
    from fuzzy_engine import evaluate_building_efficiency
    HAS_FUZZY_ENGINE = True
except ImportError:
    HAS_FUZZY_ENGINE = False

st.set_page_config(page_title="Building Energy Efficiency AI - Kelompok 8", layout="wide")
st.title("🏢 Intelligent Building Energy Efficiency System")
st.caption("Hybrid AI: GA + PSO + Multi-Output MLP + Fuzzy Logic | Kelompok 8 - ITK")

res_dir = "result" if os.path.exists("result") else "results"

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
        st.info("Unggah `ga_results.json` dan `ga_convergence.png` ke folder `result/` di repository.")

pso_json_path = f"{res_dir}/pso_mlp_results.json"
pso_data = None
if os.path.exists(pso_json_path):
    with open(pso_json_path, "r") as f:
        pso_data = json.load(f)

with tabs[3]:
    st.subheader("Particle Swarm Optimization (PSO) — Hyperparameter Tuning")
    if pso_data:
        hp = pso_data["best_hyperparams"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hidden Layer 1", f"{hp['hidden_layer_1']} Neuron")
        c2.metric("Hidden Layer 2", f"{hp['hidden_layer_2']} Neuron")
        c3.metric("Learning Rate (Adam)", f"{hp['learning_rate']:.5f}")
        c4.metric("Alpha Regularisasi (L2)", f"{hp['alpha']:.6f}")

        col_l, col_r = st.columns([1.0, 1.4])
        with col_l:
            st.write("**Parameter Swarm PSO:**")
            pp = pso_data["pso_params"]
            param_df = pd.DataFrame([
                {"Parameter": "Jumlah Partikel", "Nilai": str(pp["n_particles"])},
                {"Parameter": "Jumlah Iterasi", "Nilai": str(pp["n_iterations"])},
                {"Parameter": "Inertia Weight (w)", "Nilai": f"{pp['w_range'][0]} -> {pp['w_range'][1]}"},
                {"Parameter": "Koefisien Kognitif (c1)", "Nilai": str(pp["c1"])},
                {"Parameter": "Koefisien Sosial (c2)", "Nilai": str(pp["c2"])},
                {"Parameter": "Global Best Val RMSE", "Nilai": f"{pso_data['hybrid_val_metrics']['rmse_overall']:.4f}"}
            ])
            st.dataframe(param_df, width="stretch", hide_index=True)
        with col_r:
            st.write("**Kurva Konvergensi PSO:**")
            if os.path.exists(f"{res_dir}/pso_convergence.png"):
                st.image(f"{res_dir}/pso_convergence.png", width="stretch")
    else:
        st.info("Unggah `pso_mlp_results.json` dan `pso_convergence.png` ke folder `result/` untuk menampilkan hasil PSO.")

with tabs[4]:
    st.subheader("Multi-Output MLP Architecture & Evaluasi Prediksi")
    if pso_data:
        hp = pso_data["best_hyperparams"]
        tm = pso_data["hybrid_test_metrics"]
        st.markdown(f"**Arsitektur Jaringan:** `Input (6 Fitur GA) -> Dense ({hp['hidden_layer_1']}, ReLU) -> Dense ({hp['hidden_layer_2']}, ReLU) -> Output (2: Y1, Y2)` | **Epochs:** `{pso_data['n_epochs_trained']}`")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test RMSE Overall", f"{tm['rmse_overall']:.4f}")
        k2.metric("Test R² Overall", f"{tm['r2_overall']:.4f}")
        k3.metric("Y1 Heating RMSE / R²", f"{tm['rmse_y1']:.3f} / {tm['r2_y1']:.4f}")
        k4.metric("Y2 Cooling RMSE / R²", f"{tm['rmse_y2']:.3f} / {tm['r2_y2']:.4f}")

        if os.path.exists(f"{res_dir}/mlp_training_and_pred.png"):
            st.image(f"{res_dir}/mlp_training_and_pred.png", width="stretch")
    else:
        st.info("Unggah `pso_mlp_results.json` dan `mlp_training_and_pred.png` ke folder `result/` untuk menampilkan evaluasi MLP.")

with tabs[5]:
    st.subheader("Fuzzy Inference System (Mamdani) — Klasifikasi Efisiensi Energi")
    fuzzy_json_path = f"{res_dir}/fuzzy_results.json"
    if os.path.exists(fuzzy_json_path):
        with open(fuzzy_json_path, "r") as f:
            fz = json.load(f)

        summ = fz["test_set_summary"]
        cats = summ["category_counts"]
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Rata-rata Skor Efisiensi", f"{summ['mean_score']} / 100")
        f2.metric("Sangat Efisien (Grade A)", f"{cats['Sangat Efisien']} Bangunan")
        f3.metric("Efisien (Grade B)", f"{cats['Efisien']} Bangunan")
        f4.metric("Cukup / Boros (Grade C & D)", f"{cats['Cukup Efisien'] + cats['Boros Energi']} Bangunan")

        st.write("**Fungsi Keanggotaan Input (`Y1`, `Y2`) dan Output (`Skor Efisiensi Z`):**")
        if os.path.exists(f"{res_dir}/fuzzy_membership.png"):
            st.image(f"{res_dir}/fuzzy_membership.png", width="stretch")

        col_rule, col_dist = st.columns([1.05, 1.35])
        with col_rule:
            st.write("**Basis Pengetahuan (9 Aturan Mamdani):**")
            st.dataframe(pd.DataFrame(fz["rules_table"]), width="stretch", hide_index=True)
        with col_dist:
            st.write("**Distribusi Kelas & Pemetaan Skor Test Set:**")
            if os.path.exists(f"{res_dir}/fuzzy_test_distribution.png"):
                st.image(f"{res_dir}/fuzzy_test_distribution.png", width="stretch")
    else:
        st.info("Unggah `fuzzy_results.json`, `fuzzy_membership.png`, dan `fuzzy_test_distribution.png` ke folder `result/` untuk menampilkan modul Fuzzy Inference.")

with tabs[6]:
    st.subheader("Simulasi Prediksi & Rekomendasi Efisiensi (GA + PSO + MLP + Fuzzy)")
    model_file = "models/best_ga_pso_mlp.joblib"
    scaler_file = "models/scaler_6feat.joblib"

    if os.path.exists(model_file) and os.path.exists(scaler_file):
        mlp_model = joblib.load(model_file)
        bundle = joblib.load(scaler_file)
        scaler = bundle["scaler"]
        bounds = bundle["feature_bounds"]

        st.write("Atur 6 parameter arsitektur bangunan hasil seleksi fitur Genetic Algorithm:")
        col_a, col_b = st.columns(2)
        with col_a:
            x1 = st.slider("X1 — Relative Compactness", bounds["X1"]["min"], bounds["X1"]["max"], bounds["X1"]["mean"], step=0.01)
            x2 = st.slider("X2 — Surface Area (m²)", bounds["X2"]["min"], bounds["X2"]["max"], bounds["X2"]["mean"], step=5.0)
            x3 = st.slider("X3 — Wall Area (m²)", bounds["X3"]["min"], bounds["X3"]["max"], bounds["X3"]["mean"], step=5.0)
        with col_b:
            x4 = st.slider("X4 — Roof Area (m²)", bounds["X4"]["min"], bounds["X4"]["max"], bounds["X4"]["mean"], step=5.0)
            x5 = st.slider("X5 — Overall Height (m)", bounds["X5"]["min"], bounds["X5"]["max"], bounds["X5"]["mean"], step=0.5)
            x7 = st.slider("X7 — Glazing Area (rasio)", bounds["X7"]["min"], bounds["X7"]["max"], bounds["X7"]["mean"], step=0.05)

        if st.button("Jalankan Prediksi & Inferensi Fuzzy", type="primary"):
            x_in = np.array([[x1, x2, x3, x4, x5, x7]])
            x_scaled = scaler.transform(x_in)
            pred = mlp_model.predict(x_scaled)[0]
            y1_pred, y2_pred = float(pred[0]), float(pred[1])
            total_load = y1_pred + y2_pred

            if HAS_FUZZY_ENGINE:
                fz_res = evaluate_building_efficiency(y1_pred, y2_pred)
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Heating Load (Y1)", f"{y1_pred:.2f} kWh/m²")
                r2.metric("Cooling Load (Y2)", f"{y2_pred:.2f} kWh/m²")
                r3.metric("Total Beban Termal", f"{total_load:.2f} kWh/m²")
                r4.metric("Skor Efisiensi Fuzzy", f"{fz_res['score']} / 100")

                if fz_res["score"] >= 62.0:
                    st.success(f"**Status Efisiensi:** {fz_res['grade']} — {fz_res['recommendation']}")
                elif fz_res["score"] >= 40.0:
                    st.warning(f"**Status Efisiensi:** {fz_res['grade']} — {fz_res['recommendation']}")
                else:
                    st.error(f"**Status Efisiensi:** {fz_res['grade']} — {fz_res['recommendation']}")

                with st.expander("Lihat Detail Fuzzifikasi & Aturan Aktif (Mamdani)"):
                    st.write("**Derajat Keanggotaan Heating Load (Y1):**", fz_res["mu_y1"])
                    st.write("**Derajat Keanggotaan Cooling Load (Y2):**", fz_res["mu_y2"])
                    st.dataframe(pd.DataFrame(fz_res["active_rules"]), width="stretch", hide_index=True)
            else:
                r1, r2, r3 = st.columns(3)
                r1.metric("Prediksi Heating Load (Y1)", f"{y1_pred:.2f} kWh/m²")
                r2.metric("Prediksi Cooling Load (Y2)", f"{y2_pred:.2f} kWh/m²")
                r3.metric("Total Beban Termal (Y1 + Y2)", f"{total_load:.2f} kWh/m²")
                st.info("Unggah `fuzzy_engine.py` ke root repository untuk menampilkan skor dan klasifikasi efisiensi Fuzzy.")
    else:
        st.info("Unggah `models/best_ga_pso_mlp.joblib` dan `models/scaler_6feat.joblib` ke repository untuk mengaktifkan simulasi interaktif.")

with tabs[7]:
    st.subheader("Perbandingan Performa 4 Skenario Model Eksperimen")
    if pso_data:
        rows = []
        for c in pso_data["comparison"]:
            rows.append({
                "Skenario Model": c["model"],
                "Fitur": f"{c['features']} Fitur",
                "Arsitektur MLP": c["arch"],
                "Val RMSE": c["val"]["rmse_overall"],
                "Test RMSE": c["test"]["rmse_overall"],
                "Test MAE": c["test"]["mae_overall"],
                "Test R²": c["test"]["r2_overall"],
                "Test RMSE Y1": c["test"]["rmse_y1"],
                "Test RMSE Y2": c["test"]["rmse_y2"]
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if os.path.exists(f"{res_dir}/model_comparison.png"):
            st.image(f"{res_dir}/model_comparison.png", width="stretch")
    else:
        st.info("Unggah `pso_mlp_results.json` dan `model_comparison.png` ke folder `result/` untuk menampilkan tabel perbandingan.")
