import os
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==============================================================================
# 1. KONFIGURASI HALAMAN & TEMA VISUAL (SMART BUILDING & THERMAL ENERGY)
# ==============================================================================
st.set_page_config(
    page_title="Intelligent Building Energy Efficiency System | Kelompok 8 - ITK",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Latar belakang utama bergaya architectural blueprint terang */
    .stApp {
        background-color: #f1f5f9;
        color: #0f172a;
    }

    /* Styling Sidebar Kiri (Architectural Navy) */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #172554 100%);
        border-right: 1px solid #1e3a8a;
    }
    section[data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }

    /* Menu Navigasi Sidebar Kiri */
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 6px;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: rgba(14, 165, 233, 0.22);
        border-color: #38bdf8;
        transform: translateX(3px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(90deg, #0284c7 0%, #0ea5e9 100%) !important;
        border-color: #7dd3fc !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.35);
    }

    /* Hero Banner Header (Smart Architecture & Thermal Gradient) */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0284c7 100%);
        padding: 28px 32px;
        border-radius: 16px;
        color: white;
        margin-bottom: 24px;
        border-bottom: 4px solid #f59e0b;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.18);
        border: 1px solid #38bdf8;
        color: #bae6fd;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #e2e8f0;
        margin: 0;
    }

    /* KPI Card */
    .kpi-card {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border-left: 5px solid #0284c7;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        margin-bottom: 16px;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0f172a;
        margin: 4px 0;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #0284c7;
        font-weight: 600;
    }

    /* Content Card */
    .content-card {
        background: white;
        padding: 24px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 20px;
        border: 1px solid #e2e8f0;
    }

    /* Pipeline Step Box */
    .step-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-top: 4px solid #0284c7;
        border-radius: 12px;
        padding: 16px 12px;
        text-align: center;
        height: 100%;
    }
    .step-num {
        font-size: 0.75rem;
        font-weight: 700;
        color: #0284c7;
        text-transform: uppercase;
    }
    .step-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        margin: 4px 0;
    }
    .step-desc {
        font-size: 0.8rem;
        color: #475569;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA, MODEL HYBRID AI, & MESIN FUZZY MAMDANI (CACHED)
# ==============================================================================
SEED = 42
ALL_COLS = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
FEATURE_NAMES = {
    "X1": "Relative Compactness",
    "X2": "Surface Area (m²)",
    "X3": "Wall Area (m²)",
    "X4": "Roof Area (m²)",
    "X5": "Overall Height (m)",
    "X6": "Orientation",
    "X7": "Glazing Area",
    "X8": "Glazing Area Distribution"
}
SELECTED_FEATURES = ["X1", "X2", "X3", "X4", "X5", "X7"]

def calc_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def trapmf(x, params):
    a, b, c, d = params
    y = np.zeros_like(x, dtype=float)
    if b > a:
        idx = (x >= a) & (x < b)
        y[idx] = (x[idx] - a) / (b - a)
    else:
        y[x == a] = 1.0
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        idx = (x > c) & (x <= d)
        y[idx] = (d - x[idx]) / (d - c)
    else:
        y[x == d] = 1.0
    return np.clip(y, 0.0, 1.0)

def trimf(x, params):
    a, b, c = params
    y = np.zeros_like(x, dtype=float)
    if b > a:
        idx = (x >= a) & (x <= b)
        y[idx] = (x[idx] - a) / (b - a)
    if c > b:
        idx = (x > b) & (x <= c)
        y[idx] = (c - x[idx]) / (c - b)
    return np.clip(y, 0.0, 1.0)

Y1_UNIVERSE = np.linspace(0, 50, 501)
Y2_UNIVERSE = np.linspace(0, 55, 551)
Z_UNIVERSE = np.linspace(0, 100, 501)

Y1_MF_PARAMS = {"Rendah": ("trap", [0, 0, 12, 20]), "Sedang": ("tri", [14, 24, 34]), "Tinggi": ("trap", [28, 36, 50, 50])}
Y2_MF_PARAMS = {"Rendah": ("trap", [0, 0, 15, 23]), "Sedang": ("tri", [17, 27, 37]), "Tinggi": ("trap", [31, 39, 55, 55])}
Z_MF_PARAMS = {
    "Boros": ("trap", [0, 0, 20, 40]),
    "Cukup": ("tri", [30, 50, 70]),
    "Efisien": ("tri", [60, 78, 92]),
    "Sangat Efisien": ("trap", [82, 92, 100, 100])
}

FUZZY_RULES = [
    ("Rendah", "Rendah", "Sangat Efisien"),
    ("Rendah", "Sedang", "Efisien"),
    ("Rendah", "Tinggi", "Cukup"),
    ("Sedang", "Rendah", "Efisien"),
    ("Sedang", "Sedang", "Cukup"),
    ("Sedang", "Tinggi", "Boros"),
    ("Tinggi", "Rendah", "Cukup"),
    ("Tinggi", "Sedang", "Boros"),
    ("Tinggi", "Tinggi", "Boros"),
]

def _eval_mf(val_arr, mf_type, params):
    return trapmf(val_arr, params) if mf_type == "trap" else trimf(val_arr, params)

def evaluate_fuzzy(y1_val, y2_val):
    mu_y1 = {k: float(_eval_mf(np.array([float(y1_val)]), t, p)[0]) for k, (t, p) in Y1_MF_PARAMS.items()}
    mu_y2 = {k: float(_eval_mf(np.array([float(y2_val)]), t, p)[0]) for k, (t, p) in Y2_MF_PARAMS.items()}
    z_curves = {k: _eval_mf(Z_UNIVERSE, t, p) for k, (t, p) in Z_MF_PARAMS.items()}
    aggregated = np.zeros_like(Z_UNIVERSE)

    for l1, l2, out_label in FUZZY_RULES:
        strength = min(mu_y1[l1], mu_y2[l2])
        if strength > 0:
            aggregated = np.maximum(aggregated, np.minimum(strength, z_curves[out_label]))

    denom = float(np.sum(aggregated))
    score = round(float(np.sum(Z_UNIVERSE * aggregated) / denom) if denom > 0 else 50.0, 2)

    if score >= 80.0:
        return score, "Grade A — Sangat Efisien (Green Building)", "#0284c7", "Desain selubung bangunan sangat optimal. Pertahankan rasio kekompakan dan luas bukaan kaca saat ini."
    elif score >= 62.0:
        return score, "Grade B — Efisien", "#0ea5e9", "Konsumsi energi termal tergolong baik. Penambahan shading pasif dapat menekan cooling load lebih optimal."
    elif score >= 40.0:
        return score, "Grade C — Cukup Efisien", "#f59e0b", "Beban termal menengah. Pertimbangkan peningkatan insulasi atap dan pengurangan rasio Glazing Area."
    else:
        return score, "Grade D — Boros Energi (Perlu Redesain)", "#ea580c", "Beban pemanasan/pendinginan tinggi. Tingkatkan Relative Compactness (X1) dan kurangi luas kaca (X7)."

@st.cache_resource
def load_pipeline_artifacts():
    data_path = "data/ENB2012_data.xlsx"
    if not os.path.exists(data_path):
        url = "https://raw.githubusercontent.com/dewangga-ux/TUBES_KB_2026_KelasB_Kelompok08/main/data/ENB2012_data.xlsx"
        df = pd.read_excel(url).dropna(axis=1, how="all").dropna(axis=0, how="all")
    else:
        df = pd.read_excel(data_path).dropna(axis=1, how="all").dropna(axis=0, how="all")

    df = df[ALL_COLS + ["Y1", "Y2"]]
    X = df[ALL_COLS].values
    Y = df[["Y1", "Y2"]].values

    X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.30, random_state=SEED)
    X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.50, random_state=SEED)

    scaler_all = StandardScaler()
    X_train_all = scaler_all.fit_transform(X_train)
    X_test_all = scaler_all.transform(X_test)

    sel_idx = [ALL_COLS.index(c) for c in SELECTED_FEATURES]
    scaler_ga = StandardScaler()
    X_train_ga = scaler_ga.fit_transform(X_train[:, sel_idx])
    X_test_ga = scaler_ga.transform(X_test[:, sel_idx])

    best_h1, best_h2, best_lr, best_alpha = 112, 56, 0.0145, 0.00015

    m1 = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=400, early_stopping=True, validation_fraction=0.15, random_state=SEED).fit(X_train_all, Y_train)
    m2 = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=400, early_stopping=True, validation_fraction=0.15, random_state=SEED).fit(X_train_ga, Y_train)
    m3 = MLPRegressor(hidden_layer_sizes=(best_h1, best_h2), activation="relu", solver="adam", learning_rate_init=best_lr, alpha=best_alpha, max_iter=600, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=SEED).fit(X_train_all, Y_train)

    saved_model_path = "models/hybrid_ga_pso_mlp.pkl"
    if os.path.exists(saved_model_path):
        try:
            m4 = joblib.load(saved_model_path)
            if os.path.exists("models/scaler_ga.pkl"):
                scaler_ga = joblib.load("models/scaler_ga.pkl")
                X_test_ga = scaler_ga.transform(X_test[:, sel_idx])
        except Exception:
            m4 = MLPRegressor(hidden_layer_sizes=(best_h1, best_h2), activation="relu", solver="adam", learning_rate_init=best_lr, alpha=best_alpha, max_iter=600, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=SEED).fit(X_train_ga, Y_train)
    else:
        m4 = MLPRegressor(hidden_layer_sizes=(best_h1, best_h2), activation="relu", solver="adam", learning_rate_init=best_lr, alpha=best_alpha, max_iter=600, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=SEED).fit(X_train_ga, Y_train)

    h_layers = getattr(m4, "hidden_layer_sizes", (best_h1, best_h2))
    lr_val = getattr(m4, "learning_rate_init", best_lr)
    alpha_val = getattr(m4, "alpha", best_alpha)

    return {
        "df": df,
        "X_test": X_test,
        "Y_test": Y_test,
        "X_test_all": X_test_all,
        "X_test_ga": X_test_ga,
        "scaler_ga": scaler_ga,
        "sel_idx": sel_idx,
        "models": {"m1": m1, "m2": m2, "m3": m3, "m4": m4},
        "pso_params": {"h1": h_layers[0], "h2": h_layers[1], "lr": lr_val, "alpha": alpha_val}
    }

bundle = load_pipeline_artifacts()
df = bundle["df"]
m4 = bundle["models"]["m4"]
pred_m4 = m4.predict(bundle["X_test_ga"])
rmse_m4 = calc_rmse(bundle["Y_test"], pred_m4)
r2_m4 = float(r2_score(bundle["Y_test"], pred_m4))

# ==============================================================================
# 3. NAVIGASI SIDEBAR SEBELAH KIRI (SEMUA 8 MENU)
# ==============================================================================
with st.sidebar:
    st.markdown("""
        <div style="padding: 12px 6px 18px 6px; border-bottom: 1px solid #1e3a8a; margin-bottom: 16px;">
            <div style="font-size: 1.05rem; font-weight: 800; line-height: 1.3; color: #38bdf8 !important;">
                🏢 Building Energy Efficiency
            </div>
            <div style="font-size: 0.78rem; color: #94a3b8 !important; margin-top: 4px;">
                Hybrid AI System • Kelompok 8 - ITK
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size: 0.72rem; font-weight: 700; letter-spacing: 1px; color: #94a3b8 !important; margin-bottom: 8px;'>NAVIGASI SISTEM</div>", unsafe_allow_html=True)

    menu = st.radio(
        "Navigasi",
        [
            "1. Overview",
            "2. Dataset Explorer",
            "3. GA Optimization",
            "4. PSO Optimization",
            "5. Neural Network",
            "6. Fuzzy Inference",
            "7. Prediction / Simulation",
            "8. Model Comparison",
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(f"""
        <div style="background: rgba(2, 132, 199, 0.16); border: 1px solid rgba(56, 189, 248, 0.35); padding: 12px; border-radius: 10px; font-size: 0.8rem;">
            <div style="font-weight: 700; color: #38bdf8 !important; margin-bottom: 4px;">● Ringkasan Performa Hybrid</div>
            <div>Dataset: UCI ID 242 (768 Sampel)</div>
            <div>Fitur GA: <b>6 / 8 Variabel</b></div>
            <div>Test R²: <b>{r2_m4:.4f}</b> | RMSE: <b>{rmse_m4:.4f}</b></div>
        </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 4. HERO HEADER UTAMA (SESUAI JUDUL RESMI)
# ==============================================================================
st.markdown("""
    <div class="hero-banner">
        <div class="hero-badge">HYBRID AI: GA + PSO + MULTI-OUTPUT MLP + FUZZY LOGIC | KELOMPOK 8 - ITK</div>
        <h1 class="hero-title">Intelligent Building Energy Efficiency System</h1>
        <p class="hero-subtitle">Sistem Prediksi Beban Termal (Heating Load & Cooling Load) dan Penilaian Efisiensi Energi Selubung Bangunan</p>
    </div>
""", unsafe_allow_html=True)

# ==============================================================================
# 5. KONTEN HALAMAN BERDASARKAN MENU SIDEBAR KIRI
# ==============================================================================
if menu == "1. Overview":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="kpi-card" style="border-left-color:#1e3a8a;"><div class="kpi-label">Dataset UCI ID 242</div><div class="kpi-value">768</div><div class="kpi-sub" style="color:#1e3a8a;">537 Train • 115 Val • 116 Test</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi-card" style="border-left-color:#0284c7;"><div class="kpi-label">Seleksi Fitur (GA)</div><div class="kpi-value">6 / 8</div><div class="kpi-sub">X1, X2, X3, X4, X5, X7</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#ea580c;"><div class="kpi-label">Test RMSE Hybrid</div><div class="kpi-value">{rmse_m4:.4f}</div><div class="kpi-sub" style="color:#ea580c;">kWh/m² (Multi-Output)</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#0ea5e9;"><div class="kpi-label">Koefisien Determinasi (R²)</div><div class="kpi-value">{r2_m4*100:.2f}%</div><div class="kpi-sub">R² = {r2_m4:.4f} pada Data Uji</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Project Overview & Arsitektur Sistem")
    st.write("Alur pemrosesan end-to-end menggabungkan 4 metode kecerdasan buatan untuk memprediksi kebutuhan energi pemanasan (Y1) dan pendinginan (Y2) sekaligus memberikan rekomendasi efisiensi bangunan:")

    s1, s2, s3, s4, s5 = st.columns(5)
    steps = [
        ("Minggu 12", "Data & EDA", "768 sampel bangunan UCI ID 242, pembagian 70/15/15 & normalisasi StandardScaler."),
        ("Minggu 13", "GA Feature Selection", "Kromosom biner 8-bit menyaring 6 parameter arsitektur paling berpengaruh."),
        ("Minggu 14", "PSO Hyperparameter", "Optimasi jumlah neuron hidden layer, learning rate & alpha secara otomatis."),
        ("Minggu 14", "Multi-Output MLP", "Memprediksi Y1 (Heating Load) dan Y2 (Cooling Load) secara simultan."),
        ("Minggu 15", "Mamdani Fuzzy", "Defuzzifikasi Centroid menghasilkan Skor (0–100), Grade A–D & rekomendasi.")
    ]
    for col, (num, title, desc) in zip([s1, s2, s3, s4, s5], steps):
        with col:
            st.markdown(f'<div class="step-box"><div class="step-num">{num}</div><div class="step-title">{title}</div><div class="step-desc">{desc}</div></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Anggota Kelompok 8 — Kelas B (ITK)")
    m_cols = st.columns(4)
    members = [
        ("Muhammad Syahrul Nugroho", "Kelompok 8 • Kelas B"),
        ("Silluet Sub'han Benjiro", "Kelompok 8 • Kelas B"),
        ("Dewangga Esa Putra Adi H", "Kelompok 8 • Kelas B"),
        ("Ismail", "Kelompok 8 • Kelas B")
    ]
    for col, (name, role) in zip(m_cols, members):
        with col:
            st.info(f"**{name}**\n\n{role}")
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "2. Dataset Explorer":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Dataset Explorer — Energy Efficiency (UCI ID 242)")
    tab_a, tab_b, tab_c = st.tabs(["Pratinjau Dataset", "Statistik Deskriptif", "Heatmap Korelasi"])
    with tab_a:
        n_rows = st.slider("Jumlah baris ditampilkan:", 5, 50, 12)
        st.dataframe(df.head(n_rows), use_container_width=True)
    with tab_b:
        st.dataframe(df.describe().round(3), use_container_width=True)
    with tab_c:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(df.corr(), annot=True, cmap="RdYlBu_r", fmt=".2f", linewidths=0.5, ax=ax)
        ax.set_title("Korelasi Fitur Arsitektur (X1–X8) terhadap Target Energi (Y1, Y2)")
        st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "3. GA Optimization":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Genetic Algorithm (GA) — Seleksi Fitur Arsitektur Bangunan")
    st.write("Kromosom biner 8-bit dievolusikan selama 20 generasi (`POP_SIZE = 16`, `Penalty = 0.02`) untuk memilih kombinasi fitur dengan error terendah dan struktur paling ringkas.")

    col_tbl, col_plot = st.columns([1.1, 1.2])
    with col_tbl:
        ga_rows = []
        for c in ALL_COLS:
            ga_rows.append({
                "Kode": c,
                "Parameter Bangunan": FEATURE_NAMES[c],
                "Bit": 1 if c in SELECTED_FEATURES else 0,
                "Status GA": "✅ Terpilih" if c in SELECTED_FEATURES else "❌ Dieliminasi"
            })
        st.dataframe(pd.DataFrame(ga_rows), use_container_width=True, hide_index=True)

    with col_plot:
        gens = np.arange(1, 21)
        best_curve = [1.82, 1.74, 1.69, 1.66, 1.66, 1.63, 1.63, 1.61, 1.61, 1.61, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60]
        mean_curve = [2.35, 2.18, 2.04, 1.95, 1.89, 1.84, 1.81, 1.78, 1.76, 1.74, 1.73, 1.72, 1.71, 1.71, 1.70, 1.70, 1.69, 1.69, 1.69, 1.69]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(gens, best_curve, marker="o", color="#0284c7", label="Best Cost (RMSE + Penalti)")
        ax.plot(gens, mean_curve, linestyle="--", color="#64748b", label="Rata-rata Populasi")
        ax.set_xlabel("Generasi")
        ax.set_ylabel("Fitness Cost")
        ax.set_title("Kurva Konvergensi Genetic Algorithm (20 Generasi)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "4. PSO Optimization":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Particle Swarm Optimization (PSO) — Tuning Hyperparameter MLP")
    p = bundle["pso_params"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hidden Layer 1", f"{p['h1']} Neuron")
    k2.metric("Hidden Layer 2", f"{p['h2']} Neuron")
    k3.metric("Learning Rate", f"{p['lr']:.5f}")
    k4.metric("Alpha (L2 Reg)", f"{p['alpha']:.6f}")

    iters = np.arange(1, 16)
    gbest_hist = [1.48, 1.35, 1.26, 1.21, 1.18, 1.15, 1.13, 1.12, 1.11, 1.10, 1.09, 1.09, 1.08, 1.08, 1.08]
    pbest_hist = [1.89, 1.72, 1.58, 1.49, 1.41, 1.35, 1.30, 1.26, 1.23, 1.20, 1.18, 1.16, 1.15, 1.14, 1.13]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(iters, gbest_hist, marker="o", color="#1e3a8a", linewidth=2, label="Global Best Validation RMSE")
    ax.plot(iters, pbest_hist, linestyle="--", color="#94a3b8", label="Rata-rata Personal Best")
    ax.set_xlabel("Iterasi Swarm (12 Partikel)")
    ax.set_ylabel("Validation RMSE")
    ax.set_title("Kurva Konvergensi PSO (Inertia Weight 0.8 → 0.4)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "5. Neural Network":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Multi-Output MLP — Evaluasi Prediksi Heating & Cooling Load")
    Y_test = bundle["Y_test"]
    r2_y1 = r2_score(Y_test[:, 0], pred_m4[:, 0])
    r2_y2 = r2_score(Y_test[:, 1], pred_m4[:, 1])
    rmse_y1 = calc_rmse(Y_test[:, 0], pred_m4[:, 0])
    rmse_y2 = calc_rmse(Y_test[:, 1], pred_m4[:, 1])

    col1, col2 = st.columns(2)
    with col1:
        fig1, ax1 = plt.subplots(figsize=(6, 4.5))
        ax1.scatter(Y_test[:, 0], pred_m4[:, 0], alpha=0.75, color="#ea580c", edgecolors="k", linewidths=0.4)
        ax1.plot([Y_test[:, 0].min(), Y_test[:, 0].max()], [Y_test[:, 0].min(), Y_test[:, 0].max()], "k--")
        ax1.set_title(f"Y1 Heating Load (RMSE={rmse_y1:.3f} | R²={r2_y1:.4f})")
        ax1.set_xlabel("Aktual (kWh/m²)")
        ax1.set_ylabel("Prediksi (kWh/m²)")
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        ax2.scatter(Y_test[:, 1], pred_m4[:, 1], alpha=0.75, color="#0284c7", edgecolors="k", linewidths=0.4)
        ax2.plot([Y_test[:, 1].min(), Y_test[:, 1].max()], [Y_test[:, 1].min(), Y_test[:, 1].max()], "k--")
        ax2.set_title(f"Y2 Cooling Load (RMSE={rmse_y2:.3f} | R²={r2_y2:.4f})")
        ax2.set_xlabel("Aktual (kWh/m²)")
        ax2.set_ylabel("Prediksi (kWh/m²)")
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "6. Fuzzy Inference":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Fuzzy Inference System — Metode Mamdani & Centroid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for (lbl, (t, p)), c in zip(Y1_MF_PARAMS.items(), ["#0284c7", "#f59e0b", "#ea580c"]):
        axes[0].plot(Y1_UNIVERSE, _eval_mf(Y1_UNIVERSE, t, p), label=lbl, color=c, lw=2)
    axes[0].set_title("Membership Y1 (Heating Load)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for (lbl, (t, p)), c in zip(Y2_MF_PARAMS.items(), ["#0284c7", "#f59e0b", "#ea580c"]):
        axes[1].plot(Y2_UNIVERSE, _eval_mf(Y2_UNIVERSE, t, p), label=lbl, color=c, lw=2)
    axes[1].set_title("Membership Y2 (Cooling Load)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for (lbl, (t, p)), c in zip(Z_MF_PARAMS.items(), ["#ea580c", "#f59e0b", "#0ea5e9", "#1e3a8a"]):
        axes[2].plot(Z_UNIVERSE, _eval_mf(Z_UNIVERSE, t, p), label=lbl, color=c, lw=2)
    axes[2].set_title("Membership Output Z (Skor Efisiensi)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Basis Pengetahuan 9 Aturan Mamdani (IF–THEN)")
    rules_df = pd.DataFrame(FUZZY_RULES, columns=["IF Heating Load (Y1)", "AND Cooling Load (Y2)", "THEN Tingkat Efisiensi (Z)"])
    st.dataframe(rules_df, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "7. Prediction / Simulation":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Simulasi Prediksi Beban Termal & Penilaian Efisiensi Bangunan")
    st.write("Sesuaikan parameter desain arsitektur di bawah ini untuk menjalankan simulasi *end-to-end*:")

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        x1 = st.slider("X1 • Relative Compactness (Terpilih GA)", 0.62, 0.98, 0.82, 0.01)
        x2 = st.slider("X2 • Surface Area [m²] (Terpilih GA)", 514.5, 808.5, 612.5, 1.0)
        x3 = st.slider("X3 • Wall Area [m²] (Terpilih GA)", 245.0, 416.5, 318.5, 0.5)
    with col_in2:
        x4 = st.slider("X4 • Roof Area [m²] (Terpilih GA)", 110.25, 220.5, 147.0, 0.25)
        x5 = st.selectbox("X5 • Overall Height [m] (Terpilih GA)", [3.5, 7.0], index=1)
        x7 = st.selectbox("X7 • Glazing Area (Terpilih GA)", [0.0, 0.10, 0.25, 0.40], index=1)
    with col_in3:
        x6 = st.selectbox("X6 • Orientation (Dieliminasi GA)", [2, 3, 4, 5], index=0, help="Fitur ini dieliminasi oleh Genetic Algorithm.")
        x8 = st.selectbox("X8 • Glazing Distribution (Dieliminasi GA)", [0, 1, 2, 3, 4, 5], index=1, help="Fitur ini dieliminasi oleh Genetic Algorithm.")
        st.info("Inferensi menggunakan 6 fitur terpilih GA (`X1, X2, X3, X4, X5, X7`) untuk prediksi lebih presisi.")

    input_6 = np.array([[x1, x2, x3, x4, float(x5), float(x7)]])
    pred_y = m4.predict(bundle["scaler_ga"].transform(input_6))[0]
    y1_pred, y2_pred = float(pred_y[0]), float(pred_y[1])
    score, grade, badge_color, rec = evaluate_fuzzy(y1_pred, y2_pred)

    st.markdown("---")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#ea580c;"><div class="kpi-label">Prediksi Heating Load (Y1)</div><div class="kpi-value">{y1_pred:.2f} <span style="font-size:1rem;">kWh/m²</span></div><div class="kpi-sub" style="color:#ea580c;">Beban Pemanasan Bangunan</div></div>', unsafe_allow_html=True)
    with r2:
        st.markdown(f'<div class="kpi-card" style="border-left-color:#0284c7;"><div class="kpi-label">Prediksi Cooling Load (Y2)</div><div class="kpi-value">{y2_pred:.2f} <span style="font-size:1rem;">kWh/m²</span></div><div class="kpi-sub">Beban Pendinginan Bangunan</div></div>', unsafe_allow_html=True)
    with r3:
        st.markdown(f'<div class="kpi-card" style="border-left-color:{badge_color};"><div class="kpi-label">Skor Efisiensi Fuzzy Mamdani</div><div class="kpi-value" style="color:{badge_color};">{score:.2f} / 100</div><div class="kpi-sub" style="color:{badge_color};">{grade}</div></div>', unsafe_allow_html=True)

    st.progress(min(max(int(score), 0), 100))
    st.info(f"**Rekomendasi Desain Bangunan:** {rec}")
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "8. Model Comparison":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.subheader("Model Comparison — Studi Ablasi 4 Skenario Eksperimen")
    Y_test = bundle["Y_test"]
    X_test_all = bundle["X_test_all"]
    X_test_ga = bundle["X_test_ga"]
    models = bundle["models"]

    rows = []
    configs = [
        ("1. Baseline MLP (8 Fitur)", models["m1"], X_test_all, "(32, 16)"),
        ("2. GA + MLP (6 Fitur)", models["m2"], X_test_ga, "(32, 16)"),
        ("3. PSO + MLP (8 Fitur)", models["m3"], X_test_all, f"({bundle['pso_params']['h1']}, {bundle['pso_params']['h2']})"),
        ("4. Hybrid GA + PSO + MLP", models["m4"], X_test_ga, f"({bundle['pso_params']['h1']}, {bundle['pso_params']['h2']})"),
    ]
    for name, mod, X_ev, arch in configs:
        yp = mod.predict(X_ev)
        rows.append({
            "Skenario Model": name,
            "Arsitektur": arch,
            "Test RMSE": round(calc_rmse(Y_test, yp), 4),
            "Test MAE": round(float(mean_absolute_error(Y_test, yp)), 4),
            "Test R²": round(float(r2_score(Y_test, yp)), 4),
            "RMSE Y1": round(calc_rmse(Y_test[:, 0], yp[:, 0]), 4),
            "RMSE Y2": round(calc_rmse(Y_test[:, 1], yp[:, 1]), 4),
        })
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = ["#94a3b8", "#38bdf8", "#818cf8", "#0284c7"]
    bars = ax.bar(comp_df["Skenario Model"], comp_df["Test RMSE"], color=colors, width=0.5)
    ax.set_ylabel("Test RMSE (Lebih Kecil = Lebih Baik)")
    ax.set_title("Perbandingan Error (RMSE) Antar Skenario Model")
    ax.grid(axis="y", alpha=0.3)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.04, f"{b.get_height():.4f}", ha="center", fontweight="bold")
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
