import numpy as np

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

# Semesta pembicaraan (Universe of Discourse)
Y1_UNIVERSE = np.linspace(0, 50, 501)   # Heating Load (kWh/m2)
Y2_UNIVERSE = np.linspace(0, 55, 551)   # Cooling Load (kWh/m2)
Z_UNIVERSE = np.linspace(0, 100, 501)   # Skor Efisiensi Energi (0-100)

# Parameter fungsi keanggotaan
Y1_MF_PARAMS = {
    "Rendah": ("trap", [0, 0, 12, 20]),
    "Sedang": ("tri",  [14, 24, 34]),
    "Tinggi": ("trap", [28, 36, 50, 50])
}

Y2_MF_PARAMS = {
    "Rendah": ("trap", [0, 0, 15, 23]),
    "Sedang": ("tri",  [17, 27, 37]),
    "Tinggi": ("trap", [31, 39, 55, 55])
}

Z_MF_PARAMS = {
    "Boros":          ("trap", [0, 0, 20, 40]),
    "Cukup":          ("tri",  [30, 50, 70]),
    "Efisien":        ("tri",  [60, 78, 92]),
    "Sangat Efisien": ("trap", [82, 92, 100, 100])
}

# 9 Aturan Fuzzy Mamdani: (Y1_label, Y2_label, Output_Z_label)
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

def fuzzify_inputs(y1_val, y2_val):
    y1_arr = np.array([float(y1_val)])
    y2_arr = np.array([float(y2_val)])
    mu_y1 = {k: float(_eval_mf(y1_arr, t, p)[0]) for k, (t, p) in Y1_MF_PARAMS.items()}
    mu_y2 = {k: float(_eval_mf(y2_arr, t, p)[0]) for k, (t, p) in Y2_MF_PARAMS.items()}
    return mu_y1, mu_y2

def evaluate_building_efficiency(y1_val, y2_val):
    mu_y1, mu_y2 = fuzzify_inputs(y1_val, y2_val)

    # Precompute output membership curves
    z_curves = {k: _eval_mf(Z_UNIVERSE, t, p) for k, (t, p) in Z_MF_PARAMS.items()}
    aggregated = np.zeros_like(Z_UNIVERSE)
    active_rules = []

    for r_idx, (l1, l2, out_label) in enumerate(FUZZY_RULES, start=1):
        strength = min(mu_y1[l1], mu_y2[l2])  # Operator AND (MIN)
        if strength > 0:
            clipped = np.minimum(strength, z_curves[out_label])  # Implikasi Mamdani (MIN)
            aggregated = np.maximum(aggregated, clipped)         # Agregasi (MAX)
            active_rules.append({
                "rule": f"R{r_idx}: IF Y1={l1} AND Y2={l2} THEN {out_label}",
                "strength": round(strength, 4)
            })

    # Defuzzifikasi Centroid (Center of Gravity)
    denom = float(np.sum(aggregated))
    score = float(np.sum(Z_UNIVERSE * aggregated) / denom) if denom > 0 else 50.0
    score = round(score, 2)

    if score >= 80.0:
        grade = "Grade A — Sangat Efisien (Green Building)"
        short_label = "Sangat Efisien"
        recommendation = "Desain selubung bangunan sangat optimal. Pertahankan rasio kekompakan dan luas kaca saat ini."
    elif score >= 62.0:
        grade = "Grade B — Efisien"
        short_label = "Efisien"
        recommendation = "Konsumsi energi termal tergolong baik. Penambahan shading pasif pada bukaan kaca dapat menekan cooling load lebih jauh."
    elif score >= 40.0:
        grade = "Grade C — Cukup Efisien"
        short_label = "Cukup Efisien"
        recommendation = "Beban termal menengah. Pertimbangkan peningkatan insulasi atap (Roof Area) dan pengurangan rasio Glazing Area."
    else:
        grade = "Grade D — Boros Energi (Perlu Redesain)"
        short_label = "Boros Energi"
        recommendation = "Beban pemanasan/pendinginan tinggi. Tingkatkan Relative Compactness (X1) dan kurangi rasio bukaan kaca (X7)."

    return {
        "score": score,
        "grade": grade,
        "short_label": short_label,
        "recommendation": recommendation,
        "mu_y1": {k: round(v, 4) for k, v in mu_y1.items()},
        "mu_y2": {k: round(v, 4) for k, v in mu_y2.items()},
        "active_rules": active_rules,
        "aggregated_curve": aggregated
    }
