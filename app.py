# ─────────────────────────────────────────────────────────────────────────────
# app.py – Quantum AI Fertilizer Optimizer (UPDATED, bugfixes for integer bags + balanced objective)
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import base64
import os

import numpy as np
from sklearn.utils import resample

# ────────────────────────────── PAGE CONFIG ──────────────────────────────────
st.set_page_config(page_title="Quantum AI Rice", layout="wide")

# ────────────────────────────── CSS STYLING ──────────────────────────────────
st.markdown("""
<style>
    .main {background-color: #f8fff8;}
    .hero {background: linear-gradient(135deg, #1e3a1e, #2d5a2d); color: white; padding: 3rem; border-radius: 20px; text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.2);}
    .hero h1 {font-size: 3rem; margin: 0; font-weight: 800;}
    .hero p {font-size: 1.3rem; opacity: 0.9;}
    .card {background: white; padding: 1.5rem; border-radius: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); margin: 1rem 0;}
    .card h3 {color: #1e3a1e; border-bottom: 2px solid #4caf50; padding-bottom: 0.5rem;}
    .metric-card {background: #ffffff; color: #1e3a1e; padding: 1rem; border-radius: 12px; text-align: center; margin: 0.5rem; box-shadow: 0 2px 6px rgba(0,0,0,0.1);}
    .metric-card h4 {margin: 0; font-weight: 600;}
    .stButton>button {background: #2d5a2d; color: white; font-weight: bold; border-radius: 12px;}
    .stButton>button:hover {background: #1e3a1e;}
    .footer {text-align: center; padding: 2rem; color: #555; font-size: 0.9rem;}
    .npk-bar {height: 20px; background: #ddd; border-radius: 10px; margin: 0.5rem 0;}
    .npk-fill {height: 100%; border-radius: 10px; transition: width 1s;}
    .npk-n {background: #4caf50;}
    .npk-p {background: #ff9800;}
    .npk-k {background: #2196f3;}
    .warning-box {background: #fff3cd; border-left: 6px solid #ffc107; padding: 1rem; margin: 1rem 0;}
    .success-box {background: #d4edda; border-left: 6px solid #28a745; padding: 1rem; margin: 1rem 0;}
</style>
""", unsafe_allow_html=True)

# ────────────────────────────── LANGUAGE ────────────────────────────────────
L = {
    "hero": "Quantum AI for Fertilizer Optimization in Agriculture",
    "by": "By: Afzal Ahamed A | Reg No: 23BCE1353 | Course: Artificial Intelligence",
    "budget": "Budget (₹)", "soil_type": "Soil Type", "select_crop": "Select Crop",
    "current_n": "Current Soil N (kg/ha)", "current_p": "Current Soil P (kg/ha)", "current_k": "Current Soil K (kg/ha)",
    "analyze_soil": "Auto-detect from Crop & Soil", "manual_input": "Manual Target NPK",
    "find_fert": "Find Optimal Fertilizer", "optimal_comb": "Optimal Fertilizer Combination",
    "total_cost": "Total Cost", "farmer_guide": "Farmer Instructions",
    "apply_guide": "Mix all fertilizers and apply evenly in 2–3 splits (basal + top-dress).",
    "qaoa_running": "Quantum-inspired optimizer running…",
    "budget_exceeded": "Budget Exceeded", "budget_ok": "Within Budget",
    "quantum_info": "QUBO → Ising → QAOA-style optimization (classical solver for real-time speed)",
    "loading_model": "Initializing AI & Optimization Engine…"
}

# ────────────────────────────── HERO & PDF ──────────────────────────────────
st.markdown(f"""
<div class="hero">
    <h1>{L['hero']}</h1>
    <p>{L['by']}</p>
</div>
""", unsafe_allow_html=True)

pdf_path = "Quantum-AI-for-Fertilizer-Optimization-in-Rice-Agriculture.pdf"
if os.path.exists(pdf_path):
    with open(pdf_path, "rb") as f:
        pdf_b64 = base64.b64encode(f.read()).decode()
    href = f'<a href="data:application/pdf;base64,{pdf_b64}" download="Quantum_AI_Rice.pdf" class="stButton">Download Project PDF</a>'
else:
    href = f'<a href="https://example.com/report.pdf" target="_blank" class="stButton">Download Project PDF</a>'
st.sidebar.markdown(href, unsafe_allow_html=True)

# ────────────────────────────── LOAD DATA ───────────────────────────────────
@st.cache_data
def load_data():
    fert = pd.read_csv("fertilizers.csv")
    crop = pd.read_csv("sensor_Crop_Dataset (1).csv")
    return fert, crop

fert_df, crop_df = load_data()

if 'price_per_50kg_inr' not in fert_df.columns:
    st.error("fertilizers.csv must have column: 'price_per_50kg_inr'")
    st.stop()
fert_df["price_per_50kg_inr"] = pd.to_numeric(fert_df["price_per_50kg_inr"], errors='coerce').fillna(0)

# ────────────────────── CROP RECOMMENDER (Neural Net) ─────────────────────
@st.cache_resource
def train_crop_model():
    with st.spinner("Training Neural Network…"):
        # -- drop missing rows then balance classes by upsampling minority crops
        df = crop_df.dropna().copy()
        # ensure Crop is treated as categorical for consistent ordering
        cats = df["Crop"].astype("category")

        # Upsample minority classes to match the majority class size
        max_count = df["Crop"].value_counts().max()
        balanced_parts = []
        for cat in cats.cat.categories:
            part = df[df["Crop"] == cat]
            if len(part) < max_count:
                part_up = resample(part, replace=True, n_samples=int(max_count), random_state=42)
                balanced_parts.append(part_up)
            else:
                balanced_parts.append(part)
        df = pd.concat(balanced_parts).reset_index(drop=True)

        # one-hot soil types
        soil_dummy = pd.get_dummies(df["Soil_Type"], prefix="soil")

        feats = pd.concat([df[["Nitrogen", "Phosphorus", "Potassium", "Temperature",
                               "Humidity", "pH_Value", "Rainfall"]], soil_dummy], axis=1)

        # normalization stats
        mean = feats.mean(axis=0).values
        std = feats.std(axis=0).values + 1e-8
        feats = (feats - mean) / std

        # label encoding (stable categories)
        cats = df["Crop"].astype("category")
        X = torch.tensor(feats.values, dtype=torch.float32)
        y = torch.tensor(cats.cat.codes.values, dtype=torch.long)

        num_classes = len(cats.cat.categories)

        class Net(nn.Module):
            def __init__(self, inp, outp):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(inp, 256), nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(128, outp)
                )
            def forward(self, x):
                return self.net(x)

        model = Net(X.shape[1], num_classes)
        opt = optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        ds = TensorDataset(X, y)
        dl = DataLoader(ds, batch_size=64, shuffle=True)

        # increased epochs for better convergence
        epochs = 200
        for _ in range(epochs):
            for xb, yb in dl:
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()

    # return categories list (stable ordering) and soil dummy columns
    return model, mean, std, cats.cat.categories.tolist(), soil_dummy.columns

# ──────────────────────── ICAR RECOMMENDED DOSES (kg/ha) ─────────────────────
P2O5_TO_P = 0.436
K2O_TO_K = 0.83
BAG_KG = 50

ICAR_NPK = {
    "wheat":    {"N": 120, "P2O5": 60, "K2O": 40},
    "rice":     {"N": 120, "P2O5": 60, "K2O": 60},
    "maize":    {"N": 120, "P2O5": 60, "K2O": 40},
    "sugarcane":{"N": 250, "P2O5":100, "K2O":100},
    "cotton":   {"N": 100, "P2O5": 50, "K2O": 50},
    "tomato":   {"N": 120, "P2O5": 80, "K2O":100},
    "potato":   {"N": 150, "P2O5": 80, "K2O":150},
    "default":  {"N": 120, "P2O5": 60, "K2O": 40}
}

# ──────────────────────── QUBO SOLVER (INTEGER BAGS + WEIGHTED OBJECTIVE) ───
def solve_qubo_optimal(Nt, Pt, Kt, budget,
                       alpha=200.0,        # weight for gap + balance
                       beta=1.0,           # weight for cost
                       under_penalty_mul=10000.0,
                       max_bags_per_type=10,
                       max_restarts=300):
    """
    Integer-bag greedy optimizer that strongly prioritizes meeting N,P,K targets,
    then minimizes cost. Returns (selected_list, total_cost, (ach_n,ach_p,ach_k)).
    - Nt,Pt,Kt : required additional nutrients (kg/ha)
    - budget    : INR
    Tunables:
    - alpha: weight for nutrient gap + balance
    - beta:  weight for cost
    - under_penalty_mul: multiplier (very large) to punish undershooting nutrients
    - max_bags_per_type: absolute cap on bags per fertilizer type (keeps results realistic)
    """
    # ---- preparations and robust coercion ----
    n = len(fert_df)
    price = pd.to_numeric(fert_df.get("price_per_50kg_inr", 0), errors="coerce").fillna(0).values.astype(float)
    N_pct = pd.to_numeric(fert_df.get("N_pct", 0), errors="coerce").fillna(0).values.astype(float)
    P2O5_pct = pd.to_numeric(fert_df.get("P2O5_pct", 0), errors="coerce").fillna(0).values.astype(float)
    K2O_pct = pd.to_numeric(fert_df.get("K2O_pct", 0), errors="coerce").fillna(0).values.astype(float)

    N_per = N_pct / 100.0 * BAG_KG
    P_per = P2O5_pct / 100.0 * BAG_KG * P2O5_TO_P
    K_per = K2O_pct / 100.0 * BAG_KG * K2O_TO_K

    # realistic max bags per fertilizer (budget-limited and absolute cap)
    max_bags = np.full(n, max_bags_per_type, dtype=int)
    for i in range(n):
        if price[i] > 0:
            max_possible = int(budget // price[i]) + 1
            max_bags[i] = min(max_bags[i], max(1, max_possible))
        else:
            # if free or zero-priced weird entry, cap to small number
            max_bags[i] = min(max_bags[i], 5)

    # small helper to avoid division by zero in ratio computations
    def safe_ratio(a, b):
        if b <= 0:
            return 1.0  # neutral ratio if no target specified
        return a / b

    def compute_metrics(counts):
        """Return: cost, n_tot, p_tot, k_tot, score (lower better)."""
        cost = float((counts * price).sum())
        n_tot = float((counts * N_per).sum())
        p_tot = float((counts * P_per).sum())
        k_tot = float((counts * K_per).sum())

        # undershoot penalty: large penalty for any nutrient below target
        n_under = max(0.0, Nt - n_tot)
        p_under = max(0.0, Pt - p_tot)
        k_under = max(0.0, Kt - k_tot)
        under_penalty = under_penalty_mul * (n_under + p_under + k_under)

        # gap sum (absolute differences)
        gap_sum = abs(Nt - n_tot) + abs(Pt - p_tot) + abs(Kt - k_tot)

        # balance penalty: measure how proportional the percent-achieved are across nutrients
        # use safe ratios so small targets still get normalized importance
        rn = safe_ratio(n_tot, Nt)
        rp = safe_ratio(p_tot, Pt)
        rk = safe_ratio(k_tot, Kt)
        balance_penalty = abs(rn - rp) + abs(rp - rk) + abs(rn - rk)

        # combine into final score: nutrient priorities scaled by alpha, cost by beta
        score = alpha * (gap_sum + 50.0 * balance_penalty) + beta * cost + under_penalty
        return cost, n_tot, p_tot, k_tot, score

    best_score = float("inf")
    best_counts = np.zeros(n, dtype=int)
    best_npk = (0.0, 0.0, 0.0)

    # ---- greedy randomized restarts but with early-stop when targets met ----
    for _ in range(max_restarts):
        counts = np.zeros(n, dtype=int)
        cur_cost = cur_n = cur_p = cur_k = 0.0

        order = np.random.permutation(n)
        improved = True
        while improved:
            improved = False
            best_local_score = None
            best_idx = None

            # If we've already met or exceeded all targets, break early
            if cur_n >= Nt and cur_p >= Pt and cur_k >= Kt:
                break

            for i in order:
                if counts[i] >= max_bags[i]:
                    continue
                if cur_cost + price[i] > budget:
                    continue
                # propose adding one bag of type i
                new_cost = cur_cost + price[i]
                new_n = cur_n + N_per[i]
                new_p = cur_p + P_per[i]
                new_k = cur_k + K_per[i]
                # local scoring uses same components but cheaper computation
                new_score = alpha * (abs(Nt - new_n) + abs(Pt - new_p) + abs(Kt - new_k)
                                     + 50.0 * (abs(safe_ratio(new_n, Nt) - safe_ratio(new_p, Pt))
                                               + abs(safe_ratio(new_p, Pt) - safe_ratio(new_k, Kt))
                                               + abs(safe_ratio(new_n, Nt) - safe_ratio(new_k, Kt)))
                                    ) + beta * new_cost \
                            + under_penalty_mul * (max(0.0, Nt - new_n) + max(0.0, Pt - new_p) + max(0.0, Kt - new_k))
                if best_local_score is None or new_score < best_local_score:
                    best_local_score = new_score
                    best_idx = i

            if best_idx is not None:
                counts[best_idx] += 1
                cur_cost += price[best_idx]
                cur_n += N_per[best_idx]
                cur_p += P_per[best_idx]
                cur_k += K_per[best_idx]
                improved = True

        cur_cost, cur_n, cur_p, cur_k, cur_score = compute_metrics(counts)
        if cur_score < best_score and cur_cost <= budget + 1e-6:
            best_score = cur_score
            best_counts = counts.copy()
            best_npk = (cur_n, cur_p, cur_k)

    # ---- pruning: remove redundant bags while still meeting targets to reduce cost ----
    # Try removing one bag at a time (from any selected type) if targets remain satisfied and cost decreases
    changed = True
    pruned_counts = best_counts.copy()
    while changed:
        changed = False
        cur_cost, cur_n, cur_p, cur_k, _ = compute_metrics(pruned_counts)
        for i in np.where(pruned_counts > 0)[0]:
            test_counts = pruned_counts.copy()
            test_counts[i] -= 1
            new_cost, new_n, new_p, new_k, _ = compute_metrics(test_counts)
            # keep removal only if all nutrient targets remain met (we allow slight undershoot tolerance 1e-6)
            if new_n + 1e-6 >= Nt and new_p + 1e-6 >= Pt and new_k + 1e-6 >= Kt and new_cost <= cur_cost:
                pruned_counts = test_counts
                changed = True
                break  # restart pruning loop

    # ---- final fallback: if still undershooting (budget too small) choose best found (closest) solution ----
    final_counts = pruned_counts.copy()
    total_cost, final_n, final_p, final_k, _ = compute_metrics(final_counts)

    # ---- produce readable selection list ----
    selected = []
    for idx in np.where(final_counts > 0)[0]:
        cnt = int(final_counts[idx])
        nm = str(fert_df.iloc[idx]["name"])
        selected.append(f"**{nm}** – {BAG_KG} kg x {cnt}")

    return selected, float(total_cost), (float(final_n), float(final_p), float(final_k))


# ────────────────────────────── TABS ───────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Model Loading", "Fertilizer Optimizer", "Crop Recommender", "Quantum Workflow"
])

# ============================== TAB 1: MODEL LOADING ==============================
with tab1:
    st.markdown('<div class="card"><h3>Model Initialization</h3>', unsafe_allow_html=True)
    with st.spinner(L["loading_model"]):
        crop_model, crop_mean, crop_std, crop_names, soil_cols = train_crop_model()
    st.success("All models loaded and ready!")
    st.markdown('</div>', unsafe_allow_html=True)

# ============================== TAB 2: FERTILIZER OPTIMIZER ==========================
with tab2:
    st.markdown('<div class="card"><h3>Fertilizer Optimization</h3>', unsafe_allow_html=True)
    st.info(L["quantum_info"])

    colA, colB = st.columns([1, 1])
    with colA:
        crop_sel = st.selectbox(L["select_crop"], crop_df["Crop"].unique(), key="fert_crop")
        soil_sel = st.selectbox(L["soil_type"], crop_df["Soil_Type"].unique(), key="fert_soil")
        budget = st.number_input(L["budget"], min_value=0.0, step=50.0, value=8000.0)
        cur_n = st.number_input(L["current_n"], min_value=0.0, step=1.0, value=30.0)
        cur_p = st.number_input(L["current_p"], min_value=0.0, step=1.0, value=20.0)
        cur_k = st.number_input(L["current_k"], min_value=0.0, step=1.0, value=40.0)

        target_mode = st.radio("Target NPK", [L["analyze_soil"], L["manual_input"]], horizontal=True)

        if target_mode == L["analyze_soil"]:
            key = crop_sel.lower()
            rec = ICAR_NPK["default"]
            for k in ICAR_NPK:
                if k in key:
                    rec = ICAR_NPK[k]
                    break
            tgt_n = rec["N"]
            tgt_p = rec["P2O5"] * P2O5_TO_P
            tgt_k = rec["K2O"] * K2O_TO_K
            st.info(f"**ICAR Recommended for {crop_sel}**: N={tgt_n}, P={tgt_p:.0f}, K={tgt_k:.0f} kg/ha")
        else:
            tgt_n = st.number_input("Target N", value=120.0)
            tgt_p = st.number_input("Target P", value=60.0)
            tgt_k = st.number_input("Target K", value=80.0)

        need_n = max(tgt_n - cur_n, 0)
        need_p = max(tgt_p - cur_p, 0)
        need_k = max(tgt_k - cur_k, 0)

    if st.button(L["find_fert"], type="primary"):
        with st.spinner(L["qaoa_running"]):
            # alpha is nutrient weight; tweak if you want stronger nutrient priority
            comb, cost, (ach_n, ach_p, ach_k) = solve_qubo_optimal(need_n, need_p, need_k, budget, alpha=100.0, beta=1.0, max_restarts=500)

        is_over = cost > budget
        st.markdown(f"## {'Closest Possible' if is_over else 'Optimal'} Fertilizer Combination (1 ha)")

        if not comb:
            st.error("No valid combination found. Try increasing budget.")
        else:
            for item in comb:
                st.markdown(f"- {item}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f'<div class="metric-card"><h4>Total Cost</h4>₹{cost:,.0f}</div>', unsafe_allow_html=True)
            with col2:
                st.markdown(f'<div class="metric-card"><h4>Land Area</h4>1 hectare</div>', unsafe_allow_html=True)

            if is_over:
                st.markdown(f"""
                <div class="warning-box">
                    <strong>{L['budget_exceeded']}</strong>: ₹{cost:,.0f} > ₹{budget:,.0f}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="success-box"><strong>{L["budget_ok"]}</strong></div>', unsafe_allow_html=True)

            st.markdown("### Achieved vs Target")
            for nut, ach, need, col in [("N", ach_n, need_n, "npk-n"),
                                        ("P", ach_p, need_p, "npk-p"),
                                        ("K", ach_k, need_k, "npk-k")]:
                pct = min((ach / need * 100) if need > 0 else 1.0 * 100, 100)
                # avoid division-by-zero / NaN
                pct = 100 if need == 0 else pct
                st.markdown(f"<div><b>{nut}:</b> {ach:.1f} / {need:.0f} kg ({pct:.0f}%)</div>", unsafe_allow_html=True)
                st.markdown(f'<div class="npk-bar"><div class="npk-fill {col}" style="width:{pct}%"></div></div>', unsafe_allow_html=True)

            # compute total bags from displayed combination strings (robust)
            total_bags = 0
            for s in comb:
                # expected format: "**Name** – 50 kg x {cnt}" or "**Name** – 50 kg x 1"
                if "x" in s:
                    try:
                        cnt = int(s.split("x")[-1].strip())
                    except:
                        cnt = 1
                else:
                    cnt = 1
                total_bags += cnt

            st.markdown(f"### {L['farmer_guide']}")
            st.markdown(f"""
            - **Land**: 1 hectare (10,000 m²)  
            - **Fertilizer**: Apply the listed bag counts (shown above).  
            - **Total bags**: **{total_bags}**  
            - **Application**: {L['apply_guide']}  
            - **Scaling**: For 0.5 ha → scale bag counts by 0.5 (e.g., 1 bag → 0.5 bag)  
            """)
    st.markdown('</div>', unsafe_allow_html=True)

# ============================== TAB 3: CROP RECOMMENDER ==============================
with tab3:
    st.markdown('<div class="card"><h3>Crop Recommender</h3>', unsafe_allow_html=True)
    st.info("Enter soil & weather → Get **top 3 best crops** ranked by confidence")

    c1, c2 = st.columns(2)
    with c1:
        n_in = st.number_input(L["current_n"], min_value=0.0, step=1.0, key="crop_n")
        p_in = st.number_input(L["current_p"], min_value=0.0, step=1.0, key="crop_p")
        k_in = st.number_input(L["current_k"], min_value=0.0, step=1.0, key="crop_k")
        temp_in = st.number_input("Temperature (°C)", min_value=0.0, step=0.5, value=28.0)
    with c2:
        hum_in = st.number_input("Humidity (%)", min_value=0.0, step=1.0, value=70.0)
        ph_in = st.number_input("pH", min_value=0.0, max_value=14.0, step=0.1, value=6.5)
        rain_in = st.number_input("Rainfall (mm)", min_value=0.0, step=10.0, value=1200.0)
        soil_in = st.selectbox(L["soil_type"], soil_cols.str.replace("soil_", ""), key="crop_soil")

    if st.button("Recommend Crop", type="primary"):
        with st.spinner("Predicting best crops…"):
            soil_vec = np.zeros(len(soil_cols))
            soil_vec[soil_cols.get_loc(f"soil_{soil_in}")] = 1
            vec = np.array([n_in, p_in, k_in, temp_in, hum_in, ph_in, rain_in] + list(soil_vec))
            vec = (vec - crop_mean) / crop_std
            vec = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                logits = crop_model(vec)
                probs = torch.softmax(logits, dim=1).flatten()
                top3_idx = torch.topk(probs, 3).indices.numpy()
                top3_prob = torch.topk(probs, 3).values.numpy() * 100

            st.markdown("### Top 3 Recommended Crops")
            for i, (idx, prob) in enumerate(zip(top3_idx, top3_prob), 1):
                crop = crop_names[idx]
                st.markdown(f'<div class="metric-card"><h4>#{i} {crop}</h4>{prob:.1f}% confidence</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ============================== TAB 4: QUANTUM WORKFLOW (CONCISE) =================
with tab4:
    st.markdown('<div class="card"><h3>Quantum-Inspired Workflow</h3>', unsafe_allow_html=True)
    st.markdown("""
1. **Input**: Crop, soil, current NPK, budget  
2. **ICAR Target**: N=120, P₂O₅=60 → P=26, K₂O=60 → K=50 kg/ha  
3. **Need**: Target – Current (e.g., N: 90 kg)  
4. **QUBO Model**: xᵢ ∈ {0,1} → buy 50kg bag?  
5. **Objective**: Minimize cost + 5×|nutrient gap|  
6. **Solver**: 500 random greedy starts + N-heavy heuristic  
7. **Pruning**: Remove excess bags if gap worsens ≤30  
8. **Force Remove MOP** if K need = 0  
9. **Output**: Optimal bags, cost, % achieved  
10. **Real-time**: Classical QAOA-style (no quantum hardware needed)
    """)
    st.markdown('</div>', unsafe_allow_html=True)
# ────────────────────────────── FOOTER ─────────────────────────────────────
st.markdown(f"""
<div class="footer">
    <p><strong>Quantum AI for Sustainable Agriculture</strong> • Built with Streamlit & PyTorch</p>
    <p>Project by <strong>Afzal Ahamed A (23BCE1353)</strong> • <em>Artificial Intelligence</em></p>
</div>
""", unsafe_allow_html=True)
