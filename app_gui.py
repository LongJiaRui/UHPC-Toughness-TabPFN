# -*- coding: utf-8 -*-
"""
app_gui.py
==========
Open-Source Interactive Engineering Predictor & Probabilistic Safety-Bound
Calculator for UHPC Flexural Toughness (T_150) and Equivalent Flexural Strength
(feq,150) powered by offline TabPFN v2, CatBoost TreeSHAP, and PySR Explicit Formula.

Launch
------
    python -m streamlit run app_gui.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Ensure src/ is on path and enforce strictly offline mode BEFORE importing TabPFN
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as C  # noqa: E402

C.enforce_offline()

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402
import sympy as sp  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402
from tabpfn import TabPFNRegressor  # noqa: E402

import viz_style as V  # noqa: E402

# =============================================================================
# 1. PAGE CONFIG & CLEAN SCIENTIFIC STYLING
# =============================================================================
st.set_page_config(
    page_title="UHPC Flexural Toughness | TabPFN v2 & Multi-Scale Fiber Design Tool",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.75rem; font-weight: 700; color: #1B365D;
        margin-bottom: 0.2rem; letter-spacing: -0.01em;
    }
    .sub-header {
        font-size: 0.96rem; color: #475569; margin-bottom: 1.1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC; border: 1px solid #E2E8F0;
        border-radius: 10px; padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] { font-weight: 600; color: #334155; }
    div[data-testid="stMetricValue"] { color: #1B365D; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 2. CACHED RESOURCE LOADERS (STRICTLY OFFLINE)
# =============================================================================
@st.cache_resource(show_spinner="Loading offline TabPFN v2 & CatBoost models...")
def load_inference_engine() -> Dict[str, Any]:
    import importlib

    bundle_path = C.CACHE_DIR / "final_fitted_models.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing model cache: {bundle_path}. Run src/02_benchmark_modeling.py first."
        )
    # Register TabularMLPRegressor on __main__ so joblib.load unpickles DNN cleanly
    bm = importlib.import_module("02_benchmark_modeling")
    setattr(sys.modules["__main__"], "TabularMLPRegressor", bm.TabularMLPRegressor)
    bundle = joblib.load(bundle_path)
    t_info = bundle["S2"]["TabPFN"]
    feature_cols = list(t_info["feature_cols"])
    cat_cols = C.categorical_features(feature_cols)
    cat_indices = [feature_cols.index(c) for c in cat_cols]

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_ctx = t_info["X_context"][feature_cols].copy()
    if cat_cols:
        X_ctx[cat_cols] = enc.fit_transform(X_ctx[cat_cols].astype(str))

    ckpt = C.check_local_weight(Path(t_info["checkpoint_path"]))
    device = C.get_device("cuda")
    tabpfn_reg = TabPFNRegressor(
        model_path=str(ckpt),
        device=device,
        n_estimators=int(t_info["n_estimators"]),
        categorical_features_indices=cat_indices,
        ignore_pretraining_limits=True,
        random_state=C.SEED,
        show_progress_bar=False,
    )
    tabpfn_reg.fit(X_ctx.to_numpy(dtype=np.float32), np.asarray(t_info["y_context"], dtype=np.float32))

    cat_model = bundle["S2"]["CAT"]["estimator"]
    cat_explainer = shap.TreeExplainer(cat_model)

    # Load optional PySR explicit formula metadata
    pysr_info: Optional[Dict[str, Any]] = None
    xai_json = C.CACHE_DIR / "xai_design_summary.json"
    if xai_json.exists():
        with open(xai_json, "r", encoding="utf-8") as f:
            xai_s = json.load(f)
        pysr_info = {
            "engine": xai_s.get("pysr_engine", "PySR"),
            "equation_python": xai_s.get("pysr_equation_python", ""),
            "equation_latex": xai_s.get("pysr_equation_latex", ""),
            "metrics_feq": xai_s.get("pysr_metrics_feq", {}),
        }

    return {
        "tabpfn": tabpfn_reg,
        "encoder": enc,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "cat_model": cat_model,
        "cat_explainer": cat_explainer,
        "device": device,
        "ckpt_name": ckpt.name,
        "pysr_info": pysr_info,
    }


def predict_tabpfn_with_pi(
    engine: Dict[str, Any], df_in: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fcols = engine["feature_cols"]
    cat_cols = engine["cat_cols"]
    X = df_in[fcols].copy()
    if cat_cols:
        X[cat_cols] = engine["encoder"].transform(X[cat_cols].astype(str))
    arr = X.to_numpy(dtype=np.float32)

    mean_p = np.asarray(engine["tabpfn"].predict(arr, output_type="mean"), dtype=float).ravel()
    q_out = np.asarray(
        engine["tabpfn"].predict(arr, output_type="quantiles", quantiles=C.QUANTILES_95),
        dtype=float,
    )
    if q_out.shape == (len(C.QUANTILES_95), len(arr)):
        q_lo, q_hi = q_out[0], q_out[2]
    else:
        q_lo, q_hi = q_out[:, 0], q_out[:, 2]
    return mean_p, q_lo, q_hi


def eval_pysr_formula(pysr_info: Optional[Dict[str, Any]], row_dict: Dict[str, Any]) -> Optional[float]:
    if not pysr_info or not pysr_info.get("equation_python"):
        return None
    try:
        pysr_vars = [
            "RI", "Vf", "Aspect_Ratio", "fc_raw", "phi_def",
            "Lf_over_b", "Fiber_Orientation", "Curing",
        ]
        syms = {name: sp.Symbol(name) for name in pysr_vars}
        expr = sp.sympify(pysr_info["equation_python"], locals=syms)
        fn = sp.lambdify([syms[k] for k in pysr_vars], expr, modules=["numpy"])
        val = float(fn(*[float(row_dict[k]) for k in pysr_vars]))
        return val if np.isfinite(val) else None
    except Exception:
        return None


def compose_feature_row(
    is_hybrid: bool,
    vf1: float, shape1: str, lf1: float, df1: float,
    vf2: float, shape2: str, lf2: float, df2: float,
    orientation: int,
    w_b: float, fc_raw: float, curing: int,
    b: float, h: float, L: float, loading_mode: str,
) -> Dict[str, Any]:
    """Compute exact multi-scale fiber & mechanics-decoupled features from user inputs."""
    comps = [(vf1, shape1, lf1, df1)]
    if is_hybrid and vf2 > 0:
        comps.append((vf2, shape2, lf2, df2))

    vf_tot = sum(c[0] for c in comps)
    lf_w = sum(c[0] * c[2] for c in comps) / vf_tot
    df_w = sum(c[0] * c[3] for c in comps) / vf_tot
    ar_w = sum(c[0] * (c[2] / c[3]) for c in comps) / vf_tot
    ri = sum(c[0] * (c[2] / c[3]) for c in comps)

    vf_str = sum(c[0] for c in comps if c[1] == "Straight")
    vf_def = sum(c[0] for c in comps if c[1] in C.DEFORMED_SHAPES)
    phi_def = vf_def / vf_tot

    lfs = [c[2] for c in comps]
    ars = [c[2] / c[3] for c in comps]
    dlf = max(lfs) - min(lfs)
    ar_span = max(ars) - min(ars)

    fiber_shape = "Hybrid" if (is_hybrid and len(comps) >= 2) else shape1
    return {
        "Vf": vf_tot,
        "Lf": lf_w,
        "df": df_w,
        "Aspect_Ratio": ar_w,
        "Fiber_Shape": fiber_shape,
        "Is_Hybrid": 1 if (is_hybrid and len(comps) >= 2) else 0,
        "Fiber_Orientation": int(orientation),
        "RI": ri,
        "Vf_straight": vf_str,
        "Vf_deformed": vf_def,
        "phi_def": phi_def,
        "dLf": dlf,
        "AR_span": ar_span,
        "s_f": df_w / np.sqrt(vf_tot),
        "Lf_over_b": lf_w / b,
        "Lf_over_h": lf_w / h,
        "w_b": w_b,
        "fc_raw": fc_raw,
        "Curing": int(curing),
        "Loading_Mode": loading_mode,
        "L_over_h": L / h,
        "b": b,
        "h": h,
        "L": L,
        "bh2": b * (h ** 2),
    }


# =============================================================================
# 3. MAIN STREAMLIT APPLICATION
# =============================================================================
def main() -> None:
    st.markdown(
        '<div class="main-header">UHPC Flexural Toughness &amp; Equivalent Flexural Strength Predictor</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        'Mechanics-Decoupled Dual-Track Framework (<i>f</i><sub>eq,150</sub> &rarr; <i>T</i><sub>150</sub>) '
        'powered by Offline TabPFN v2 (Nature 2025), CatBoost TreeSHAP &amp; PySR Explicit Formula'
        '</div>',
        unsafe_allow_html=True,
    )

    try:
        engine = load_inference_engine()
    except Exception as exc:
        st.error(f"Initialization Error: {exc}")
        st.stop()

    # -------------------------------------------------------------------------
    # LEFT SIDEBAR: MULTI-SCALE STEEL FIBER, MATRIX & BEAM INPUTS
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Steel Fiber Configuration")
        mode_choice = st.radio(
            "Fiber System",
            ["Mono-Fiber (Single)", "Hybrid Fiber (Binary Blend)"],
            horizontal=False,
        )
        is_hybrid = mode_choice.startswith("Hybrid")
        mono_shapes = ["Straight", "Hooked", "Twisted", "Corrugated"]

        st.subheader("Primary Component (Fiber 1)")
        shape1 = st.selectbox("Morphology 1", mono_shapes, index=1 if is_hybrid else 0)
        vf1 = st.slider("Volume Fraction Vf1 (%)", 0.25, 4.50, 1.00 if is_hybrid else 2.00, 0.05)
        lf1 = st.slider("Fiber Length Lf1 (mm)", 6.0, 35.0, 30.0 if shape1 in ("Hooked", "Twisted") else 13.0, 0.5)
        df1 = st.slider("Fiber Diameter df1 (mm)", 0.12, 0.55, 0.38 if shape1 == "Hooked" else 0.20, 0.01)

        vf2, shape2, lf2, df2 = 0.0, "Straight", 13.0, 0.20
        if is_hybrid:
            st.subheader("Secondary Component (Fiber 2)")
            shape2 = st.selectbox("Morphology 2", mono_shapes, index=0)
            vf2 = st.slider("Volume Fraction Vf2 (%)", 0.25, 3.00, 1.00, 0.05)
            lf2 = st.slider("Fiber Length Lf2 (mm)", 6.0, 35.0, 13.0, 0.5)
            df2 = st.slider("Fiber Diameter df2 (mm)", 0.12, 0.55, 0.20, 0.01)

        ori_label = st.radio("Fiber Alignment", ["Random (Conventional)", "Aligned (Flow / Magnetic)"], horizontal=True)
        orientation = 1 if ori_label.startswith("Aligned") else 0

        st.divider()
        st.header("2. UHPC Matrix & Curing")
        fc_raw = st.slider("Compressive Strength fc (MPa)", 120.0, 225.0, 165.0, 1.0)
        w_b = st.slider("Water-to-Binder Ratio (w/b)", 0.13, 0.28, 0.18, 0.005)
        cure_label = st.radio("Curing Regime", ["Standard (20 °C)", "Heat / Steam (90 °C+)"], horizontal=True)
        curing = 1 if cure_label.startswith("Heat") else 0

        st.divider()
        st.header("3. Beam Geometry & Test Setup")
        loading_mode = st.selectbox("Loading Mode", ["4PB", "3PB"], index=0)
        b_dim = st.number_input("Beam Width b (mm)", min_value=40.0, max_value=150.0, value=100.0, step=5.0)
        h_dim = st.number_input("Beam Depth h (mm)", min_value=40.0, max_value=150.0, value=100.0, step=5.0)
        L_dim = st.number_input("Clear Span L (mm)", min_value=100.0, max_value=450.0, value=300.0, step=10.0)

        st.caption(
            f"Offline Engine: `{engine['ckpt_name']}` on `{engine['device'].upper()}` | "
            "Zero Network Downloads"
        )

    # Assemble physics-linked feature row
    row_dict = compose_feature_row(
        is_hybrid=is_hybrid,
        vf1=vf1, shape1=shape1, lf1=lf1, df1=df1,
        vf2=vf2, shape2=shape2, lf2=lf2, df2=df2,
        orientation=orientation,
        w_b=w_b, fc_raw=fc_raw, curing=curing,
        b=b_dim, h=h_dim, L=L_dim, loading_mode=loading_mode,
    )
    df_query = pd.DataFrame([row_dict])

    # Run offline inference: TabPFN v2 (mean + 95% posterior PI), CatBoost, PySR
    feq_tab, feq_lo, feq_hi = predict_tabpfn_with_pi(engine, df_query)
    feq_tab_v, feq_lo_v, feq_hi_v = float(feq_tab[0]), float(feq_lo[0]), float(feq_hi[0])
    t150_tab_v = float(C.T_from_feq(feq_tab_v, b_dim, h_dim, loading_mode)[0])
    t150_lo_v = float(C.T_from_feq(feq_lo_v, b_dim, h_dim, loading_mode)[0])
    t150_hi_v = float(C.T_from_feq(feq_hi_v, b_dim, h_dim, loading_mode)[0])

    X_cat_q = df_query[engine["feature_cols"]].copy()
    for c in engine["cat_cols"]:
        X_cat_q[c] = X_cat_q[c].astype(str)
    feq_cat_v = float(engine["cat_model"].predict(X_cat_q)[0])
    t150_cat_v = float(C.T_from_feq(feq_cat_v, b_dim, h_dim, loading_mode)[0])

    feq_pysr_v = eval_pysr_formula(engine["pysr_info"], row_dict)
    t150_pysr_v = (
        float(C.T_from_feq(feq_pysr_v, b_dim, h_dim, loading_mode)[0])
        if feq_pysr_v is not None
        else None
    )

    # -------------------------------------------------------------------------
    # TOP KPI CARDS
    # -------------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        label="TabPFN v2: feq,150 (MPa)",
        value=f"{feq_tab_v:.2f} MPa",
        delta=f"95% Lower Bound: {feq_lo_v:.2f} MPa",
        delta_color="normal",
    )
    k2.metric(
        label="Mechanics-Reconstructed T150 (J)",
        value=f"{t150_tab_v:.1f} J",
        delta=f"95% PI: [{t150_lo_v:.1f}, {t150_hi_v:.1f}] J",
        delta_color="off",
    )
    k3.metric(
        label="CatBoost Cross-Check",
        value=f"{feq_cat_v:.2f} MPa",
        delta=f"T150 = {t150_cat_v:.1f} J (diff {feq_cat_v - feq_tab_v:+.2f})",
        delta_color="off",
    )
    if feq_pysr_v is not None and t150_pysr_v is not None:
        k4.metric(
            label="PySR Explicit Formula",
            value=f"{feq_pysr_v:.2f} MPa",
            delta=f"Hand-calc T150 = {t150_pysr_v:.1f} J",
            delta_color="off",
        )
    else:
        k4.metric(
            label="Reinforcement Index (RI)",
            value=f"{row_dict['RI']:.1f} %",
            delta=f"phi_def = {row_dict['phi_def']:.2f}, Lf/b = {row_dict['Lf_over_b']:.3f}",
            delta_color="off",
        )

    if engine["pysr_info"] and engine["pysr_info"].get("equation_latex"):
        st.info(
            f"**Closed-Form PySR Design Equation ({engine['pysr_info']['engine']}):**  "
            f"$f_{{\\mathrm{{eq,150}}}} = {engine['pysr_info']['equation_latex']}$"
        )

    # -------------------------------------------------------------------------
    # INTERACTIVE DIAGNOSTIC PANELS: SHAP WATERFALL & LIVE Vf SWEEP
    # -------------------------------------------------------------------------
    V.set_pub_style()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Local Physical Attribution (CatBoost TreeSHAP)")
        sv = np.asarray(engine["cat_explainer"].shap_values(X_cat_q), dtype=float).ravel()
        base_v = float(np.asarray(engine["cat_explainer"].expected_value).ravel()[0])
        top_k = np.argsort(np.abs(sv))[::-1][:10][::-1]

        fig_sh, ax_sh = plt.subplots(figsize=(6.4, 4.2))
        labels_sh = [C.label(engine["feature_cols"][i], short=True) for i in top_k]
        vals_sh = sv[top_k]
        colors_sh = [V.PALETTE["coral"] if v >= 0 else V.PALETTE["steel"] for v in vals_sh]
        bars = ax_sh.barh(range(len(top_k)), vals_sh, color=colors_sh, edgecolor="white", height=0.68)
        ax_sh.axvline(0.0, color=V.NEUTRALS["black"], lw=0.9)
        ax_sh.set_yticks(range(len(top_k)))
        ax_sh.set_yticklabels(labels_sh, fontsize=9)
        ax_sh.set_xlabel(r"SHAP contribution to $f_{\mathrm{eq,150}}$ (MPa)")
        ax_sh.set_title(
            rf"Base = {base_v:.2f} MPa $\rightarrow$ Pred = {feq_cat_v:.2f} MPa",
            fontsize=10,
        )
        V.soft_grid(ax_sh, axis="x")
        ax_sh.grid(False, axis="y")
        for bar, v in zip(bars, vals_sh):
            ha = "left" if v >= 0 else "right"
            off = 0.06 if v >= 0 else -0.06
            ax_sh.text(
                v + off, bar.get_y() + bar.get_height() / 2.0,
                f"{v:+.2f}", va="center", ha=ha, fontsize=8, color=V.NEUTRALS["black"],
            )
        fig_sh.tight_layout()
        st.pyplot(fig_sh, clear_figure=True)

    with col_right:
        st.subheader("Real-Time Fiber Dosage (Vf) Response Curve")
        vf_curve = np.linspace(0.5, 4.0, 29)
        ratio_1 = vf1 / max(row_dict["Vf"], 1e-6)
        sweep_rows = []
        for vf_v in vf_curve:
            c1_v = vf_v * ratio_1 if is_hybrid else vf_v
            c2_v = vf_v * (1.0 - ratio_1) if is_hybrid else 0.0
            sweep_rows.append(
                compose_feature_row(
                    is_hybrid=is_hybrid,
                    vf1=c1_v, shape1=shape1, lf1=lf1, df1=df1,
                    vf2=c2_v, shape2=shape2, lf2=lf2, df2=df2,
                    orientation=orientation,
                    w_b=w_b, fc_raw=fc_raw, curing=curing,
                    b=b_dim, h=h_dim, L=L_dim, loading_mode=loading_mode,
                )
            )
        df_sw = pd.DataFrame(sweep_rows)
        sw_mean, sw_lo, sw_hi = predict_tabpfn_with_pi(engine, df_sw)

        fig_sw, ax_sw = plt.subplots(figsize=(6.4, 4.2))
        ax_sw.fill_between(
            vf_curve, sw_lo, sw_hi, color=V.PALETTE["steel"], alpha=0.18, label="TabPFN 95% posterior PI"
        )
        ax_sw.plot(vf_curve, sw_mean, color=V.PALETTE["navy"], lw=2.0, label="TabPFN v2 mean")
        ax_sw.scatter(
            [row_dict["Vf"]], [feq_tab_v],
            color=V.PALETTE["coral"], edgecolor="white", s=130, marker="*", zorder=6,
            label=f"Current mix ({row_dict['Vf']:.2f}%, {feq_tab_v:.2f} MPa)",
        )
        ax_sw.axvline(row_dict["Vf"], color=V.PALETTE["coral"], ls=":", lw=1.0, alpha=0.7)
        ax_sw.set_xlabel(C.label("Vf"))
        ax_sw.set_ylabel(C.label("feq_150"))
        ax_sw.set_title("Dosage Sensitivity & 95% Probabilistic Band", fontsize=10)
        ax_sw.legend(loc="lower right", frameon=True, framealpha=0.9)
        V.soft_grid(ax_sw)
        fig_sw.tight_layout()
        st.pyplot(fig_sw, clear_figure=True)

    # -------------------------------------------------------------------------
    # DERIVED PHYSICS TABLE & ONE-CLICK CSV REPORT EXPORT
    # -------------------------------------------------------------------------
    with st.expander("Inspect Multi-Scale Engineered Feature Vector & Export Report", expanded=True):
        report_df = pd.DataFrame(
            [
                {
                    **row_dict,
                    "TabPFN_feq150_Mean_MPa": round(feq_tab_v, 3),
                    "TabPFN_feq150_q025_MPa": round(feq_lo_v, 3),
                    "TabPFN_feq150_q975_MPa": round(feq_hi_v, 3),
                    "TabPFN_T150_Mean_J": round(t150_tab_v, 2),
                    "TabPFN_T150_q025_J": round(t150_lo_v, 2),
                    "TabPFN_T150_q975_J": round(t150_hi_v, 2),
                    "CatBoost_feq150_MPa": round(feq_cat_v, 3),
                    "CatBoost_T150_J": round(t150_cat_v, 2),
                    "PySR_feq150_MPa": round(feq_pysr_v, 3) if feq_pysr_v is not None else np.nan,
                    "PySR_T150_J": round(t150_pysr_v, 2) if t150_pysr_v is not None else np.nan,
                }
            ]
        )
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        csv_bytes = report_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="Download Engineering Design Report (.CSV)",
            data=csv_bytes,
            file_name=f"UHPC_Design_Report_{row_dict['Fiber_Shape']}_Vf{row_dict['Vf']:.2f}.csv",
            mime="text/csv",
            type="primary",
        )


if __name__ == "__main__":
    main()
