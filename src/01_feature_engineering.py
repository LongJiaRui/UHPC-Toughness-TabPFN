# -*- coding: utf-8 -*-
"""
01_feature_engineering.py
=========================
Stage 1: Multi-scale steel fiber feature engineering, strict Fiber_Components
parsing (all 289 samples, incl. 45 Main + 2 Sensitivity hybrid mixtures),
beam-mechanics normalization audit (feq,150 error < 0.02%), geometric confounding
reversal check, and automated export of Table 1 & Table 2.

Directly aligned with src/config.py (import config as C).

Outputs
-------
- outputs/cache/UHPC_Features_Engineered.parquet        (N = 289, full engineered)
- outputs/cache/UHPC_Features_Core_Main.parquet         (n = 235, core unnotched)
- outputs/cache/fe_audit_summary.json                   (full audit & Spearman check)
- outputs/tables/UHPC_Features_Engineered.csv           (N = 289, UTF-8-SIG)
- outputs/tables/Table_1_Core_Main_Descriptive_Stats.csv (.md)
- outputs/tables/Table_2A_Dataset_Tier_Summary.csv (.md)
- outputs/tables/Table_2B_Multiscale_Feature_Definitions.csv (.md)
- outputs/tables/Table_2_Combined_Dataset_and_Features.md
- outputs/tables/Tables_1_and_2_Feature_Engineering.xlsx

Run
---
    python src/01_feature_engineering.py
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("01_feature_engineering")

# Regex matching every component inside Fiber_Components, e.g.:
#   "1.5% Hooked 35×0.55 mm + 0.125% Straight 13×0.2 mm + 0.375% Straight 6×0.16 mm"
#   "0.5% Twisted 30×0.3 mm (2428 MPa) + 1.5% Straight 19.5×0.2 mm (2500 MPa)"
_COMPONENT_PATTERN = re.compile(
    r"^\s*(?P<vf>\d+(?:\.\d+)?)\s*%\s+"
    r"(?P<shape>[A-Za-z]+)\s+"
    r"(?P<lf>\d+(?:\.\d+)?)\s*[×xX*]\s*(?P<df>\d+(?:\.\d+)?)\s*mm"
    r"(?:\s*\(\s*(?P<fft>\d+(?:\.\d+)?)\s*MPa\s*\))?\s*$"
)

# Standardized conversion factors from fc_Type to equivalent 100 mm cube (fc_std)
# Refs: Graybeal & Davis (2008) ACI Mater. J.; Riedel et al. (2019); T/CBMF 37-2018.
FC_TO_CUBE100_FACTORS: Dict[str, float] = {
    "Cube_100": 1.00,
    "Cube_70.7": 0.97,
    "Cube_50": 0.95,
    "PrismHalf_40": 0.94,
    "Cyl_100": 1.04,
    "Cyl_75": 1.02,
    "Cyl_50": 1.00,
    "Cube_未列尺寸": 1.00,
    "未报告": 1.00,
}


# =============================================================================
# 1. MULTI-SCALE FIBER_COMPONENTS PARSER
# =============================================================================
def parse_single_fiber_components(raw_text: Any, sample_id: str) -> Dict[str, Any]:
    """
    Parse a Fiber_Components string (1, 2, or 3+ fiber components) into exact
    multi-scale micromechanical features aligned with config.py column names:
      RI, Vf_straight, Vf_deformed, phi_def, dLf, AR_span (+ auxiliary counts).
    """
    if pd.isna(raw_text) or not str(raw_text).strip():
        raise ValueError(f"[{sample_id}] Empty or NaN Fiber_Components encountered.")

    parts = [p.strip() for p in str(raw_text).split("+") if p.strip()]
    components: List[Dict[str, Any]] = []

    for part in parts:
        match = _COMPONENT_PATTERN.match(part)
        if not match:
            raise ValueError(
                f"[{sample_id}] Failed to parse Fiber_Components token: '{part}' "
                f"(full string: '{raw_text}')"
            )
        vf_i = float(match.group("vf"))
        shape_i = match.group("shape").strip()
        lf_i = float(match.group("lf"))
        df_i = float(match.group("df"))
        fft_i = float(match.group("fft")) if match.group("fft") is not None else np.nan
        ar_i = lf_i / df_i
        components.append(
            {
                "vf": vf_i,
                "shape": shape_i,
                "lf": lf_i,
                "df": df_i,
                "ar": ar_i,
                "fft": fft_i,
            }
        )

    vf_sum = sum(c["vf"] for c in components)
    if vf_sum <= 0:
        raise ValueError(f"[{sample_id}] Non-positive parsed Vf sum ({vf_sum}).")

    lf_weighted = sum(c["vf"] * c["lf"] for c in components) / vf_sum
    df_weighted = sum(c["vf"] * c["df"] for c in components) / vf_sum
    ar_weighted = sum(c["vf"] * c["ar"] for c in components) / vf_sum

    # Exact physical Reinforcement Index: RI = sum_i Vf_i * (Lf_i / df_i) = Vf * Aspect_Ratio
    ri_exact = sum(c["vf"] * c["ar"] for c in components)

    # Preserve NaN when component fiber morphology is Unknown (Sensitivity Tier)
    has_unknown_shape = any(c["shape"].lower() == "unknown" for c in components)
    if has_unknown_shape:
        vf_straight = np.nan
        vf_deformed = np.nan
        vf_hooked = np.nan
        vf_twisted = np.nan
        vf_corrugated = np.nan
        phi_def = np.nan
    else:
        vf_straight = sum(c["vf"] for c in components if c["shape"] == "Straight")
        vf_hooked = sum(c["vf"] for c in components if c["shape"] == "Hooked")
        vf_twisted = sum(c["vf"] for c in components if c["shape"] == "Twisted")
        vf_corrugated = sum(c["vf"] for c in components if c["shape"] == "Corrugated")
        vf_deformed = sum(c["vf"] for c in components if c["shape"] in C.DEFORMED_SHAPES)
        if abs((vf_straight + vf_deformed) - vf_sum) > 1e-6:
            unknown_shapes = {
                c["shape"]
                for c in components
                if c["shape"] != "Straight" and c["shape"] not in C.DEFORMED_SHAPES
            }
            raise ValueError(f"[{sample_id}] Unrecognized fiber shape(s): {unknown_shapes}")
        phi_def = vf_deformed / vf_sum

    lfs = [c["lf"] for c in components]
    dfs = [c["df"] for c in components]
    ars = [c["ar"] for c in components]

    return {
        "n_fiber_components": len(components),
        "parsed_Vf_sum": vf_sum,
        "parsed_Lf_w": lf_weighted,
        "parsed_df_w": df_weighted,
        "parsed_AR_w": ar_weighted,
        "RI": ri_exact,
        "Vf_straight": vf_straight,
        "Vf_deformed": vf_deformed,
        "Vf_hooked": vf_hooked,
        "Vf_twisted": vf_twisted,
        "Vf_corrugated": vf_corrugated,
        "phi_def": phi_def,
        "Lf_min": min(lfs),
        "Lf_max": max(lfs),
        "df_min": min(dfs),
        "dLf": max(lfs) - min(lfs),
        "AR_span": max(ars) - min(ars),
    }


def engineer_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run complete feature engineering & physical integrity audits on N=289 rows."""
    df = df_raw.copy()
    audit: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Step A: Frozen Dataset Schema & Tier Integrity
    # -------------------------------------------------------------------------
    assert df.shape == (C.N_TOTAL_EXPECTED, C.N_COLS_EXPECTED), (
        f"Expected {(C.N_TOTAL_EXPECTED, C.N_COLS_EXPECTED)}, got {df.shape}"
    )
    logger.info(
        f"Loaded frozen dataset: N={len(df)}, Cols={df.shape[1]}, "
        f"Study_ID={df[C.GROUP_COL].nunique()}, Report_ID={df['Report_ID'].nunique()}"
    )

    conditions = [
        (df[C.TIER_COL] == C.TIER_MAIN) & (df[C.NOTCH_COL] == 0.0),
        (df[C.TIER_COL] == C.TIER_MAIN) & (df[C.NOTCH_COL] > 0.0),
        (df[C.TIER_COL] == C.TIER_SENS),
    ]
    choices = ["Core_Main", "Notched_S22", "Sensitivity_Tier2"]
    df["Split_Subset"] = np.select(conditions, choices, default="Unclassified")
    assert not (df["Split_Subset"] == "Unclassified").any(), "Unclassified rows detected!"

    subset_counts = df["Split_Subset"].value_counts().to_dict()
    assert subset_counts.get("Core_Main", 0) == C.N_CORE_EXPECTED
    assert subset_counts.get("Sensitivity_Tier2", 0) == C.N_SENS_EXPECTED
    logger.info(f"Tier breakdown: {subset_counts}")

    # -------------------------------------------------------------------------
    # Step B: Parse Fiber_Components (all 289 rows, incl. 45 Main + 2 Sens hybrid)
    # -------------------------------------------------------------------------
    logger.info("Parsing Fiber_Components across all 289 rows (incl. 47 hybrid mixtures)...")
    parsed_records = [
        parse_single_fiber_components(row["Fiber_Components"], str(row["Sample_ID"]))
        for _, row in df.iterrows()
    ]
    parsed_df = pd.DataFrame(parsed_records, index=df.index)

    vf_err = float((parsed_df["parsed_Vf_sum"] - df["Vf"]).abs().max())
    lf_err = float((parsed_df["parsed_Lf_w"] - df["Lf"]).abs().max())
    df_err = float((parsed_df["parsed_df_w"] - df["df"]).abs().max())
    ar_err = float((parsed_df["parsed_AR_w"] - df["Aspect_Ratio"]).abs().max())
    ri_err = float((parsed_df["RI"] - df["Vf"] * df["Aspect_Ratio"]).abs().max())

    logger.info(
        f"Fiber_Components cross-check (max abs diff): "
        f"Vf={vf_err:.6f}, Lf={lf_err:.6f}, df={df_err:.6f}, "
        f"AR={ar_err:.6f}, RI_vs_Vf*AR={ri_err:.6f}"
    )
    if max(vf_err, lf_err, df_err, ar_err) > 1e-3:
        raise AssertionError("Parsed Fiber_Components deviate from frozen columns by > 1e-3!")

    attach_cols = [
        "n_fiber_components", "RI", "Vf_straight", "Vf_deformed",
        "Vf_hooked", "Vf_twisted", "Vf_corrugated",
        "phi_def", "Lf_min", "Lf_max", "df_min", "dLf", "AR_span",
    ]
    for col in attach_cols:
        df[col] = parsed_df[col]

    n_hybrid_main = int(((df["Split_Subset"] == "Core_Main") & (df["Is_Hybrid"] == 1)).sum())
    n_hybrid_total = int((df["Is_Hybrid"] == 1).sum())
    assert (df.loc[df["Is_Hybrid"] == 1, "n_fiber_components"] >= 2).all()
    logger.info(
        f"Hybrid parser verified: {n_hybrid_main} Core Main hybrid rows "
        f"({n_hybrid_total} total incl. Sensitivity; max components = {int(df['n_fiber_components'].max())})."
    )

    # -------------------------------------------------------------------------
    # Step C: Layer 1B / Layer 2 / Layer 3 / Diagnostic Features (exact config.py names)
    # -------------------------------------------------------------------------
    # Equivalent fiber spacing proxy s_f = df / sqrt(Vf) (config.py line 204)
    df["s_f"] = df["df"] / np.sqrt(df["Vf"])
    # Wall-effect confinement ratios
    df["Lf_over_b"] = df["Lf"] / df["b"]
    df["Lf_over_h"] = df["Lf"] / df["h"]
    # Span-to-depth ratio
    df["L_over_h"] = df["L"] / df["h"]
    # Absolute section modulus scale bh^2 (diagnostic & confounding audit ONLY)
    df["bh2"] = df["b"] * (df["h"] ** 2)
    # Layer 3: Pullout-vs-rupture propensity index psi_pr = (Lf * sqrt(fc_raw)) / (df * f_ft)
    df["psi_pr"] = (df["Lf"] * np.sqrt(df["fc_raw"])) / (df["df"] * df["f_ft"])

    # Standardized equivalent 100 mm cube compressive strength fc_std (Audit 4)
    unmapped_fc = set(df["fc_Type"].dropna().unique()) - set(FC_TO_CUBE100_FACTORS.keys())
    if unmapped_fc:
        raise ValueError(f"Unmapped fc_Type values encountered: {unmapped_fc}")
    df["fc_conv_factor"] = df["fc_Type"].map(FC_TO_CUBE100_FACTORS).astype(float)
    df["fc_std"] = df["fc_raw"] * df["fc_conv_factor"]

    # Clean string categories
    df["Fiber_Shape"] = df["Fiber_Shape"].astype(str).str.strip()
    df["Loading_Mode"] = df["Loading_Mode"].astype(str).str.strip()

    # -------------------------------------------------------------------------
    # Step D: Mechanics Normalization Verification (feq,150 error < 0.02%)
    # -------------------------------------------------------------------------
    unnotched_mask = df[C.NOTCH_COL] == 0.0
    notched_mask = df[C.NOTCH_COL] > 0.0

    # Strict fracture-mechanics boundary: notched beams must leave feq_150 NaN
    assert df.loc[notched_mask, C.TARGET_FEQ].isna().all(), (
        "Notched specimens must have NaN feq_150!"
    )

    df["feq_150_calc"] = np.nan
    df.loc[unnotched_mask, "feq_150_calc"] = C.feq_from_T(
        df.loc[unnotched_mask, C.TARGET_T].values,
        df.loc[unnotched_mask, "b"].values,
        df.loc[unnotched_mask, "h"].values,
        df.loc[unnotched_mask, "Loading_Mode"].values,
    )
    df["feq_150_rel_err_pct"] = (
        (df["feq_150_calc"] - df[C.TARGET_FEQ]).abs() / df[C.TARGET_FEQ] * 100.0
    )

    max_err_all = float(df.loc[unnotched_mask, "feq_150_rel_err_pct"].max())
    c_mask = C.core_mask(df)
    max_err_core = float(df.loc[c_mask, "feq_150_rel_err_pct"].max())
    worst_idx = df.loc[unnotched_mask, "feq_150_rel_err_pct"].idxmax()
    worst_sample = str(df.loc[worst_idx, "Sample_ID"])
    threshold_pct = C.FEQ_CHECK_RTOL * 100.0

    logger.info(
        f"Mechanics feq,150 audit: max rel error = {max_err_all:.4f}% "
        f"(Core Main = {max_err_core:.4f}%, worst = {worst_sample}, gate < {threshold_pct:.2f}%)"
    )
    assert max_err_all < threshold_pct, (
        f"feq,150 check FAILED: {max_err_all:.4f}% >= {threshold_pct:.2f}%"
    )

    # -------------------------------------------------------------------------
    # Step E: Zero-Missing Gate on Core Main (n = 235)
    # -------------------------------------------------------------------------
    core_df = df.loc[c_mask].copy()
    all_core_required = list(
        dict.fromkeys(
            C.FEATURES_S2_CORE + C.FEATURES_S1_CORE + C.FIBER_DERIVED_AUX + C.DIAGNOSTIC + C.TARGETS
        )
    )
    missing_core = core_df[all_core_required].isna().sum()
    if (missing_core > 0).any():
        raise AssertionError(
            f"Unexpected NaN in Core Main features: {missing_core[missing_core > 0].to_dict()}"
        )
    logger.info(
        f"Zero-missing gate PASSED on Core Main: n={len(core_df)}, "
        f"Study_ID={core_df[C.GROUP_COL].nunique()}, "
        f"S2_core={len(C.FEATURES_S2_CORE)} features, S1_core={len(C.FEATURES_S1_CORE)} features."
    )

    # -------------------------------------------------------------------------
    # Step F: Killer Empirical Audit (Geometric Confounding Reversal, Table 1-2)
    # -------------------------------------------------------------------------
    confound_vars = [
        ("bh2", "Section modulus scale bh^2"),
        ("RI", "Reinforcement index RI"),
        ("Vf", "Fiber volume fraction Vf"),
        ("Aspect_Ratio", "Aspect ratio Lf/df"),
        ("f_ft", "Fiber tensile strength f_ft"),
        ("Lf_over_b", "Wall-effect ratio Lf/b"),
        ("fc_raw", "Matrix compressive strength fc_raw"),
        ("Curing", "Heat/steam curing"),
        ("phi_def", "Deformed fiber ratio phi_def"),
        ("s_f", "Equivalent fiber spacing s_f"),
    ]
    spearman_audit: List[Dict[str, Any]] = []
    logger.info("-" * 78)
    logger.info("EMPIRICAL AUDIT: Geometric Confounding vs. Mechanics-Decoupled Signal (n=235)")
    logger.info(f"{'Feature':<15} | {'n':>4} | {'rho(T_150)':>11} | {'rho(feq,150)':>12} | {'Delta':>8}")
    logger.info("-" * 78)
    for col, desc in confound_vars:
        sub = core_df[[col, C.TARGET_T, C.TARGET_FEQ]].dropna()
        r_t, p_t = spearmanr(sub[col], sub[C.TARGET_T])
        r_f, p_f = spearmanr(sub[col], sub[C.TARGET_FEQ])
        logger.info(
            f"{col:<15} | {len(sub):>4d} | {r_t:>+11.4f} | {r_f:>+12.4f} | {(r_f - r_t):>+8.4f}"
        )
        spearman_audit.append(
            {
                "feature": col,
                "description": desc,
                "n_valid": int(len(sub)),
                "rho_T150": round(float(r_t), 4),
                "p_T150": float(p_t),
                "rho_feq150": round(float(r_f), 4),
                "p_feq150": float(p_f),
            }
        )
    logger.info("-" * 78)

    audit.update(
        {
            "n_total": int(len(df)),
            "n_studies_total": int(df[C.GROUP_COL].nunique()),
            "n_reports_total": int(df["Report_ID"].nunique()),
            "subset_counts": {k: int(v) for k, v in subset_counts.items()},
            "n_core_main": int(len(core_df)),
            "n_core_studies": int(core_df[C.GROUP_COL].nunique()),
            "n_core_reports": int(core_df["Report_ID"].nunique()),
            "n_hybrid_main": n_hybrid_main,
            "n_hybrid_total": n_hybrid_total,
            "n_aligned_main": int((core_df["Fiber_Orientation"] == 1).sum()),
            "n_aligned_total": int((df["Fiber_Orientation"] == 1).sum()),
            "parser_max_abs_diff": {
                "Vf": round(vf_err, 6),
                "Lf": round(lf_err, 6),
                "df": round(df_err, 6),
                "Aspect_Ratio": round(ar_err, 6),
                "RI_vs_Vf_AR": round(ri_err, 6),
            },
            "feq_verification": {
                "max_rel_err_pct_all_unnotched": round(max_err_all, 6),
                "max_rel_err_pct_core_main": round(max_err_core, 6),
                "worst_sample_id": worst_sample,
                "threshold_pct": threshold_pct,
                "passed": bool(max_err_all < threshold_pct),
            },
            "feature_sets": C.FEATURE_SETS,
            "spearman_confounding_audit": spearman_audit,
        }
    )

    return df, audit


# =============================================================================
# 2. PUBLICATION TABLE 1 & TABLE 2 GENERATORS
# =============================================================================
def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    sep = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if pd.isna(val):
                cells.append("—")
            elif isinstance(val, (float, np.floating)):
                v = float(val)
                cells.append(f"{v:.4g}" if abs(v) >= 1000 or (0 < abs(v) < 0.01) else f"{v:.3f}")
            else:
                cells.append(str(val).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_table_1(core_df: pd.DataFrame) -> pd.DataFrame:
    """Table 1: Core Main (n=235, 23 Study_IDs) descriptive statistics & Spearman audit."""
    var_specs: List[Tuple[str, str, str, str]] = [
        ("Vf", "Layer 1A: Fiber Base", "Total steel fiber volume fraction (Vf)", "%"),
        ("Lf", "Layer 1A: Fiber Base", "Volume-weighted fiber length (Lf)", "mm"),
        ("df", "Layer 1A: Fiber Base", "Volume-weighted fiber diameter (df)", "mm"),
        ("Aspect_Ratio", "Layer 1A: Fiber Base", "Fiber aspect ratio (Lf/df)", "—"),
        ("Is_Hybrid", "Layer 1A: Fiber Base", "Hybrid fiber indicator (Is_Hybrid)", "0/1"),
        ("Fiber_Orientation", "Layer 1A: Fiber Base", "Aligned fiber indicator (Fiber_Orientation)", "0/1"),
        ("RI", "Layer 1B: Multi-Scale", "Reinforcement index (RI)", "%"),
        ("Vf_straight", "Layer 1B: Multi-Scale", "Straight fiber volume fraction (Vf,str)", "%"),
        ("Vf_deformed", "Layer 1B: Multi-Scale", "Deformed fiber volume fraction (Vf,def)", "%"),
        ("phi_def", "Layer 1B: Multi-Scale", "Deformed fiber fraction (phi_def)", "—"),
        ("dLf", "Layer 1B: Multi-Scale", "Hybrid fiber length span (dLf)", "mm"),
        ("AR_span", "Layer 1B: Multi-Scale", "Hybrid aspect ratio span (AR_span)", "—"),
        ("s_f", "Layer 1B: Multi-Scale", "Equivalent fiber spacing proxy (s_f = df/sqrt(Vf))", "mm/%^0.5"),
        ("Lf_over_b", "Layer 1B: Multi-Scale", "Wall-effect confinement ratio (Lf/b)", "—"),
        ("w_b", "Layer 2: Matrix & Test", "Water-to-binder ratio (w/b)", "—"),
        ("fc_raw", "Layer 2: Matrix & Test", "Matrix compressive strength (fc,raw)", "MPa"),
        ("Curing", "Layer 2: Matrix & Test", "Heat/steam curing regime (Curing)", "0/1"),
        ("L_over_h", "Layer 2: Matrix & Test", "Span-to-depth ratio (L/h)", "—"),
        ("f_ft", "Layer 3: Extended", "Fiber tensile strength (f_ft)", "MPa"),
        ("SF_b", "Layer 3: Extended", "Silica fume-to-binder ratio (SF/b)", "%"),
        ("Max_Agg", "Layer 3: Extended", "Maximum aggregate size (Max_Agg)", "mm"),
        ("psi_pr", "Layer 3: Extended", "Pullout-vs-rupture propensity index (psi_pr)", "—"),
        ("b", "Geometry (Strategy I)", "Beam width (b)", "mm"),
        ("h", "Geometry (Strategy I)", "Beam depth (h)", "mm"),
        ("L", "Geometry (Strategy I)", "Clear span (L)", "mm"),
        ("bh2", "Diagnostic (Scale)", "Section modulus scale (b*h^2)", "mm^3"),
        ("fc_std", "Diagnostic (Audit 4)", "Standardized 100 mm cube strength (fc,std)", "MPa"),
        (C.TARGET_FEQ, "Target (Strategy II)", "Equivalent flexural strength (feq,150)", "MPa"),
        (C.TARGET_T, "Target (Strategy I/II)", "Flexural toughness (T_150)", "J"),
    ]

    rows: List[Dict[str, Any]] = []
    n_core = len(core_df)
    for col, layer, desc, unit in var_specs:
        valid = core_df[col].dropna()
        n_val = len(valid)
        miss_pct = (1.0 - n_val / n_core) * 100.0
        sub_t = core_df[[col, C.TARGET_T]].dropna()
        sub_f = core_df[[col, C.TARGET_FEQ]].dropna()
        rho_t = float(spearmanr(sub_t[col], sub_t[C.TARGET_T]).statistic) if col != C.TARGET_T else 1.0
        rho_f = float(spearmanr(sub_f[col], sub_f[C.TARGET_FEQ]).statistic) if col != C.TARGET_FEQ else 1.0
        rows.append(
            {
                "Layer": layer,
                "Variable": col,
                "Description": desc,
                "Unit": unit,
                "N_Valid": n_val,
                "Missing_%": round(miss_pct, 1),
                "Min": round(float(valid.min()), 4),
                "Q25": round(float(valid.quantile(0.25)), 4),
                "Median": round(float(valid.median()), 4),
                "Mean": round(float(valid.mean()), 4),
                "Q75": round(float(valid.quantile(0.75)), 4),
                "Max": round(float(valid.max()), 4),
                "Std": round(float(valid.std(ddof=1)), 4),
                "Skewness": round(float(valid.skew()), 3),
                "Spearman_T150": round(rho_t, 3),
                "Spearman_feq150": round(rho_f, 3),
            }
        )
    return pd.DataFrame(rows)


def build_table_2a_tiers(full_df: pd.DataFrame) -> pd.DataFrame:
    """Table 2A: Two-tier database stratification summary."""
    subsets: List[Tuple[str, pd.DataFrame, str]] = [
        ("Full Frozen Database", full_df, "PRISMA provenance audit & panoramic distribution (Fig. 2)"),
        (
            "Tier-1: Core Main (Unnotched)",
            full_df[full_df["Split_Subset"] == "Core_Main"],
            "Primary modeling & Strategy I vs. II benchmark (n=235, 23 Study_IDs)",
        ),
        (
            "Tier-1: Notched Group (S22)",
            full_df[full_df["Split_Subset"] == "Notched_S22"],
            "Direct-T150 notched sensitivity check (feq,150 intentionally NaN)",
        ),
        (
            "Tier-2: Sensitivity Tier",
            full_df[full_df["Split_Subset"] == "Sensitivity_Tier2"],
            "Tier-1 vs. Tier-1+2 robustness stress test (Table 8 & Fig. 12)",
        ),
        (
            "High-Value Subset: Aligned Fiber",
            full_df[full_df["Fiber_Orientation"] == 1],
            "Electromagnetic / flow alignment gain quantification (30 Main / 34 Total)",
        ),
        (
            "High-Value Subset: Hybrid Fiber",
            full_df[full_df["Is_Hybrid"] == 1],
            "Multi-scale hybrid synergy via Fiber_Components (45 Main / 47 Total)",
        ),
    ]
    rows: List[Dict[str, Any]] = []
    for name, sub, role in subsets:
        feq_v = sub[C.TARGET_FEQ].dropna()
        feq_str = (
            f"{feq_v.mean():.2f} ± {feq_v.std(ddof=1):.2f}" if len(feq_v) > 1 else "N/A (Notched)"
        )
        t_str = f"{sub[C.TARGET_T].mean():.2f} ± {sub[C.TARGET_T].std(ddof=1):.2f}"
        rows.append(
            {
                "Dataset_Tier_or_Subset": name,
                "Samples_n": int(len(sub)),
                "Study_IDs": int(sub[C.GROUP_COL].nunique()),
                "Report_IDs": int(sub["Report_ID"].nunique()),
                "4PB_n": int((sub["Loading_Mode"] == "4PB").sum()),
                "3PB_n": int((sub["Loading_Mode"] == "3PB").sum()),
                "Notched_n": int((sub[C.NOTCH_COL] > 0).sum()),
                "feq_150_Mean_SD_MPa": feq_str,
                "T_150_Mean_SD_J": t_str,
                "Modeling_Role": role,
            }
        )
    return pd.DataFrame(rows)


def build_table_2b_feature_definitions(core_df: pd.DataFrame) -> pd.DataFrame:
    """Table 2B: Multi-scale feature architecture & physical formulas."""
    def _pct(col: str) -> str:
        return f"{core_df[col].notna().mean() * 100.0:.1f}%"

    defs: List[Dict[str, Any]] = [
        {
            "Layer": "Layer 1A (Fiber Base)",
            "Feature_Column": "Vf, Lf, df, Aspect_Ratio",
            "Formula_or_Source": "Volume-weighted means from Fiber_Components; AR = sum((Vf_i/Vf)*(Lf_i/df_i))",
            "Unit": "%, mm, mm, —",
            "Completeness_Core": "100.0%",
            "Physical_Meaning": "Total dosage, fiber geometry, and slenderness governing crack bridging.",
        },
        {
            "Layer": "Layer 1A (Fiber Base)",
            "Feature_Column": "Fiber_Shape, Is_Hybrid, Fiber_Orientation",
            "Formula_or_Source": "Morphology (5 classes); hybrid flag (0/1); random vs. aligned (0/1)",
            "Unit": "Cat, 0/1, 0/1",
            "Completeness_Core": "100.0%",
            "Physical_Meaning": "End-anchorage shape, hybridization status, and casting/magnetic orientation.",
        },
        {
            "Layer": "Layer 1B (Multi-Scale)",
            "Feature_Column": "RI",
            "Formula_or_Source": "RI = sum_i [ Vf_i * (Lf_i / df_i) ] = Vf * Aspect_Ratio",
            "Unit": "%",
            "Completeness_Core": _pct("RI"),
            "Physical_Meaning": "Fiber reinforcement index representing total interfacial bridging potential (#1 driver).",
        },
        {
            "Layer": "Layer 1B (Multi-Scale)",
            "Feature_Column": "Vf_straight, Vf_deformed, phi_def",
            "Formula_or_Source": "Parsed from Fiber_Components; phi_def = Vf_deformed / Vf in [0, 1]",
            "Unit": "%, %, —",
            "Completeness_Core": _pct("phi_def"),
            "Physical_Meaning": "Continuous proportion of deformed (Hooked/Twisted/Corrugated) mechanical anchorage.",
        },
        {
            "Layer": "Layer 1B (Multi-Scale)",
            "Feature_Column": "dLf, AR_span",
            "Formula_or_Source": "dLf = max(Lf_i) - min(Lf_i); AR_span = max(Lf_i/df_i) - min(Lf_i/df_i)",
            "Unit": "mm, —",
            "Completeness_Core": _pct("dLf"),
            "Physical_Meaning": "Multi-scale hybrid span bridging micro-cracks (short) and macro-cracks (long).",
        },
        {
            "Layer": "Layer 1B (Multi-Scale)",
            "Feature_Column": "s_f",
            "Formula_or_Source": "s_f = df / sqrt(Vf)",
            "Unit": "mm/%^0.5",
            "Completeness_Core": _pct("s_f"),
            "Physical_Meaning": "Equivalent inter-fiber spacing proxy; smaller s_f elevates crack-arresting density.",
        },
        {
            "Layer": "Layer 1B (Multi-Scale)",
            "Feature_Column": "Lf_over_b",
            "Formula_or_Source": "Lf / b (identical to Lf / h since b = h across all specimens)",
            "Unit": "—",
            "Completeness_Core": _pct("Lf_over_b"),
            "Physical_Meaning": "Dimensionless mold wall-effect factor inducing longitudinal 2D alignment.",
        },
        {
            "Layer": "Layer 2 (Matrix & Test)",
            "Feature_Column": "w_b, fc_raw, Curing, Loading_Mode, L_over_h",
            "Formula_or_Source": "Water/binder ratio, compressive strength, heat curing, 4PB/3PB, span-to-depth L/h",
            "Unit": "—, MPa, 0/1, Cat, —",
            "Completeness_Core": "100.0%",
            "Physical_Meaning": "Matrix ITZ bond quality, maturity, and stress-gradient loading state (size-free).",
        },
        {
            "Layer": "Layer 3 (Extended)",
            "Feature_Column": "f_ft, SF_b, Max_Agg",
            "Formula_or_Source": "Fiber tensile strength, silica fume %, max aggregate size (native NaN retained)",
            "Unit": "MPa, %, mm",
            "Completeness_Core": f"{_pct('f_ft')} / {_pct('SF_b')} / {_pct('Max_Agg')}",
            "Physical_Meaning": "Optional fiber rupture ceiling and matrix packing covariates for ablation audit.",
        },
        {
            "Layer": "Layer 3 (Extended)",
            "Feature_Column": "psi_pr",
            "Formula_or_Source": "psi_pr = (Lf * sqrt(fc_raw)) / (df * f_ft)",
            "Unit": "—",
            "Completeness_Core": _pct("psi_pr"),
            "Physical_Meaning": "Pullout-vs-rupture propensity index (ITZ bond demand vs. fiber tensile capacity).",
        },
        {
            "Layer": "Mechanics Normalization",
            "Feature_Column": "feq_150 <-> T_150",
            "Formula_or_Source": "feq,150 = alpha * 1000 * T_150 / (b * h^2); alpha = 150 (4PB), 225 (unnotched 3PB)",
            "Unit": "MPa <-> J",
            "Completeness_Core": f"{len(core_df)}/{len(core_df)} (100.0%)",
            "Physical_Meaning": "Exact elastic flexural work equivalence removing bh^2 confounding (err < 0.02%).",
        },
    ]
    return pd.DataFrame(defs)


def export_outputs(full_df: pd.DataFrame, audit: Dict[str, Any]) -> None:
    """Save engineered parquet/CSV caches and publication Table 1 & Table 2."""
    C.ensure_dirs()
    core_df = full_df.loc[C.core_mask(full_df)].reset_index(drop=True)

    # 1. Engineered datasets (Parquet + CSV matching config.py paths)
    full_df.to_parquet(C.FEATURES_PARQUET, index=False)
    full_df.to_csv(C.FEATURES_CSV, index=False, encoding="utf-8-sig")

    core_parquet = C.CACHE_DIR / "UHPC_Features_Core_Main.parquet"
    core_df.to_parquet(core_parquet, index=False)

    audit_json = C.CACHE_DIR / "fe_audit_summary.json"
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved full parquet (N={len(full_df)}) -> {C.FEATURES_PARQUET}")
    logger.info(f"Saved core parquet (n={len(core_df)}) -> {core_parquet}")
    logger.info(f"Saved audit JSON           -> {audit_json}")

    # 2. Publication Tables 1 & 2
    t1 = build_table_1(core_df)
    t2a = build_table_2a_tiers(full_df)
    t2b = build_table_2b_feature_definitions(core_df)

    t1.to_csv(C.TABLES_DIR / "Table_1_Core_Main_Descriptive_Stats.csv", index=False, encoding="utf-8-sig")
    t2a.to_csv(C.TABLES_DIR / "Table_2A_Dataset_Tier_Summary.csv", index=False, encoding="utf-8-sig")
    t2b.to_csv(C.TABLES_DIR / "Table_2B_Multiscale_Feature_Definitions.csv", index=False, encoding="utf-8-sig")

    (C.TABLES_DIR / "Table_1_Core_Main_Descriptive_Stats.md").write_text(
        "# Table 1. Descriptive Statistics of Input Variables and Targets (Core Main Unnotched, n = 235, 23 Study_IDs)\n\n"
        + _df_to_markdown(t1)
        + "\n",
        encoding="utf-8",
    )
    (C.TABLES_DIR / "Table_2A_Dataset_Tier_Summary.md").write_text(
        "# Table 2A. Two-Tier Frozen Database Stratification Summary (N = 289, 31 Study_IDs, 37 Reports)\n\n"
        + _df_to_markdown(t2a)
        + "\n",
        encoding="utf-8",
    )
    (C.TABLES_DIR / "Table_2B_Multiscale_Feature_Definitions.md").write_text(
        "# Table 2B. Three-Layer Multi-Scale Steel Fiber Feature Architecture and Physical Definitions\n\n"
        + _df_to_markdown(t2b)
        + "\n",
        encoding="utf-8",
    )
    (C.TABLES_DIR / "Table_2_Combined_Dataset_and_Features.md").write_text(
        "# Table 2. Two-Tier Database Summary and Multi-Scale Feature Definitions\n\n"
        "## Part A: Database Stratification Summary\n\n"
        + _df_to_markdown(t2a)
        + "\n\n## Part B: Multi-Scale Feature Architecture & Formulas\n\n"
        + _df_to_markdown(t2b)
        + "\n",
        encoding="utf-8",
    )

    xlsx_path = C.TABLES_DIR / "Tables_1_and_2_Feature_Engineering.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        t1.to_excel(writer, sheet_name="Table_1_Stats", index=False)
        t2a.to_excel(writer, sheet_name="Table_2A_Tiers", index=False)
        t2b.to_excel(writer, sheet_name="Table_2B_Features", index=False)

    logger.info(f"Exported Table 1 & Table 2 (CSV + MD + XLSX) -> {C.TABLES_DIR}")


def main() -> None:
    logger.info("=" * 78)
    logger.info("STAGE 1 | UHPC MULTI-SCALE FEATURE ENGINEERING & MECHANICS AUDIT")
    logger.info("=" * 78)
    df_raw = C.load_raw()
    df_eng, audit = engineer_features(df_raw)
    export_outputs(df_eng, audit)
    logger.info("=" * 78)
    logger.info("STAGE 1 PASSED 100%!")
    logger.info(
        f"  * 289/289 Fiber_Components parsed (45 Main + 2 Sens = 47 Hybrid groups)"
    )
    logger.info(
        f"  * feq,150 max relative error = "
        f"{audit['feq_verification']['max_rel_err_pct_all_unnotched']:.4f}% (< 0.02%)"
    )
    logger.info(
        f"  * Core Main ready: n={audit['n_core_main']}, Study_ID={audit['n_core_studies']}, "
        f"S2_core={len(C.FEATURES_S2_CORE)}, S1_core={len(C.FEATURES_S1_CORE)}"
    )
    logger.info("=" * 78)


if __name__ == "__main__":
    main()
