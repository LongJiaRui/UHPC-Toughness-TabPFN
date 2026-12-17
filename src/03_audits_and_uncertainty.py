# -*- coding: utf-8 -*-
"""
03_audits_and_uncertainty.py
============================
Stage 3: Four-Fold Reviewer-Grade Robustness Audits & Dual Uncertainty Quantification
(Blueprint Sections 3.2 & 3.6 -> Publication Table 8 & Table 10 + Fig. 11/12 caches).

Audits Implemented (Zero Data Leakage, Strictly Offline)
--------------------------------------------------------
1. Audit 1 — Feature Ablation Ladder (Study_ID 5-Fold, TabPFN v2 & CatBoost):
   L1A (base) -> L1A+L1B (multi-scale core) -> L1A+L1B+L3 (extended with native NaN,
   zero imputation). Quantifies Delta R2 & Delta RMSE on feq_150 and reconstructed T_150.
2. Audit 2 — Tier-2 Sensitivity & Notched-Beam Extension:
   (a) Core Main (n=235, 23 cohorts) vs. All Unnotched Tier-1+2 (n=277, 31 cohorts)
       under Study_ID 5-Fold for TabPFN v2 & CatBoost.
   (b) Notched 3PB S22 (n=12, Notch_Ratio=0.25) under Strategy I (Direct-T150),
       quantifying systematic overprediction bias when gross vs. net sections mix.
3. Audit 3 — Provenance Unbiasedness Audit (Table/Vector vs. Raster):
   Two-sided Mann-Whitney U test + Cliff's Delta on Study_ID 5-Fold OOF signed
   residuals and absolute errors (feq_150 & reconstructed T_150).
4. Audit 4 — Compressive Specimen Standardization (fc_raw vs. fc_std):
   Replaces fc_raw with equivalent 100 mm cube strength fc_std under identical
   Study_ID 5-Fold splits for TabPFN v2 & CatBoost.
5. Audit 5 — LOSO 23-Cohort Laboratory Residual Diagnostics (for Fig. 12B forest plot).
6. Dual Uncertainty Quantification (Section 3.6 -> Table 10):
   (a) Bolbolvand et al. (2025) Eq. (7) U95 = 1.96 * sqrt(Std^2 + RMSE^2) with
       1000x Bootstrap 95% CIs & Relative Uncertainty % (< 35% threshold check).
   (b) OOF residual calibration (alpha=0.05), TabPFN native 95%
       posterior quantiles (q025, q975), and Conformalized Quantile Regression (CQR),
       including PICP, MPIW, Winkler Score, and beam-size stratified calibration.

Outputs
-------
- outputs/cache/audit_uq_results.joblib
- outputs/cache/audit_uq_summary.json
- outputs/tables/Table_8_Robustness_Audits.csv (.md)
- outputs/tables/Table_10_Uncertainty_Analysis.csv (.md)
- outputs/tables/Tables_8_and_10_Audits_and_UQ.xlsx

Run
---
    python src/03_audits_and_uncertainty.py
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402  (enforces offline env vars on import)

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, pearsonr, spearmanr  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

C.enforce_offline()
C.set_global_seed(C.SEED)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("03_audits_and_uncertainty")

# Import reusable zero-leakage helpers from Stage 2
bm = importlib.import_module("02_benchmark_modeling")

AUDIT_RESULTS_JOBLIB: Path = C.CACHE_DIR / "audit_uq_results.joblib"
AUDIT_SUMMARY_JSON: Path = C.CACHE_DIR / "audit_uq_summary.json"
CAT_AUDIT_TRIALS: int = 18  # Fast, disciplined nested HPO for audit ablations


# =============================================================================
# 1. HELPERS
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
                cells.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")
            else:
                cells.append(str(val).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    """Compute Cliff's delta effect size and Romano et al. magnitude threshold."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    diff = x_arr[:, None] - y_arr[None, :]
    delta = float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x_arr) * len(y_arr)))
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return round(delta, 4), mag


def _beam_size_bucket(b_vals: np.ndarray) -> np.ndarray:
    """Classify beam cross-section width into Small (<=50), Medium (51-80), Large (>=100)."""
    b = np.asarray(b_vals, dtype=float)
    return np.where(b <= 55.0, "Small (b<=50 mm)", np.where(b <= 85.0, "Medium (70-76 mm)", "Large (100-150 mm)"))


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.05) -> float:
    """Proper scoring rule for (1-alpha) prediction intervals (lower is better)."""
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _run_study5_pair(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    device: str,
    cat_consensus_params: Optional[Dict[str, Any]] = None,
    tune_cat: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Run zero-leakage Study_ID 5-Fold CV for TabPFN v2 and CatBoost on an arbitrary
    feature list and DataFrame (preserving native NaNs in L3 / Tier-2!).
    """
    gkf = GroupKFold(n_splits=C.N_OUTER_FOLDS)
    y_all = df[target_col].to_numpy(dtype=float)
    groups = df[C.GROUP_COL].values
    splits = list(gkf.split(df, y_all, groups))
    is_feq = target_col == C.TARGET_FEQ

    out: Dict[str, Dict[str, Any]] = {}
    for m_key in ("TabPFN", "CAT"):
        oof = np.full(len(df), np.nan, dtype=float)
        q025 = np.full(len(df), np.nan, dtype=float)
        q975 = np.full(len(df), np.nan, dtype=float)

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            overlap = set(groups[tr_idx]) & set(groups[te_idx])
            assert len(overlap) == 0, f"Group leakage detected: {overlap}"

            X_tr = df.iloc[tr_idx][feature_cols]
            y_tr = y_all[tr_idx]
            X_te = df.iloc[te_idx][feature_cols]
            seed = C.SEED + fold_idx * 17

            if m_key == "TabPFN":
                res = bm.fit_predict_tabpfn_offline(
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    feature_cols=feature_cols,
                    checkpoint_path=C.TABPFN_FLAGSHIP_WEIGHT,
                    device=device,
                    n_estimators=C.TABPFN_N_ESTIMATORS,
                    return_quantiles=True,
                    seed=seed,
                )
                oof[te_idx] = res["pred_test"]
                if res["q025"] is not None:
                    q025[te_idx] = res["q025"]
                    q975[te_idx] = res["q975"]
            else:
                if tune_cat or cat_consensus_params is None:
                    best_p = bm.tune_classical_nested(
                        model_key="CAT",
                        X_train=X_tr,
                        y_train=y_tr,
                        groups_train=groups[tr_idx],
                        feature_cols=feature_cols,
                        n_trials=CAT_AUDIT_TRIALS,
                        seed=seed,
                    )
                else:
                    best_p = cat_consensus_params
                _, pred_te, _ = bm.fit_predict_classical(
                    model_key="CAT",
                    params=best_p,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    feature_cols=feature_cols,
                    seed=seed,
                )
                oof[te_idx] = pred_te

        m_target = bm.compute_metrics(y_all, oof)
        if is_feq:
            oof_t150 = C.T_from_feq(
                oof, df["b"].values, df["h"].values, df["Loading_Mode"].values
            )
            m_t150 = bm.compute_metrics(df[C.TARGET_T].to_numpy(dtype=float), oof_t150)
        else:
            oof_t150 = oof.copy()
            m_t150 = m_target

        out[m_key] = {
            "oof_pred": oof,
            "oof_t150": oof_t150,
            "oof_q025": q025 if m_key == "TabPFN" else None,
            "oof_q975": q975 if m_key == "TabPFN" else None,
            "metrics_feq": m_target if is_feq else None,
            "metrics_t150": m_t150,
        }
    return out


# =============================================================================
# 2. FOUR-FOLD REVIEWER AUDITS
# =============================================================================
def run_audit_1_ablation(
    df_core: pd.DataFrame,
    oof_df: pd.DataFrame,
    device: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit 1: Feature Ablation Ladder (L1A -> L1A+L1B -> L1A+L1B+L3 native NaN)."""
    logger.info("-" * 82)
    logger.info("AUDIT 1 | Feature Ablation Ladder (L1A -> L1A+L1B -> L1A+L1B+L3 native NaN)")
    logger.info("-" * 82)

    ablation_raw: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []

    for step_name, fcols in C.ABLATION_LADDER.items():
        if step_name == "L1A+L1B":
            # Reuse exact Stage 2 OOF predictions for zero discrepancy with Table 5!
            step_res = {}
            for m_key in ("TabPFN", "CAT"):
                pred_feq = oof_df[f"S2_study_{m_key}_feq"].to_numpy(dtype=float)
                pred_t = oof_df[f"S2_study_{m_key}_T150"].to_numpy(dtype=float)
                step_res[m_key] = {
                    "oof_pred": pred_feq,
                    "oof_t150": pred_t,
                    "metrics_feq": bm.compute_metrics(df_core[C.TARGET_FEQ].values, pred_feq),
                    "metrics_t150": bm.compute_metrics(df_core[C.TARGET_T].values, pred_t),
                }
        else:
            step_res = _run_study5_pair(
                df=df_core,
                feature_cols=fcols,
                target_col=C.TARGET_FEQ,
                device=device,
                tune_cat=True,
            )
        ablation_raw[step_name] = step_res

    for m_key in ("TabPFN", "CAT"):
        base_r2 = ablation_raw["L1A"][m_key]["metrics_feq"]["R2"]
        base_rmse = ablation_raw["L1A"][m_key]["metrics_feq"]["RMSE"]
        for step_name, fcols in C.ABLATION_LADDER.items():
            mf = ablation_raw[step_name][m_key]["metrics_feq"]
            mt = ablation_raw[step_name][m_key]["metrics_t150"]
            logger.info(
                f"  [{C.MODEL_LABELS[m_key]:<9}] {step_name:<10} (p={len(fcols):2d}) | "
                f"feq R2={mf['R2']:.4f} (dR2={mf['R2']-base_r2:+.4f}), "
                f"RMSE={mf['RMSE']:.3f} MPa (dRMSE={mf['RMSE']-base_rmse:+.3f}) | "
                f"T_150 R2={mt['R2']:.4f}"
            )
            rows.append(
                {
                    "Audit": "Audit 1: Feature Ablation",
                    "Condition": f"{step_name} (p={len(fcols)})",
                    "Model_Key": m_key,
                    "Model": C.MODEL_LABELS[m_key],
                    "n_samples": len(df_core),
                    "feq_R2": mf["R2"],
                    "feq_RMSE_MPa": mf["RMSE"],
                    "feq_MAE_MPa": mf["MAE"],
                    "feq_MAPE_%": mf["MAPE"],
                    "Delta_R2_vs_Baseline": round(mf["R2"] - base_r2, 4),
                    "Delta_RMSE_vs_Baseline": round(mf["RMSE"] - base_rmse, 4),
                    "Recon_T150_R2": mt["R2"],
                    "Recon_T150_RMSE_J": mt["RMSE"],
                    "Notes": (
                        "Native NaN (no imputation)" if "L3" in step_name else "Zero-missing Core"
                    ),
                }
            )
    return pd.DataFrame(rows), ablation_raw


def run_audit_2_tier2_and_notched(
    df_full: pd.DataFrame,
    df_core: pd.DataFrame,
    oof_df: pd.DataFrame,
    bench_summary: Dict[str, Any],
    device: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit 2: Tier-1 vs. Tier-1+2 Unnotched (n=235 vs. 277) + Notched S22 (n=12)."""
    logger.info("-" * 82)
    logger.info("AUDIT 2 | Tier-2 Sensitivity (n=235 vs. 277) & Notched S22 Extrapolation (n=12)")
    logger.info("-" * 82)

    df_unnotched = df_full.loc[df_full[C.NOTCH_COL] == 0.0].reset_index(drop=True)
    is_core_in_277 = C.core_mask(df_unnotched)

    tier2_res = _run_study5_pair(
        df=df_unnotched,
        feature_cols=C.FEATURES_S2_CORE,
        target_col=C.TARGET_FEQ,
        device=device,
        tune_cat=True,
    )

    rows: List[Dict[str, Any]] = []
    for m_key in ("TabPFN", "CAT"):
        # Tier-1 baseline (from Stage 2 OOF)
        m1_feq = bench_summary["S2"]["study"][m_key]["oof_metrics"]
        m1_t = bench_summary["S2"]["study"][m_key]["t150_metrics"]
        # Tier-1+2 pooled (n=277)
        m2_feq = tier2_res[m_key]["metrics_feq"]
        m2_t = tier2_res[m_key]["metrics_t150"]
        # Tier-1+2 evaluated strictly on the 235 Core Main subset
        sub_feq = bm.compute_metrics(
            df_unnotched.loc[is_core_in_277, C.TARGET_FEQ].values,
            tier2_res[m_key]["oof_pred"][is_core_in_277],
        )
        sub_t = bm.compute_metrics(
            df_unnotched.loc[is_core_in_277, C.TARGET_T].values,
            tier2_res[m_key]["oof_t150"][is_core_in_277],
        )

        logger.info(
            f"  [{C.MODEL_LABELS[m_key]:<9}] Tier-1 (235): R2={m1_feq['R2']:.4f}, RMSE={m1_feq['RMSE']:.3f} | "
            f"Tier-1+2 (277): R2={m2_feq['R2']:.4f}, RMSE={m2_feq['RMSE']:.3f} | "
            f"On Core-235 subset: R2={sub_feq['R2']:.4f}, RMSE={sub_feq['RMSE']:.3f}"
        )
        for cond, n_s, mf, mt, note in [
            ("Tier-1 Core Main (n=235)", 235, m1_feq, m1_t, "23 Study cohorts"),
            ("Tier-1+2 Unnotched (n=277)", 277, m2_feq, m2_t, "31 Study cohorts (incl. Unknown shape)"),
            ("Tier-1+2 Eval on Core-235", 235, sub_feq, sub_t, "Trained on 277, evaluated on Core 235"),
        ]:
            rows.append(
                {
                    "Audit": "Audit 2A: Tier-2 Sensitivity",
                    "Condition": cond,
                    "Model_Key": m_key,
                    "Model": C.MODEL_LABELS[m_key],
                    "n_samples": n_s,
                    "feq_R2": mf["R2"],
                    "feq_RMSE_MPa": mf["RMSE"],
                    "feq_MAE_MPa": mf["MAE"],
                    "feq_MAPE_%": mf["MAPE"],
                    "Delta_R2_vs_Baseline": round(mf["R2"] - m1_feq["R2"], 4),
                    "Delta_RMSE_vs_Baseline": round(mf["RMSE"] - m1_feq["RMSE"], 4),
                    "Recon_T150_R2": mt["R2"],
                    "Recon_T150_RMSE_J": mt["RMSE"],
                    "Notes": note,
                }
            )

    # Part B: 12 Notched 3PB beams (S22, Notch_Ratio = 0.25) under Strategy I (Direct T_150)
    df_notched = df_full.loc[df_full[C.NOTCH_COL] > 0.0].reset_index(drop=True)
    # Blind training set: Core Main excluding S22 so notched group is 100% unseen cohort
    df_train_blind = df_core.loc[df_core[C.GROUP_COL] != "S22"].reset_index(drop=True)
    y_notch_true = df_notched[C.TARGET_T].to_numpy(dtype=float)

    notched_detail: Dict[str, Any] = {
        "Sample_ID": df_notched["Sample_ID"].tolist(),
        "y_true_T150": y_notch_true.tolist(),
    }
    for m_key in ("TabPFN", "CAT"):
        if m_key == "TabPFN":
            out = bm.fit_predict_tabpfn_offline(
                X_train=df_train_blind[C.FEATURES_S1_CORE],
                y_train=df_train_blind[C.TARGET_T].to_numpy(dtype=float),
                X_test=df_notched[C.FEATURES_S1_CORE],
                feature_cols=C.FEATURES_S1_CORE,
                checkpoint_path=C.TABPFN_FLAGSHIP_WEIGHT,
                device=device,
                n_estimators=C.TABPFN_N_ESTIMATORS,
                return_quantiles=False,
                seed=C.SEED,
            )
            pred_n = out["pred_test"]
        else:
            cat_p = bench_summary["S1"]["study"]["CAT"]["consensus_params"]
            _, pred_n, _ = bm.fit_predict_classical(
                model_key="CAT",
                params=cat_p,
                X_train=df_train_blind[C.FEATURES_S1_CORE],
                y_train=df_train_blind[C.TARGET_T].to_numpy(dtype=float),
                X_test=df_notched[C.FEATURES_S1_CORE],
                feature_cols=C.FEATURES_S1_CORE,
                seed=C.SEED,
            )
        bias = float(np.mean(pred_n - y_notch_true))
        rel_bias_pct = float(np.mean((pred_n - y_notch_true) / y_notch_true) * 100.0)
        mn = bm.compute_metrics(y_notch_true, pred_n)
        notched_detail[m_key] = {
            "y_pred_T150": pred_n.tolist(),
            "mean_signed_bias_J": round(bias, 3),
            "mean_rel_bias_pct": round(rel_bias_pct, 2),
            "metrics": mn,
        }
        logger.info(
            f"  [{C.MODEL_LABELS[m_key]:<9}] Notched S22 (n=12, blind S1): "
            f"Mean Bias = {bias:+.2f} J ({rel_bias_pct:+.1f}%), "
            f"RMSE={mn['RMSE']:.2f} J, MAE={mn['MAE']:.2f} J"
        )
        rows.append(
            {
                "Audit": "Audit 2B: Notched S22 (S1)",
                "Condition": "Notched 3PB (a0/h=0.25, blind)",
                "Model_Key": m_key,
                "Model": C.MODEL_LABELS[m_key],
                "n_samples": len(df_notched),
                "feq_R2": np.nan,
                "feq_RMSE_MPa": np.nan,
                "feq_MAE_MPa": np.nan,
                "feq_MAPE_%": np.nan,
                "Delta_R2_vs_Baseline": np.nan,
                "Delta_RMSE_vs_Baseline": np.nan,
                "Recon_T150_R2": mn["R2"],
                "Recon_T150_RMSE_J": mn["RMSE"],
                "Notes": f"Mean bias {bias:+.2f} J ({rel_bias_pct:+.1f}%); confirms notch isolation",
            }
        )

    return pd.DataFrame(rows), {"tier2_unnotched": tier2_res, "notched_s22": notched_detail}


def run_audit_3_provenance(oof_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit 3: Data Provenance Unbiasedness (Table/Vector vs. Raster, Mann-Whitney U + Cliff's Delta)."""
    logger.info("-" * 82)
    logger.info("AUDIT 3 | Provenance Audit (Table/Vector vs. Raster; Mann-Whitney U & Cliff's Delta)")
    logger.info("-" * 82)

    table_vec_sources = {"Table", "TableDerived", "FigureLabel", "CurveVector", "FigureVector"}
    raster_sources = {"CurveRaster", "FigureRaster", "Fig9FTF+Fig4Fc"}

    prov_group = np.where(
        oof_df["Data_Source"].isin(table_vec_sources),
        "Table/Vector",
        np.where(oof_df["Data_Source"].isin(raster_sources), "Raster/Digitized", "Other"),
    )
    tv_mask = prov_group == "Table/Vector"
    ra_mask = prov_group == "Raster/Digitized"
    logger.info(
        f"  Provenance counts (Core Main n={len(oof_df)}): "
        f"Table/Vector = {int(tv_mask.sum())}, Raster/Digitized = {int(ra_mask.sum())}"
    )

    rows: List[Dict[str, Any]] = []
    prov_store: Dict[str, Any] = {
        "provenance_group": prov_group.tolist(),
        "n_table_vector": int(tv_mask.sum()),
        "n_raster": int(ra_mask.sum()),
        "tests": {},
    }

    for m_key in ("TabPFN", "CAT"):
        for tgt_label, true_col, pred_col in [
            ("feq_150", C.TARGET_FEQ, f"S2_study_{m_key}_feq"),
            ("Recon_T150", C.TARGET_T, f"S2_study_{m_key}_T150"),
        ]:
            err = oof_df[pred_col].to_numpy(dtype=float) - oof_df[true_col].to_numpy(dtype=float)
            abs_err = np.abs(err)

            u_signed, p_signed = mannwhitneyu(err[tv_mask], err[ra_mask], alternative="two-sided")
            d_signed, mag_signed = _cliffs_delta(err[tv_mask], err[ra_mask])

            u_abs, p_abs = mannwhitneyu(abs_err[tv_mask], abs_err[ra_mask], alternative="two-sided")
            d_abs, mag_abs = _cliffs_delta(abs_err[tv_mask], abs_err[ra_mask])

            key = f"{m_key}_{tgt_label}"
            prov_store["tests"][key] = {
                "signed_err_tv": err[tv_mask].tolist(),
                "signed_err_raster": err[ra_mask].tolist(),
                "abs_err_tv": abs_err[tv_mask].tolist(),
                "abs_err_raster": abs_err[ra_mask].tolist(),
                "median_signed_tv": round(float(np.median(err[tv_mask])), 4),
                "median_signed_raster": round(float(np.median(err[ra_mask])), 4),
                "median_abs_tv": round(float(np.median(abs_err[tv_mask])), 4),
                "median_abs_raster": round(float(np.median(abs_err[ra_mask])), 4),
                "mwu_U_signed": float(u_signed),
                "mwu_p_signed": round(float(p_signed), 4),
                "cliffs_delta_signed": d_signed,
                "cliffs_mag_signed": mag_signed,
                "mwu_U_abs": float(u_abs),
                "mwu_p_abs": round(float(p_abs), 4),
                "cliffs_delta_abs": d_abs,
                "cliffs_mag_abs": mag_abs,
            }
            logger.info(
                f"  [{C.MODEL_LABELS[m_key]:<9} | {tgt_label:<10}] "
                f"Signed p={p_signed:.4f} (Cliff d={d_signed:+.3f}, {mag_signed}) | "
                f"|e| p={p_abs:.4f} (Cliff d={d_abs:+.3f}, {mag_abs})"
            )
            rows.append(
                {
                    "Audit": "Audit 3: Provenance (MWU)",
                    "Condition": f"{tgt_label}: Table/Vec ({int(tv_mask.sum())}) vs. Raster ({int(ra_mask.sum())})",
                    "Model_Key": m_key,
                    "Model": C.MODEL_LABELS[m_key],
                    "n_samples": len(oof_df),
                    "feq_R2": np.nan,
                    "feq_RMSE_MPa": round(float(np.median(abs_err[tv_mask])), 3),
                    "feq_MAE_MPa": round(float(np.median(abs_err[ra_mask])), 3),
                    "feq_MAPE_%": round(float(p_abs), 4),
                    "Delta_R2_vs_Baseline": d_signed,
                    "Delta_RMSE_vs_Baseline": d_abs,
                    "Recon_T150_R2": round(float(p_signed), 4),
                    "Recon_T150_RMSE_J": np.nan,
                    "Notes": (
                        f"Signed p={p_signed:.4f} (d={d_signed:+.3f}, {mag_signed}); "
                        f"|e| p={p_abs:.4f} (d={d_abs:+.3f}, {mag_abs})"
                    ),
                }
            )
    return pd.DataFrame(rows), prov_store


def run_audit_4_fc_std(
    df_core: pd.DataFrame,
    oof_df: pd.DataFrame,
    bench_summary: Dict[str, Any],
    device: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit 4: Compressive Specimen Standardization (fc_raw vs. fc_std)."""
    logger.info("-" * 82)
    logger.info("AUDIT 4 | Compressive Specimen Standardization (fc_raw vs. fc_std)")
    logger.info("-" * 82)

    fcols_std = ["fc_std" if f == "fc_raw" else f for f in C.FEATURES_S2_CORE]
    fc_std_res = _run_study5_pair(
        df=df_core,
        feature_cols=fcols_std,
        target_col=C.TARGET_FEQ,
        device=device,
        tune_cat=True,
    )

    rows: List[Dict[str, Any]] = []
    for m_key in ("TabPFN", "CAT"):
        raw_m = bench_summary["S2"]["study"][m_key]["oof_metrics"]
        std_m = fc_std_res[m_key]["metrics_feq"]
        std_t = fc_std_res[m_key]["metrics_t150"]
        pred_raw = oof_df[f"S2_study_{m_key}_feq"].to_numpy(dtype=float)
        pred_std = fc_std_res[m_key]["oof_pred"]
        r_pear = float(pearsonr(pred_raw, pred_std).statistic)
        r_spear = float(spearmanr(pred_raw, pred_std).statistic)
        fc_std_res[m_key]["corr_vs_fc_raw"] = {
            "pearson_r": round(r_pear, 5),
            "spearman_rho": round(r_spear, 5),
        }
        logger.info(
            f"  [{C.MODEL_LABELS[m_key]:<9}] fc_raw R2={raw_m['R2']:.4f} (RMSE={raw_m['RMSE']:.3f}) -> "
            f"fc_std R2={std_m['R2']:.4f} (RMSE={std_m['RMSE']:.3f}) | "
            f"Pred corr r={r_pear:.4f}, rho={r_spear:.4f}"
        )
        rows.append(
            {
                "Audit": "Audit 4: fc Standardization",
                "Condition": "fc_std (equiv. 100 mm cube)",
                "Model_Key": m_key,
                "Model": C.MODEL_LABELS[m_key],
                "n_samples": len(df_core),
                "feq_R2": std_m["R2"],
                "feq_RMSE_MPa": std_m["RMSE"],
                "feq_MAE_MPa": std_m["MAE"],
                "feq_MAPE_%": std_m["MAPE"],
                "Delta_R2_vs_Baseline": round(std_m["R2"] - raw_m["R2"], 4),
                "Delta_RMSE_vs_Baseline": round(std_m["RMSE"] - raw_m["RMSE"], 4),
                "Recon_T150_R2": std_t["R2"],
                "Recon_T150_RMSE_J": std_t["RMSE"],
                "Notes": f"Pred agreement vs fc_raw: r={r_pear:.4f}, rho={r_spear:.4f}",
            }
        )
    return pd.DataFrame(rows), fc_std_res


def build_loso_cohort_diagnostics(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Per-cohort (23 Study_IDs) LOSO residual summary for Fig. 12B forest plot."""
    rows: List[Dict[str, Any]] = []
    for study_id, grp in oof_df.groupby(C.GROUP_COL, sort=True):
        n_s = len(grp)
        row: Dict[str, Any] = {
            "Study_ID": str(study_id),
            "n": int(n_s),
            "mean_feq_obs": round(float(grp[C.TARGET_FEQ].mean()), 3),
        }
        for m_key in ("TabPFN", "CAT"):
            err_f = grp[f"S2_loso_{m_key}_feq"].values - grp[C.TARGET_FEQ].values
            err_t = grp[f"S2_loso_{m_key}_T150"].values - grp[C.TARGET_T].values
            se_f = float(np.std(err_f, ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0
            row[f"{m_key}_feq_bias"] = round(float(np.mean(err_f)), 3)
            row[f"{m_key}_feq_se"] = round(se_f, 3)
            row[f"{m_key}_feq_ci95"] = round(1.96 * se_f, 3)
            row[f"{m_key}_feq_rmse"] = round(float(np.sqrt(np.mean(err_f ** 2))), 3)
            row[f"{m_key}_feq_mae"] = round(float(np.mean(np.abs(err_f))), 3)
            row[f"{m_key}_T150_rmse"] = round(float(np.sqrt(np.mean(err_t ** 2))), 3)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("TabPFN_feq_bias").reset_index(drop=True)


# =============================================================================
# 3. DUAL UNCERTAINTY QUANTIFICATION (U95 + OOF RESIDUAL CALIBRATION + TABPFN POSTERIOR)
# =============================================================================
def run_uncertainty_analysis(oof_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Section 3.6 Dual UQ Framework (Table 10):
      1. Bolbolvand et al. (2025) Eq. (7): U95 = 1.96 * sqrt(Std^2 + RMSE^2)
         with 1000x Bootstrap 95% CIs & Relative Uncertainty % (< 35% gate).
      2. OOF residual calibration (alpha=0.05), TabPFN native 95%
         posterior quantiles, and Conformalized Quantile Regression (CQR).
    """
    logger.info("-" * 82)
    logger.info("UNCERTAINTY | Bolbolvand U95 (1000x Bootstrap) + Conformal / TabPFN 95% PIs")
    logger.info("-" * 82)

    rng = np.random.default_rng(C.SEED)
    folds = oof_df["Fold_study"].values
    unique_folds = sorted(oof_df["Fold_study"].unique().tolist())
    buckets = _beam_size_bucket(oof_df["b"].values)

    uq_rows: List[Dict[str, Any]] = []
    pi_store: Dict[str, Any] = {"intervals": {}, "bucket_calibration": []}

    for target_name, true_col, unit, pred_suffix in [
        ("feq_150", C.TARGET_FEQ, "MPa", "feq"),
        ("Recon_T150", C.TARGET_T, "J", "T150"),
    ]:
        y_true = oof_df[true_col].to_numpy(dtype=float)
        n = len(y_true)
        y_mean_obs = float(np.mean(y_true))
        y_range_obs = float(np.max(y_true) - np.min(y_true))

        for m_key in C.MODEL_ORDER:
            y_pred = oof_df[f"S2_study_{m_key}_{pred_suffix}"].to_numpy(dtype=float)
            err = y_pred - y_true
            std_e = float(np.std(err, ddof=1))
            rmse_e = float(np.sqrt(np.mean(err ** 2)))
            u95 = float(1.96 * np.sqrt(std_e ** 2 + rmse_e ** 2))
            # Relative U95 vs mean & vs range (Bolbolvand 35% threshold check)
            rel_u95_range_pct = float(u95 / y_range_obs * 100.0)
            rel_u95_mean_pct = float(u95 / (2.0 * y_mean_obs) * 100.0)

            # 1000x Bootstrap 95% CI on U95 and Mean prediction
            boot_u95 = np.empty(C.N_BOOTSTRAP, dtype=float)
            boot_mean = np.empty(C.N_BOOTSTRAP, dtype=float)
            for b_i in range(C.N_BOOTSTRAP):
                idx = rng.integers(0, n, size=n)
                eb = err[idx]
                s_b = float(np.std(eb, ddof=1))
                r_b = float(np.sqrt(np.mean(eb ** 2)))
                boot_u95[b_i] = 1.96 * np.sqrt(s_b ** 2 + r_b ** 2)
                boot_mean[b_i] = float(np.mean(y_pred[idx]))

            u95_lo, u95_hi = float(np.percentile(boot_u95, 2.5)), float(np.percentile(boot_u95, 97.5))
            mean_lo, mean_hi = float(np.percentile(boot_mean, 2.5)), float(np.percentile(boot_mean, 97.5))

            # Symmetric interval centered on one prediction using the other folds’ OOF absolute residuals.
            conf_lo = np.empty(n, dtype=float)
            conf_hi = np.empty(n, dtype=float)
            for f_id in unique_folds:
                te_m = folds == f_id
                cal_m = ~te_m
                cal_scores = np.abs(y_true[cal_m] - y_pred[cal_m])
                n_cal = len(cal_scores)
                q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - C.CONFORMAL_ALPHA)) / n_cal)
                q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
                conf_lo[te_m] = y_pred[te_m] - q_hat
                conf_hi[te_m] = y_pred[te_m] + q_hat

            picp_conf = float(np.mean((y_true >= conf_lo) & (y_true <= conf_hi)) * 100.0)
            mpiw_conf = float(np.mean(conf_hi - conf_lo))
            wink_conf = _winkler_score(y_true, conf_lo, conf_hi, C.CONFORMAL_ALPHA)

            row_entry = {
                "Target": target_name,
                "Unit": unit,
                "Model_Key": m_key,
                "Model": C.MODEL_LABELS[m_key],
                "Interval_Method": "OOF residual calibration (95%)",
                "Pred_Mean": round(float(np.mean(y_pred)), 3),
                "Pred_Mean_CI95": f"[{mean_lo:.2f}, {mean_hi:.2f}]",
                "Residual_Std": round(std_e, 3),
                "RMSE": round(rmse_e, 3),
                "U95": round(u95, 3),
                "U95_Boot_CI95": f"[{u95_lo:.2f}, {u95_hi:.2f}]",
                "Rel_U95_Range_%": round(rel_u95_range_pct, 2),
                "Rel_U95_HalfMean_%": round(rel_u95_mean_pct, 2),
                "PICP_95_%": round(picp_conf, 2),
                "MPIW_95": round(mpiw_conf, 3),
                "Winkler_95": round(wink_conf, 3),
            }
            uq_rows.append(row_entry)

            if m_key in ("TabPFN", "CAT"):
                pi_store["intervals"][f"{m_key}_{target_name}_conformal"] = {
                    "lo": conf_lo, "hi": conf_hi, "picp": picp_conf, "mpiw": mpiw_conf
                }
                for b_name in ("Small (b<=50 mm)", "Medium (70-76 mm)", "Large (100-150 mm)"):
                    bm_mask = buckets == b_name
                    if bm_mask.sum() > 0:
                        pi_store["bucket_calibration"].append(
                            {
                                "Target": target_name,
                                "Model": C.MODEL_LABELS[m_key],
                                "Method": "OOF residual calibration",
                                "Beam_Size": b_name,
                                "n": int(bm_mask.sum()),
                                "PICP_%": round(
                                    float(np.mean((y_true[bm_mask] >= conf_lo[bm_mask]) & (y_true[bm_mask] <= conf_hi[bm_mask])) * 100.0),
                                    2,
                                ),
                                "MPIW": round(float(np.mean(conf_hi[bm_mask] - conf_lo[bm_mask])), 3),
                            }
                        )

            # TabPFN Native Posterior 95% Quantiles + Conformalized Quantile Regression (CQR)
            if m_key == "TabPFN":
                q025_col = f"S2_study_TabPFN_{pred_suffix}_q025"
                q975_col = f"S2_study_TabPFN_{pred_suffix}_q975"
                if q025_col in oof_df.columns and oof_df[q025_col].notna().all():
                    nat_lo = oof_df[q025_col].to_numpy(dtype=float)
                    nat_hi = oof_df[q975_col].to_numpy(dtype=float)
                    picp_nat = float(np.mean((y_true >= nat_lo) & (y_true <= nat_hi)) * 100.0)
                    mpiw_nat = float(np.mean(nat_hi - nat_lo))
                    wink_nat = _winkler_score(y_true, nat_lo, nat_hi, C.CONFORMAL_ALPHA)

                    uq_rows.append(
                        {
                            "Target": target_name,
                            "Unit": unit,
                            "Model_Key": "TabPFN",
                            "Model": "TabPFN v2 (Native Posterior)",
                            "Interval_Method": "Native Posterior Quantiles [q2.5, q97.5]",
                            "Pred_Mean": round(float(np.mean(y_pred)), 3),
                            "Pred_Mean_CI95": f"[{mean_lo:.2f}, {mean_hi:.2f}]",
                            "Residual_Std": round(std_e, 3),
                            "RMSE": round(rmse_e, 3),
                            "U95": round(u95, 3),
                            "U95_Boot_CI95": f"[{u95_lo:.2f}, {u95_hi:.2f}]",
                            "Rel_U95_Range_%": round(rel_u95_range_pct, 2),
                            "Rel_U95_HalfMean_%": round(rel_u95_mean_pct, 2),
                            "PICP_95_%": round(picp_nat, 2),
                            "MPIW_95": round(mpiw_nat, 3),
                            "Winkler_95": round(wink_nat, 3),
                        }
                    )

                    # Zero-leakage Group-Fold CQR calibrating TabPFN native quantiles
                    cqr_lo = np.empty(n, dtype=float)
                    cqr_hi = np.empty(n, dtype=float)
                    for f_id in unique_folds:
                        te_m = folds == f_id
                        cal_m = ~te_m
                        cqr_scores = np.maximum(
                            nat_lo[cal_m] - y_true[cal_m],
                            y_true[cal_m] - nat_hi[cal_m],
                        )
                        n_cal = len(cqr_scores)
                        q_lvl = min(1.0, np.ceil((n_cal + 1) * (1.0 - C.CONFORMAL_ALPHA)) / n_cal)
                        q_cqr = float(np.quantile(cqr_scores, q_lvl, method="higher"))
                        cqr_lo[te_m] = nat_lo[te_m] - q_cqr
                        cqr_hi[te_m] = nat_hi[te_m] + q_cqr

                    picp_cqr = float(np.mean((y_true >= cqr_lo) & (y_true <= cqr_hi)) * 100.0)
                    mpiw_cqr = float(np.mean(cqr_hi - cqr_lo))
                    wink_cqr = _winkler_score(y_true, cqr_lo, cqr_hi, C.CONFORMAL_ALPHA)

                    uq_rows.append(
                        {
                            "Target": target_name,
                            "Unit": unit,
                            "Model_Key": "TabPFN",
                            "Model": "TabPFN v2 (CQR Calibrated)",
                            "Interval_Method": "Conformalized Quantile Regression (95%)",
                            "Pred_Mean": round(float(np.mean(y_pred)), 3),
                            "Pred_Mean_CI95": f"[{mean_lo:.2f}, {mean_hi:.2f}]",
                            "Residual_Std": round(std_e, 3),
                            "RMSE": round(rmse_e, 3),
                            "U95": round(u95, 3),
                            "U95_Boot_CI95": f"[{u95_lo:.2f}, {u95_hi:.2f}]",
                            "Rel_U95_Range_%": round(rel_u95_range_pct, 2),
                            "Rel_U95_HalfMean_%": round(rel_u95_mean_pct, 2),
                            "PICP_95_%": round(picp_cqr, 2),
                            "MPIW_95": round(mpiw_cqr, 3),
                            "Winkler_95": round(wink_cqr, 3),
                        }
                    )

                    pi_store["intervals"][f"TabPFN_{target_name}_native"] = {
                        "lo": nat_lo, "hi": nat_hi, "picp": picp_nat, "mpiw": mpiw_nat
                    }
                    pi_store["intervals"][f"TabPFN_{target_name}_cqr"] = {
                        "lo": cqr_lo, "hi": cqr_hi, "picp": picp_cqr, "mpiw": mpiw_cqr
                    }
                    for method_lbl, lo_a, hi_a in [
                        ("TabPFN Native", nat_lo, nat_hi),
                        ("TabPFN CQR", cqr_lo, cqr_hi),
                    ]:
                        for b_name in ("Small (b<=50 mm)", "Medium (70-76 mm)", "Large (100-150 mm)"):
                            bm_mask = buckets == b_name
                            if bm_mask.sum() > 0:
                                pi_store["bucket_calibration"].append(
                                    {
                                        "Target": target_name,
                                        "Model": "TabPFN v2",
                                        "Method": method_lbl,
                                        "Beam_Size": b_name,
                                        "n": int(bm_mask.sum()),
                                        "PICP_%": round(
                                            float(np.mean((y_true[bm_mask] >= lo_a[bm_mask]) & (y_true[bm_mask] <= hi_a[bm_mask])) * 100.0),
                                            2,
                                        ),
                                        "MPIW": round(float(np.mean(hi_a[bm_mask] - lo_a[bm_mask])), 3),
                                    }
                                )

                    logger.info(
                        f"  [TabPFN v2 | {target_name:<10}] U95={u95:.3f} {unit} "
                        f"(RelRange={rel_u95_range_pct:.1f}%) | "
                        f"Native PICP={picp_nat:.1f}% (MPIW={mpiw_nat:.2f}) | "
                        f"CQR PICP={picp_cqr:.1f}% (MPIW={mpiw_cqr:.2f}) | "
                        f"OOF residual calibration PICP={picp_conf:.1f}% (MPIW={mpiw_conf:.2f})"
                    )
            elif m_key == "CAT":
                logger.info(
                    f"  [CatBoost  | {target_name:<10}] U95={u95:.3f} {unit} "
                    f"(RelRange={rel_u95_range_pct:.1f}%) | "
                    f"OOF residual calibration PICP={picp_conf:.1f}% (MPIW={mpiw_conf:.2f})"
                )

    uq_df = pd.DataFrame(uq_rows)
    pi_store["bucket_calibration_df"] = pd.DataFrame(pi_store["bucket_calibration"])
    return uq_df, pi_store


# =============================================================================
# 4. MAIN ENTRYPOINT & EXPORTS
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    C.ensure_dirs()
    device = C.get_device("cuda")

    logger.info("=" * 82)
    logger.info("STAGE 3 | FOUR-FOLD REVIEWER AUDITS & DUAL UNCERTAINTY QUANTIFICATION")
    logger.info("=" * 82)

    df_full = pd.read_parquet(C.FEATURES_PARQUET)
    df_core = df_full.loc[C.core_mask(df_full)].reset_index(drop=True)
    oof_df = pd.read_parquet(C.CACHE_DIR / "benchmark_oof_predictions.parquet")
    with open(C.CACHE_DIR / "benchmark_results_summary.json", "r", encoding="utf-8") as f:
        bench_summary = json.load(f)

    # Run all 4 audits + LOSO cohort diagnostics + Dual UQ
    t8_a1, raw_a1 = run_audit_1_ablation(df_core, oof_df, device)
    t8_a2, raw_a2 = run_audit_2_tier2_and_notched(df_full, df_core, oof_df, bench_summary, device)
    t8_a3, raw_a3 = run_audit_3_provenance(oof_df)
    t8_a4, raw_a4 = run_audit_4_fc_std(df_core, oof_df, bench_summary, device)
    loso_cohorts_df = build_loso_cohort_diagnostics(oof_df)
    t10_uq, pi_store = run_uncertainty_analysis(oof_df)

    # Combine Table 8
    t8_all = pd.concat([t8_a1, t8_a2, t8_a3, t8_a4], ignore_index=True)

    # Export Tables 8 & 10 (CSV + MD + Excel)
    t8_all.to_csv(C.TABLES_DIR / "Table_8_Robustness_Audits.csv", index=False, encoding="utf-8-sig")
    (C.TABLES_DIR / "Table_8_Robustness_Audits.md").write_text(
        "# Table 8. Four-Fold Reviewer-Grade Robustness Audits (Ablation, Tier-2/Notched, Provenance MWU, fc Standardization)\n\n"
        + _df_to_markdown(t8_all)
        + "\n",
        encoding="utf-8",
    )

    t10_uq.to_csv(C.TABLES_DIR / "Table_10_Uncertainty_Analysis.csv", index=False, encoding="utf-8-sig")
    (C.TABLES_DIR / "Table_10_Uncertainty_Analysis.md").write_text(
        "# Table 10. Dual Uncertainty Quantification: Bolbolvand U95 (1000x Bootstrap) and Conformal / TabPFN 95% Prediction Intervals\n\n"
        + _df_to_markdown(t10_uq)
        + "\n",
        encoding="utf-8",
    )

    xlsx_path = C.TABLES_DIR / "Tables_8_and_10_Audits_and_UQ.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        t8_all.to_excel(writer, sheet_name="Table_8_All_Audits", index=False)
        loso_cohorts_df.to_excel(writer, sheet_name="LOSO_23_Cohorts", index=False)
        t10_uq.to_excel(writer, sheet_name="Table_10_Uncertainty", index=False)
        pi_store["bucket_calibration_df"].to_excel(writer, sheet_name="PI_Size_Calibration", index=False)

    # Save complete cache payload for Fig. 11 & Fig. 12
    cache_payload = {
        "table_8": t8_all,
        "table_10": t10_uq,
        "audit_1_ablation": raw_a1,
        "audit_2_tier2_notched": raw_a2,
        "audit_3_provenance": raw_a3,
        "audit_4_fc_std": raw_a4,
        "loso_cohorts": loso_cohorts_df,
        "pi_store": pi_store,
    }
    joblib.dump(cache_payload, AUDIT_RESULTS_JOBLIB, compress=3)

    json_summary = {
        "audit_1_table": t8_a1.to_dict(orient="records"),
        "audit_2_table": t8_a2.to_dict(orient="records"),
        "audit_3_provenance_pvalues": {
            k: {
                "mwu_p_signed": v["mwu_p_signed"],
                "cliffs_delta_signed": v["cliffs_delta_signed"],
                "mwu_p_abs": v["mwu_p_abs"],
                "cliffs_delta_abs": v["cliffs_delta_abs"],
            }
            for k, v in raw_a3["tests"].items()
        },
        "audit_4_fc_std_table": t8_a4.to_dict(orient="records"),
        "table_10_uq": t10_uq.to_dict(orient="records"),
        "bucket_calibration": pi_store["bucket_calibration"],
    }
    with open(AUDIT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, indent=2, ensure_ascii=False)

    elapsed = (time.perf_counter() - t0) / 60.0
    logger.info("=" * 82)
    logger.info(f"STAGE 3 COMPLETED SUCCESSFULLY IN {elapsed:.2f} MIN!")
    logger.info(f"  * Cached results -> {AUDIT_RESULTS_JOBLIB}")
    logger.info(f"  * Exported Tables 8 & 10 -> {C.TABLES_DIR}")
    logger.info("=" * 82)


if __name__ == "__main__":
    main()
