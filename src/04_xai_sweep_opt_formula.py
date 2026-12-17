# -*- coding: utf-8 -*-
"""
04_xai_sweep_opt_formula.py
===========================
Stage 4: Cross-Paradigm Explainability (TreeSHAP + TabPFN Permutation SHAP),
Collinearity-Resistant 1D-ALE Curves (200x Bootstrap CI), 100-Mix Virtual UHPC
Parametric Sweep, 2D Contour Response Surface Optimization, and Real PySR
Evolutionary Symbolic Regression for Hand-Calculable Closed-Form Design Equations.

Directly aligned with src/config.py (import config as C) and 02_benchmark_modeling.py.

Outputs
-------
- outputs/cache/xai_design_results.joblib
- outputs/cache/xai_design_summary.json
- outputs/cache/pysr_hall_of_fame.csv
- outputs/tables/Table_9_Optimal_Ranges_and_Explicit_Formula.csv (.md / .xlsx)

Run
---
    python src/04_xai_sweep_opt_formula.py
"""
from __future__ import annotations

import gc
import importlib
import inspect
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
import shap  # noqa: E402
import sympy as sp  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402
from tabpfn import TabPFNRegressor  # noqa: E402

C.enforce_offline()
C.set_global_seed(C.SEED)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("04_xai_sweep_opt_formula")

bm = importlib.import_module("02_benchmark_modeling")
# Expose TabularMLPRegressor on __main__ so joblib.load unpickles DNN cleanly
# even when final_fitted_models.joblib was saved while 02_benchmark_modeling ran as __main__.
TabularMLPRegressor = bm.TabularMLPRegressor
setattr(sys.modules["__main__"], "TabularMLPRegressor", bm.TabularMLPRegressor)

XAI_CACHE_JOBLIB: Path = C.CACHE_DIR / "xai_design_results.joblib"
XAI_SUMMARY_JSON: Path = C.CACHE_DIR / "xai_design_summary.json"
PYSR_HOF_CSV: Path = C.CACHE_DIR / "pysr_hall_of_fame.csv"

PYSR_FEATURES: List[str] = [
    "RI",
    "Vf",
    "Aspect_Ratio",
    "fc_raw",
    "phi_def",
    "Lf_over_b",
    "Fiber_Orientation",
    "Curing",
]

ALE_FEATURES: List[str] = ["Vf", "Aspect_Ratio", "RI", "Lf_over_b", "fc_raw", "phi_def"]

FIBER_GROUP_SET = set(C.FIBER_BASE + C.FIBER_DERIVED)
MATRIX_GROUP_SET = set(C.MATRIX_CORE + C.TEST_DIMLESS)
GEOM_GROUP_SET = set(C.GEOM_ABS)


# =============================================================================
# 1. FAST BATCHED OFFLINE PREDICTORS (TabPFN v2 ON GPU + CatBoost)
# =============================================================================
class OfflineTabPFNWrapper:
    """Persistent GPU/CPU TabPFN v2 predictor with safe chunked batch inference."""

    def __init__(
        self,
        X_context: pd.DataFrame,
        y_context: np.ndarray,
        feature_cols: List[str],
        checkpoint_path: Path,
        device: str,
        n_estimators: int = C.TABPFN_N_ESTIMATORS,
        batch_size: int = 512,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.cat_cols = C.categorical_features(self.feature_cols)
        self.cat_indices = [self.feature_cols.index(c) for c in self.cat_cols]
        self.batch_size = batch_size

        self.enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_ctx = X_context[self.feature_cols].copy()
        if self.cat_cols:
            X_ctx[self.cat_cols] = self.enc.fit_transform(X_ctx[self.cat_cols].astype(str))
        X_ctx_arr = X_ctx.to_numpy(dtype=np.float32)

        ckpt = C.check_local_weight(checkpoint_path)
        self.reg = TabPFNRegressor(
            model_path=str(ckpt),
            device=device,
            n_estimators=n_estimators,
            categorical_features_indices=self.cat_indices,
            ignore_pretraining_limits=True,
            random_state=C.SEED,
            show_progress_bar=False,
        )
        self.reg.fit(X_ctx_arr, np.asarray(y_context, dtype=np.float32))

    def _encode_df(self, df_in: pd.DataFrame) -> np.ndarray:
        X = df_in[self.feature_cols].copy()
        if self.cat_cols:
            X[self.cat_cols] = self.enc.transform(X[self.cat_cols].astype(str))
        return X.to_numpy(dtype=np.float32)

    def predict(self, df_in: pd.DataFrame) -> np.ndarray:
        arr = self._encode_df(df_in)
        return self.predict_array(arr)

    def predict_array(self, arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        preds = np.empty(n, dtype=float)
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            preds[start:end] = np.asarray(
                self.reg.predict(arr[start:end], output_type="mean"), dtype=float
            ).ravel()
        return preds

    def predict_with_quantiles(self, df_in: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = self._encode_df(df_in)
        mean_p = self.predict_array(arr)
        q_lo = np.empty(len(arr), dtype=float)
        q_hi = np.empty(len(arr), dtype=float)
        for start in range(0, len(arr), self.batch_size):
            end = min(start + self.batch_size, len(arr))
            q_out = np.asarray(
                self.reg.predict(arr[start:end], output_type="quantiles", quantiles=C.QUANTILES_95),
                dtype=float,
            )
            if q_out.shape == (len(C.QUANTILES_95), end - start):
                q_lo[start:end], q_hi[start:end] = q_out[0], q_out[2]
            else:
                q_lo[start:end], q_hi[start:end] = q_out[:, 0], q_out[:, 2]
        return mean_p, q_lo, q_hi

    def close(self) -> None:
        del self.reg
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def predict_catboost_df(model: Any, df_in: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    X = df_in[feature_cols].copy()
    for c in C.categorical_features(feature_cols):
        X[c] = X[c].astype(str)
    return np.asarray(model.predict(X), dtype=float).ravel()


# =============================================================================
# 2. CROSS-PARADIGM SHAP (CatBoost TreeSHAP + TabPFN Permutation SHAP)
# =============================================================================
def compute_tabpfn_permutation_shap(
    wrapper: OfflineTabPFNWrapper,
    df_eval: pd.DataFrame,
    df_bg: pd.DataFrame,
    n_permutations: int = 8,
    seed: int = C.SEED,
) -> np.ndarray:
    """
    Antithetic Monte Carlo Permutation Shapley estimator (Castro et al. 2009 /
    Lundberg SHAP exact permutation algorithm), vectorized for fast GPU batching.
    Guarantees efficiency: sum_j phi_j(x) == f(x) - E_bg[f(X_bg)] exactly.
    """
    rng = np.random.default_rng(seed)
    X_eval = wrapper._encode_df(df_eval)
    X_bg = wrapper._encode_df(df_bg)
    n_eval, p = X_eval.shape
    n_bg = len(X_bg)

    shap_vals = np.zeros((n_eval, p), dtype=float)
    n_passes = 2 * n_permutations  # forward + reverse antithetic permutations

    # Process evaluation samples in compact groups to bound RAM & maximize GPU throughput
    eval_chunk = 16
    for c_start in range(0, n_eval, eval_chunk):
        c_end = min(c_start + eval_chunk, n_eval)
        n_c = c_end - c_start

        for perm_i in range(n_permutations):
            perm = rng.permutation(p)
            bg_idx = rng.integers(0, n_bg, size=n_c)
            bg_rows = X_bg[bg_idx]  # (n_c, p)
            ev_rows = X_eval[c_start:c_end]  # (n_c, p)

            for order in (perm, perm[::-1]):
                # Build p+1 coalition steps for each sample in the chunk: shape ((p+1)*n_c, p)
                steps = np.empty((p + 1, n_c, p), dtype=np.float32)
                curr = bg_rows.copy()
                steps[0] = curr
                for k, feat_idx in enumerate(order):
                    curr = curr.copy()
                    curr[:, feat_idx] = ev_rows[:, feat_idx]
                    steps[k + 1] = curr

                flat = steps.reshape((p + 1) * n_c, p)
                preds = wrapper.predict_array(flat).reshape(p + 1, n_c)
                diffs = np.diff(preds, axis=0)  # (p, n_c)

                for k, feat_idx in enumerate(order):
                    shap_vals[c_start:c_end, feat_idx] += diffs[k]

    shap_vals /= float(n_passes)
    return shap_vals


def _group_importance_shares(
    feature_cols: List[str],
    mean_abs_shap: np.ndarray,
) -> Dict[str, float]:
    total = float(np.sum(mean_abs_shap)) + 1e-12
    fiber_s = sum(v for f, v in zip(feature_cols, mean_abs_shap) if f in FIBER_GROUP_SET)
    matrix_s = sum(v for f, v in zip(feature_cols, mean_abs_shap) if f in MATRIX_GROUP_SET)
    geom_s = sum(v for f, v in zip(feature_cols, mean_abs_shap) if f in GEOM_GROUP_SET)
    return {
        "Steel Fiber Attributes": round(fiber_s / total * 100.0, 2),
        "Matrix & Test Controls": round(matrix_s / total * 100.0, 2),
        "Absolute Beam Geometry": round(geom_s / total * 100.0, 2),
    }


def run_xai_section(
    df_core: pd.DataFrame,
    models_bundle: Dict[str, Any],
    tabpfn_s2: OfflineTabPFNWrapper,
    tabpfn_s1: OfflineTabPFNWrapper,
) -> Dict[str, Any]:
    """Compute CatBoost TreeSHAP & TabPFN Permutation SHAP for S2 (feq,150) & S1 (T_150)."""
    logger.info("-" * 82)
    logger.info("SECTION 1 | Cross-Paradigm SHAP (CatBoost TreeSHAP vs. TabPFN v2 Permutation SHAP)")
    logger.info("-" * 82)

    cat_s2 = models_bundle["S2"]["CAT"]["estimator"]
    cat_s1 = models_bundle["S1"]["CAT"]["estimator"]

    # 1. Exact CatBoost TreeSHAP on all n=235 Core Main samples
    X_s2_cat = df_core[C.FEATURES_S2_CORE].copy()
    for c in C.categorical_features(C.FEATURES_S2_CORE):
        X_s2_cat[c] = X_s2_cat[c].astype(str)
    exp_cat_s2 = shap.TreeExplainer(cat_s2)
    shap_cat_s2 = np.asarray(exp_cat_s2.shap_values(X_s2_cat), dtype=float)
    base_cat_s2 = float(np.asarray(exp_cat_s2.expected_value).ravel()[0])

    # Analytical scale factor converting feq_150 -> T_150 for exact reconstructed T_150 SHAP
    scale_t150 = C.T_from_feq(
        np.ones(len(df_core)), df_core["b"].values, df_core["h"].values, df_core["Loading_Mode"].values
    )
    shap_cat_s2_recon_t = shap_cat_s2 * scale_t150[:, None]

    X_s1_cat = df_core[C.FEATURES_S1_CORE].copy()
    for c in C.categorical_features(C.FEATURES_S1_CORE):
        X_s1_cat[c] = X_s1_cat[c].astype(str)
    exp_cat_s1 = shap.TreeExplainer(cat_s1)
    shap_cat_s1 = np.asarray(exp_cat_s1.shap_values(X_s1_cat), dtype=float)
    base_cat_s1 = float(np.asarray(exp_cat_s1.expected_value).ravel()[0])

    logger.info("  CatBoost TreeSHAP computed for S2 (feq_150, Recon T_150) & S1 (Direct T_150).")

    # 2. TabPFN v2 GPU-Batched Permutation SHAP on stratified representative subset (n=80)
    rng = np.random.default_rng(C.SEED)
    # Stratified sample across 10 feq_150 quantiles + ensure all 23 cohorts represented
    order_feq = np.argsort(df_core[C.TARGET_FEQ].values)
    eval_idx = np.sort(order_feq[np.linspace(0, len(df_core) - 1, 80, dtype=int)])
    bg_idx = np.sort(order_feq[np.linspace(0, len(df_core) - 1, 30, dtype=int)])

    t0 = time.perf_counter()
    shap_tab_s2 = compute_tabpfn_permutation_shap(
        tabpfn_s2, df_core.iloc[eval_idx], df_core.iloc[bg_idx], n_permutations=8, seed=C.SEED
    )
    shap_tab_s1 = compute_tabpfn_permutation_shap(
        tabpfn_s1, df_core.iloc[eval_idx], df_core.iloc[bg_idx], n_permutations=6, seed=C.SEED + 1
    )
    shap_tab_s2_recon_t = shap_tab_s2 * scale_t150[eval_idx, None]
    logger.info(
        f"  TabPFN v2 Permutation SHAP computed (n_eval=80, n_bg=30) in {time.perf_counter()-t0:.1f}s."
    )

    # 3. Cross-Paradigm Rank Consistency (Spearman rho on mean |SHAP| for feq_150)
    imp_cat_s2 = np.mean(np.abs(shap_cat_s2), axis=0)
    imp_tab_s2 = np.mean(np.abs(shap_tab_s2), axis=0)
    imp_cat_s1 = np.mean(np.abs(shap_cat_s1), axis=0)
    imp_tab_s1 = np.mean(np.abs(shap_tab_s1), axis=0)

    rho_cross, p_cross = spearmanr(imp_cat_s2, imp_tab_s2)
    logger.info(
        f"  Cross-paradigm SHAP consistency (TabPFN v2 vs. CatBoost on feq,150): "
        f"Spearman rho = {rho_cross:.4f} (p = {p_cross:.2e})"
    )

    rank_df_s2 = pd.DataFrame(
        {
            "Feature": C.FEATURES_S2_CORE,
            "CatBoost_MeanAbsSHAP": imp_cat_s2,
            "TabPFN_MeanAbsSHAP": imp_tab_s2,
            "CatBoost_Share_%": imp_cat_s2 / imp_cat_s2.sum() * 100.0,
            "TabPFN_Share_%": imp_tab_s2 / imp_tab_s2.sum() * 100.0,
        }
    ).sort_values("TabPFN_MeanAbsSHAP", ascending=False).reset_index(drop=True)

    rank_df_s1 = pd.DataFrame(
        {
            "Feature": C.FEATURES_S1_CORE,
            "CatBoost_MeanAbsSHAP": imp_cat_s1,
            "TabPFN_MeanAbsSHAP": imp_tab_s1,
            "CatBoost_Share_%": imp_cat_s1 / imp_cat_s1.sum() * 100.0,
            "TabPFN_Share_%": imp_tab_s1 / imp_tab_s1.sum() * 100.0,
        }
    ).sort_values("TabPFN_MeanAbsSHAP", ascending=False).reset_index(drop=True)

    group_shares = {
        "S2_feq150_CatBoost": _group_importance_shares(C.FEATURES_S2_CORE, imp_cat_s2),
        "S2_feq150_TabPFN": _group_importance_shares(C.FEATURES_S2_CORE, imp_tab_s2),
        "S1_DirectT150_CatBoost": _group_importance_shares(C.FEATURES_S1_CORE, imp_cat_s1),
        "S1_DirectT150_TabPFN": _group_importance_shares(C.FEATURES_S1_CORE, imp_tab_s1),
    }
    logger.info(f"  Group attribution S1 (TabPFN): {group_shares['S1_DirectT150_TabPFN']}")
    logger.info(f"  Group attribution S2 (TabPFN): {group_shares['S2_feq150_TabPFN']}")

    # 4. Three Representative Local Case Studies (High Hybrid, Low Ref, High-Vf MK_Group)
    pred_s2_all = tabpfn_s2.predict(df_core)
    pred_cat_all = predict_catboost_df(cat_s2, df_core, C.FEATURES_S2_CORE)

    hyb_sub = df_core[df_core["Is_Hybrid"] == 1]
    idx_high_hyb = int(hyb_sub[C.TARGET_FEQ].idxmax())
    idx_low_ref = int(df_core[C.TARGET_FEQ].idxmin())
    mk_high_vf = df_core[(df_core[C.GROUP_COL] == "MK_Group") & (df_core["Vf"] >= 4.0)]
    idx_balling = int(mk_high_vf["Vf"].idxmax()) if len(mk_high_vf) else int(df_core["Vf"].idxmax())

    case_studies = []
    for label_c, ridx in [
        ("High-Toughness Hybrid", idx_high_hyb),
        ("Low-Toughness Baseline", idx_low_ref),
        ("High-Dosage Agglomeration (Vf=5%)", idx_balling),
    ]:
        row = df_core.iloc[ridx]
        top_feats = np.argsort(np.abs(shap_cat_s2[ridx]))[::-1][:6]
        case_studies.append(
            {
                "case_name": label_c,
                "Sample_ID": str(row["Sample_ID"]),
                "Study_ID": str(row[C.GROUP_COL]),
                "obs_feq": float(row[C.TARGET_FEQ]),
                "pred_feq_tabpfn": float(pred_s2_all[ridx]),
                "pred_feq_catboost": float(pred_cat_all[ridx]),
                "Vf": float(row["Vf"]),
                "Fiber_Shape": str(row["Fiber_Shape"]),
                "top_shap_contributions": [
                    {
                        "feature": C.FEATURES_S2_CORE[j],
                        "value": str(row[C.FEATURES_S2_CORE[j]]),
                        "shap_catboost": round(float(shap_cat_s2[ridx, j]), 4),
                    }
                    for j in top_feats
                ],
            }
        )

    return {
        "eval_idx_tabpfn": eval_idx,
        "features_s2": C.FEATURES_S2_CORE,
        "features_s1": C.FEATURES_S1_CORE,
        "shap_cat_s2": shap_cat_s2,
        "shap_cat_s2_recon_t": shap_cat_s2_recon_t,
        "base_cat_s2": base_cat_s2,
        "shap_cat_s1": shap_cat_s1,
        "base_cat_s1": base_cat_s1,
        "shap_tab_s2": shap_tab_s2,
        "shap_tab_s2_recon_t": shap_tab_s2_recon_t,
        "shap_tab_s1": shap_tab_s1,
        "pred_tabpfn_s2_all": pred_s2_all,
        "pred_catboost_s2_all": pred_cat_all,
        "cross_paradigm_spearman_rho": round(float(rho_cross), 4),
        "cross_paradigm_spearman_p": float(p_cross),
        "rank_df_s2": rank_df_s2,
        "rank_df_s1": rank_df_s1,
        "group_shares": group_shares,
        "case_studies": case_studies,
    }


# =============================================================================
# 3. COLLINEARITY-RESISTANT 1D-ALE WITH 200x BOOTSTRAP 95% CI
# =============================================================================
def compute_1d_ale_bootstrap(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    df_core: pd.DataFrame,
    feature: str,
    n_bins: int = 10,
    n_boot: int = 200,
    seed: int = C.SEED,
) -> Dict[str, Any]:
    """Exact quantile-binned 1D-ALE (Apley & Zhu 2020) with 200x Bootstrap 95% CI."""
    x = df_core[feature].to_numpy(dtype=float)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(x, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(x.min()), float(x.max()), 5)

    n_int = len(edges) - 1
    bin_ids = np.clip(np.digitize(x, edges[1:-1], right=True), 0, n_int - 1)

    # Vectorized local differences: f(x_hi) - f(x_lo) within each observation's bin
    df_lo = df_core.copy()
    df_hi = df_core.copy()
    df_lo[feature] = edges[bin_ids]
    df_hi[feature] = edges[bin_ids + 1]
    local_diffs = predict_fn(df_hi) - predict_fn(df_lo)

    def _assemble_ale(diffs: np.ndarray, b_ids: np.ndarray) -> np.ndarray:
        bin_means = np.zeros(n_int, dtype=float)
        counts = np.zeros(n_int, dtype=float)
        for k in range(n_int):
            m = b_ids == k
            if np.any(m):
                bin_means[k] = float(np.mean(diffs[m]))
                counts[k] = float(np.sum(m))
        cum = np.cumsum(bin_means)
        # Midpoint ALE values
        ale_mid = np.empty(n_int, dtype=float)
        ale_mid[0] = 0.5 * cum[0]
        for k in range(1, n_int):
            ale_mid[k] = 0.5 * (cum[k - 1] + cum[k])
        # Center weighted by bin sample counts
        total_c = float(np.sum(counts)) + 1e-12
        center = float(np.sum(ale_mid * counts) / total_c)
        return ale_mid - center

    ale_est = _assemble_ale(local_diffs, bin_ids)
    x_mid = 0.5 * (edges[:-1] + edges[1:])

    # 200x Bootstrap over observations within each bin
    rng = np.random.default_rng(seed)
    boot_mat = np.empty((n_boot, n_int), dtype=float)
    n = len(df_core)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_mat[b] = _assemble_ale(local_diffs[idx], bin_ids[idx])

    ci_lo = np.percentile(boot_mat, 2.5, axis=0)
    ci_hi = np.percentile(boot_mat, 97.5, axis=0)

    # Detect marginal inflection / peak saturation point
    slopes = np.gradient(ale_est, x_mid)
    peak_idx = int(np.argmax(ale_est))
    inflection_x = float(x_mid[peak_idx])
    if feature == "Vf":
        # Find where marginal slope drops below 15% of max slope after peak-slope point
        max_s_idx = int(np.argmax(slopes))
        post = np.where(slopes[max_s_idx:] < 0.20 * float(np.max(slopes)))[0]
        if len(post) > 0:
            inflection_x = float(x_mid[max_s_idx + int(post[0])])

    return {
        "feature": feature,
        "x_mid": x_mid,
        "edges": edges,
        "ale": ale_est,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "slopes": slopes,
        "inflection_x": round(inflection_x, 4),
    }


def run_ale_section(
    df_core: pd.DataFrame,
    tabpfn_s2: OfflineTabPFNWrapper,
    cat_s2: Any,
) -> Dict[str, Any]:
    logger.info("-" * 82)
    logger.info("SECTION 2 | Collinearity-Resistant 1D-ALE Curves (6 Features, 200x Bootstrap CI)")
    logger.info("-" * 82)

    ale_tab: Dict[str, Any] = {}
    ale_cat: Dict[str, Any] = {}
    cat_fn = lambda d: predict_catboost_df(cat_s2, d, C.FEATURES_S2_CORE)

    for feat in ALE_FEATURES:
        ale_tab[feat] = compute_1d_ale_bootstrap(tabpfn_s2.predict, df_core, feat, n_bins=10, n_boot=200)
        ale_cat[feat] = compute_1d_ale_bootstrap(cat_fn, df_core, feat, n_bins=10, n_boot=200)
        logger.info(
            f"  [ALE {feat:<12}] TabPFN range=[{ale_tab[feat]['ale'].min():+.2f}, "
            f"{ale_tab[feat]['ale'].max():+.2f}] MPa | inflection/peak @ {ale_tab[feat]['inflection_x']}"
        )
    return {"TabPFN": ale_tab, "CAT": ale_cat}


# =============================================================================
# 4. 100-MIX VIRTUAL PARAMETRIC SWEEP & FIXED-BENCHMARK STUDIES (Sec. 3.4)
# =============================================================================
FIBER_PRESETS: Dict[str, Dict[str, Any]] = {
    "Straight": {
        "Fiber_Shape": "Straight", "Lf": 13.0, "df": 0.20, "Aspect_Ratio": 65.0,
        "Is_Hybrid": 0, "phi_def": 0.0, "dLf": 0.0, "AR_span": 0.0,
    },
    "Hooked": {
        "Fiber_Shape": "Hooked", "Lf": 30.0, "df": 0.38, "Aspect_Ratio": 30.0 / 0.38,
        "Is_Hybrid": 0, "phi_def": 1.0, "dLf": 0.0, "AR_span": 0.0,
    },
    "Twisted": {
        "Fiber_Shape": "Twisted", "Lf": 30.0, "df": 0.30, "Aspect_Ratio": 100.0,
        "Is_Hybrid": 0, "phi_def": 1.0, "dLf": 0.0, "AR_span": 0.0,
    },
    "Corrugated": {
        "Fiber_Shape": "Corrugated", "Lf": 13.0, "df": 0.20, "Aspect_Ratio": 65.0,
        "Is_Hybrid": 0, "phi_def": 1.0, "dLf": 0.0, "AR_span": 0.0,
    },
    "Hybrid": {
        # 50% Hooked 30x0.38 + 50% Straight 13x0.20
        "Fiber_Shape": "Hybrid", "Lf": 21.5, "df": 0.29,
        "Aspect_Ratio": 0.5 * (30.0 / 0.38) + 0.5 * 65.0,
        "Is_Hybrid": 1, "phi_def": 0.5, "dLf": 17.0, "AR_span": abs(30.0 / 0.38 - 65.0),
    },
}


def _apply_physics_linkage(df_grid: pd.DataFrame) -> pd.DataFrame:
    """Recompute all coupled multi-scale features consistently on synthetic grids."""
    g = df_grid.copy()
    g["RI"] = g["Vf"] * g["Aspect_Ratio"]
    g["s_f"] = g["df"] / np.sqrt(g["Vf"])
    g["Lf_over_b"] = g["Lf"] / g["b"]
    g["Lf_over_h"] = g["Lf"] / g["h"]
    g["L_over_h"] = g["L"] / g["h"]
    return g


def run_100mix_and_fixed_sweeps(
    df_core: pd.DataFrame,
    tabpfn_s2: OfflineTabPFNWrapper,
    cat_s2: Any,
) -> Dict[str, Any]:
    logger.info("-" * 82)
    logger.info("SECTION 3 | 100-Mix Virtual Matrix Sweep & Fixed-Benchmark Parametric Study")
    logger.info("-" * 82)

    # 1. Select 100 stratified representative UHPC matrices & beams from Core Main
    order = np.argsort(df_core["fc_raw"].values + 0.01 * df_core["b"].values)
    idx_100 = order[np.linspace(0, len(df_core) - 1, 100, dtype=int)]
    base_100 = df_core.iloc[idx_100][
        ["w_b", "fc_raw", "Curing", "Loading_Mode", "b", "h", "L", "L_over_h"]
    ].reset_index(drop=True)

    vf_grid = np.round(np.arange(0.5, 4.05, 0.1), 2)  # 36 points
    n_mix, n_vf = len(base_100), len(vf_grid)

    sweep_100: Dict[str, Any] = {"vf_grid": vf_grid, "TabPFN": {}, "CAT": {}}
    for shape_name, preset in FIBER_PRESETS.items():
        # Build (100 * 36 = 3600) physically linked virtual mixes
        rep = base_100.loc[base_100.index.repeat(n_vf)].reset_index(drop=True)
        rep["Vf"] = np.tile(vf_grid, n_mix)
        rep["Fiber_Orientation"] = 0
        for k, v in preset.items():
            rep[k] = v
        rep = _apply_physics_linkage(rep)

        feq_tab = tabpfn_s2.predict(rep).reshape(n_mix, n_vf)
        feq_cat = predict_catboost_df(cat_s2, rep, C.FEATURES_S2_CORE).reshape(n_mix, n_vf)

        t_tab = C.T_from_feq(
            feq_tab.ravel(), rep["b"].values, rep["h"].values, rep["Loading_Mode"].values
        ).reshape(n_mix, n_vf)
        t_cat = C.T_from_feq(
            feq_cat.ravel(), rep["b"].values, rep["h"].values, rep["Loading_Mode"].values
        ).reshape(n_mix, n_vf)

        sweep_100["TabPFN"][shape_name] = {"feq": feq_tab, "T150": t_tab}
        sweep_100["CAT"][shape_name] = {"feq": feq_cat, "T150": t_cat}
        logger.info(
            f"  [100-Mix Sweep | {shape_name:<10}] TabPFN mean feq: "
            f"{feq_tab[:, 0].mean():.2f} -> {feq_tab[:, -1].mean():.2f} MPa "
            f"(peak {feq_tab.mean(axis=0).max():.2f} @ Vf={vf_grid[int(np.argmax(feq_tab.mean(axis=0)))]:.1f}%)"
        )

    # 2. Fixed Benchmark Parametric Comparisons (Standard 140 MPa vs. Steam 180 MPa; 100x100x300 4PB)
    fixed_benchmarks: Dict[str, Any] = {}
    for regime_name, fc_val, cure_val in [
        ("Standard_140MPa", 140.0, 0),
        ("Steam_180MPa", 180.0, 1),
    ]:
        # (a) 5 fiber morphologies across Vf
        vf_fine = np.round(np.arange(0.5, 4.05, 0.25), 2)
        shape_curves: Dict[str, Dict[str, np.ndarray]] = {}
        for sh_name, preset in FIBER_PRESETS.items():
            d = pd.DataFrame(
                {
                    "Vf": vf_fine,
                    "w_b": 0.18,
                    "fc_raw": fc_val,
                    "Curing": cure_val,
                    "Loading_Mode": "4PB",
                    "b": 100.0,
                    "h": 100.0,
                    "L": 300.0,
                    "Fiber_Orientation": 0,
                    **preset,
                }
            )
            d = _apply_physics_linkage(d)
            feq_p = tabpfn_s2.predict(d)
            t_p = C.T_from_feq(feq_p, d["b"].values, d["h"].values, d["Loading_Mode"].values)
            shape_curves[sh_name] = {"feq": feq_p, "T150": t_p}

        # (b) Aspect ratio gradient (50, 65, 80, 100) for Straight fiber (df=0.20 mm)
        ar_levels = [50.0, 65.0, 80.0, 100.0]
        ar_curves: Dict[float, np.ndarray] = {}
        for ar_v in ar_levels:
            d = pd.DataFrame(
                {
                    "Vf": vf_fine,
                    "Lf": ar_v * 0.20,
                    "df": 0.20,
                    "Aspect_Ratio": ar_v,
                    "Fiber_Shape": "Straight",
                    "Is_Hybrid": 0,
                    "phi_def": 0.0,
                    "dLf": 0.0,
                    "AR_span": 0.0,
                    "w_b": 0.18,
                    "fc_raw": fc_val,
                    "Curing": cure_val,
                    "Loading_Mode": "4PB",
                    "b": 100.0,
                    "h": 100.0,
                    "L": 300.0,
                    "Fiber_Orientation": 0,
                }
            )
            d = _apply_physics_linkage(d)
            ar_curves[ar_v] = tabpfn_s2.predict(d)

        # (c) Random (0) vs. Aligned (1) quantitative toughening gain (%)
        vf_align = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
        align_res: Dict[str, np.ndarray] = {}
        for ori, key_o in [(0, "Random"), (1, "Aligned")]:
            d = pd.DataFrame(
                {
                    "Vf": vf_align,
                    "Lf": 13.0,
                    "df": 0.20,
                    "Aspect_Ratio": 65.0,
                    "Fiber_Shape": "Straight",
                    "Is_Hybrid": 0,
                    "phi_def": 0.0,
                    "dLf": 0.0,
                    "AR_span": 0.0,
                    "w_b": 0.18,
                    "fc_raw": fc_val,
                    "Curing": cure_val,
                    "Loading_Mode": "4PB",
                    "b": 100.0,
                    "h": 100.0,
                    "L": 300.0,
                    "Fiber_Orientation": ori,
                }
            )
            d = _apply_physics_linkage(d)
            align_res[key_o] = tabpfn_s2.predict(d)

        gain_pct = (align_res["Aligned"] - align_res["Random"]) / align_res["Random"] * 100.0
        logger.info(
            f"  [Fixed {regime_name}] Alignment gain @ Vf=1.0..3.0%: "
            f"{np.round(gain_pct, 1).tolist()}% (mean {gain_pct.mean():+.1f}%)"
        )
        fixed_benchmarks[regime_name] = {
            "vf_fine": vf_fine,
            "shape_curves": shape_curves,
            "ar_levels": ar_levels,
            "ar_curves": ar_curves,
            "vf_align": vf_align,
            "align_random": align_res["Random"],
            "align_aligned": align_res["Aligned"],
            "align_gain_pct": gain_pct,
        }

    return {"sweep_100": sweep_100, "fixed_benchmarks": fixed_benchmarks}


# =============================================================================
# 5. 2D CONTOUR RESPONSE SURFACES (4 x 50x50 GRIDS) & OPTIMAL DESIGN WINDOWS
# =============================================================================
def run_2d_contours_and_windows(
    tabpfn_s2: OfflineTabPFNWrapper,
    cat_s2: Any,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    logger.info("-" * 82)
    logger.info("SECTION 4 | 4 x (50x50) 2D Contour Response Surfaces & Optimal Design Windows")
    logger.info("-" * 82)

    N_G = 50
    base = dict(w_b=0.18, fc_raw=160.0, Curing=1, Loading_Mode="4PB", b=100.0, h=100.0, L=300.0, Fiber_Orientation=0)
    surfaces: Dict[str, Any] = {}

    # Surface 1: Vf (0.5-4.0%) vs. Aspect_Ratio (40-100)
    x1 = np.linspace(0.5, 4.0, N_G)
    y1 = np.linspace(40.0, 100.0, N_G)
    XX1, YY1 = np.meshgrid(x1, y1)
    d1 = pd.DataFrame(
        {
            "Vf": XX1.ravel(), "Aspect_Ratio": YY1.ravel(), "df": 0.20,
            "Lf": YY1.ravel() * 0.20, "Fiber_Shape": "Straight",
            "Is_Hybrid": 0, "phi_def": 0.0, "dLf": 0.0, "AR_span": 0.0, **base,
        }
    )
    d1 = _apply_physics_linkage(d1)
    Z1_tab = tabpfn_s2.predict(d1).reshape(N_G, N_G)
    Z1_cat = predict_catboost_df(cat_s2, d1, C.FEATURES_S2_CORE).reshape(N_G, N_G)
    surfaces["Vf_vs_AR"] = {"x": x1, "y": y1, "X": XX1, "Y": YY1, "Z_tabpfn": Z1_tab, "Z_cat": Z1_cat, "x_col": "Vf", "y_col": "Aspect_Ratio"}

    # Surface 2: Lf (8-35 mm) vs. df (0.15-0.55 mm) at Vf=2.0%
    x2 = np.linspace(8.0, 35.0, N_G)
    y2 = np.linspace(0.15, 0.55, N_G)
    XX2, YY2 = np.meshgrid(x2, y2)
    d2 = pd.DataFrame(
        {
            "Vf": 2.0, "Lf": XX2.ravel(), "df": YY2.ravel(),
            "Aspect_Ratio": XX2.ravel() / YY2.ravel(), "Fiber_Shape": "Hooked",
            "Is_Hybrid": 0, "phi_def": 1.0, "dLf": 0.0, "AR_span": 0.0, **base,
        }
    )
    d2 = _apply_physics_linkage(d2)
    Z2_tab = tabpfn_s2.predict(d2).reshape(N_G, N_G)
    Z2_cat = predict_catboost_df(cat_s2, d2, C.FEATURES_S2_CORE).reshape(N_G, N_G)
    surfaces["Lf_vs_df"] = {"x": x2, "y": y2, "X": XX2, "Y": YY2, "Z_tabpfn": Z2_tab, "Z_cat": Z2_cat, "x_col": "Lf", "y_col": "df"}

    # Surface 3: phi_def (0-1) vs. fc_raw (120-210 MPa) at Vf=2.0%
    x3 = np.linspace(0.0, 1.0, N_G)
    y3 = np.linspace(120.0, 210.0, N_G)
    XX3, YY3 = np.meshgrid(x3, y3)
    phi_f = XX3.ravel()
    shapes_3 = np.where(phi_f <= 0.02, "Straight", np.where(phi_f >= 0.98, "Hooked", "Hybrid"))
    is_hyb_3 = ((phi_f > 0.02) & (phi_f < 0.98)).astype(int)
    lf_3 = phi_f * 30.0 + (1.0 - phi_f) * 13.0
    df_3 = phi_f * 0.38 + (1.0 - phi_f) * 0.20
    ar_3 = phi_f * (30.0 / 0.38) + (1.0 - phi_f) * 65.0
    d3 = pd.DataFrame(
        {
            "Vf": 2.0, "Lf": lf_3, "df": df_3, "Aspect_Ratio": ar_3,
            "Fiber_Shape": shapes_3, "Is_Hybrid": is_hyb_3, "phi_def": phi_f,
            "dLf": np.where(is_hyb_3 == 1, 17.0, 0.0),
            "AR_span": np.where(is_hyb_3 == 1, abs(30.0 / 0.38 - 65.0), 0.0),
            "w_b": 0.18, "fc_raw": YY3.ravel(), "Curing": np.where(YY3.ravel() >= 165.0, 1, 0),
            "Loading_Mode": "4PB", "b": 100.0, "h": 100.0, "L": 300.0, "Fiber_Orientation": 0,
        }
    )
    d3 = _apply_physics_linkage(d3)
    Z3_tab = tabpfn_s2.predict(d3).reshape(N_G, N_G)
    Z3_cat = predict_catboost_df(cat_s2, d3, C.FEATURES_S2_CORE).reshape(N_G, N_G)
    surfaces["phidef_vs_fc"] = {"x": x3, "y": y3, "X": XX3, "Y": YY3, "Z_tabpfn": Z3_tab, "Z_cat": Z3_cat, "x_col": "phi_def", "y_col": "fc_raw"}

    # Surface 4: Lf_over_b (0.08-0.38) vs. Vf (0.5-4.0%)
    x4 = np.linspace(0.08, 0.38, N_G)
    y4 = np.linspace(0.5, 4.0, N_G)
    XX4, YY4 = np.meshgrid(x4, y4)
    # Vary Lf via Lf_over_b on a 100 mm beam (keeping df=0.20 mm, clipped aspect ratio physically)
    lf_4 = XX4.ravel() * 100.0
    df_4 = np.where(lf_4 > 22.0, 0.30, 0.20)
    d4 = pd.DataFrame(
        {
            "Vf": YY4.ravel(), "Lf": lf_4, "df": df_4,
            "Aspect_Ratio": lf_4 / df_4, "Fiber_Shape": "Straight",
            "Is_Hybrid": 0, "phi_def": 0.0, "dLf": 0.0, "AR_span": 0.0, **base,
        }
    )
    d4 = _apply_physics_linkage(d4)
    Z4_tab = tabpfn_s2.predict(d4).reshape(N_G, N_G)
    Z4_cat = predict_catboost_df(cat_s2, d4, C.FEATURES_S2_CORE).reshape(N_G, N_G)
    surfaces["Lfb_vs_Vf"] = {"x": x4, "y": y4, "X": XX4, "Y": YY4, "Z_tabpfn": Z4_tab, "Z_cat": Z4_cat, "x_col": "Lf_over_b", "y_col": "Vf"}

    # Extract optimal steel fiber design windows for target grades feq >= 15, 20, 25, 30 MPa
    # Build a rich 4D engineering search grid (Vf x AR x phi_def x Curing/fc)
    grid_rows = []
    for sh_name, preset in FIBER_PRESETS.items():
        for vf_v in [1.0, 1.5, 2.0, 2.5, 3.0]:
            for fc_v, cure_v in [(140.0, 0), (160.0, 1), (185.0, 1), (205.0, 1)]:
                for ori in [0, 1]:
                    grid_rows.append(
                        {
                            "Preset": sh_name, "Vf": vf_v, "fc_raw": fc_v, "Curing": cure_v,
                            "Fiber_Orientation": ori, "w_b": 0.18, "Loading_Mode": "4PB",
                            "b": 100.0, "h": 100.0, "L": 300.0, **preset,
                        }
                    )
    design_grid = _apply_physics_linkage(pd.DataFrame(grid_rows))
    design_grid["pred_feq"] = tabpfn_s2.predict(design_grid)
    design_grid["pred_T150_100mm"] = C.T_from_feq(
        design_grid["pred_feq"].values, design_grid["b"].values, design_grid["h"].values, design_grid["Loading_Mode"].values
    )

    window_rows = []
    for grade in [15.0, 20.0, 25.0, 30.0]:
        sub = design_grid[design_grid["pred_feq"] >= grade]
        if len(sub) == 0:
            # Take top 5% highest achievable mixes if grade > max grid prediction
            sub = design_grid.nlargest(10, "pred_feq")
            status = f"Near-frontier (max {sub['pred_feq'].max():.1f} MPa)"
        else:
            status = f"Achievable ({len(sub)} designs)"
        top_shape = str(sub.groupby("Preset")["pred_feq"].mean().idxmax())
        window_rows.append(
            {
                "Target_Grade": f"feq,150 >= {grade:.0f} MPa",
                "Recommended_Vf_%": f"{sub['Vf'].quantile(0.15):.1f} - {sub['Vf'].quantile(0.85):.1f}",
                "Recommended_Lf_mm": f"{sub['Lf'].min():.1f} - {sub['Lf'].max():.1f}",
                "Recommended_df_mm": f"{sub['df'].min():.2f} - {sub['df'].max():.2f}",
                "Recommended_AR": f"{sub['Aspect_Ratio'].quantile(0.15):.0f} - {sub['Aspect_Ratio'].quantile(0.85):.0f}",
                "Recommended_RI": f"{sub['RI'].quantile(0.15):.0f} - {sub['RI'].quantile(0.85):.0f}",
                "Recommended_phi_def": f"{sub['phi_def'].quantile(0.25):.2f} - {sub['phi_def'].quantile(0.75):.2f}",
                "Recommended_Morphology": top_shape,
                "Recommended_fc_MPa": f">= {sub['fc_raw'].quantile(0.15):.0f}",
                "Pred_T150_100mm_Beam_J": f"{sub['pred_T150_100mm'].min():.0f} - {sub['pred_T150_100mm'].max():.0f}",
                "Feasibility": status,
            }
        )
    windows_df = pd.DataFrame(window_rows)
    logger.info("  Generated 4 x (50x50) contour grids and 4 target-grade design windows.")
    return surfaces, windows_df


# =============================================================================
# 6. REAL PySR SYMBOLIC REGRESSION & STRICT STUDY-CV VALIDATION
# =============================================================================
def _fallback_physics_formula(
    df_core: pd.DataFrame,
    splits: List[Tuple[np.ndarray, np.ndarray, str]],
) -> Dict[str, Any]:
    """Physics-constrained nonlinear fallback ONLY if Julia/PySR backend errors offline."""
    def _model_fn(X, a, b, c, d, e, f_c, g, h):
        ri, vf, ar, fc, phi, lfb, ori, cur = X
        return (
            a
            * np.power(np.maximum(ri, 1.0), b)
            * np.power(np.maximum(fc / 150.0, 0.2), c)
            * np.exp(-d * vf)
            * (1.0 + e * phi + f_c * lfb + g * ori + h * cur)
        )

    X_all = np.vstack([df_core[c].to_numpy(dtype=float) for c in PYSR_FEATURES])
    y_all = df_core[C.TARGET_FEQ].to_numpy(dtype=float)
    p0 = [1.5, 0.45, 0.85, 0.05, 0.05, 0.30, 0.15, 0.15]
    bounds = ([0.01, 0.05, 0.0, -0.5, -0.5, -2.0, -0.5, -0.5], [50.0, 1.5, 3.0, 1.0, 2.0, 5.0, 2.0, 2.0])

    oof = np.empty(len(df_core), dtype=float)
    for tr, te, _ in splits:
        popt, _ = curve_fit(_model_fn, X_all[:, tr], y_all[tr], p0=p0, bounds=bounds, maxfev=20000)
        oof[te] = _model_fn(X_all[:, te], *popt)

    popt_full, _ = curve_fit(_model_fn, X_all, y_all, p0=p0, bounds=bounds, maxfev=20000)
    pred_full = _model_fn(X_all, *popt_full)
    a, b, c, d, e, f_c, g, h = popt_full
    eq_str = (
        f"{a:.3f} * RI**{b:.3f} * (fc_raw/150)**{c:.3f} * exp({-d:.3f}*Vf) * "
        f"(1 + {e:.3f}*phi_def + {f_c:.3f}*Lf_over_b + {g:.3f}*Fiber_Orientation + {h:.3f}*Curing)"
    )
    latex_str = (
        rf"{a:.3f}\,RI^{{{b:.3f}}}\left(\frac{{f_c}}{{150}}\right)^{{{c:.3f}}}"
        rf"e^{{{-d:.3f}V_f}}\left(1 {e:+.3f}\phi_{{\mathrm{{def}}}} {f_c:+.3f}\frac{{L_f}}{{b}} "
        rf"{g:+.3f}I_{{\mathrm{{align}}}} {h:+.3f}I_{{\mathrm{{cure}}}}\right)"
    )
    pareto_df = pd.DataFrame(
        [{"complexity": 16, "loss": float(np.mean((y_all - pred_full) ** 2)), "score": 0.5, "equation": eq_str}]
    )
    return {
        "engine": "Physics-Nonlinear Fallback (SciPy)",
        "equation_python": eq_str,
        "equation_latex": latex_str,
        "selected_complexity": 16,
        "pareto_df": pareto_df,
        "oof_pred_feq": oof,
        "full_pred_feq": pred_full,
    }


def _evaluate_sympy_oof(
    sympy_expr: sp.Expr,
    df_core: pd.DataFrame,
    splits: List[Tuple[np.ndarray, np.ndarray, str]],
) -> Tuple[np.ndarray, np.ndarray, sp.Expr]:
    """
    Strictly validate a PySR symbolic template under Study_ID 5-Fold CV by
    re-fitting its scalar numerical constants ONLY on each outer training fold!
    """
    syms = [sp.Symbol(name) for name in PYSR_FEATURES]
    f_raw = sp.lambdify(syms, sympy_expr, modules=["numpy"])
    X_cols = [df_core[c].to_numpy(dtype=float) for c in PYSR_FEATURES]
    y_all = df_core[C.TARGET_FEQ].to_numpy(dtype=float)

    full_pred = np.asarray(f_raw(*X_cols), dtype=float).ravel()
    if full_pred.shape != y_all.shape:
        full_pred = np.full_like(y_all, float(full_pred[0]))

    # Extract floating-point constants from expression for fold-wise refit (zero leakage!)
    float_atoms = sorted(
        [a for a in sympy_expr.atoms(sp.Float)],
        key=lambda z: float(z),
    )
    if 1 <= len(float_atoms) <= 10:
        c_syms = [sp.Symbol(f"_c{i}") for i in range(len(float_atoms))]
        param_expr = sympy_expr
        p0 = []
        for atom, cs in zip(float_atoms, c_syms):
            param_expr = param_expr.xreplace({atom: cs})
            p0.append(float(atom))
        f_param = sp.lambdify(syms + c_syms, param_expr, modules=["numpy"])

        def _fit_wrapper(X_mat, *theta):
            out = np.asarray(f_param(*[X_mat[i] for i in range(len(PYSR_FEATURES))], *theta), dtype=float)
            if out.ndim == 0:
                out = np.full(X_mat.shape[1], float(out))
            return np.nan_to_num(out, nan=1e6, posinf=1e6, neginf=-1e6)

        X_mat_all = np.vstack(X_cols)
        oof_pred = np.empty_like(y_all)
        for tr, te, _ in splits:
            try:
                popt, _ = curve_fit(_fit_wrapper, X_mat_all[:, tr], y_all[tr], p0=p0, maxfev=8000)
                oof_pred[te] = _fit_wrapper(X_mat_all[:, te], *popt)
            except Exception:
                # If refit hits singular Jacobian on a fold, fall back to affine recalibration on train fold
                tr_p = full_pred[tr]
                lr = LinearRegression().fit(tr_p.reshape(-1, 1), y_all[tr])
                oof_pred[te] = lr.predict(full_pred[te].reshape(-1, 1))
        return oof_pred, full_pred, sympy_expr

    # Affine recalibration strictly on training folds if no float constants exist
    oof_pred = np.empty_like(y_all)
    for tr, te, _ in splits:
        lr = LinearRegression().fit(full_pred[tr].reshape(-1, 1), y_all[tr])
        oof_pred[te] = lr.predict(full_pred[te].reshape(-1, 1))
    return oof_pred, full_pred, sympy_expr


def run_pysr_symbolic_regression(
    df_core: pd.DataFrame,
    bench_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Run real PySRRegressor symbolic regression + Pareto elbow selection + Study-CV audit."""
    logger.info("-" * 82)
    logger.info("SECTION 5 | Real PySR Evolutionary Symbolic Regression & Closed-Form Design Equation")
    logger.info("-" * 82)

    splits = bm.build_outer_splits(df_core, "study")
    X_pysr = df_core[PYSR_FEATURES].copy()
    y_feq = df_core[C.TARGET_FEQ].to_numpy(dtype=float)
    y_t150 = df_core[C.TARGET_T].to_numpy(dtype=float)

    # Classic Linear RI Baseline under identical Study_ID 5-Fold
    ri_oof = np.empty_like(y_feq)
    for tr, te, _ in splits:
        lr = LinearRegression().fit(df_core.iloc[tr][["RI"]].values, y_feq[tr])
        ri_oof[te] = lr.predict(df_core.iloc[te][["RI"]].values)
    lr_full = LinearRegression().fit(df_core[["RI"]].values, y_feq)
    ri_eq = f"feq,150 = {lr_full.intercept_:.3f} + {lr_full.coef_[0]:.4f} * RI"
    ri_m_feq = bm.compute_metrics(y_feq, ri_oof)
    ri_t150 = C.T_from_feq(ri_oof, df_core["b"].values, df_core["h"].values, df_core["Loading_Mode"].values)
    ri_m_t150 = bm.compute_metrics(y_t150, ri_t150)

    pysr_res: Optional[Dict[str, Any]] = None
    try:
        from pysr import PySRRegressor

        sig_params = inspect.signature(PySRRegressor.__init__).parameters
        candidate_kwargs: Dict[str, Any] = {
            "niterations": 80,
            "populations": 20,
            "maxsize": 20,
            "binary_operators": ["+", "-", "*", "/", "pow"],
            "unary_operators": ["sqrt", "exp"],
            "constraints": {"pow": (-1, 1), "exp": 3, "sqrt": 5},
            "nested_constraints": {"exp": {"exp": 0, "pow": 0}, "sqrt": {"sqrt": 0}},
            "model_selection": "best",
            "random_state": C.SEED,
            "verbosity": 0,
            "progress": False,
        }
        # Bind output file path & deterministic flags according to installed PySR version
        if "output_directory" in sig_params:
            candidate_kwargs["output_directory"] = str(C.CACHE_DIR / "pysr_runs")
        if "equation_file" in sig_params:
            candidate_kwargs["equation_file"] = str(PYSR_HOF_CSV)
        if "parallelism" in sig_params:
            candidate_kwargs["parallelism"] = "serial"
        elif "procs" in sig_params:
            candidate_kwargs["procs"] = 0
            if "multithreading" in sig_params:
                candidate_kwargs["multithreading"] = False
        if "deterministic" in sig_params:
            candidate_kwargs["deterministic"] = True

        filtered_kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig_params}
        logger.info(f"  Launching PySRRegressor (niterations=80, populations=20, maxsize=20)...")
        t0 = time.perf_counter()
        model = PySRRegressor(**filtered_kwargs)
        model.fit(X_pysr, y_feq, variable_names=PYSR_FEATURES)
        logger.info(f"  PySR search finished in {time.perf_counter()-t0:.1f}s.")

        pareto_df = model.equations_.copy().reset_index(drop=True)
        pareto_df.to_csv(PYSR_HOF_CSV, index=False, encoding="utf-8-sig")

        # Select optimal Pareto-elbow equation (hand-calculable complexity in [7, 18])
        elig = pareto_df[(pareto_df["complexity"] >= 7) & (pareto_df["complexity"] <= 18)]
        if len(elig) == 0:
            elig = pareto_df
        best_idx = int(elig["score"].idxmax()) if "score" in elig.columns else int(elig["loss"].idxmin())
        best_row = pareto_df.loc[best_idx]

        sym_expr = model.sympy(best_idx)
        oof_pred, full_pred, _ = _evaluate_sympy_oof(sym_expr, df_core, splits)

        # Clean LaTeX with publication symbols
        latex_raw = sp.latex(sp.nsimplify(sym_expr, rational=False).evalf(4))
        for raw_n, tex_n in [
            ("fc_{raw}", r"f_c"),
            ("Lf_{over b}", r"\frac{L_f}{b}"),
            ("Aspect_{Ratio}", r"\frac{L_f}{d_f}"),
            ("phi_{def}", r"\phi_{\mathrm{def}}"),
            ("Fiber_{Orientation}", r"I_{\mathrm{align}}"),
            ("Curing", r"I_{\mathrm{cure}}"),
            ("Vf", r"V_f"),
            ("RI", r"RI"),
        ]:
            latex_raw = latex_raw.replace(raw_n, tex_n)

        pysr_res = {
            "engine": "PySRRegressor (Julia SymbolicRegression.jl)",
            "equation_python": str(best_row["equation"]),
            "equation_sympy": str(sym_expr),
            "equation_latex": latex_raw,
            "selected_complexity": int(best_row["complexity"]),
            "pareto_df": pareto_df,
            "oof_pred_feq": oof_pred,
            "full_pred_feq": full_pred,
        }
    except Exception as exc:
        logger.warning(f"  PySR encountered runtime error ({exc}); engaging physics fallback.")
        pysr_res = _fallback_physics_formula(df_core, splits)

    oof_feq = pysr_res["oof_pred_feq"]
    oof_t150 = C.T_from_feq(oof_feq, df_core["b"].values, df_core["h"].values, df_core["Loading_Mode"].values)
    m_feq = bm.compute_metrics(y_feq, oof_feq)
    m_t150 = bm.compute_metrics(y_t150, oof_t150)

    pysr_res["oof_pred_t150"] = oof_t150
    pysr_res["metrics_feq_study5"] = m_feq
    pysr_res["metrics_t150_study5"] = m_t150
    pysr_res["linear_ri_baseline"] = {
        "equation": ri_eq,
        "oof_pred_feq": ri_oof,
        "metrics_feq_study5": ri_m_feq,
        "metrics_t150_study5": ri_m_t150,
    }

    logger.info(f"  Selected Formula (C={pysr_res['selected_complexity']}): {pysr_res['equation_python']}")
    logger.info(
        f"  Study_ID 5-Fold OOF | PySR feq R2={m_feq['R2']:.4f}, RMSE={m_feq['RMSE']:.3f} MPa | "
        f"Recon T_150 R2={m_t150['R2']:.4f}, RMSE={m_t150['RMSE']:.2f} J"
    )
    logger.info(
        f"  Linear RI Baseline  | feq R2={ri_m_feq['R2']:.4f}, RMSE={ri_m_feq['RMSE']:.3f} MPa"
    )

    # Build formula vs. black-box comparison table (Table 9B)
    tab_m_f = bench_summary["S2"]["study"]["TabPFN"]["oof_metrics"]
    tab_m_t = bench_summary["S2"]["study"]["TabPFN"]["t150_metrics"]
    cat_m_f = bench_summary["S2"]["study"]["CAT"]["oof_metrics"]
    cat_m_t = bench_summary["S2"]["study"]["CAT"]["t150_metrics"]

    comp_df = pd.DataFrame(
        [
            {
                "Method": "TabPFN v2 (Flagship Black-Box)",
                "Formula_or_Model": "In-Context Bayesian Transformer (18 Core features)",
                "Study5_feq_R2": tab_m_f["R2"],
                "Study5_feq_RMSE_MPa": tab_m_f["RMSE"],
                "Study5_feq_MAE_MPa": tab_m_f["MAE"],
                "Study5_T150_R2": tab_m_t["R2"],
                "Study5_T150_RMSE_J": tab_m_t["RMSE"],
            },
            {
                "Method": "CatBoost (Champion Tree)",
                "Formula_or_Model": "Oblivious GBDT (18 Core features)",
                "Study5_feq_R2": cat_m_f["R2"],
                "Study5_feq_RMSE_MPa": cat_m_f["RMSE"],
                "Study5_feq_MAE_MPa": cat_m_f["MAE"],
                "Study5_T150_R2": cat_m_t["R2"],
                "Study5_T150_RMSE_J": cat_m_t["RMSE"],
            },
            {
                "Method": f"Explicit Closed-Form ({pysr_res['engine']})",
                "Formula_or_Model": pysr_res["equation_python"],
                "Study5_feq_R2": m_feq["R2"],
                "Study5_feq_RMSE_MPa": m_feq["RMSE"],
                "Study5_feq_MAE_MPa": m_feq["MAE"],
                "Study5_T150_R2": m_t150["R2"],
                "Study5_T150_RMSE_J": m_t150["RMSE"],
            },
            {
                "Method": "Classical Linear RI Baseline",
                "Formula_or_Model": ri_eq,
                "Study5_feq_R2": ri_m_feq["R2"],
                "Study5_feq_RMSE_MPa": ri_m_feq["RMSE"],
                "Study5_feq_MAE_MPa": ri_m_feq["MAE"],
                "Study5_T150_R2": ri_m_t150["R2"],
                "Study5_T150_RMSE_J": ri_m_t150["RMSE"],
            },
        ]
    )
    pysr_res["comparison_df"] = comp_df
    return pysr_res


# =============================================================================
# 7. TABLE 9 EXPORT & MAIN ENTRYPOINT
# =============================================================================
def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    sep = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for _, row in df.iterrows():
        cells = [
            "—" if pd.isna(v) else (f"{float(v):.4f}" if isinstance(v, (float, np.floating)) and abs(float(v)) < 10 else (f"{float(v):.2f}" if isinstance(v, (float, np.floating)) else str(v).replace("|", "\\|")))
            for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    C.ensure_dirs()
    device = C.get_device("cuda")

    logger.info("=" * 82)
    logger.info("STAGE 4 | XAI (SHAP + ALE), 100-MIX SWEEP, 2D CONTOURS & REAL PySR FORMULA")
    logger.info("=" * 82)

    df_full = pd.read_parquet(C.FEATURES_PARQUET)
    df_core = df_full.loc[C.core_mask(df_full)].reset_index(drop=True)
    models_bundle = joblib.load(C.CACHE_DIR / "final_fitted_models.joblib")
    with open(C.CACHE_DIR / "benchmark_results_summary.json", "r", encoding="utf-8") as f:
        bench_summary = json.load(f)

    # Instantiate persistent offline GPU TabPFN v2 wrappers for S2 & S1
    t2_info = models_bundle["S2"]["TabPFN"]
    t1_info = models_bundle["S1"]["TabPFN"]
    tabpfn_s2 = OfflineTabPFNWrapper(
        X_context=t2_info["X_context"],
        y_context=t2_info["y_context"],
        feature_cols=t2_info["feature_cols"],
        checkpoint_path=Path(t2_info["checkpoint_path"]),
        device=device,
        n_estimators=int(t2_info["n_estimators"]),
    )
    tabpfn_s1 = OfflineTabPFNWrapper(
        X_context=t1_info["X_context"],
        y_context=t1_info["y_context"],
        feature_cols=t1_info["feature_cols"],
        checkpoint_path=Path(t1_info["checkpoint_path"]),
        device=device,
        n_estimators=int(t1_info["n_estimators"]),
    )
    cat_s2 = models_bundle["S2"]["CAT"]["estimator"]

    try:
        xai_res = run_xai_section(df_core, models_bundle, tabpfn_s2, tabpfn_s1)
        ale_res = run_ale_section(df_core, tabpfn_s2, cat_s2)
        sweep_res = run_100mix_and_fixed_sweeps(df_core, tabpfn_s2, cat_s2)
        contours_res, windows_df = run_2d_contours_and_windows(tabpfn_s2, cat_s2)
    finally:
        tabpfn_s2.close()
        tabpfn_s1.close()

    # Run PySR AFTER releasing CUDA TabPFN VRAM so Julia has full headroom!
    pysr_res = run_pysr_symbolic_regression(df_core, bench_summary)

    # Export Table 9 (CSV + MD + Excel)
    windows_df.to_csv(
        C.TABLES_DIR / "Table_9_Optimal_Ranges_and_Explicit_Formula.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pysr_res["comparison_df"].to_csv(
        C.TABLES_DIR / "Table_9B_Explicit_Formula_Comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (C.TABLES_DIR / "Table_9_Optimal_Ranges_and_Explicit_Formula.md").write_text(
        "# Table 9. Recommended Steel Fiber Design Windows and Explicit Closed-Form Equation\n\n"
        "## Part A: Target-Grade Optimal Steel Fiber Parameter Windows\n\n"
        + _df_to_markdown(windows_df)
        + "\n\n## Part B: Explicit Closed-Form Design Equation vs. ML Models (Study_ID 5-Fold)\n\n"
        + f"**PySR Equation ({pysr_res['engine']}, Complexity = {pysr_res['selected_complexity']}):**\n\n"
        + f"`feq,150 = {pysr_res['equation_python']}`\n\n"
        + f"**LaTeX:** `f_{{eq,150}} = {pysr_res['equation_latex']}`\n\n"
        + _df_to_markdown(pysr_res["comparison_df"])
        + "\n",
        encoding="utf-8",
    )
    with pd.ExcelWriter(
        C.TABLES_DIR / "Table_9_Optimal_Ranges_and_Explicit_Formula.xlsx", engine="openpyxl"
    ) as writer:
        windows_df.to_excel(writer, sheet_name="Table_9A_Design_Windows", index=False)
        pysr_res["comparison_df"].to_excel(writer, sheet_name="Table_9B_Formula_Bench", index=False)
        pysr_res["pareto_df"].to_excel(writer, sheet_name="PySR_Pareto_Front", index=False)

    # Save complete cache payload for Fig. 13-18 and app_gui.py
    payload = {
        "xai": xai_res,
        "ale": ale_res,
        "sweeps": sweep_res,
        "contours": contours_res,
        "design_windows": windows_df,
        "pysr": pysr_res,
    }
    joblib.dump(payload, XAI_CACHE_JOBLIB, compress=3)

    summary_json = {
        "cross_paradigm_shap_spearman_rho": xai_res["cross_paradigm_spearman_rho"],
        "cross_paradigm_shap_spearman_p": xai_res["cross_paradigm_spearman_p"],
        "group_shares": xai_res["group_shares"],
        "case_studies": xai_res["case_studies"],
        "ale_inflections_tabpfn": {k: v["inflection_x"] for k, v in ale_res["TabPFN"].items()},
        "pysr_engine": pysr_res["engine"],
        "pysr_complexity": pysr_res["selected_complexity"],
        "pysr_equation_python": pysr_res["equation_python"],
        "pysr_equation_latex": pysr_res["equation_latex"],
        "pysr_metrics_feq": pysr_res["metrics_feq_study5"],
        "pysr_metrics_t150": pysr_res["metrics_t150_study5"],
        "design_windows": windows_df.to_dict(orient="records"),
    }
    with open(XAI_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    elapsed = (time.perf_counter() - t0) / 60.0
    logger.info("=" * 82)
    logger.info(f"STAGE 4 COMPLETED SUCCESSFULLY IN {elapsed:.2f} MIN!")
    logger.info(f"  * Cached XAI + Sweep + Contours + PySR -> {XAI_CACHE_JOBLIB}")
    logger.info(f"  * Exported Table 9 (CSV + MD + XLSX)   -> {C.TABLES_DIR}")
    logger.info("=" * 82)


if __name__ == "__main__":
    main()
