# -*- coding: utf-8 -*-
"""
02_benchmark_modeling.py
========================
Stage 2: Core 7-Model Benchmark (GBDT / XGB / CAT / LGBM / ERT / DNN / TabPFN v2),
Nested Optuna HPO, Multi-Level Anti-Leakage Cross-Validation (Random / Report_ID /
Study_ID 5-Fold + 23-Group LOSO), and Mechanics-Decoupled Dual-Track Showdown
(Strategy I: direct T_150 vs. Strategy II: feq_150 -> analytical T_150).

Directly aligned with src/config.py (import config as C).

Strict Scientific & Engineering Guarantees
------------------------------------------
1. ZERO online downloads: TabPFN / TabICL load exclusively from local MODEL_DIR.
2. ZERO data leakage: every scaler, encoder, categorical vocabulary, Optuna inner
   GroupKFold tuning, and TabPFN in-context support set is fitted EXCLUSIVELY inside
   the outer training fold.
3. Per-block checkpoint caching in outputs/cache/_bench_ckpt_*.joblib for safe resume.
4. Full persistence of OOF predictions (incl. TabPFN native 95% quantiles), JSON
   metrics summary, and final Core-Main fitted models for downstream scripts 03-05
   and app_gui.py.
5. Automated export of publication Tables 4, 5, 6, 7 (+ Table S1 foundation audit).

Run
---
    python src/02_benchmark_modeling.py
"""
from __future__ import annotations

import gc
import importlib
import json
import logging
import os
import sys
import time
import warnings
from collections import Counter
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
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402
from tabpfn import TabPFNRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

C.enforce_offline()
C.set_global_seed(C.SEED)
torch.set_num_threads(min(4, os.cpu_count() or 4))
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("02_benchmark_modeling")


# =============================================================================
# 1. BENCHMARK SETTINGS
# =============================================================================
USE_BLOCK_CACHE: bool = True

# Nested Optuna budgets (strictly inside each outer training fold)
OPTUNA_TRIALS_5FOLD: Dict[str, int] = {
    "GBDT": 30,
    "XGB": 30,
    "CAT": 25,
    "LGBM": 30,
    "ERT": 30,
    "DNN": 25,
}
OPTUNA_TRIALS_LOSO: Dict[str, int] = {
    "GBDT": 12,
    "XGB": 12,
    "CAT": 10,
    "LGBM": 12,
    "ERT": 12,
    "DNN": 10,
}

# Cache artifact paths
OOF_CACHE_PARQUET: Path = C.CACHE_DIR / "benchmark_oof_predictions.parquet"
OOF_CACHE_CSV: Path = C.CACHE_DIR / "benchmark_oof_predictions.csv"
BENCHMARK_SUMMARY_JSON: Path = C.CACHE_DIR / "benchmark_results_summary.json"
FINAL_MODELS_JOBLIB: Path = C.CACHE_DIR / "final_fitted_models.joblib"


# =============================================================================
# 2. METRICS & HELPERS
# =============================================================================
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute R2, MSE, RMSE, MAE, and MAPE (%)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    mape = float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-8))) * 100.0)
    return {
        "R2": round(r2, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE": round(mape, 2),
    }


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


def _aggregate_consensus_params(param_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Median (numeric) / mode (categorical) consensus hyperparameters across folds."""
    if not param_list:
        return {}
    out: Dict[str, Any] = {}
    for k in param_list[0].keys():
        vals = [p[k] for p in param_list if k in p]
        if all(isinstance(v, bool) for v in vals):
            out[k] = Counter(vals).most_common(1)[0][0]
        elif all(isinstance(v, (int, np.integer)) for v in vals):
            out[k] = int(round(float(np.median(vals))))
        elif all(isinstance(v, (float, np.floating, int, np.integer)) for v in vals):
            out[k] = round(float(np.median(vals)), 6)
        else:
            out[k] = Counter(vals).most_common(1)[0][0]
    return out


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 3. PYTORCH TABULAR MLP (M6: DNN WITH DROPOUT + L2 + EARLY STOPPING)
# =============================================================================
class TabularMLPRegressor(BaseEstimator, RegressorMixin):
    """
    Deterministic PyTorch Tabular MLP (Blueprint Table 5-1):
    StandardScaler (features + target) + LayerNorm + SiLU + Dropout + AdamW L2 + EarlyStopping.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        max_epochs: int = 260,
        patience: int = 22,
        batch_size: int = 32,
        random_state: int = C.SEED,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.random_state = random_state

    def _build_net(self, in_dim: int) -> nn.Module:
        layers: List[nn.Module] = []
        curr = in_dim
        for _ in range(self.n_layers):
            layers.append(nn.Linear(curr, self.hidden_dim))
            layers.append(nn.LayerNorm(self.hidden_dim))
            layers.append(nn.SiLU())
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            curr = self.hidden_dim
        layers.append(nn.Linear(curr, 1))
        return nn.Sequential(*layers)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularMLPRegressor":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        self.y_scaler_ = StandardScaler()
        y_scaled = self.y_scaler_.fit_transform(y_arr).astype(np.float32)

        n = len(X_arr)
        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(n)
        n_val = max(12, int(round(0.15 * n)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        X_tr_t = torch.from_numpy(X_arr[tr_idx])
        y_tr_t = torch.from_numpy(y_scaled[tr_idx])
        X_va_t = torch.from_numpy(X_arr[val_idx])
        y_va_t = torch.from_numpy(y_scaled[val_idx])

        self.in_dim_ = X_arr.shape[1]
        net = self._build_net(self.in_dim_)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        wait = 0
        n_tr = len(tr_idx)

        for _ in range(self.max_epochs):
            net.train()
            batch_perm = torch.randperm(n_tr)
            for start in range(0, n_tr, self.batch_size):
                idx = batch_perm[start : start + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(net(X_tr_t[idx]), y_tr_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()

            net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(net(X_va_t), y_va_t).item())

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        self.net_.eval()
        with torch.no_grad():
            pred_scaled = self.net_(torch.from_numpy(X_arr)).cpu().numpy()
        return self.y_scaler_.inverse_transform(pred_scaled).ravel()


# =============================================================================
# 4. ZERO-LEAKAGE PREPROCESSORS, MODEL FACTORIES & OPTUNA SPACES
# =============================================================================
def _prepare_cat_df(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit categorical vocabulary strictly on X_train for XGBoost / LightGBM (Pandas 3+ safe)."""
    X_tr = X_train.copy()
    X_ev = X_eval.copy()
    for c in cat_cols:
        cats = sorted(X_tr[c].astype(str).unique().tolist())
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats, ordered=False)
        X_ev[c] = pd.Categorical(X_ev[c].astype(str), categories=cats, ordered=False)
    return X_tr, X_ev


def _prepare_foundation_arrays(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, List[int], OrdinalEncoder]:
    """Fit OrdinalEncoder strictly on X_train for TabPFN / TabICL categorical columns."""
    cat_cols = C.categorical_features(feature_cols)
    X_tr = X_train[feature_cols].copy()
    X_ev = X_eval[feature_cols].copy()
    cat_indices = [feature_cols.index(c) for c in cat_cols]

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols].astype(str))
        X_ev[cat_cols] = enc.transform(X_ev[cat_cols].astype(str))
    return (
        X_tr.to_numpy(dtype=np.float32),
        X_ev.to_numpy(dtype=np.float32),
        cat_indices,
        enc,
    )


def _suggest_params(model_key: str, trial: optuna.Trial) -> Dict[str, Any]:
    """Small-sample-disciplined Optuna search spaces (matching config.py MODEL_ORDER keys)."""
    if model_key == "GBDT":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.18, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 12),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
    if model_key == "XGB":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.18, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
    if model_key == "CAT":
        return {
            "iterations": trial.suggest_int("iterations", 150, 700),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        }
    if model_key == "LGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.18, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 6, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 25),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
    if model_key == "ERT":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_categorical("max_depth", [6, 10, 15, None]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", [0.6, 0.8, 1.0, "sqrt"]),
        }
    if model_key == "DNN":
        return {
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 96, 128]),
            "n_layers": trial.suggest_int("n_layers", 2, 3),
            "dropout": trial.suggest_float("dropout", 0.05, 0.35),
            "lr": trial.suggest_float("lr", 8e-4, 8e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-4, 3e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        }
    raise ValueError(f"Unknown classical model key: {model_key}")


def fit_predict_classical(
    model_key: str,
    params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    feature_cols: List[str],
    seed: int = C.SEED,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Fit one classical model strictly on X_train and predict on X_train & X_test."""
    num_cols = C.numeric_features(feature_cols)
    cat_cols = C.categorical_features(feature_cols)

    if model_key == "CAT":
        X_tr = X_train[feature_cols].copy()
        X_te = X_test[feature_cols].copy()
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(str)
            X_te[c] = X_te[c].astype(str)
        model = CatBoostRegressor(
            **params,
            loss_function="RMSE",
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        model.fit(X_tr, y_train, cat_features=cat_cols)
        return model.predict(X_tr).ravel(), model.predict(X_te).ravel(), model

    if model_key == "XGB":
        X_tr, X_te = _prepare_cat_df(X_train[feature_cols], X_test[feature_cols], cat_cols)
        model = XGBRegressor(
            **params,
            objective="reg:squarederror",
            tree_method="hist",
            device="cpu",
            enable_categorical=True,
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_tr, y_train)
        bundle = {"model": model, "cat_dtypes": {c: X_tr[c].dtype for c in cat_cols}}
        return model.predict(X_tr).ravel(), model.predict(X_te).ravel(), bundle

    if model_key == "LGBM":
        X_tr, X_te = _prepare_cat_df(X_train[feature_cols], X_test[feature_cols], cat_cols)
        model = LGBMRegressor(
            **params,
            objective="regression",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_train)
        bundle = {"model": model, "cat_dtypes": {c: X_tr[c].dtype for c in cat_cols}}
        return model.predict(X_tr).ravel(), model.predict(X_te).ravel(), bundle

    if model_key in ("GBDT", "ERT"):
        pre = ColumnTransformer(
            transformers=[
                ("num", "passthrough", num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        est = (
            GradientBoostingRegressor(**params, random_state=seed)
            if model_key == "GBDT"
            else ExtraTreesRegressor(**params, random_state=seed, n_jobs=-1)
        )
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train[feature_cols], y_train)
        return (
            pipe.predict(X_train[feature_cols]).ravel(),
            pipe.predict(X_test[feature_cols]).ravel(),
            pipe,
        )

    if model_key == "DNN":
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        est = TabularMLPRegressor(**params, random_state=seed)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train[feature_cols], y_train)
        return (
            pipe.predict(X_train[feature_cols]).ravel(),
            pipe.predict(X_test[feature_cols]).ravel(),
            pipe,
        )

    raise ValueError(f"Unsupported classical model key: {model_key}")


def fit_predict_tabpfn_offline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    feature_cols: List[str],
    checkpoint_path: Path,
    device: str,
    n_estimators: int = C.TABPFN_N_ESTIMATORS,
    return_quantiles: bool = True,
    seed: int = C.SEED,
) -> Dict[str, Any]:
    """
    Strictly offline TabPFNRegressor fit/predict using verified tabpfn 9.2.0 API.
    Uses X_train exclusively as in-context support set.
    """
    ckpt = C.check_local_weight(checkpoint_path)
    X_tr_arr, X_te_arr, cat_indices, _ = _prepare_foundation_arrays(
        X_train, X_test, feature_cols
    )

    reg = TabPFNRegressor(
        model_path=str(ckpt),
        device=device,
        n_estimators=n_estimators,
        categorical_features_indices=cat_indices,
        ignore_pretraining_limits=True,
        random_state=seed,
        show_progress_bar=False,
    )
    reg.fit(X_tr_arr, np.asarray(y_train, dtype=np.float32))
    pred_test = np.asarray(reg.predict(X_te_arr, output_type="mean"), dtype=float).ravel()
    pred_train = np.asarray(reg.predict(X_tr_arr, output_type="mean"), dtype=float).ravel()

    q_dict: Dict[str, Optional[np.ndarray]] = {"q025": None, "q500": None, "q975": None}
    if return_quantiles:
        try:
            q_out = reg.predict(
                X_te_arr, output_type="quantiles", quantiles=C.QUANTILES_95
            )
            q_arr = np.asarray(q_out, dtype=float)
            if q_arr.shape == (len(C.QUANTILES_95), len(X_te_arr)):
                q_dict["q025"], q_dict["q500"], q_dict["q975"] = q_arr[0], q_arr[1], q_arr[2]
            elif q_arr.shape == (len(X_te_arr), len(C.QUANTILES_95)):
                q_dict["q025"], q_dict["q500"], q_dict["q975"] = (
                    q_arr[:, 0],
                    q_arr[:, 1],
                    q_arr[:, 2],
                )
        except Exception as exc:
            logger.warning(f"TabPFN quantile prediction warning: {exc}")

    del reg
    _free_cuda()

    return {
        "pred_train": pred_train,
        "pred_test": pred_test,
        **q_dict,
    }


def tune_classical_nested(
    model_key: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: Optional[np.ndarray],
    feature_cols: List[str],
    n_trials: int,
    seed: int,
) -> Dict[str, Any]:
    """Strictly leak-free inner Optuna HPO inside the outer training fold."""
    if groups_train is not None:
        n_inner = min(C.N_INNER_FOLDS, len(np.unique(groups_train)))
        inner_splits = list(GroupKFold(n_splits=n_inner).split(X_train, y_train, groups_train))
    else:
        inner_splits = list(
            KFold(n_splits=C.N_INNER_FOLDS, shuffle=True, random_state=seed).split(X_train, y_train)
        )

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(model_key, trial)
        rmses: List[float] = []
        for in_tr, in_va in inner_splits:
            _, va_pred, _ = fit_predict_classical(
                model_key=model_key,
                params=params,
                X_train=X_train.iloc[in_tr],
                y_train=y_train[in_tr],
                X_test=X_train.iloc[in_va],
                feature_cols=feature_cols,
                seed=seed,
            )
            rmses.append(float(np.sqrt(mean_squared_error(y_train[in_va], va_pred))))
        return float(np.mean(rmses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


# =============================================================================
# 5. OUTER CV RUNNER (random / report / study / loso)
# =============================================================================
def build_outer_splits(
    df: pd.DataFrame,
    cv_scheme: str,
) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """Build deterministic outer splits matching config.py CV_LABELS keys."""
    y_dummy = df[C.TARGET_FEQ].values
    if cv_scheme == "random":
        kf = KFold(n_splits=C.N_OUTER_FOLDS, shuffle=True, random_state=C.SEED)
        return [(tr, te, f"Fold_{i+1}") for i, (tr, te) in enumerate(kf.split(df, y_dummy))]

    if cv_scheme == "report":
        gkf = GroupKFold(n_splits=C.N_OUTER_FOLDS)
        return [
            (tr, te, f"Fold_{i+1}")
            for i, (tr, te) in enumerate(gkf.split(df, y_dummy, df["Report_ID"].values))
        ]

    if cv_scheme == "study":
        gkf = GroupKFold(n_splits=C.N_OUTER_FOLDS)
        return [
            (tr, te, f"Fold_{i+1}")
            for i, (tr, te) in enumerate(gkf.split(df, y_dummy, df[C.GROUP_COL].values))
        ]

    if cv_scheme == "loso":
        logo = LeaveOneGroupOut()
        splits = []
        for tr, te in logo.split(df, y_dummy, df[C.GROUP_COL].values):
            held = str(df.iloc[te][C.GROUP_COL].iloc[0])
            splits.append((tr, te, held))
        return splits

    raise ValueError(f"Unknown cv_scheme: {cv_scheme}")


def run_cv_block(
    df: pd.DataFrame,
    strategy: str,
    cv_scheme: str,
    device: str,
) -> Dict[str, Any]:
    """
    Run full zero-leakage nested-CV benchmark for one (strategy, cv_scheme) pair.
    - strategy == 'S2': target = feq_150 (FEATURES_S2_CORE) -> analytical T_150.
    - strategy == 'S1': target = T_150 directly (FEATURES_S1_CORE).
    """
    block_ckpt = C.CACHE_DIR / f"_bench_ckpt_{strategy}_{cv_scheme}.joblib"
    if USE_BLOCK_CACHE and block_ckpt.exists():
        logger.info(f"[CACHE HIT] Loaded {strategy} | {cv_scheme} from {block_ckpt.name}")
        return joblib.load(block_ckpt)

    is_s2 = strategy == "S2"
    feature_cols = C.FEATURES_S2_CORE if is_s2 else C.FEATURES_S1_CORE
    target_col = C.STRATEGY_TARGET[strategy]
    y_all = df[target_col].to_numpy(dtype=float)
    y_t150_true = df[C.TARGET_T].to_numpy(dtype=float)

    splits = build_outer_splits(df, cv_scheme)
    is_loso = cv_scheme == "loso"
    group_col_inner = (
        C.GROUP_COL
        if cv_scheme in ("study", "loso")
        else ("Report_ID" if cv_scheme == "report" else None)
    )
    trial_map = OPTUNA_TRIALS_LOSO if is_loso else OPTUNA_TRIALS_5FOLD

    logger.info("-" * 86)
    logger.info(
        f"RUNNING | {strategy:<2} ({C.STRATEGY_LABELS[strategy]}) | "
        f"CV={cv_scheme:<6} | target={target_col:<7} | p={len(feature_cols)} | folds={len(splits)}"
    )
    logger.info("-" * 86)

    results: Dict[str, Any] = {}

    for m_key in C.MODEL_ORDER:
        t0 = time.perf_counter()
        oof_pred = np.full(len(df), np.nan, dtype=float)
        oof_q025 = np.full(len(df), np.nan, dtype=float)
        oof_q500 = np.full(len(df), np.nan, dtype=float)
        oof_q975 = np.full(len(df), np.nan, dtype=float)
        train_metrics_folds: List[Dict[str, float]] = []
        test_metrics_folds: List[Dict[str, float]] = []
        test_t150_folds: List[Dict[str, float]] = []
        fold_params: List[Dict[str, Any]] = []

        for fold_idx, (tr_idx, te_idx, fold_label) in enumerate(splits):
            # Strict zero-leakage assertion
            if group_col_inner is not None:
                overlap = set(df.iloc[tr_idx][group_col_inner]) & set(
                    df.iloc[te_idx][group_col_inner]
                )
                assert len(overlap) == 0, f"LEAKAGE DETECTED in {cv_scheme}/{fold_label}: {overlap}"

            X_tr = df.iloc[tr_idx][feature_cols]
            y_tr = y_all[tr_idx]
            X_te = df.iloc[te_idx][feature_cols]
            y_te = y_all[te_idx]
            fold_seed = C.SEED + fold_idx * 17

            if m_key == "TabPFN":
                out = fit_predict_tabpfn_offline(
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    feature_cols=feature_cols,
                    checkpoint_path=C.TABPFN_FLAGSHIP_WEIGHT,
                    device=device,
                    n_estimators=C.TABPFN_N_ESTIMATORS,
                    return_quantiles=True,
                    seed=fold_seed,
                )
                pred_tr = out["pred_train"]
                pred_te = out["pred_test"]
                if out["q025"] is not None:
                    oof_q025[te_idx] = out["q025"]
                    oof_q500[te_idx] = out["q500"]
                    oof_q975[te_idx] = out["q975"]
                fold_params.append(
                    {
                        "checkpoint": C.TABPFN_FLAGSHIP_WEIGHT.name,
                        "n_estimators": C.TABPFN_N_ESTIMATORS,
                        "tuning": "Zero dataset-level HPO (In-Context Bayesian Inference)",
                    }
                )
            else:
                groups_tr = (
                    df.iloc[tr_idx][group_col_inner].values
                    if group_col_inner is not None
                    else None
                )
                best_p = tune_classical_nested(
                    model_key=m_key,
                    X_train=X_tr,
                    y_train=y_tr,
                    groups_train=groups_tr,
                    feature_cols=feature_cols,
                    n_trials=trial_map[m_key],
                    seed=fold_seed,
                )
                pred_tr, pred_te, _ = fit_predict_classical(
                    model_key=m_key,
                    params=best_p,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    feature_cols=feature_cols,
                    seed=fold_seed,
                )
                fold_params.append(best_p)

            oof_pred[te_idx] = pred_te
            train_metrics_folds.append(compute_metrics(y_tr, pred_tr))

            if len(te_idx) >= 2:
                fm = compute_metrics(y_te, pred_te)
                fm["fold"] = fold_label
                fm["n_test"] = int(len(te_idx))
                test_metrics_folds.append(fm)

                if is_s2:
                    t150_te_pred = C.T_from_feq(
                        pred_te,
                        df.iloc[te_idx]["b"].values,
                        df.iloc[te_idx]["h"].values,
                        df.iloc[te_idx]["Loading_Mode"].values,
                    )
                    ft = compute_metrics(y_t150_true[te_idx], t150_te_pred)
                    ft["fold"] = fold_label
                    ft["n_test"] = int(len(te_idx))
                    test_t150_folds.append(ft)

        assert not np.isnan(oof_pred).any(), f"NaN OOF prediction detected for {m_key}!"
        oof_metrics = compute_metrics(y_all, oof_pred)
        train_mean = {
            k: round(float(np.mean([f[k] for f in train_metrics_folds])), 4)
            for k in ("R2", "MSE", "RMSE", "MAE", "MAPE")
        }

        if is_s2:
            oof_t150 = C.T_from_feq(
                oof_pred, df["b"].values, df["h"].values, df["Loading_Mode"].values
            )
            t150_metrics = compute_metrics(y_t150_true, oof_t150)
        else:
            oof_t150 = oof_pred.copy()
            t150_metrics = oof_metrics

        elapsed = time.perf_counter() - t0
        extra = (
            f" | Recon T_150 R2={t150_metrics['R2']:.4f}, RMSE={t150_metrics['RMSE']:.2f} J"
            if is_s2
            else ""
        )
        logger.info(
            f"  [{C.MODEL_LABELS[m_key]:<9}] ({elapsed:5.1f}s) | "
            f"Train R2={train_mean['R2']:.4f} | "
            f"OOF {target_col:<7} R2={oof_metrics['R2']:.4f}, "
            f"RMSE={oof_metrics['RMSE']:.3f}, MAE={oof_metrics['MAE']:.3f}, "
            f"MAPE={oof_metrics['MAPE']:.1f}%{extra}"
        )

        results[m_key] = {
            "oof_pred": oof_pred,
            "oof_t150": oof_t150,
            "oof_q025": oof_q025 if m_key == "TabPFN" else None,
            "oof_q500": oof_q500 if m_key == "TabPFN" else None,
            "oof_q975": oof_q975 if m_key == "TabPFN" else None,
            "train_metrics_mean": train_mean,
            "oof_metrics": oof_metrics,
            "t150_metrics": t150_metrics,
            "per_fold_metrics": test_metrics_folds,
            "per_fold_t150_metrics": test_t150_folds if is_s2 else test_metrics_folds,
            "fold_params": fold_params,
            "consensus_params": (
                fold_params[0]
                if m_key == "TabPFN"
                else _aggregate_consensus_params(fold_params)
            ),
            "elapsed_sec": round(elapsed, 2),
        }

    joblib.dump(results, block_ckpt, compress=3)
    return results


# =============================================================================
# 6. BONUS OFFLINE FOUNDATION-MODEL VERSION COMPARISON (Table S1)
# =============================================================================
def run_bonus_foundation_comparison(df: pd.DataFrame, device: str) -> pd.DataFrame:
    """Compare all 5 verified offline foundation weights under Study_ID 5-Fold."""
    logger.info("-" * 86)
    logger.info("BONUS AUDIT | Offline Tabular Foundation Models (Study_ID 5-Fold, feq,150)")
    logger.info("-" * 86)

    splits = build_outer_splits(df, "study")
    y_feq = df[C.TARGET_FEQ].to_numpy(dtype=float)
    y_t150 = df[C.TARGET_T].to_numpy(dtype=float)
    rows: List[Dict[str, Any]] = []

    candidates: List[Tuple[str, str, Path]] = [
        (f"TabPFN {ver}", "tabpfn", path) for ver, path in C.TABPFN_WEIGHTS.items()
    ] + [
        (f"TabICL {ver}", "tabicl", path) for ver, path in C.TABICL_WEIGHTS.items()
    ]

    for label, family, ckpt in candidates:
        if not ckpt.is_file():
            continue
        t0 = time.perf_counter()
        oof = np.full(len(df), np.nan, dtype=float)
        try:
            for fold_idx, (tr_idx, te_idx, _) in enumerate(splits):
                X_tr = df.iloc[tr_idx][C.FEATURES_S2_CORE]
                X_te = df.iloc[te_idx][C.FEATURES_S2_CORE]
                y_tr = y_feq[tr_idx]

                if family == "tabpfn":
                    out = fit_predict_tabpfn_offline(
                        X_train=X_tr,
                        y_train=y_tr,
                        X_test=X_te,
                        feature_cols=C.FEATURES_S2_CORE,
                        checkpoint_path=ckpt,
                        device=device,
                        n_estimators=C.TABPFN_N_ESTIMATORS,
                        return_quantiles=False,
                        seed=C.SEED + fold_idx * 17,
                    )
                    oof[te_idx] = out["pred_test"]
                else:
                    from tabicl import TabICLRegressor

                    X_tr_arr, X_te_arr, _, _ = _prepare_foundation_arrays(
                        X_tr, X_te, C.FEATURES_S2_CORE
                    )
                    reg = TabICLRegressor(
                        n_estimators=C.TABICL_N_ESTIMATORS,
                        model_path=str(ckpt),
                        allow_auto_download=False,
                        device=device,
                        random_state=C.SEED + fold_idx * 17,
                        verbose=False,
                    )
                    reg.fit(X_tr_arr, y_tr)
                    oof[te_idx] = np.asarray(reg.predict(X_te_arr), dtype=float).ravel()
                    del reg
                    _free_cuda()

            m_feq = compute_metrics(y_feq, oof)
            t150_rec = C.T_from_feq(
                oof, df["b"].values, df["h"].values, df["Loading_Mode"].values
            )
            m_t150 = compute_metrics(y_t150, t150_rec)
            elapsed = round(time.perf_counter() - t0, 2)
            logger.info(
                f"  [{label:<11}] ({elapsed:4.1f}s) | "
                f"feq_150 R2={m_feq['R2']:.4f}, RMSE={m_feq['RMSE']:.3f} MPa | "
                f"Recon T_150 R2={m_t150['R2']:.4f}, RMSE={m_t150['RMSE']:.2f} J"
            )
            rows.append(
                {
                    "Foundation_Model": label,
                    "Checkpoint_File": ckpt.name,
                    "feq_R2": m_feq["R2"],
                    "feq_RMSE_MPa": m_feq["RMSE"],
                    "feq_MAE_MPa": m_feq["MAE"],
                    "feq_MAPE_%": m_feq["MAPE"],
                    "Recon_T150_R2": m_t150["R2"],
                    "Recon_T150_RMSE_J": m_t150["RMSE"],
                    "Runtime_s": elapsed,
                }
            )
        except Exception as exc:
            logger.warning(f"  [FAIL] {label}: {exc}")

    return pd.DataFrame(rows)


# =============================================================================
# 7. PUBLICATION TABLES 4, 5, 6, 7 (+ Table S1) EXPORT
# =============================================================================
def export_publication_tables(
    exp_s2_study: Dict[str, Any],
    exp_s2_report: Dict[str, Any],
    exp_s2_random: Dict[str, Any],
    exp_s2_loso: Dict[str, Any],
    exp_s1_study: Dict[str, Any],
    exp_s1_random: Dict[str, Any],
    exp_s1_loso: Dict[str, Any],
    bonus_df: pd.DataFrame,
) -> None:
    C.ensure_dirs()

    # Table 4: Hyperparameters & TabPFN Zero-Tuning Config
    search_space_desc = {
        "GBDT": "n_est[60,400], lr[0.015,0.18], max_depth[2,5], min_leaf[2,12], subsample[0.65,1]",
        "XGB": "n_est[60,450], lr[0.015,0.18], max_depth[2,6], min_child[1,10], sub/col[0.55,1], L1/L2",
        "CAT": "iterations[150,700], lr[0.015,0.15], depth[3,7], l2_leaf_reg[1,20], subsample[0.65,1]",
        "LGBM": "n_est[60,450], lr[0.015,0.18], leaves[6,31], depth[3,7], min_child_samples[5,25], L1/L2",
        "ERT": "n_est[100,500], max_depth{6,10,15,None}, min_split[2,10], min_leaf[1,6], max_features",
        "DNN": "hidden{32,64,96,128}, layers[2,3], dropout[0.05,0.35], lr[8e-4,8e-3], L2[1e-4,3e-2], EarlyStop",
        "TabPFN": f"Zero dataset-level HPO (Nature 2025 v2; n_estimators={C.TABPFN_N_ESTIMATORS}, offline ckpt)",
    }
    t4 = pd.DataFrame(
        [
            {
                "Model_Key": m,
                "Model": C.MODEL_LABELS[m],
                "Search_Space_or_Config": search_space_desc[m],
                "Consensus_Params_S2_feq150": json.dumps(
                    exp_s2_study[m]["consensus_params"], ensure_ascii=False
                ),
                "Consensus_Params_S1_DirectT150": json.dumps(
                    exp_s1_study[m]["consensus_params"], ensure_ascii=False
                ),
            }
            for m in C.MODEL_ORDER
        ]
    )
    t4.to_csv(C.TABLES_DIR / "Table_4_Hyperparameters_and_TabPFN_Config.csv", index=False, encoding="utf-8-sig")
    (C.TABLES_DIR / "Table_4_Hyperparameters_and_TabPFN_Config.md").write_text(
        "# Table 4. Nested Optuna Hyperparameter Search Spaces, Consensus Optimal Parameters, and TabPFN v2 Configuration\n\n"
        + _df_to_markdown(t4)
        + "\n",
        encoding="utf-8",
    )

    # Table 5: 7 Models Predicting feq,150 across Random / Report / Study / LOSO
    t5_rows = []
    for cv_key, exp_dict in [
        ("random", exp_s2_random),
        ("report", exp_s2_report),
        ("study", exp_s2_study),
        ("loso", exp_s2_loso),
    ]:
        for m in C.MODEL_ORDER:
            tr_m = exp_dict[m]["train_metrics_mean"]
            te_m = exp_dict[m]["oof_metrics"]
            rand_rmse = exp_s2_random[m]["oof_metrics"]["RMSE"]
            rand_r2 = exp_s2_random[m]["oof_metrics"]["R2"]
            t5_rows.append(
                {
                    "CV_Key": cv_key,
                    "CV_Scheme": C.CV_LABELS[cv_key],
                    "Model_Key": m,
                    "Model": C.MODEL_LABELS[m],
                    "Train_R2": tr_m["R2"],
                    "Train_RMSE": tr_m["RMSE"],
                    "Test_R2": te_m["R2"],
                    "Test_MSE": te_m["MSE"],
                    "Test_RMSE": te_m["RMSE"],
                    "Test_MAE": te_m["MAE"],
                    "Test_MAPE_%": te_m["MAPE"],
                    "RMSE_Inflation_vs_Random": round(te_m["RMSE"] / max(rand_rmse, 1e-8), 3),
                    "R2_Drop_vs_Random": round(rand_r2 - te_m["R2"], 4),
                }
            )
    t5 = pd.DataFrame(t5_rows)
    t5.to_csv(C.TABLES_DIR / "Table_5_feq150_CV_Comparison.csv", index=False, encoding="utf-8-sig")
    (C.TABLES_DIR / "Table_5_feq150_CV_Comparison.md").write_text(
        "# Table 5. Prediction Performance of 7 ML Models for Equivalent Flexural Strength (feq,150, MPa) Across Leakage-Control CV Regimes\n\n"
        + _df_to_markdown(t5)
        + "\n",
        encoding="utf-8",
    )

    # Table 6: Strategy I (Direct T_150) vs. Strategy II (Mechanics-Decoupled T_150)
    t6_rows = []
    for cv_key, d_s1, d_s2 in [
        ("study", exp_s1_study, exp_s2_study),
        ("random", exp_s1_random, exp_s2_random),
        ("loso", exp_s1_loso, exp_s2_loso),
    ]:
        for m in C.MODEL_ORDER:
            m1 = d_s1[m]["t150_metrics"]
            m2 = d_s2[m]["t150_metrics"]
            rmse_red = (m1["RMSE"] - m2["RMSE"]) / max(m1["RMSE"], 1e-8) * 100.0
            t6_rows.append(
                {
                    "CV_Key": cv_key,
                    "CV_Scheme": C.CV_LABELS[cv_key],
                    "Model_Key": m,
                    "Model": C.MODEL_LABELS[m],
                    "StratI_Direct_R2": m1["R2"],
                    "StratI_Direct_RMSE_J": m1["RMSE"],
                    "StratI_Direct_MAE_J": m1["MAE"],
                    "StratI_Direct_MAPE_%": m1["MAPE"],
                    "StratII_Decoupled_R2": m2["R2"],
                    "StratII_Decoupled_RMSE_J": m2["RMSE"],
                    "StratII_Decoupled_MAE_J": m2["MAE"],
                    "StratII_Decoupled_MAPE_%": m2["MAPE"],
                    "StratII_Delta_R2": round(m2["R2"] - m1["R2"], 4),
                    "StratII_RMSE_Reduction_%": round(rmse_red, 2),
                }
            )
    t6 = pd.DataFrame(t6_rows)
    t6.to_csv(C.TABLES_DIR / "Table_6_StrategyI_vs_StrategyII_T150.csv", index=False, encoding="utf-8-sig")
    (C.TABLES_DIR / "Table_6_StrategyI_vs_StrategyII_T150.md").write_text(
        "# Table 6. Dual-Track Showdown: Strategy I (Direct T_150) vs. Strategy II (Mechanics-Decoupled feq,150 -> T_150)\n\n"
        + _df_to_markdown(t6)
        + "\n",
        encoding="utf-8",
    )

    # Table 7: Per-Fold Stability under Study_ID-Grouped 5-Fold CV
    t7_rows = []
    for track_label, exp_dict, field in [
        ("S2_feq150 (MPa)", exp_s2_study, "per_fold_metrics"),
        ("S2_Recon_T150 (J)", exp_s2_study, "per_fold_t150_metrics"),
        ("S1_Direct_T150 (J)", exp_s1_study, "per_fold_metrics"),
    ]:
        for m in C.MODEL_ORDER:
            folds = exp_dict[m][field]
            r2s = [f["R2"] for f in folds]
            rmses = [f["RMSE"] for f in folds]
            row: Dict[str, Any] = {
                "Track_Target": track_label,
                "Model_Key": m,
                "Model": C.MODEL_LABELS[m],
            }
            for i in range(len(folds)):
                row[f"Fold{i+1}_R2"] = round(r2s[i], 4)
            row["Mean_SD_R2"] = f"{np.mean(r2s):.4f} ± {np.std(r2s, ddof=1):.4f}"
            for i in range(len(folds)):
                row[f"Fold{i+1}_RMSE"] = round(rmses[i], 3)
            row["Mean_SD_RMSE"] = f"{np.mean(rmses):.3f} ± {np.std(rmses, ddof=1):.3f}"
            t7_rows.append(row)
    t7 = pd.DataFrame(t7_rows)
    t7.to_csv(C.TABLES_DIR / "Table_7_Study_5Fold_Stability.csv", index=False, encoding="utf-8-sig")
    (C.TABLES_DIR / "Table_7_Study_5Fold_Stability.md").write_text(
        "# Table 7. Per-Fold Stability (Fold 1-5 & Mean ± SD) Under Study_ID-Grouped 5-Fold Cross-Validation\n\n"
        + _df_to_markdown(t7)
        + "\n",
        encoding="utf-8",
    )

    if not bonus_df.empty:
        bonus_df.to_csv(
            C.TABLES_DIR / "Table_S1_Foundation_Models_Comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )
        (C.TABLES_DIR / "Table_S1_Foundation_Models_Comparison.md").write_text(
            "# Table S1. Offline Comparison of Local Tabular Foundation Model Checkpoints (Study_ID 5-Fold)\n\n"
            + _df_to_markdown(bonus_df)
            + "\n",
            encoding="utf-8",
        )

    xlsx_path = C.TABLES_DIR / "Tables_4_to_7_Benchmark_Results.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        t4.to_excel(writer, sheet_name="Table_4_HPO", index=False)
        t5.to_excel(writer, sheet_name="Table_5_feq150_CV", index=False)
        t6.to_excel(writer, sheet_name="Table_6_StratI_vs_II", index=False)
        t7.to_excel(writer, sheet_name="Table_7_Fold_Stability", index=False)
        if not bonus_df.empty:
            bonus_df.to_excel(writer, sheet_name="Table_S1_Foundations", index=False)

    logger.info(f"Exported Tables 4, 5, 6, 7 (+ S1 + XLSX) -> {C.TABLES_DIR}")


# =============================================================================
# 8. FULL-DATA REFITTING FOR DOWNSTREAM XAI / SWEEP / GUI
# =============================================================================
def fit_final_models_on_core_main(
    df: pd.DataFrame,
    exp_s2_study: Dict[str, Any],
    exp_s1_study: Dict[str, Any],
) -> None:
    """Fit all 7 models on full Core Main (n=235) with consensus Study-5Fold HPO params."""
    logger.info("-" * 86)
    logger.info("FITTING FINAL CORE-MAIN MODELS (n=235) FOR 04_XAI / SWEEP / CONTOURS / GUI")
    logger.info("-" * 86)

    bundle: Dict[str, Any] = {
        "feature_cols_S2": C.FEATURES_S2_CORE,
        "feature_cols_S1": C.FEATURES_S1_CORE,
        "flagship_tabpfn_checkpoint": str(C.TABPFN_FLAGSHIP_WEIGHT),
        "tabpfn_n_estimators": C.TABPFN_N_ESTIMATORS,
        "S2": {},
        "S1": {},
    }

    for strat, exp_dict, fcols, tcol in [
        ("S2", exp_s2_study, C.FEATURES_S2_CORE, C.TARGET_FEQ),
        ("S1", exp_s1_study, C.FEATURES_S1_CORE, C.TARGET_T),
    ]:
        y_vec = df[tcol].to_numpy(dtype=float)
        for m_key in C.MODEL_ORDER:
            if m_key == "TabPFN":
                bundle[strat]["TabPFN"] = {
                    "type": "tabpfn_context_bundle",
                    "checkpoint_path": str(C.TABPFN_FLAGSHIP_WEIGHT),
                    "n_estimators": C.TABPFN_N_ESTIMATORS,
                    "feature_cols": fcols,
                    "X_context": df[fcols].copy(),
                    "y_context": y_vec.copy(),
                }
            else:
                params = exp_dict[m_key]["consensus_params"]
                _, _, fitted = fit_predict_classical(
                    model_key=m_key,
                    params=params,
                    X_train=df[fcols],
                    y_train=y_vec,
                    X_test=df[fcols].iloc[:2],
                    feature_cols=fcols,
                    seed=C.SEED,
                )
                bundle[strat][m_key] = {
                    "type": "fitted_classical",
                    "params": params,
                    "estimator": fitted,
                }
        logger.info(f"  Final models cached for Strategy {strat} (7/7 ready).")

    joblib.dump(bundle, FINAL_MODELS_JOBLIB, compress=3)
    logger.info(f"Saved final fitted models -> {FINAL_MODELS_JOBLIB}")


# =============================================================================
# 9. MAIN PIPELINE ENTRYPOINT
# =============================================================================
def main() -> None:
    t_global = time.perf_counter()
    C.ensure_dirs()
    device = C.get_device("cuda")

    logger.info("=" * 86)
    logger.info("STAGE 2 | 7-MODEL BENCHMARK, ANTI-LEAKAGE CV & STRATEGY I VS. II SHOWDOWN")
    logger.info("=" * 86)
    logger.info(f"Device: {device} | Flagship TabPFN: {C.TABPFN_FLAGSHIP_WEIGHT.name}")

    # 1. Load Core Main engineered dataset (auto-trigger Stage 1 if parquet absent)
    if not C.FEATURES_PARQUET.exists():
        logger.info("Engineered feature parquet not found; running 01_feature_engineering first...")
        fe_mod = importlib.import_module("01_feature_engineering")
        fe_mod.main()

    df_full = pd.read_parquet(C.FEATURES_PARQUET)
    df_core = df_full.loc[C.core_mask(df_full)].reset_index(drop=True)
    logger.info(
        f"Loaded Core Main: n={len(df_core)}, Study_ID={df_core[C.GROUP_COL].nunique()}, "
        f"Report_ID={df_core['Report_ID'].nunique()}"
    )

    # Verify local offline TabPFN v2 weight exists
    C.check_local_weight(C.TABPFN_FLAGSHIP_WEIGHT)

    # 2. Strategy II (Mechanics-Decoupled: feq,150 -> analytical T_150) across 4 CV regimes
    exp_s2_study = run_cv_block(df_core, "S2", "study", device)
    exp_s2_report = run_cv_block(df_core, "S2", "report", device)
    exp_s2_random = run_cv_block(df_core, "S2", "random", device)
    exp_s2_loso = run_cv_block(df_core, "S2", "loso", device)

    # 3. Strategy I (Direct T_150 black-box) across study / random / loso
    exp_s1_study = run_cv_block(df_core, "S1", "study", device)
    exp_s1_random = run_cv_block(df_core, "S1", "random", device)
    exp_s1_loso = run_cv_block(df_core, "S1", "loso", device)

    # 4. Bonus offline foundation-model comparison (TabPFN v2/v2.5/v3/v3.5 & TabICL v2)
    bonus_df = run_bonus_foundation_comparison(df_core, device)

    # 5. Assemble unified OOF prediction DataFrame
    oof_df = df_core[
        [
            "Sample_ID", "Study_ID", "Report_ID", "Data_Source", "Fiber_Shape",
            "Is_Hybrid", "Fiber_Orientation", "Loading_Mode", "b", "h", "L",
            "fc_raw", "fc_Type", "fc_std", C.TARGET_FEQ, C.TARGET_T,
        ]
    ].copy()

    for col_name, scheme in [
        ("Fold_study", "study"),
        ("Fold_report", "report"),
        ("Fold_random", "random"),
    ]:
        f_ids = np.empty(len(df_core), dtype=object)
        for _, te_idx, flabel in build_outer_splits(df_core, scheme):
            f_ids[te_idx] = flabel
        oof_df[col_name] = f_ids

    exp_registry = [
        ("S2_study", exp_s2_study, True),
        ("S2_report", exp_s2_report, True),
        ("S2_random", exp_s2_random, True),
        ("S2_loso", exp_s2_loso, True),
        ("S1_study", exp_s1_study, False),
        ("S1_random", exp_s1_random, False),
        ("S1_loso", exp_s1_loso, False),
    ]
    for prefix, exp_d, is_s2 in exp_registry:
        for m in C.MODEL_ORDER:
            if is_s2:
                oof_df[f"{prefix}_{m}_feq"] = exp_d[m]["oof_pred"]
                oof_df[f"{prefix}_{m}_T150"] = exp_d[m]["oof_t150"]
                if m == "TabPFN" and exp_d[m]["oof_q025"] is not None:
                    oof_df[f"{prefix}_TabPFN_feq_q025"] = exp_d[m]["oof_q025"]
                    oof_df[f"{prefix}_TabPFN_feq_q500"] = exp_d[m]["oof_q500"]
                    oof_df[f"{prefix}_TabPFN_feq_q975"] = exp_d[m]["oof_q975"]
                    oof_df[f"{prefix}_TabPFN_T150_q025"] = C.T_from_feq(
                        exp_d[m]["oof_q025"],
                        df_core["b"].values,
                        df_core["h"].values,
                        df_core["Loading_Mode"].values,
                    )
                    oof_df[f"{prefix}_TabPFN_T150_q975"] = C.T_from_feq(
                        exp_d[m]["oof_q975"],
                        df_core["b"].values,
                        df_core["h"].values,
                        df_core["Loading_Mode"].values,
                    )
            else:
                oof_df[f"{prefix}_{m}_T150"] = exp_d[m]["oof_pred"]

    oof_df.to_parquet(OOF_CACHE_PARQUET, index=False)
    oof_df.to_csv(OOF_CACHE_CSV, index=False, encoding="utf-8-sig")
    logger.info(f"Saved OOF predictions -> {OOF_CACHE_PARQUET} ({oof_df.shape})")

    # Identify overall champion and top tree champion under Study_ID 5-Fold feq_150
    ranked = sorted(C.MODEL_ORDER, key=lambda m: exp_s2_study[m]["oof_metrics"]["RMSE"])
    champ_all = ranked[0]
    tree_keys = ["CAT", "XGB", "LGBM", "ERT", "GBDT"]
    champ_tree = sorted(tree_keys, key=lambda m: exp_s2_study[m]["oof_metrics"]["RMSE"])[0]

    def _strip(exp_d: Dict[str, Any]) -> Dict[str, Any]:
        return {
            m: {
                "train_metrics_mean": v["train_metrics_mean"],
                "oof_metrics": v["oof_metrics"],
                "t150_metrics": v["t150_metrics"],
                "per_fold_metrics": v["per_fold_metrics"],
                "per_fold_t150_metrics": v["per_fold_t150_metrics"],
                "consensus_params": v["consensus_params"],
                "elapsed_sec": v["elapsed_sec"],
            }
            for m, v in exp_d.items()
        }

    summary = {
        "flagship_tabpfn_checkpoint": str(C.TABPFN_FLAGSHIP_WEIGHT),
        "champion_overall_study5_feq150": champ_all,
        "champion_tree_study5_feq150": champ_tree,
        "ranking_study5_feq150_by_rmse": ranked,
        "S2": {
            "study": _strip(exp_s2_study),
            "report": _strip(exp_s2_report),
            "random": _strip(exp_s2_random),
            "loso": _strip(exp_s2_loso),
        },
        "S1": {
            "study": _strip(exp_s1_study),
            "random": _strip(exp_s1_random),
            "loso": _strip(exp_s1_loso),
        },
        "bonus_foundation_comparison": bonus_df.to_dict(orient="records"),
    }
    with open(BENCHMARK_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved summary JSON    -> {BENCHMARK_SUMMARY_JSON}")

    # 6. Export Tables 4-7 (+ S1)
    export_publication_tables(
        exp_s2_study=exp_s2_study,
        exp_s2_report=exp_s2_report,
        exp_s2_random=exp_s2_random,
        exp_s2_loso=exp_s2_loso,
        exp_s1_study=exp_s1_study,
        exp_s1_random=exp_s1_random,
        exp_s1_loso=exp_s1_loso,
        bonus_df=bonus_df,
    )

    # 7. Fit final production models on full Core Main (n=235)
    fit_final_models_on_core_main(df_core, exp_s2_study, exp_s1_study)

    total_min = (time.perf_counter() - t_global) / 60.0
    logger.info("=" * 86)
    logger.info(f"STAGE 2 COMPLETED IN {total_min:.2f} MIN!")
    logger.info(
        f"  * Study-5Fold Champion (feq,150) : {C.MODEL_LABELS[champ_all]} "
        f"(R2={exp_s2_study[champ_all]['oof_metrics']['R2']:.4f}, "
        f"RMSE={exp_s2_study[champ_all]['oof_metrics']['RMSE']:.3f} MPa)"
    )
    logger.info(
        f"  * Top Tree Champion (TreeSHAP)   : {C.MODEL_LABELS[champ_tree]} "
        f"(R2={exp_s2_study[champ_tree]['oof_metrics']['R2']:.4f}, "
        f"RMSE={exp_s2_study[champ_tree]['oof_metrics']['RMSE']:.3f} MPa)"
    )
    logger.info(
        f"  * Strat II vs. I on T_150 ({C.MODEL_LABELS[champ_all]}): "
        f"RMSE {exp_s1_study[champ_all]['t150_metrics']['RMSE']:.2f} J -> "
        f"{exp_s2_study[champ_all]['t150_metrics']['RMSE']:.2f} J"
    )
    logger.info("=" * 86)


if __name__ == "__main__":
    main()
