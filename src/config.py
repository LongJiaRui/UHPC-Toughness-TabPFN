# -*- coding: utf-8 -*-
"""
config.py
=========
Single source of truth for the UHPC flexural-toughness project
("Prediction of flexural toughness and equivalent flexural strength of UHPC
using TabPFN and ensemble learning for multi-scale steel fiber attributes").

Contents
--------
1. Repository-relative paths (root / data / offline weights / outputs).
2. Global reproducibility settings (SEED = 42, CV protocol constants).
3. Offline guard for foundation models (no network, no weight download).
4. Dataset vocabulary (tiers, ID columns, targets, categorical levels).
5. Feature groups: Core (zero-missing) vs. Extended (native missing),
   Strategy I (direct T150, absolute geometry) vs. Strategy II
   (mechanics-decoupled feq,150, dimensionless geometry only).
6. Publication-grade English / LaTeX display names (FEATURE_LABELS etc.).
7. Beam-mechanics conversion constants (4PB: 150, unnotched 3PB: 225)
   and vectorised helpers feq <-> T150.

Every other script must import from here; never hard-code paths elsewhere.
"""
from __future__ import annotations

import os
import sys
import random
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

# =============================================================================
# 1. PATHS  (relative to the repository root)
# =============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
PYTHON_EXE: Path = Path(sys.executable)

SRC_DIR: Path = PROJECT_ROOT / "src"
DATA_DIR: Path = PROJECT_ROOT
DATA_CSV: Path = DATA_DIR / "UHPC_Frozen_Dataset.csv"
MODEL_DIR: Path = PROJECT_ROOT / "model"

OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
CACHE_DIR: Path = OUTPUT_DIR / "cache"        # .parquet / .pkl / .json (all computations)
TABLES_DIR: Path = OUTPUT_DIR / "tables"      # .csv + formatted .xlsx
FIGURES_DIR: Path = OUTPUT_DIR / "figures"    # 600-dpi .png + vector .pdf
LOG_DIR: Path = OUTPUT_DIR / "logs"

# Engineered feature table (produced later by the feature-engineering script)
FEATURES_PARQUET: Path = CACHE_DIR / "UHPC_Features_Engineered.parquet"
FEATURES_CSV: Path = TABLES_DIR / "UHPC_Features_Engineered.csv"

# ---- Offline foundation-model weights (explicit local paths ONLY) ----------
TABPFN_WEIGHTS: Dict[str, Path] = {
    "v2":   MODEL_DIR / "tabpfn-v2-regressor.ckpt",
    "v2.5": MODEL_DIR / "tabpfn-v2.5-regressor-v2.5_default.ckpt",
    "v3":   MODEL_DIR / "tabpfn-v3-regressor-v3_default.ckpt",
    "v3.5": MODEL_DIR / "tabpfn-v3.5-20260909.safetensors",
}
TABICL_WEIGHTS: Dict[str, Path] = {
    "v2": MODEL_DIR / "tabicl-regressor-v2-20260212.ckpt",
}
# Flagship model declared in the manuscript: TabPFN v2 (Hollmann et al., Nature 2025)
TABPFN_FLAGSHIP_VERSION: str = "v2"
TABPFN_FLAGSHIP_WEIGHT: Path = TABPFN_WEIGHTS[TABPFN_FLAGSHIP_VERSION]
TABPFN_N_ESTIMATORS: int = 8           # the only "setting" of TabPFN (no HPO)
TABICL_N_ESTIMATORS: int = 8


def ensure_dirs() -> None:
    """Create the output directory tree (idempotent)."""
    for d in (SRC_DIR, CACHE_DIR, TABLES_DIR, FIGURES_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. REPRODUCIBILITY & VALIDATION PROTOCOL
# =============================================================================
SEED: int = 42

GROUP_COL: str = "Study_ID"       # minimal indivisible CV unit (lab/cohort level)
N_OUTER_FOLDS: int = 5            # Study_ID-grouped outer CV
N_INNER_FOLDS: int = 3            # Study_ID-grouped inner CV (nested Optuna)
OPTUNA_N_TRIALS: int = 50
RUN_LOSO: bool = True             # Leave-One-Study-Out audit
CONFORMAL_ALPHA: float = 0.05     # 95 % prediction intervals
QUANTILES_95: List[float] = [0.025, 0.5, 0.975]
N_BOOTSTRAP: int = 1000


def set_global_seed(seed: int = SEED) -> None:
    """Seed python / numpy / torch (CPU + CUDA) for bit-level reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device(prefer: str = "cuda") -> str:
    """Return 'cuda' if a usable CUDA device is present, otherwise 'cpu'."""
    try:
        import torch
        if prefer == "cuda" and torch.cuda.is_available():
            _ = torch.zeros(1, device="cuda")  # make sure the context really works
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


# =============================================================================
# 3. OFFLINE GUARD  (weights are loaded from MODEL_DIR exclusively)
# =============================================================================
OFFLINE_ENV: Dict[str, str] = {
    "HF_HUB_OFFLINE": "1",             # huggingface_hub: never hit the network
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TABPFN_NO_BROWSER": "1",          # never open the browser licence flow
    "TABPFN_DISABLE_TELEMETRY": "1",
    "TABPFN_MODEL_CACHE_DIR": str(MODEL_DIR),
}


def enforce_offline() -> None:
    """Set offline environment variables. Call BEFORE importing tabpfn / tabicl."""
    for k, v in OFFLINE_ENV.items():
        os.environ[k] = v


enforce_offline()  # applied as soon as config is imported


def check_local_weight(path: Path) -> Path:
    """Fail fast if a weight file is missing (prevents any implicit download)."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Offline weight not found: {path}\n"
            f"Place the file in {MODEL_DIR} - online download is forbidden."
        )
    return path


# =============================================================================
# 4. DATASET VOCABULARY
# =============================================================================
TIER_COL: str = "Dataset_Tier"
TIER_MAIN: str = "主集"           # Tier 1 (main evidence), n = 247
TIER_SENS: str = "敏感性"         # Tier 2 (sensitivity), n = 42
NOTCH_COL: str = "Notch_Ratio"

N_TOTAL_EXPECTED: int = 289
N_COLS_EXPECTED: int = 37
N_MAIN_EXPECTED: int = 247
N_SENS_EXPECTED: int = 42
N_CORE_EXPECTED: int = 235        # main & unnotched
N_CORE_STUDIES_EXPECTED: int = 23

ID_COLS: List[str] = ["Sample_ID", "Study_ID", "Report_ID", "Group", "Author_Year"]
PROVENANCE_COLS: List[str] = [
    "Dataset_Tier", "Data_Source", "Strength_Source", "fc_Type",
    "Evidence", "Notes", "Fiber_Components",
]

TARGET_T: str = "T_150"           # flexural toughness (J)
TARGET_FEQ: str = "feq_150"       # equivalent flexural strength (MPa)
TARGETS: List[str] = [TARGET_FEQ, TARGET_T]

FIBER_SHAPES: List[str] = ["Straight", "Hooked", "Twisted", "Corrugated", "Hybrid", "Unknown"]
DEFORMED_SHAPES: List[str] = ["Hooked", "Twisted", "Corrugated"]
LOADING_MODES: List[str] = ["4PB", "3PB"]


def load_raw(path: Path = DATA_CSV):
    """Read the frozen CSV (UTF-8, Chinese tier labels preserved)."""
    import pandas as pd
    return pd.read_csv(path, encoding="utf-8")


def core_mask(df) -> "np.ndarray":
    """Tier-1 main set AND unnotched beams -> n = 235 core modelling set."""
    return ((df[TIER_COL] == TIER_MAIN) & (df[NOTCH_COL] == 0.0)).to_numpy()


# =============================================================================
# 5. FEATURE GROUPS
# =============================================================================
# --- Layer 1A: raw steel-fiber attributes (100 % complete) -------------------
FIBER_BASE: List[str] = [
    "Vf", "Lf", "df", "Aspect_Ratio", "Fiber_Shape", "Is_Hybrid", "Fiber_Orientation",
]
# --- Layer 1B: engineered multi-scale / hybrid descriptors (100 % complete) --
#     RI = Vf*(Lf/df); phi_def = Vf_deformed/Vf; dLf = Lf_max-Lf_min;
#     AR_span = (Lf/df)_max-(Lf/df)_min; s_f = df/sqrt(Vf); Lf_over_b = Lf/b
FIBER_DERIVED: List[str] = ["RI", "phi_def", "dLf", "AR_span", "s_f", "Lf_over_b"]
FIBER_DERIVED_AUX: List[str] = ["Vf_straight", "Vf_deformed", "Lf_over_h"]
# --- Layer 2: core matrix control (100 % complete, zero imputation) ----------
MATRIX_CORE: List[str] = ["w_b", "fc_raw", "Curing"]
# --- Test-configuration controls --------------------------------------------
TEST_DIMLESS: List[str] = ["Loading_Mode", "L_over_h"]     # Strategy II
GEOM_ABS: List[str] = ["b", "h", "L"]                       # Strategy I only
# --- Layer 3: Extended (native missing, ablation only) ----------------------
EXTENDED: List[str] = ["f_ft", "SF_b", "Max_Agg", "psi_pr"]
# --- Diagnostics (never used as model inputs) --------------------------------
DIAGNOSTIC: List[str] = ["bh2", "fc_std"]

# Strategy II (mechanics-decoupled, target feq_150) - CORE
FEATURES_S2_CORE: List[str] = FIBER_BASE + FIBER_DERIVED + MATRIX_CORE + TEST_DIMLESS
# Strategy I (direct energy, target T_150) - CORE: absolute geometry instead of
# the dimensionless ratios (Lf/b and L/h are algebraic functions of b, h, L).
FEATURES_S1_CORE: List[str] = (
    FIBER_BASE + [f for f in FIBER_DERIVED if f != "Lf_over_b"]
    + MATRIX_CORE + ["Loading_Mode"] + GEOM_ABS
)
FEATURES_S2_EXT: List[str] = FEATURES_S2_CORE + EXTENDED
FEATURES_S1_EXT: List[str] = FEATURES_S1_CORE + EXTENDED

FEATURE_SETS: Dict[str, List[str]] = {
    "S2_core": FEATURES_S2_CORE,
    "S2_ext":  FEATURES_S2_EXT,
    "S1_core": FEATURES_S1_CORE,
    "S1_ext":  FEATURES_S1_EXT,
}
STRATEGY_TARGET: Dict[str, str] = {"S1": TARGET_T, "S2": TARGET_FEQ}

# Feature ablation ladder (Table 8 / Fig. 12A)
ABLATION_LADDER: Dict[str, List[str]] = {
    "L1A":         FIBER_BASE + MATRIX_CORE + TEST_DIMLESS,
    "L1A+L1B":     FEATURES_S2_CORE,
    "L1A+L1B+L3":  FEATURES_S2_EXT,
}

CATEGORICAL_FEATURES: List[str] = ["Fiber_Shape", "Loading_Mode"]
BINARY_FEATURES: List[str] = ["Is_Hybrid", "Fiber_Orientation", "Curing"]
MISSING_ALLOWED: List[str] = EXTENDED          # only these may carry NaN


def numeric_features(features: Iterable[str]) -> List[str]:
    return [f for f in features if f not in CATEGORICAL_FEATURES]


def categorical_features(features: Iterable[str]) -> List[str]:
    return [f for f in features if f in CATEGORICAL_FEATURES]


# =============================================================================
# 6. PUBLICATION-GRADE DISPLAY NAMES  (English + LaTeX mathtext only)
# =============================================================================
# Typographic convention (ISO 80000 / Elsevier): physical-quantity symbols are
# italic (mathtext), while digits, descriptive subscripts and units are upright.
# Units are therefore written OUTSIDE the $...$ block (rendered in the Times text
# font, inheriting the bold axis-label weight) and numeric sub/superscripts are
# wrapped in \mathrm{} - otherwise matplotlib's mathtext italicises '150' and '('.
# Full axis labels (symbol + unit)
FEATURE_LABELS: Dict[str, str] = {
    # targets
    "T_150":            r"$T_{\mathrm{150}}$ (J)",
    "feq_150":          r"$f_{\mathrm{eq,150}}$ (MPa)",
    "T_150_hat":        r"$\hat{T}_{\mathrm{150}}$ (J)",
    "feq_150_hat":      r"$\hat{f}_{\mathrm{eq,150}}$ (MPa)",
    # Layer 1A
    "Vf":               r"$V_f$ (%)",
    "Lf":               r"$L_f$ (mm)",
    "df":               r"$d_f$ (mm)",
    "Aspect_Ratio":     r"$L_f/d_f$",
    "Fiber_Shape":      "Fiber shape",
    "Is_Hybrid":        "Hybrid fiber",
    "Fiber_Orientation": "Fiber alignment",
    "f_ft":             r"$f_{\mathrm{ft}}$ (MPa)",
    # Layer 1B
    "RI":               r"$RI$",
    "Vf_straight":      r"$V_{f,\mathrm{str}}$ (%)",
    "Vf_deformed":      r"$V_{f,\mathrm{def}}$ (%)",
    "phi_def":          r"$\phi_{\mathrm{def}}$",
    "dLf":              r"$\Delta L_f$ (mm)",
    "AR_span":          r"$\Delta (L_f/d_f)$",
    "s_f":              r"$s_f$",
    "Lf_over_b":        r"$L_f/b$",
    "Lf_over_h":        r"$L_f/h$",
    # Layer 2 / matrix
    "w_b":              r"$w/b$",
    "fc_raw":           r"$f_c$ (MPa)",
    "fc_std":           r"$f_{c,\mathrm{std}}$ (MPa)",
    "Curing":           "Heat curing",
    "Cure_Temp_C":      r"$T_{\mathrm{cure}}$ (°C)",
    "Cure_Duration_h":  r"$t_{\mathrm{cure}}$ (h)",
    "fc_Age_d":         r"$t_{f_c}$ (d)",
    "Bend_Age_d":       r"$t_{\mathrm{bend}}$ (d)",
    "SF_b":             r"$\mathrm{SF}/b$ (%)",
    "Max_Agg":          r"$D_{\mathrm{max}}$ (mm)",
    "psi_pr":           r"$\psi_{\mathrm{pr}}$",
    # geometry / test set-up
    "b":                r"$b$ (mm)",
    "h":                r"$h$ (mm)",
    "L":                r"$L$ (mm)",
    "Beam_Length":      r"$L_{\mathrm{beam}}$ (mm)",
    "L_over_h":         r"$L/h$",
    "bh2":              r"$bh^{\mathrm{2}}$ (mm$^{\mathrm{3}}$)",
    "Loading_Mode":     "Loading mode",
    "Notch_Ratio":      r"$a_{\mathrm{0}}/h$",
}

# Compact symbols (no units) for SHAP / ALE / importance tick labels
FEATURE_SYMBOLS: Dict[str, str] = {
    "T_150": r"$T_{\mathrm{150}}$", "feq_150": r"$f_{\mathrm{eq,150}}$",
    "Vf": r"$V_f$", "Lf": r"$L_f$", "df": r"$d_f$", "Aspect_Ratio": r"$L_f/d_f$",
    "Fiber_Shape": "Shape", "Is_Hybrid": "Hybrid", "Fiber_Orientation": "Alignment",
    "f_ft": r"$f_{\mathrm{ft}}$", "RI": r"$RI$",
    "Vf_straight": r"$V_{f,\mathrm{str}}$", "Vf_deformed": r"$V_{f,\mathrm{def}}$",
    "phi_def": r"$\phi_{\mathrm{def}}$", "dLf": r"$\Delta L_f$",
    "AR_span": r"$\Delta (L_f/d_f)$", "s_f": r"$s_f$",
    "Lf_over_b": r"$L_f/b$", "Lf_over_h": r"$L_f/h$",
    "w_b": r"$w/b$", "fc_raw": r"$f_c$", "fc_std": r"$f_{c,\mathrm{std}}$",
    "Curing": "Curing", "SF_b": r"$\mathrm{SF}/b$", "Max_Agg": r"$D_{\mathrm{max}}$",
    "psi_pr": r"$\psi_{\mathrm{pr}}$", "b": r"$b$", "h": r"$h$", "L": r"$L$",
    "L_over_h": r"$L/h$", "bh2": r"$bh^{\mathrm{2}}$", "Loading_Mode": "Mode",
    "Notch_Ratio": r"$a_{\mathrm{0}}/h$",
}

TARGET_LABELS: Dict[str, str] = {
    TARGET_FEQ: FEATURE_LABELS["feq_150"],
    TARGET_T:   FEATURE_LABELS["T_150"],
}

MODEL_LABELS: Dict[str, str] = {
    "GBDT": "GBDT", "XGB": "XGBoost", "CAT": "CatBoost", "LGBM": "LightGBM",
    "ERT": "ERT", "DNN": "DNN", "TabPFN": "TabPFN v2", "TabICL": "TabICL",
    "PySR": "PySR",
}
MODEL_ORDER: List[str] = ["GBDT", "XGB", "CAT", "LGBM", "ERT", "DNN", "TabPFN"]

STRATEGY_LABELS: Dict[str, str] = {
    "S1": r"Strategy I (direct $T_{\mathrm{150}}$)",
    "S2": "Strategy II (mechanics-decoupled)",
}
CV_LABELS: Dict[str, str] = {
    "random": "Random 5-fold",
    "report": "Report-grouped 5-fold",
    "study":  "Study-grouped 5-fold",
    "loso":   "LOSO",
}
METRIC_LABELS: Dict[str, str] = {
    "R2": r"$R^{\mathrm{2}}$", "MSE": "MSE", "RMSE": "RMSE", "MAE": "MAE",
    "MAPE": "MAPE (%)", "PICP": "PICP (%)", "U95": r"$U_{\mathrm{95}}$",
}

CATEGORY_LABELS: Dict[str, Dict] = {
    "Dataset_Tier": {TIER_MAIN: "Tier 1 (main)", TIER_SENS: "Tier 2 (sensitivity)"},
    "Fiber_Shape": {s: s for s in FIBER_SHAPES},
    "Loading_Mode": {"4PB": "Four-point bending", "3PB": "Three-point bending"},
    "Curing": {0: "Standard curing", 1: "Heat/steam curing"},
    "Fiber_Orientation": {0: "Random", 1: "Aligned"},
    "Is_Hybrid": {0: "Mono-fiber", 1: "Hybrid fiber"},
    "fc_Type": {
        "Cube_100": "Cube 100 mm", "Cube_50": "Cube 50 mm", "Cube_70.7": "Cube 70.7 mm",
        "Cube_未列尺寸": "Cube (size n.r.)", "Cyl_100": "Cylinder 100 mm",
        "Cyl_75": "Cylinder 75 mm", "Cyl_50": "Cylinder 50 mm",
        "PrismHalf_40": "Prism half 40 mm", "未报告": "Not reported",
    },
    "Data_Source": {
        "Table": "Table", "TableDerived": "Table-derived",
        "FigureLabel": "Figure label", "FigureVector": "Figure (vector)",
        "FigureRaster": "Figure (raster)", "CurveVector": "Curve (vector)",
        "CurveRaster": "Curve (raster)", "CurveEnvelope": "Curve envelope",
        "Fig9FTF+Fig4Fc": "Figure (combined)",
    },
}


def label(col: str, short: bool = False) -> str:
    """Publication label for a column; raises if no English label is defined."""
    table = FEATURE_SYMBOLS if short else FEATURE_LABELS
    if col in table:
        return table[col]
    if col in MODEL_LABELS:
        return MODEL_LABELS[col]
    if col in METRIC_LABELS:
        return METRIC_LABELS[col]
    raise KeyError(f"No publication label defined for '{col}' - add it to config.py")


def category_label(col: str, value) -> str:
    return CATEGORY_LABELS.get(col, {}).get(value, str(value))


# =============================================================================
# 7. BEAM-MECHANICS CONVERSION CONSTANTS
#    feq,150 = alpha * 1000 * T150 / (b h^2)     [T in J, b/h in mm -> MPa]
#    T150    = b h^2 * feq,150 / (1000 * alpha)
#    alpha = 150 (4PB, ASTM C1609 / JSCE SF-4), 225 (unnotched 3PB)
# =============================================================================
ALPHA_4PB: float = 150.0
ALPHA_3PB: float = 225.0
ALPHA_MODE: Dict[str, float] = {"4PB": ALPHA_4PB, "3PB": ALPHA_3PB}
DEFLECTION_LIMIT_RATIO: float = 150.0          # delta = L/150
FEQ_CHECK_RTOL: float = 2e-4                   # 0.02 % max tolerated rel. error


def _alpha(mode) -> np.ndarray:
    modes = np.atleast_1d(np.asarray(mode, dtype=object))
    bad = set(modes) - set(ALPHA_MODE)
    if bad:
        raise ValueError(f"Unknown Loading_Mode(s): {bad}")
    return np.array([ALPHA_MODE[m] for m in modes], dtype=float)


def feq_from_T(T150, b, h, mode) -> np.ndarray:
    """Equivalent flexural strength feq,150 (MPa) from T150 (J)."""
    return _alpha(mode) * 1000.0 * np.asarray(T150, float) / (
        np.asarray(b, float) * np.asarray(h, float) ** 2)


def T_from_feq(feq150, b, h, mode) -> np.ndarray:
    """Analytical reconstruction T150 (J) from feq,150 (MPa) - Strategy II step 2."""
    return np.asarray(b, float) * np.asarray(h, float) ** 2 * np.asarray(feq150, float) / (
        1000.0 * _alpha(mode))


if __name__ == "__main__":
    ensure_dirs()
    print(f"PROJECT_ROOT : {PROJECT_ROOT}  (exists={PROJECT_ROOT.exists()})")
    print(f"DATA_CSV     : {DATA_CSV}  (exists={DATA_CSV.exists()})")
    for k, p in {**{f'TabPFN {k}': v for k, v in TABPFN_WEIGHTS.items()},
                 **{f'TabICL {k}': v for k, v in TABICL_WEIGHTS.items()}}.items():
        print(f"{k:<12}: {p.name:<45} exists={p.exists()}")
    print(f"Device       : {get_device()}")
    if DATA_CSV.exists():
        d = load_raw()
        m = core_mask(d)
        print(f"Shape {d.shape}; core n={m.sum()}, studies={d.loc[m, GROUP_COL].nunique()}")
        rel = np.abs(feq_from_T(d.loc[m, TARGET_T], d.loc[m, 'b'], d.loc[m, 'h'],
                                d.loc[m, 'Loading_Mode']) / d.loc[m, TARGET_FEQ] - 1)
        print(f"feq <- T150 max relative error on core set: {rel.max():.4%}")
        missing = [c for c in FIBER_BASE + MATRIX_CORE + GEOM_ABS + ['Loading_Mode']
                   if d.loc[m, c].isna().any()]
        print(f"Core raw columns with missing values: {missing or 'none'}")
