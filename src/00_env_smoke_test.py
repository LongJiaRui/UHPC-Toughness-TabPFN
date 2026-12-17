# -*- coding: utf-8 -*-
"""
00_env_smoke_test.py
====================
One-click environment audit for the UHPC flexural-toughness project.

Checks
------
1. Interpreter, OS, project paths, frozen dataset integrity (289 x 37; core n = 235,
   23 Study_ID cohorts; feq <-> T150 conversion error).
2. Package versions: torch (CUDA), tabpfn, tabicl, catboost, xgboost, lightgbm,
   scikit-learn, optuna, shap, pysr, streamlit (+ pandas / numpy / matplotlib /
   seaborn / openpyxl / pyarrow / safetensors).
3. CUDA: device name, memory, a real GPU matmul; automatic fallback to CPU.
4. Prints the exact signatures of TabPFNRegressor.__init__ / .predict and
   TabICLRegressor.__init__ (installed versions).
5. Loads every OFFLINE weight in model/ via an explicit absolute path and runs a
   real fit/predict on 20 synthetic UHPC-like samples (16 context / 4 query),
   incl. NaN handling (Extended set) and a categorical column; TabPFN native
   95 % quantiles are tested as well. GPU first, CPU retry on failure.
6. Mini fit of GBDT / ERT / MLP / XGBoost / LightGBM / CatBoost, a 2-trial Optuna
   study evaluated with GroupKFold (group-level CV) and a TreeSHAP call.
7. Writes outputs/cache/env_smoke_test.json and prints a final summary table.

Run
---
    python src/00_env_smoke_test.py
"""
from __future__ import annotations

import gc
import importlib
import importlib.metadata as imd
import importlib.util
import inspect
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402  (enforces offline env vars on import)

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LINE = "=" * 88
SUB = "-" * 88
REPORT: dict = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": C.SEED}


def header(title: str) -> None:
    print(f"\n{LINE}\n {title}\n{LINE}")


def short_tb(e: BaseException, n: int = 3) -> str:
    tb = traceback.format_exception(type(e), e, e.__traceback__)
    tail = "".join(tb[-n:]).strip()
    return f"{type(e).__name__}: {e}"[:400] + ("\n" + tail[-800:] if tail else "")


def free_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# =============================================================================
# 1. SYSTEM, PATHS, DATA
# =============================================================================
def check_system_and_data() -> None:
    header("1. SYSTEM / PATHS / FROZEN DATASET")
    print(f"Python        : {sys.version.split()[0]}  ({sys.executable})")
    print(f"Expected exe  : {C.PYTHON_EXE}  match={Path(sys.executable).resolve() == C.PYTHON_EXE.resolve()}")
    print(f"Platform      : {platform.platform()}")
    C.ensure_dirs()
    paths = {"PROJECT_ROOT": C.PROJECT_ROOT, "DATA_CSV": C.DATA_CSV, "MODEL_DIR": C.MODEL_DIR,
             "CACHE_DIR": C.CACHE_DIR, "TABLES_DIR": C.TABLES_DIR, "FIGURES_DIR": C.FIGURES_DIR}
    for k, p in paths.items():
        print(f"{k:<14}: {str(p):<60} exists={p.exists()}")
    REPORT["paths"] = {k: [str(p), p.exists()] for k, p in paths.items()}

    print(f"\nOffline env   : " + ", ".join(f"{k}={v}" for k, v in C.OFFLINE_ENV.items()
                                           if k != "TABPFN_MODEL_CACHE_DIR"))
    data = {"ok": False}
    if not C.DATA_CSV.exists():
        print("[FAIL] dataset not found")
        REPORT["data"] = data
        return
    d = C.load_raw()
    m = C.core_mask(d)
    n_main = int((d[C.TIER_COL] == C.TIER_MAIN).sum())
    n_sens = int((d[C.TIER_COL] == C.TIER_SENS).sum())
    n_core = int(m.sum())
    n_std = int(d.loc[m, C.GROUP_COL].nunique())
    rel = np.abs(C.feq_from_T(d.loc[m, C.TARGET_T], d.loc[m, "b"], d.loc[m, "h"],
                              d.loc[m, "Loading_Mode"]) / d.loc[m, C.TARGET_FEQ] - 1.0)
    core_cols = C.FIBER_BASE + C.MATRIX_CORE + C.GEOM_ABS + ["Loading_Mode", C.TARGET_T, C.TARGET_FEQ]
    miss_core = {c: int(d.loc[m, c].isna().sum()) for c in core_cols if d.loc[m, c].isna().any()}
    miss_ext = {c: f"{d.loc[m, c].notna().mean():.1%}" for c in ["f_ft", "SF_b", "Max_Agg"]}
    checks = {
        "shape": (d.shape == (C.N_TOTAL_EXPECTED, C.N_COLS_EXPECTED), d.shape),
        "main_247": (n_main == C.N_MAIN_EXPECTED, n_main),
        "sens_42": (n_sens == C.N_SENS_EXPECTED, n_sens),
        "core_235": (n_core == C.N_CORE_EXPECTED, n_core),
        "studies_23": (n_std == C.N_CORE_STUDIES_EXPECTED, n_std),
        "feq_rel_err": (float(rel.max()) <= C.FEQ_CHECK_RTOL, f"{rel.max():.4%}"),
        "core_zero_missing": (len(miss_core) == 0, miss_core or "none"),
    }
    for k, (ok, val) in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {k:<18} -> {val}")
    print(f"[INFO] Extended completeness (core set): {miss_ext}")
    data = {k: {"ok": bool(ok), "value": str(val)} for k, (ok, val) in checks.items()}
    data["ok"] = all(ok for ok, _ in checks.values())
    data["extended_completeness"] = miss_ext
    REPORT["data"] = data


# =============================================================================
# 2. PACKAGE VERSIONS
# =============================================================================
PACKAGES = [
    # (display, distribution name, import name, import?)
    ("torch", "torch", "torch", True),
    ("tabpfn", "tabpfn", "tabpfn", True),
    ("tabicl", "tabicl", "tabicl", True),
    ("catboost", "catboost", "catboost", True),
    ("xgboost", "xgboost", "xgboost", True),
    ("lightgbm", "lightgbm", "lightgbm", True),
    ("sklearn", "scikit-learn", "sklearn", True),
    ("optuna", "optuna", "optuna", True),
    ("shap", "shap", "shap", True),
    # Importing pysr boots juliacall and may try to install Julia online -> metadata only
    ("pysr", "pysr", "pysr", False),
    ("streamlit", "streamlit", "streamlit", True),
    ("pandas", "pandas", "pandas", True),
    ("numpy", "numpy", "numpy", True),
    ("matplotlib", "matplotlib", "matplotlib", True),
    ("seaborn", "seaborn", "seaborn", True),
    ("openpyxl", "openpyxl", "openpyxl", True),
    ("pyarrow", "pyarrow", "pyarrow", True),
    ("safetensors", "safetensors", "safetensors", True),
]


def check_packages() -> None:
    header("2. PACKAGE VERSIONS")
    res = {}
    print(f"{'package':<13}{'version':<22}{'import':<10}note")
    print(SUB)
    for disp, dist, mod, do_import in PACKAGES:
        try:
            ver = imd.version(dist)
        except imd.PackageNotFoundError:
            ver = None
        status, note = "-", ""
        if ver is None:
            status = "MISSING"
            note = "pip install " + dist
        elif do_import:
            t0 = time.perf_counter()
            try:
                importlib.import_module(mod)
                status = "OK"
                note = f"{time.perf_counter() - t0:.1f}s"
            except Exception as e:  # noqa: BLE001
                status = "ERROR"
                note = f"{type(e).__name__}: {str(e)[:60]}"
        else:
            status = "SKIP" if importlib.util.find_spec(mod) else "MISSING"
            note = "metadata only (Julia backend not initialised)"
        print(f"{disp:<13}{str(ver):<22}{status:<10}{note}")
        res[disp] = {"version": ver, "status": status, "note": note}
    REPORT["packages"] = res


# =============================================================================
# 3. TORCH / CUDA
# =============================================================================
def check_cuda() -> str:
    header("3. TORCH / CUDA")
    info = {"cuda": False}
    try:
        import torch
        info.update(torch=torch.__version__, cuda_build=torch.version.cuda,
                    cuda=torch.cuda.is_available())
        print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | "
              f"available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            for i in range(n):
                p = torch.cuda.get_device_properties(i)
                print(f"  GPU[{i}] {p.name} | {p.total_memory / 1024**3:.1f} GB | "
                      f"CC {p.major}.{p.minor}")
            print(f"  cuDNN {torch.backends.cudnn.version()} | bf16 supported="
                  f"{torch.cuda.is_bf16_supported()}")
            t0 = time.perf_counter()
            a = torch.randn(2048, 2048, device="cuda")
            s = float((a @ a).sum().item())
            torch.cuda.synchronize()
            print(f"  GPU matmul 2048^2 OK ({time.perf_counter() - t0:.2f}s, checksum finite="
                  f"{np.isfinite(s)})")
            info.update(n_gpu=n, gpu_name=torch.cuda.get_device_name(0),
                        gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
            del a
            free_cuda()
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] CUDA probe failed: {short_tb(e)}")
    device = C.get_device()
    info["device_selected"] = device
    print(f"--> Selected device: {device.upper()}")
    REPORT["cuda"] = info
    return device


# =============================================================================
# 4. SYNTHETIC UHPC-LIKE DATA (20 samples)
# =============================================================================
def make_dummy(n: int = 20, seed: int = C.SEED):
    """20 synthetic rows: Vf, Lf/df, fc, w/b, Lf/b, f_ft (with NaN), shape code."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "Vf": rng.uniform(0.5, 4.0, n),
        "Aspect_Ratio": rng.uniform(50, 100, n),
        "fc_raw": rng.uniform(110, 200, n),
        "w_b": rng.uniform(0.16, 0.24, n),
        "Lf_over_b": rng.uniform(0.1, 0.4, n),
        "f_ft": rng.uniform(2000, 2800, n),
        "Fiber_Shape_code": rng.integers(0, 3, n).astype(float),  # categorical (ordinal code)
    })
    X.loc[rng.choice(n, 5, replace=False), "f_ft"] = np.nan      # native-missing test
    y = (2.0 + 0.05 * X["Vf"] * X["Aspect_Ratio"] + 0.04 * X["fc_raw"]
         - 15 * X["w_b"] + 8 * X["Lf_over_b"] + 1.5 * X["Fiber_Shape_code"]
         + rng.normal(0, 0.8, n))
    idx_tr, idx_te = np.arange(16), np.arange(16, 20)
    return X, y.to_numpy(), idx_tr, idx_te


# =============================================================================
# 5. FOUNDATION MODELS (offline weights)
# =============================================================================
def print_signatures() -> None:
    header("4. API SIGNATURES (installed versions)")
    try:
        from tabpfn import TabPFNRegressor
        print("TabPFNRegressor.__init__" + str(inspect.signature(TabPFNRegressor.__init__)))
        print("\nTabPFNRegressor.predict" + str(inspect.signature(TabPFNRegressor.predict)))
        REPORT["tabpfn_init_signature"] = str(inspect.signature(TabPFNRegressor.__init__))
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] tabpfn import: {short_tb(e)}")
    try:
        from tabicl import TabICLRegressor
        print("\nTabICLRegressor.__init__" + str(inspect.signature(TabICLRegressor.__init__)))
        REPORT["tabicl_init_signature"] = str(inspect.signature(TabICLRegressor.__init__))
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] tabicl import: {short_tb(e)}")


def _metrics(y_true, y_pred) -> dict:
    y_pred = np.asarray(y_pred, float).ravel()
    return {"finite": bool(np.all(np.isfinite(y_pred))),
            "rmse_query": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
            "pred": [round(float(v), 3) for v in y_pred]}


def run_tabpfn(version: str, path: Path, device: str, X, y, tr, te) -> dict:
    from tabpfn import TabPFNRegressor
    out = {"weight": path.name, "size_MB": round(path.stat().st_size / 1024**2, 1)}
    cat_idx = [X.columns.get_loc("Fiber_Shape_code")]
    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        t0 = time.perf_counter()
        try:
            reg = TabPFNRegressor(
                model_path=str(C.check_local_weight(path)),   # explicit absolute local path
                device=dev,
                n_estimators=4,
                categorical_features_indices=cat_idx,
                ignore_pretraining_limits=True,
                random_state=C.SEED,
            )
            reg.fit(X.iloc[tr], y[tr])
            pred = reg.predict(X.iloc[te])
            out.update(_metrics(y[te], pred))
            # native posterior quantiles (UQ for Table 10)
            try:
                q = reg.predict(X.iloc[te], output_type="quantiles", quantiles=C.QUANTILES_95)
                q = np.vstack([np.asarray(a).ravel() for a in q])
                out["quantiles_ok"] = bool(np.all(q[0] <= q[2]) and np.all(np.isfinite(q)))
            except Exception as e:  # noqa: BLE001
                out["quantiles_ok"] = False
                out["quantiles_error"] = f"{type(e).__name__}: {str(e)[:120]}"
            out.update(status="OK" if out["finite"] else "NaN-PRED", device=dev,
                       seconds=round(time.perf_counter() - t0, 2))
            del reg
            free_cuda()
            return out
        except Exception as e:  # noqa: BLE001
            out.update(status="FAIL", device=dev, error=short_tb(e))
            print(f"   [{version}] failed on {dev}: {type(e).__name__}: {str(e)[:150]}")
            free_cuda()
    return out


def run_tabicl(version: str, path: Path, device: str, X, y, tr, te) -> dict:
    from tabicl import TabICLRegressor
    out = {"weight": path.name, "size_MB": round(path.stat().st_size / 1024**2, 1)}
    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        t0 = time.perf_counter()
        try:
            reg = TabICLRegressor(
                model_path=str(C.check_local_weight(path)),   # explicit absolute local path
                allow_auto_download=False,                     # hard offline
                checkpoint_version=path.name,
                device=dev,
                n_estimators=4,
                random_state=C.SEED,
            )
            reg.fit(X.iloc[tr], y[tr])
            pred = reg.predict(X.iloc[te])
            out.update(_metrics(y[te], pred))
            out.update(status="OK" if out["finite"] else "NaN-PRED", device=dev,
                       seconds=round(time.perf_counter() - t0, 2))
            del reg
            free_cuda()
            return out
        except Exception as e:  # noqa: BLE001
            out.update(status="FAIL", device=dev, error=short_tb(e))
            print(f"   [TabICL {version}] failed on {dev}: {type(e).__name__}: {str(e)[:150]}")
            free_cuda()
    return out


def check_foundation_models(device: str) -> None:
    header("5. OFFLINE FOUNDATION-MODEL WEIGHTS: real fit/predict on 20 synthetic samples")
    X, y, tr, te = make_dummy()
    print(f"Synthetic data: X{X.shape} (16 context / 4 query), NaN in f_ft = "
          f"{int(X['f_ft'].isna().sum())}, categorical col = Fiber_Shape_code")
    print(f"Query y_true  : {np.round(y[te], 3).tolist()}\n")
    res = {}
    for ver, p in C.TABPFN_WEIGHTS.items():
        key = f"TabPFN {ver}"
        if not p.is_file():
            res[key] = {"weight": p.name, "status": "MISSING-FILE"}
            print(f"[MISS] {key:<12} {p.name}")
            continue
        print(f"... {key:<12} loading {p.name}")
        res[key] = run_tabpfn(ver, p, device, X, y, tr, te)
    for ver, p in C.TABICL_WEIGHTS.items():
        key = f"TabICL {ver}"
        if not p.is_file():
            res[key] = {"weight": p.name, "status": "MISSING-FILE"}
            print(f"[MISS] {key:<12} {p.name}")
            continue
        print(f"... {key:<12} loading {p.name}")
        res[key] = run_tabicl(ver, p, device, X, y, tr, te)

    print(f"\n{'model':<13}{'weight':<44}{'status':<9}{'dev':<6}{'sec':>7}{'RMSE':>8}  q95")
    print(SUB)
    for k, r in res.items():
        print(f"{k:<13}{r.get('weight', ''):<44}{r.get('status', ''):<9}{r.get('device', ''):<6}"
              f"{r.get('seconds', float('nan')):>7.2f}{r.get('rmse_query', float('nan')):>8.3f}  "
              f"{r.get('quantiles_ok', '-')}")
    ok = [k for k, r in res.items() if r.get("status") == "OK"]
    print(f"\n--> Weights ready for offline inference: {ok if ok else 'NONE'}")
    for k, r in res.items():
        if r.get("status") == "FAIL":
            print(f"\n[{k}] error detail:\n{r['error']}")
    REPORT["foundation_models"] = res
    REPORT["foundation_models_ok"] = ok


# =============================================================================
# 6. CLASSICAL ML STACK
# =============================================================================
def check_classical(device: str) -> None:
    header("6. CLASSICAL ML STACK (GBDT / ERT / DNN / XGB / LGBM / CatBoost / Optuna / SHAP)")
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(C.SEED)
    n = 60
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    y = X["x0"] * 2 + X["x1"] ** 2 + rng.normal(0, 0.2, n)
    groups = np.repeat(np.arange(6), 10)
    res = {}

    def _try(name, fn):
        t0 = time.perf_counter()
        try:
            info = fn() or {}
            res[name] = {"status": "OK", "seconds": round(time.perf_counter() - t0, 2), **info}
        except Exception as e:  # noqa: BLE001
            res[name] = {"status": "FAIL", "error": short_tb(e, 2)}
        r = res[name]
        print(f"[{r['status']:<4}] {name:<26} {r.get('seconds', '')}"
              f"{'  ' + r.get('note', '') if r.get('note') else ''}"
              f"{'  ' + r['error'][:140] if r['status'] == 'FAIL' else ''}")

    def gbdt():
        from sklearn.ensemble import GradientBoostingRegressor
        GradientBoostingRegressor(random_state=C.SEED, n_estimators=50).fit(X, y)

    def ert():
        from sklearn.ensemble import ExtraTreesRegressor
        ExtraTreesRegressor(random_state=C.SEED, n_estimators=50, n_jobs=-1).fit(X, y)

    def dnn():
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300,
                                                     early_stopping=False,
                                                     random_state=C.SEED)).fit(X, y)

    def xgb_fit():
        import xgboost as xgb
        dev = "cuda" if device == "cuda" else "cpu"
        try:
            xgb.XGBRegressor(n_estimators=50, tree_method="hist", device=dev,
                             random_state=C.SEED).fit(X, y)
            return {"note": f"device={dev}"}
        except Exception:  # noqa: BLE001
            xgb.XGBRegressor(n_estimators=50, tree_method="hist", device="cpu",
                             random_state=C.SEED).fit(X, y)
            return {"note": "device=cpu (cuda fallback)"}

    def lgbm():
        import lightgbm as lgb
        Xn = X.copy()
        Xn.iloc[::7, 2] = np.nan
        lgb.LGBMRegressor(n_estimators=50, min_child_samples=5, verbose=-1,
                          random_state=C.SEED).fit(Xn, y)
        return {"note": "native NaN OK"}

    def cat():
        from catboost import CatBoostRegressor
        Xc = X.copy()
        Xc["shape"] = rng.choice(["Straight", "Hooked", "Hybrid"], n)
        Xc.iloc[::9, 0] = np.nan
        CatBoostRegressor(iterations=50, verbose=0, random_seed=C.SEED,
                          cat_features=["shape"], allow_writing_files=False).fit(Xc, y)
        return {"note": "categorical + NaN OK"}

    def optuna_study():
        import optuna
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.model_selection import cross_val_score
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def obj(trial):
            m = ExtraTreesRegressor(n_estimators=trial.suggest_int("n", 20, 60),
                                    random_state=C.SEED)
            return cross_val_score(m, X, y, groups=groups, cv=GroupKFold(3),
                                   scoring="neg_root_mean_squared_error").mean()
        st = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=C.SEED))
        st.optimize(obj, n_trials=2)
        return {"note": f"GroupKFold best={st.best_value:.3f}"}

    def shap_tree():
        import shap
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=30, random_state=C.SEED).fit(X, y)
        sv = shap.TreeExplainer(m)(X)
        return {"note": f"TreeSHAP values {sv.values.shape}"}

    for name, fn in [("GBDT (sklearn)", gbdt), ("ERT (sklearn)", ert),
                     ("DNN (sklearn MLP)", dnn), ("XGBoost", xgb_fit), ("LightGBM", lgbm),
                     ("CatBoost", cat), ("Optuna + GroupKFold", optuna_study),
                     ("SHAP TreeExplainer", shap_tree)]:
        _try(name, fn)
    REPORT["classical"] = res


# =============================================================================
# 7. MAIN
# =============================================================================
def main() -> int:
    t_start = time.perf_counter()
    C.set_global_seed(C.SEED)
    check_system_and_data()
    check_packages()
    device = check_cuda()
    print_signatures()
    check_foundation_models(device)
    check_classical(device)

    out = C.CACHE_DIR / "env_smoke_test.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(REPORT, f, indent=2, ensure_ascii=False, default=str)

    header("SUMMARY")
    pk = REPORT.get("packages", {})
    missing = [k for k, v in pk.items() if v["status"] in ("MISSING", "ERROR")]
    fm_ok = REPORT.get("foundation_models_ok", [])
    cl_fail = [k for k, v in REPORT.get("classical", {}).items() if v["status"] != "OK"]
    print(f"Dataset integrity        : {'PASS' if REPORT.get('data', {}).get('ok') else 'FAIL'}")
    print(f"Compute device           : {REPORT['cuda'].get('device_selected', 'cpu').upper()}")
    print(f"Missing/broken packages  : {missing or 'none'}")
    print(f"Offline weights OK       : {len(fm_ok)}/{len(C.TABPFN_WEIGHTS) + len(C.TABICL_WEIGHTS)} "
          f"-> {fm_ok}")
    print(f"Classical stack failures : {cl_fail or 'none'}")
    print(f"Flagship weight (paper)  : TabPFN {C.TABPFN_FLAGSHIP_VERSION} -> "
          f"{'READY' if f'TabPFN {C.TABPFN_FLAGSHIP_VERSION}' in fm_ok else 'NOT READY'}")
    print(f"Report saved             : {out}")
    print(f"Total time               : {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
