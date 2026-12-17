# -*- coding: utf-8 -*-
"""
05_plot_master_figures.py
=========================
Stage 5: Master Publication Figure Suite (Fig02 through Fig18 — 17 Composite Figures).

Strict Decoupling & Aesthetic Rules
-----------------------------------
1. Reads ONLY cached artifacts in outputs/cache/ (zero heavy model training).
2. Calls viz_style.set_pub_style() and viz_style.save_pub_fig(..., strict=True)
   for EVERY figure -> 600 DPI PNG + editable vector PDF in outputs/figures/.
3. 100% English + ISO 80000 LaTeX mathtext via C.label() / C.category_label();
   ZERO CJK characters and ZERO raw CSV identifiers pass the strict text audit.

Run
---
    python src/05_plot_master_figures.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import viz_style as V  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import joblib  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import gaussian_kde, norm, spearmanr  # noqa: E402

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("05_plot_master_figures")


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def _beam_group(b_vals: np.ndarray) -> np.ndarray:
    b = np.asarray(b_vals, dtype=float)
    return np.where(
        b <= 55.0,
        "Small ($b \\leq 50$ mm)",
        np.where(b <= 85.0, "Medium ($70$–$76$ mm)", "Large ($100$–$150$ mm)"),
    )


def _beam_colors() -> Dict[str, str]:
    return {
        "Small ($b \\leq 50$ mm)": V.PALETTE["amber"],
        "Medium ($70$–$76$ mm)": V.PALETTE["teal"],
        "Large ($100$–$150$ mm)": V.PALETTE["navy"],
    }


def _kde_line(ax, data: np.ndarray, color: str, lw: float = 1.6, label: str = None) -> None:
    d = np.asarray(data, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 4 or np.std(d) < 1e-9:
        return
    xs = np.linspace(d.min(), d.max(), 200)
    kde = gaussian_kde(d)
    ax.plot(xs, kde(xs), color=color, lw=lw, label=label)


def _clean_cohort_label(study_id: str) -> str:
    """Format cohort identifier cleanly without underscores for publication axes."""
    mapping = {
        "Yoo_Park": "Yoo & Park",
        "MK_Group": "MK Group",
        "Wu_Group": "Wu Group",
        "Huang_2022": "Huang 2022",
        "Kazemi_Lubell": "Kazemi & Lubell",
        "Guo_Yang_SCUT": "Guo & Yang",
        "Prem_R": "Prem et al.",
    }
    return mapping.get(study_id, str(study_id).replace("_", " "))


# =============================================================================
# FIG 02: TWO-TIER DATASET PANORAMIC OVERVIEW
# =============================================================================
def plot_fig02(df_full: pd.DataFrame, df_core: pd.DataFrame) -> None:
    fig = plt.figure(figsize=V.fig_size("double", aspect=0.72))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.38)

    df_sens = df_full[df_full[C.TIER_COL] == C.TIER_SENS]

    # (a) feq,150 distribution (Core vs. Sensitivity)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.hist(df_core[C.TARGET_FEQ], bins=18, density=True, color=V.TIER_COLORS["main"],
             alpha=0.45, edgecolor="white", label="Tier 1 core ($n=235$)")
    ax0.hist(df_sens[C.TARGET_FEQ].dropna(), bins=12, density=True, color=V.TIER_COLORS["sensitivity"],
             alpha=0.45, edgecolor="white", label="Tier 2 sens. ($n=42$)")
    _kde_line(ax0, df_core[C.TARGET_FEQ].values, V.TIER_COLORS["main"], lw=1.6)
    _kde_line(ax0, df_sens[C.TARGET_FEQ].dropna().values, V.TIER_COLORS["sensitivity"], lw=1.4)
    ax0.set_xlabel(C.label("feq_150"))
    ax0.set_ylabel("Density")
    ax0.legend(loc="upper right", fontsize=7.5)
    V.add_panel_label(ax0, "(a)")

    # (b) T_150 distribution (Core vs. Sensitivity)
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.hist(df_core[C.TARGET_T], bins=18, density=True, color=V.PALETTE["steel"],
             alpha=0.45, edgecolor="white", label="Tier 1 core")
    ax1.hist(df_sens[C.TARGET_T], bins=12, density=True, color=V.TIER_COLORS["sensitivity"],
             alpha=0.45, edgecolor="white", label="Tier 2 sens.")
    _kde_line(ax1, df_core[C.TARGET_T].values, V.PALETTE["steel"], lw=1.6)
    ax1.set_xlabel(C.label("T_150"))
    ax1.set_ylabel("Density")
    ax1.legend(loc="upper right", fontsize=7.5)
    V.add_panel_label(ax1, "(b)")

    # (c) RI distribution
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(df_core["RI"], bins=18, density=True, color=V.PALETTE["teal"],
             alpha=0.50, edgecolor="white", label="Tier 1 core")
    _kde_line(ax2, df_core["RI"].values, V.PALETTE["navy"], lw=1.6)
    ax2.axvline(df_core["RI"].median(), color=V.PALETTE["coral"], ls="--", lw=1.2,
                label=f"Median = {df_core['RI'].median():.0f}")
    ax2.set_xlabel(C.label("RI"))
    ax2.set_ylabel("Density")
    ax2.legend(loc="upper right", fontsize=7.5)
    V.add_panel_label(ax2, "(c)")

    # (d) Fiber morphology donut chart (Full N=289) — legend cleanly centered below
    ax3 = fig.add_subplot(gs[1, 0])
    sh_counts = df_full["Fiber_Shape"].value_counts()
    sh_labels = list(sh_counts.index)
    sh_vals = sh_counts.values
    sh_cols = [V.SHAPE_COLORS.get(s, V.PALETTE["slate"]) for s in sh_labels]
    wedges, _ = ax3.pie(
        sh_vals, colors=sh_cols, startangle=140, radius=0.88,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=1.0),
    )
    ax3.text(0, 0, f"$N = {len(df_full)}$\n31 cohorts", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=V.NEUTRALS["black"])
    leg_lbls = [f"{s} ({v})" for s, v in zip(sh_labels, sh_vals)]
    ax3.legend(
        wedges, leg_lbls, loc="upper center", bbox_to_anchor=(0.5, -0.05),
        ncol=2, fontsize=7.2, frameon=False,
        columnspacing=0.9, handlelength=1.1, handletextpad=0.4,
    )
    ax3.set_title("Fiber morphology", fontsize=9.5, pad=4)
    V.add_panel_label(ax3, "(d)", x=-0.12, y=1.04)

    # (e) Beam size & loading mode breakdown
    ax4 = fig.add_subplot(gs[1, 1])
    b_grp = _beam_group(df_full["b"].values)
    cats = ["Small ($b \\leq 50$ mm)", "Medium ($70$–$76$ mm)", "Large ($100$–$150$ mm)"]
    short_cats = ["Small\n($\\leq 50$)", "Medium\n($70$–$76$)", "Large\n($100$–$150$)"]
    n_4pb = [int(((b_grp == c) & (df_full["Loading_Mode"] == "4PB")).sum()) for c in cats]
    n_3pb_un = [int(((b_grp == c) & (df_full["Loading_Mode"] == "3PB") & (df_full[C.NOTCH_COL] == 0)).sum()) for c in cats]
    n_3pb_no = [int(((b_grp == c) & (df_full[C.NOTCH_COL] > 0)).sum()) for c in cats]
    x_pos = np.arange(len(cats))
    ax4.bar(x_pos, n_4pb, color=V.PALETTE["navy"], edgecolor="white", width=0.58, label="4PB unnotched")
    ax4.bar(x_pos, n_3pb_un, bottom=n_4pb, color=V.PALETTE["teal"], edgecolor="white", width=0.58, label="3PB unnotched")
    ax4.bar(x_pos, n_3pb_no, bottom=np.array(n_4pb) + np.array(n_3pb_un),
            color=V.PALETTE["coral"], edgecolor="white", width=0.58, label="3PB notched")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(short_cats, fontsize=8)
    ax4.set_ylabel("Sample count")
    ax4.set_xlabel("Beam width class (mm)")
    ax4.legend(loc="upper left", fontsize=7.2)
    V.soft_grid(ax4, axis="y")
    ax4.grid(False, axis="x")
    V.add_panel_label(ax4, "(e)", x=-0.16, y=1.04)

    # (f) Matrix strength vs Vf colored by curing regime
    ax5 = fig.add_subplot(gs[1, 2])
    for cure_v, clr, lbl in [
        (0, V.PALETTE["steel"], "Standard curing"),
        (1, V.PALETTE["coral"], "Heat/steam curing"),
    ]:
        sub = df_core[df_core["Curing"] == cure_v]
        ax5.scatter(sub["Vf"], sub["fc_raw"], c=clr, s=26, alpha=0.78, edgecolors="white", lw=0.4, label=lbl)
    ax5.set_xlabel(C.label("Vf"))
    ax5.set_ylabel(C.label("fc_raw"))
    ax5.legend(loc="upper right", fontsize=7.5)
    V.soft_grid(ax5)
    V.add_panel_label(ax5, "(f)", x=-0.16, y=1.04)

    fig.subplots_adjust(bottom=0.14)
    V.save_pub_fig(fig, "Fig02_dataset_overview")


# =============================================================================
# FIG 03: CORRELATION MATRIX & GEOMETRIC CONFOUNDING ELIMINATION DUMBBELL
# =============================================================================
def plot_fig03(df_core: pd.DataFrame) -> None:
    fig = plt.figure(figsize=V.fig_size("double", aspect=0.55))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.05], wspace=0.34)

    # (a) Spearman correlation heatmap
    ax0 = fig.add_subplot(gs[0, 0])
    corr_cols = [
        "Vf", "Lf", "df", "Aspect_Ratio", "RI", "phi_def", "s_f", "Lf_over_b",
        "w_b", "fc_raw", "Curing", "bh2", C.TARGET_T, C.TARGET_FEQ,
    ]
    corr_mat = df_core[corr_cols].corr(method="spearman").values
    im = ax0.imshow(corr_mat, cmap=V.CMAP_DIV, vmin=-1.0, vmax=1.0, aspect="equal")
    ticks = [C.label(c, short=True) for c in corr_cols]
    ax0.set_xticks(range(len(corr_cols)))
    ax0.set_yticks(range(len(corr_cols)))
    ax0.set_xticklabels(ticks, rotation=45, ha="right", fontsize=7.5)
    ax0.set_yticklabels(ticks, fontsize=7.5)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            v = corr_mat[i, j]
            if abs(v) >= 0.25 or i == j:
                ax0.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                         color="white" if abs(v) > 0.58 else V.NEUTRALS["black"])
    V.style_heatmap_axis(ax0)
    V.colorbar(fig, im, ax0, label=r"Spearman $\rho$", shrink=0.82, pad=0.02)
    V.add_panel_label(ax0, "(a)", x=-0.16, y=1.04)

    # (b) Killer Confounding Elimination Dumbbell Plot
    ax1 = fig.add_subplot(gs[0, 1])
    db_cols = ["bh2", "RI", "Vf", "Aspect_Ratio", "f_ft", "Lf_over_b", "s_f", "fc_raw", "Curing"]
    rho_t, rho_f = [], []
    for c in db_cols:
        sub = df_core[[c, C.TARGET_T, C.TARGET_FEQ]].dropna()
        rho_t.append(float(spearmanr(sub[c], sub[C.TARGET_T]).statistic))
        rho_f.append(float(spearmanr(sub[c], sub[C.TARGET_FEQ]).statistic))

    y_pos = np.arange(len(db_cols))[::-1]
    ax1.axvline(0.0, color=V.NEUTRALS["black"], ls="--", lw=0.9, zorder=1)
    for idx, yp in enumerate(y_pos):
        rt, rf = rho_t[idx], rho_f[idx]
        ax1.plot([rt, rf], [yp, yp], color=V.NEUTRALS["mid"], lw=1.6, zorder=2)
        ax1.annotate(
            "", xy=(rf, yp), xytext=(rt, yp),
            arrowprops=dict(arrowstyle="-|>", color=V.PALETTE["navy"] if abs(rf - rt) > 0.1 else V.NEUTRALS["mid"],
                            lw=1.1, mutation_scale=8, shrinkA=4, shrinkB=4),
            zorder=3,
        )
    ax1.scatter(rho_t, y_pos, color=V.PALETTE["coral"], s=46, zorder=4, edgecolors="white", lw=0.6,
                label=r"Raw $T_{\mathrm{150}}$ (J)")
    ax1.scatter(rho_f, y_pos, color=V.PALETTE["steel"], s=50, marker="D", zorder=5, edgecolors="white", lw=0.6,
                label=r"Normalized $f_{\mathrm{eq,150}}$ (MPa)")

    # Place numeric annotations cleanly on opposite outer ends of each key dumbbell
    key_annot = {"bh2", "RI", "Vf", "f_ft", "Lf_over_b", "s_f", "Curing"}
    for idx, yp in enumerate(y_pos):
        c = db_cols[idx]
        if c not in key_annot:
            continue
        rt, rf = rho_t[idx], rho_f[idx]
        if rf >= rt:
            ax1.text(rt - 0.04, yp, f"{rt:+.2f}", fontsize=6.9, color=V.PALETTE["coral"],
                     ha="right", va="center")
            ax1.text(rf + 0.04, yp, f"{rf:+.2f}", fontsize=7.1, fontweight="bold",
                     color=V.PALETTE["steel"], ha="left", va="center")
        else:
            ax1.text(rf - 0.04, yp, f"{rf:+.2f}", fontsize=7.1, fontweight="bold",
                     color=V.PALETTE["steel"], ha="right", va="center")
            ax1.text(rt + 0.04, yp, f"{rt:+.2f}", fontsize=6.9, color=V.PALETTE["coral"],
                     ha="left", va="center")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([C.label(c, short=True) for c in db_cols], fontsize=8.5)
    ax1.set_xlim(-0.62, 1.04)
    ax1.set_ylim(-0.6, len(db_cols) - 0.4)
    ax1.set_xlabel(r"Spearman rank correlation $\rho$ ($n=235$)")
    V.legend_outside(ax1, loc="upper center", ncol=2, bbox=(0.5, -0.17), fontsize=7.8)
    V.soft_grid(ax1, axis="x")
    ax1.grid(False, axis="y")
    V.add_panel_label(ax1, "(b)", x=-0.16, y=1.04)

    fig.subplots_adjust(bottom=0.20)
    V.save_pub_fig(fig, "Fig03_correlation_confounding")


# =============================================================================
# FIG 04: CROSS-SPECIMEN SIZE COLLAPSE (T_150 vs. feq,150)
# =============================================================================
def plot_fig04(df_core: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=V.fig_size("double", aspect=0.44))
    b_grp = _beam_group(df_core["b"].values)
    b_cols = _beam_colors()
    markers = {"Small ($b \\leq 50$ mm)": "^", "Medium ($70$–$76$ mm)": "s", "Large ($100$–$150$ mm)": "o"}

    for ax, tgt, ttl in [
        (axes[0], C.TARGET_T, r"Raw $T_{\mathrm{150}}$: severe beam-size stratification"),
        (axes[1], C.TARGET_FEQ, r"Normalized $f_{\mathrm{eq,150}}$: collapse onto master band"),
    ]:
        for grp_lbl in b_cols:
            m = b_grp == grp_lbl
            ax.scatter(
                df_core.loc[m, "RI"], df_core.loc[m, tgt],
                c=b_cols[grp_lbl], marker=markers[grp_lbl], s=32, alpha=0.80,
                edgecolors="white", lw=0.5, label=f"{grp_lbl} ($n={int(m.sum())}$)",
            )
            # Per-size trend line in panel (a)
            if tgt == C.TARGET_T and m.sum() >= 5:
                xs = df_core.loc[m, "RI"].values
                ys = df_core.loc[m, tgt].values
                coef = np.polyfit(xs, ys, 1)
                xg = np.linspace(xs.min(), xs.max(), 50)
                ax.plot(xg, np.polyval(coef, xg), color=b_cols[grp_lbl], ls="--", lw=1.1, alpha=0.8)

        if tgt == C.TARGET_FEQ:
            # Universal master trend + 95% confidence band via bootstrap
            xs = df_core["RI"].values
            ys = df_core[tgt].values
            xg = np.linspace(xs.min(), xs.max(), 100)
            rng = np.random.default_rng(C.SEED)
            boots = np.array([
                np.polyval(np.polyfit(xs[idx], ys[idx], 1), xg)
                for idx in (rng.integers(0, len(xs), len(xs)) for _ in range(300))
            ])
            ax.fill_between(xg, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0),
                            color=V.PALETTE["coral"], alpha=0.16, lw=0)
            ax.plot(xg, np.polyval(np.polyfit(xs, ys, 1), xg), color=V.PALETTE["coral"], lw=1.8,
                    label="Unified physical trend (95% CI)")

        ax.set_xlabel(C.label("RI"))
        ax.set_ylabel(C.label(tgt))
        ax.set_title(ttl, fontsize=9.5)
        ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.88)
        V.keep_full_frame(ax)
        V.soft_grid(ax)

    V.label_panels(axes, x=-0.12, y=1.04)
    fig.subplots_adjust(wspace=0.25)
    V.save_pub_fig(fig, "Fig04_size_collapse")


# =============================================================================
# FIG 05: STUDY-GROUPED 5-FOLD CV BALANCE CHECK
# =============================================================================
def plot_fig05(oof_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=V.fig_size("double", aspect=0.38))
    folds = sorted(oof_df["Fold_study"].unique().tolist())
    fold_labels = [f.replace("_", " ") for f in folds]
    cols = V.get_colors(len(folds))

    # (a) Sample count & cohort count per fold
    ax0 = axes[0]
    n_samps = [int((oof_df["Fold_study"] == f).sum()) for f in folds]
    n_cohs = [int(oof_df.loc[oof_df["Fold_study"] == f, C.GROUP_COL].nunique()) for f in folds]
    x = np.arange(len(folds))
    bars = ax0.bar(x, n_samps, color=cols, edgecolor="white", width=0.60)
    for b, ns, nc in zip(bars, n_samps, n_cohs):
        ax0.text(b.get_x() + b.get_width() / 2.0, ns + 1.2, f"$n={ns}$\n({nc} labs)",
                 ha="center", va="bottom", fontsize=7.2, color=V.NEUTRALS["black"])
    ax0.set_xticks(x)
    ax0.set_xticklabels(fold_labels, fontsize=8)
    ax0.set_ylim(0, max(n_samps) * 1.25)
    ax0.set_ylabel("Samples per test fold")
    ax0.set_title("Cohort & sample allocation", fontsize=9.5)
    V.soft_grid(ax0, axis="y")
    ax0.grid(False, axis="x")

    # (b) feq,150 and (c) T_150 distributions per fold
    rng = np.random.default_rng(C.SEED)
    for ax, col, ttl in [
        (axes[1], C.TARGET_FEQ, r"$f_{\mathrm{eq,150}}$ distribution"),
        (axes[2], C.TARGET_T, r"$T_{\mathrm{150}}$ distribution"),
    ]:
        data_f = [oof_df.loc[oof_df["Fold_study"] == f, col].values for f in folds]
        bp = ax.boxplot(
            data_f, positions=x, widths=0.45, patch_artist=True, showfliers=False,
            medianprops=dict(color="white", lw=1.4),
            whiskerprops=dict(color=V.NEUTRALS["black"], lw=0.9),
            capprops=dict(color=V.NEUTRALS["black"], lw=0.9),
        )
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.72)
            patch.set_edgecolor(V.NEUTRALS["black"])
        for i, arr in enumerate(data_f):
            jit = rng.normal(i, 0.08, size=len(arr))
            ax.scatter(jit, arr, s=11, c=cols[i], alpha=0.55, edgecolors="white", lw=0.25, zorder=3)
        ax.axhline(oof_df[col].mean(), color=V.PALETTE["coral"], ls="--", lw=1.2,
                   label=f"Global mean = {oof_df[col].mean():.1f}")
        ax.set_xticks(x)
        ax.set_xticklabels(fold_labels, fontsize=8)
        ax.set_ylabel(C.label(col))
        ax.set_title(ttl, fontsize=9.5)
        ax.legend(loc="upper right", fontsize=7.4)
        V.soft_grid(ax, axis="y")
        ax.grid(False, axis="x")

    V.label_panels(axes, x=-0.16, y=1.05)
    fig.subplots_adjust(wspace=0.32)
    V.save_pub_fig(fig, "Fig05_fold_balance")


# =============================================================================
# FIG 06: ANTI-LEAKAGE CV ARCHITECTURE SCHEMATIC (VECTOR)
# =============================================================================
def plot_fig06() -> None:
    fig, axes = plt.subplots(1, 2, figsize=V.fig_size("double", aspect=0.47))
    cohort_cols = [V.PALETTE["navy"], V.PALETTE["teal"], V.PALETTE["amber"], V.PALETTE["purple"], V.PALETTE["steel"]]

    # (a) Naive Random K-Fold (Laboratory Leakage)
    ax0 = axes[0]
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(-0.7, 7.0)
    ax0.axis("off")
    ax0.set_title("Naive random 5-fold (intra-lab leakage)", fontsize=9.2, fontweight="bold",
                  color=V.PALETTE["coral"], pad=8)
    for row_i in range(5):
        y = 5.4 - row_i * 1.1
        ax0.text(0.10, y + 0.28, f"Fold {row_i+1}", fontsize=8, fontweight="bold", va="center")
        for blk in range(5):
            is_te = blk == row_i
            x = 1.40 + blk * 1.66
            rect = mpatches.FancyBboxPatch(
                (x, y), 1.44, 0.56, boxstyle="round,pad=0.06",
                fc="#FEE2E2" if is_te else "#EFF6FF",
                ec=V.PALETTE["coral"] if is_te else V.PALETTE["navy"], lw=0.9,
            )
            ax0.add_patch(rect)
            for d_i in range(5):
                ax0.scatter(x + 0.22 + d_i * 0.25, y + 0.28, s=19, c=cohort_cols[d_i],
                            edgecolors="white", lw=0.3, zorder=4)
    ax0.text(
        5.0, -0.05,
        "Same-lab mixes split across train & test\n"
        r"$\rightarrow$ intra-lab leakage & inflated $R^{\mathrm{2}}$",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=V.PALETTE["coral"],
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec=V.PALETTE["coral"], lw=0.75),
    )
    V.add_panel_label(ax0, "(a)", x=-0.06, y=1.06)

    # (b) Study-Grouped Nested 5-Fold & 23-Cohort LOSO
    ax1 = axes[1]
    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(-0.7, 7.0)
    ax1.axis("off")
    ax1.set_title("Study-grouped nested 5-fold & 23-cohort LOSO", fontsize=9.2, fontweight="bold",
                  color=V.PALETTE["navy"], pad=8)
    for row_i in range(5):
        y = 5.4 - row_i * 1.1
        ax1.text(0.10, y + 0.28, f"Fold {row_i+1}", fontsize=8, fontweight="bold", va="center")
        for blk in range(5):
            is_te = blk == row_i
            x = 1.40 + blk * 1.66
            rect = mpatches.FancyBboxPatch(
                (x, y), 1.44, 0.56, boxstyle="round,pad=0.06",
                fc="#DCFCE7" if is_te else "#F1F5F9",
                ec=V.PALETTE["teal"] if is_te else V.PALETTE["slate"], lw=1.0 if is_te else 0.8,
            )
            ax1.add_patch(rect)
            for d_i in range(5):
                ax1.scatter(x + 0.22 + d_i * 0.25, y + 0.28, s=19, c=cohort_cols[blk],
                            edgecolors="white", lw=0.3, zorder=4)
            if is_te:
                ax1.text(x + 0.72, y + 0.67, "Blind labs", ha="center", va="bottom",
                         fontsize=6.4, fontweight="bold", color=V.PALETTE["teal"])
    ax1.text(
        5.0, -0.05,
        "Strict cohort wall (train-only fitting)\n"
        "Scalers, Optuna HPO & TabPFN context isolated",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=V.PALETTE["navy"],
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec=V.PALETTE["navy"], lw=0.75),
    )
    V.add_panel_label(ax1, "(b)", x=-0.06, y=1.06)

    fig.subplots_adjust(left=0.03, right=0.97, wspace=0.18, bottom=0.06, top=0.88)
    V.save_pub_fig(fig, "Fig06_cv_protocol_schematic")


# =============================================================================
# FIG 07: ARTICLE RESEARCH FRAMEWORK (2-ROW WIDE CARD VECTOR FLOWCHART)
# =============================================================================
def plot_fig07() -> None:
    fig, ax = plt.subplots(figsize=V.fig_size(210.0, height_mm=130.0))
    ax.set_xlim(0.0, 21.0)
    ax.set_ylim(0.0, 13.0)
    ax.axis("off")

    def _draw_card(
        x: float, y: float, w: float, h: float, hdr_h: float,
        title: str, bullets: List[str], ec: str, fc: str, body_fs: float = 7.9,
    ) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.22",
            fc=fc, ec=ec, lw=1.35, zorder=2,
        )
        ax.add_patch(box)
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.08,rounding_size=0.22",
            fc=ec, ec=ec, lw=1.0, zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0, y + h - hdr_h / 2.0, title,
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=4,
        )
        body_txt = "\n".join(bullets)
        ax.text(
            x + 0.24, y + h - hdr_h - 0.28, body_txt,
            ha="left", va="top", fontsize=body_fs, color=V.NEUTRALS["black"],
            linespacing=1.45, zorder=4,
        )

    # Top banner title
    ax.text(
        10.5, 12.48,
        "Mechanics-Decoupled Multi-Scale ML & Engineering Design Framework for UHPC Flexural Toughness",
        ha="center", va="center", fontsize=10.4, fontweight="bold", color=V.PALETTE["navy"],
    )

    # ---- ROW 1: Two wide cards (Stage 1 -> Stage 2) ----
    r1_y, r1_h, r1_w = 7.25, 4.55, 9.20
    _draw_card(
        x=0.50, y=r1_y, w=r1_w, h=r1_h, hdr_h=1.12,
        title="Stage 1: Two-Tier Frozen Database\n& Mechanics Normalization",
        bullets=[
            r"• 37 peer-reviewed studies, 31 cohorts ($N = 289$)",
            r"• Core unnotched benchmark ($n = 235$, 23 labs)",
            r"• Isolated notched ($n = 12$) & Tier-2 ($n = 42$)",
            r"• $f_{\mathrm{eq,150}} = 1000\,\alpha\,T_{\mathrm{150}}/(bh^{\mathrm{2}})$ (err $< 0.02\%$)",
            r"• Confounding removed: $bh^{\mathrm{2}}\,\rho: 0.795 \rightarrow 0.012$",
        ],
        ec=V.PALETTE["navy"], fc="#EFF6FF", body_fs=7.9,
    )
    _draw_card(
        x=11.30, y=r1_y, w=r1_w, h=r1_h, hdr_h=1.12,
        title="Stage 2: Multi-Scale Steel Fiber\nParsing & Feature Hierarchy",
        bullets=[
            r"• Regex parser for all 289 blends (47 hybrids)",
            r"• Layer 1A: $V_f, L_f, d_f, L_f/d_f$, shape, alignment",
            r"• Layer 1B: $RI, \phi_{\mathrm{def}}, \Delta L_f, \Delta(L_f/d_f), s_f, L_f/b$",
            r"• Layer 2: $w/b, f_c$, heat curing, mode, $L/h$",
            r"• Layer 3 (ablation, NaN): $f_{\mathrm{ft}}, \mathrm{SF}/b, D_{\mathrm{max}}, \psi_{\mathrm{pr}}$",
        ],
        ec=V.PALETTE["teal"], fc="#ECFDF5", body_fs=7.9,
    )

    # Arrow Stage 1 -> Stage 2
    ax.annotate(
        "", xy=(11.18, r1_y + r1_h / 2.0), xytext=(9.82, r1_y + r1_h / 2.0),
        arrowprops=dict(arrowstyle="-|>", color=V.NEUTRALS["black"], lw=1.6, mutation_scale=14),
        zorder=5,
    )

    # ---- ROW 2: Three wide cards (Stage 3 -> Stage 4 -> Stage 5) ----
    r2_y, r2_h, r2_w, r2_gap = 0.55, 5.15, 6.10, 0.85
    x3 = 0.50
    x4 = x3 + r2_w + r2_gap
    x5 = x4 + r2_w + r2_gap

    _draw_card(
        x=x3, y=r2_y, w=r2_w, h=r2_h, hdr_h=1.08,
        title="Stage 3: Dual-Track 7-Model\n& Anti-Leakage Benchmark",
        bullets=[
            r"• Strategy I: direct $T_{\mathrm{150}}$ baseline",
            r"• Strategy II: $f_{\mathrm{eq,150}} \rightarrow$ analytical $T_{\mathrm{150}}$",
            r"• Offline TabPFN v2 (zero-tuning)",
            r"• 6 Optuna-tuned ML models",
            r"• Random / Report / Study 5-fold",
            r"• Blind 23-cohort LOSO audit",
        ],
        ec=V.PALETTE["coral"], fc="#FEF2F2", body_fs=7.8,
    )
    _draw_card(
        x=x4, y=r2_y, w=r2_w, h=r2_h, hdr_h=1.08,
        title="Stage 4: Four-Fold Audits,\nUQ & Cross-Paradigm XAI",
        bullets=[
            r"• Feature ablation (native NaN)",
            r"• Tier-2 & notched stress tests",
            r"• Provenance MWU & $f_{c,\mathrm{std}}$ check",
            r"• Bolbolvand $U_{\mathrm{95}}$ & CQR 95% PI",
            r"• TreeSHAP vs. TabPFN SHAP",
            r"• 1D-ALE curves (95% CI)",
        ],
        ec=V.PALETTE["purple"], fc="#F5F3FF", body_fs=7.8,
    )
    _draw_card(
        x=x5, y=r2_y, w=r2_w, h=r2_h, hdr_h=1.08,
        title="Stage 5: Parametric Sweeps,\nContours, PySR & GUI",
        bullets=[
            r"• 100-mix $V_f$ sweeps (5 shapes)",
            r"• Aspect ratio & alignment gains",
            r"• 4 $\times$ 2D contour response maps",
            r"• Optimal steel fiber windows",
            r"• PySR closed-form equation",
            r"• Open-source Streamlit GUI",
        ],
        ec=V.PALETTE["amber"], fc="#FFFBEB", body_fs=7.8,
    )

    # Orthogonal connector arrow: Stage 2 bottom -> Stage 3 top
    mid_y = 6.48
    x_s2_mid = 11.30 + r1_w / 2.0
    x_s3_mid = x3 + r2_w / 2.0
    ax.plot(
        [x_s2_mid, x_s2_mid, x_s3_mid],
        [r1_y - 0.12, mid_y, mid_y],
        color=V.NEUTRALS["black"], lw=1.5, zorder=5,
    )
    ax.annotate(
        "", xy=(x_s3_mid, r2_y + r2_h + 0.12), xytext=(x_s3_mid, mid_y),
        arrowprops=dict(arrowstyle="-|>", color=V.NEUTRALS["black"], lw=1.6, mutation_scale=14),
        zorder=5,
    )

    # Horizontal arrows Stage 3 -> Stage 4 -> Stage 5
    for xa, xb in [(x3 + r2_w + 0.12, x4 - 0.12), (x4 + r2_w + 0.12, x5 - 0.12)]:
        ax.annotate(
            "", xy=(xb, r2_y + r2_h / 2.0), xytext=(xa, r2_y + r2_h / 2.0),
            arrowprops=dict(arrowstyle="-|>", color=V.NEUTRALS["black"], lw=1.6, mutation_scale=14),
            zorder=5,
        )

    V.save_pub_fig(fig, "Fig07_article_framework")


# =============================================================================
# FIG 08: 7-MODEL POLAR RADAR CHARTS FOR feq,150 (Random vs. Study-Grouped)
# =============================================================================
def plot_fig08(bench_summary: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=V.fig_size("double", aspect=0.48), subplot_kw=dict(polar=True)
    )
    metric_keys = ["R2", "RMSE", "MAE", "MAPE", "MSE"]
    metric_lbls = [r"$R^{\mathrm{2}}$", r"$1-\mathrm{RMSE}^*$", r"$1-\mathrm{MAE}^*$",
                   r"$1-\mathrm{MAPE}^*$", r"$1-\mathrm{MSE}^*$"]
    angles = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False).tolist()
    angles += angles[:1]

    for ax, cv_key, ttl in [
        (axes[0], "random", "Random 5-fold (optimistic baseline)"),
        (axes[1], "study", "Study-grouped 5-fold (blind cohorts)"),
    ]:
        data_cv = bench_summary["S2"][cv_key]
        # Compute min-max normalization across models for error metrics (higher = better)
        raw_mat = {k: [data_cv[m]["oof_metrics"][k] for m in C.MODEL_ORDER] for k in metric_keys}

        for m in C.MODEL_ORDER:
            vals = []
            for k in metric_keys:
                v = data_cv[m]["oof_metrics"][k]
                if k == "R2":
                    vals.append(max(0.0, min(1.0, v)))
                else:
                    lo, hi = min(raw_mat[k]), max(raw_mat[k])
                    # Map best error -> 0.95, worst error -> 0.25 for crisp radar separation
                    norm_v = 0.95 - 0.70 * ((v - lo) / max(hi - lo, 1e-9))
                    vals.append(norm_v)
            vals += vals[:1]
            is_flag = m == "TabPFN"
            is_cat = m == "CAT"
            ax.plot(
                angles, vals, color=V.MODEL_COLORS[m],
                lw=2.2 if is_flag else (1.7 if is_cat else 1.1),
                marker=V.MODEL_MARKERS[m], markersize=6.5 if is_flag else 4.2,
                zorder=6 if is_flag else (5 if is_cat else 3),
                label=C.MODEL_LABELS[m],
            )
            if is_flag:
                ax.fill(angles, vals, color=V.MODEL_COLORS[m], alpha=0.14, zorder=2)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_lbls, fontsize=8.2, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.25, 0.50, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7, color=V.NEUTRALS["mid"])
        ax.set_title(ttl, fontsize=9.5, pad=14)
        ax.grid(color=V.NEUTRALS["mid"], linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=8.2)
    V.add_panel_label(axes[0], "(a)", x=-0.16, y=1.10)
    V.add_panel_label(axes[1], "(b)", x=-0.16, y=1.10)
    fig.subplots_adjust(wspace=0.32, bottom=0.12)
    V.save_pub_fig(fig, "Fig08_radar_feq150")


# =============================================================================
# FIG 09: STRATEGY I vs. II SHOWDOWN & LEAKAGE RMSE INFLATION
# =============================================================================
def plot_fig09(bench_summary: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=V.fig_size("double", aspect=0.50))

    # (a) Strategy I vs. Strategy II final T_150 RMSE under Study-grouped 5-fold
    ax0 = axes[0]
    x = np.arange(len(C.MODEL_ORDER))
    w = 0.36
    s1_rmse = [bench_summary["S1"]["study"][m]["t150_metrics"]["RMSE"] for m in C.MODEL_ORDER]
    s2_rmse = [bench_summary["S2"]["study"][m]["t150_metrics"]["RMSE"] for m in C.MODEL_ORDER]

    ax0.bar(x - w / 2, s1_rmse, width=w, color=V.STRATEGY_COLORS["S1"], edgecolor="white",
            label=C.STRATEGY_LABELS["S1"])
    ax0.bar(x + w / 2, s2_rmse, width=w, color=V.STRATEGY_COLORS["S2"], edgecolor="white",
            label=C.STRATEGY_LABELS["S2"])
    for i, (r1, r2) in enumerate(zip(s1_rmse, s2_rmse)):
        red = (r1 - r2) / max(r1, 1e-8) * 100.0
        top_y = max(r1, r2) + 1.2
        ax0.text(i, top_y, f"{-red:+.1f}%", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold", color=V.PALETTE["teal"] if red > 0 else V.PALETTE["coral"])
    ax0.set_xticks(x)
    ax0.set_xticklabels([C.MODEL_LABELS[m] for m in C.MODEL_ORDER], rotation=30, ha="right", fontsize=8)
    y_upper = max(72.0, max(max(s1_rmse), max(s2_rmse)) * 1.28)
    ax0.set_ylim(0, y_upper)
    ax0.set_ylabel(r"Final $T_{\mathrm{150}}$ RMSE (J)")
    ax0.set_title(r"Study-grouped 5-fold: Strategy I vs. II ($T_{\mathrm{150}}$)", fontsize=9.2, pad=8)
    ax0.legend(loc="upper center", ncol=1, fontsize=7.4, frameon=False)
    V.soft_grid(ax0, axis="y")
    ax0.grid(False, axis="x")

    # (b) Leakage RMSE Inflation across CV Regimes on feq,150
    ax1 = axes[1]
    cv_keys = ["random", "report", "study", "loso"]
    y_pos = np.arange(len(C.MODEL_ORDER))
    max_x = 0.0
    for i, m in enumerate(C.MODEL_ORDER):
        vals = [bench_summary["S2"][ck][m]["oof_metrics"]["RMSE"] for ck in cv_keys]
        max_x = max(max_x, max(vals))
        ax1.plot([min(vals), max(vals)], [i, i], color=V.NEUTRALS["light"], lw=3.0, zorder=1)
        for ck, v in zip(cv_keys, vals):
            ax1.scatter(v, i, color=V.CV_COLORS[ck], s=48, edgecolors="white", lw=0.6,
                        zorder=4, label=C.CV_LABELS[ck] if i == 0 else None)
        infl = vals[2] / max(vals[0], 1e-8)
        ax1.text(max(vals) + 0.14, i, f"{infl:.2f}$\\times$", va="center", ha="left",
                 fontsize=7.4, fontweight="bold", color=V.PALETTE["navy"])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([C.MODEL_LABELS[m] for m in C.MODEL_ORDER], fontsize=8.2)
    ax1.set_xlim(0.0, max_x * 1.20)
    ax1.set_ylim(-0.6, len(C.MODEL_ORDER) - 0.4)
    ax1.set_xlabel(r"$f_{\mathrm{eq,150}}$ OOF RMSE (MPa)")
    ax1.set_title("Leakage-driven error inflation (Study / Random)", fontsize=9.2, pad=8)
    V.legend_outside(ax1, loc="upper center", ncol=2, bbox=(0.5, -0.20), fontsize=7.4)
    V.soft_grid(ax1, axis="x")
    ax1.grid(False, axis="y")

    V.label_panels(axes, x=-0.14, y=1.06)
    fig.subplots_adjust(wspace=0.34, bottom=0.24)
    V.save_pub_fig(fig, "Fig09_strategy_showdown_leakage")


# =============================================================================
# FIG 10: CHAMPION OBSERVED-PREDICTED SEQUENCE & RESIDUAL HISTOGRAMS
# =============================================================================
def plot_fig10(oof_df: pd.DataFrame, champ_key: str) -> None:
    fig = plt.figure(figsize=V.fig_size("double", aspect=0.62))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.65, 1.0], hspace=0.38, wspace=0.28)
    champ_lbl = C.MODEL_LABELS[champ_key]

    configs = [
        (0, C.TARGET_FEQ, f"S2_study_{champ_key}_feq", "MPa", "(a)", "(b)"),
        (1, C.TARGET_T, f"S2_study_{champ_key}_T150", "J", "(c)", "(d)"),
    ]
    for row_i, true_col, pred_col, unit, tag_l, tag_r in configs:
        obs = oof_df[true_col].values
        pred = oof_df[pred_col].values
        order = np.argsort(obs)
        idx = np.arange(1, len(obs) + 1)

        # Sequence comparison
        ax_l = fig.add_subplot(gs[row_i, 0])
        ax_l.plot(idx, obs[order], color=V.PALETTE["navy"], lw=1.6, label="Observed (sorted)")
        ax_l.plot(idx, pred[order], color=V.PALETTE["coral"], lw=1.0, alpha=0.85,
                  label=f"{champ_lbl} predicted")
        ax_l.fill_between(idx, obs[order], pred[order], color=V.PALETTE["coral"], alpha=0.14)
        ax_l.set_xlabel("Specimen index (sorted by observed value)")
        ax_l.set_ylabel(C.label(true_col))
        ax_l.legend(loc="upper left", fontsize=7.8)
        V.soft_grid(ax_l)
        V.add_panel_label(ax_l, tag_l, x=-0.10)

        # Residual histogram + Normal PDF
        ax_r = fig.add_subplot(gs[row_i, 1])
        res = pred - obs
        mu, sd = float(np.mean(res)), float(np.std(res, ddof=1))
        ax_r.hist(res, bins=22, density=True, color=V.PALETTE["steel"], alpha=0.55, edgecolor="white")
        xs = np.linspace(res.min(), res.max(), 200)
        ax_r.plot(xs, norm.pdf(xs, mu, sd), color=V.PALETTE["coral"], lw=1.6, label="Normal fit")
        ax_r.axvline(0.0, color=V.NEUTRALS["black"], ls="--", lw=0.9)
        ax_r.set_xlabel(f"Residual (Pred $-$ Obs, {unit})")
        ax_r.set_ylabel("Density")
        V.annotate_metrics(ax_r, {r"$\mu$": mu, r"$\sigma$": sd}, loc=(0.56, 0.94), fmt="{:.2f}", fontsize=7.6)
        V.soft_grid(ax_r)
        V.add_panel_label(ax_r, tag_r, x=-0.16)

    V.save_pub_fig(fig, "Fig10_error_histograms")


# =============================================================================
# FIG 11: JOINTGRID-STYLE 1:1 PARITY SCATTER WITH ERROR BANDS & 95% PI
# =============================================================================
def plot_fig11(oof_df: pd.DataFrame, audit_payload: Dict[str, Any], champ_key: str) -> None:
    fig = plt.figure(figsize=V.fig_size("double", aspect=0.50))
    outer = gridspec.GridSpec(1, 2, figure=fig, wspace=0.28)
    b_grp = _beam_group(oof_df["b"].values)
    b_cols = _beam_colors()
    pi_intervals = audit_payload["pi_store"]["intervals"]

    specs = [
        (0, C.TARGET_FEQ, f"S2_study_{champ_key}_feq", "feq_150", "(a)", "MPa"),
        (1, C.TARGET_T, f"S2_study_{champ_key}_T150", "Recon_T150", "(b)", "J"),
    ]
    for col_i, true_col, pred_col, pi_tgt, tag, unit in specs:
        sub_gs = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[0, col_i],
            width_ratios=[4.2, 1.0], height_ratios=[1.0, 4.2],
            hspace=0.05, wspace=0.05,
        )
        ax_main = fig.add_subplot(sub_gs[1, 0])
        ax_top = fig.add_subplot(sub_gs[0, 0], sharex=ax_main)
        ax_right = fig.add_subplot(sub_gs[1, 1], sharey=ax_main)

        obs = oof_df[true_col].values
        pred = oof_df[pred_col].values
        lo_lim = 0.0
        hi_lim = float(max(obs.max(), pred.max()) * 1.08)

        V.add_error_band(ax_main, (lo_lim, hi_lim), 20, color=V.NEUTRALS["mid"], alpha=0.10, ls=":", label=r"$\pm 20\%$ band")
        V.add_error_band(ax_main, (lo_lim, hi_lim), 15, color=V.PALETTE["steel"], alpha=0.12, ls="--", label=r"$\pm 15\%$ band")
        V.add_identity_line(ax_main, (lo_lim, hi_lim), color=V.NEUTRALS["black"], lw=1.0)

        # Plot 95% prediction interval whiskers if available for TabPFN or Conformal
        pi_key = f"{champ_key}_{pi_tgt}_cqr" if f"{champ_key}_{pi_tgt}_cqr" in pi_intervals else f"{champ_key}_{pi_tgt}_conformal"
        picp_val = None
        if pi_key in pi_intervals:
            lo_pi = pi_intervals[pi_key]["lo"]
            hi_pi = pi_intervals[pi_key]["hi"]
            picp_val = pi_intervals[pi_key]["picp"]
            yerr = np.vstack([np.maximum(pred - lo_pi, 0.0), np.maximum(hi_pi - pred, 0.0)])
            ax_main.errorbar(obs, pred, yerr=yerr, fmt="none", ecolor=V.NEUTRALS["mid"], elinewidth=0.45, alpha=0.35, zorder=2)

        for grp_lbl, clr in b_cols.items():
            m = b_grp == grp_lbl
            ax_main.scatter(obs[m], pred[m], c=clr, s=26, alpha=0.84, edgecolors="white", lw=0.45, zorder=4, label=grp_lbl)

        r2 = float(1.0 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2))
        rmse = float(np.sqrt(np.mean((obs - pred) ** 2)))
        mae = float(np.mean(np.abs(obs - pred)))
        mbox = {r"$R^{\mathrm{2}}$": r2, f"RMSE ({unit})": rmse, f"MAE ({unit})": mae}
        if picp_val is not None:
            mbox["PICP (%)"] = picp_val
        V.annotate_metrics(ax_main, mbox, loc=(0.04, 0.96), fmt="{:.2f}", fontsize=7.4)

        ax_main.set_xlabel(f"Observed {C.label(true_col)}")
        ax_main.set_ylabel(f"Predicted {C.label(true_col)}")
        V.keep_full_frame(ax_main)
        V.soft_grid(ax_main)
        if col_i == 0:
            ax_main.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.88)

        # Top marginal KDE
        xs = np.linspace(lo_lim, hi_lim, 200)
        kde_x = gaussian_kde(obs)(xs)
        ax_top.fill_between(xs, 0, kde_x, color=V.PALETTE["navy"], alpha=0.28)
        ax_top.plot(xs, kde_x, color=V.PALETTE["navy"], lw=1.2)
        ax_top.axis("off")
        V.add_panel_label(ax_top, tag, x=-0.16, y=0.95)

        # Right marginal KDE
        kde_y = gaussian_kde(pred)(xs)
        ax_right.fill_betweenx(xs, 0, kde_y, color=V.PALETTE["coral"], alpha=0.28)
        ax_right.plot(kde_y, xs, color=V.PALETTE["coral"], lw=1.2)
        ax_right.axis("off")

    V.save_pub_fig(fig, "Fig11_parity_scatter")


# =============================================================================
# FIG 12: FOUR-FOLD REVIEWER-GRADE ROBUSTNESS AUDITS (2x2 MASTER PANEL)
# =============================================================================
def plot_fig12(audit_payload: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=V.fig_size("double", aspect=0.78))

    # (a) Audit 1: Feature Ablation Ladder
    ax0 = axes[0, 0]
    a1 = audit_payload["audit_1_ablation"]
    steps = ["L1A", "L1A+L1B", "L1A+L1B+L3"]
    step_lbls = ["Layer 1A\n(base, $p=12$)", "L1A + L1B\n(core, $p=18$)", "L1A + L1B + L3\n(ext. NaN, $p=22$)"]
    x = np.arange(len(steps))
    w = 0.34
    for offset, m_key in [(-w / 2, "TabPFN"), (w / 2, "CAT")]:
        rmses = [a1[s][m_key]["metrics_feq"]["RMSE"] for s in steps]
        r2s = [a1[s][m_key]["metrics_feq"]["R2"] for s in steps]
        bars = ax0.bar(x + offset, rmses, width=w, color=V.MODEL_COLORS[m_key], edgecolor="white",
                       label=C.MODEL_LABELS[m_key])
        for b, r2v in zip(bars, r2s):
            ax0.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.12,
                     f"{r2v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                     color=V.NEUTRALS["black"])
    ax0.set_xticks(x)
    ax0.set_xticklabels(step_lbls, fontsize=7.6)
    ax0.set_ylim(0.0, 8.8)
    ax0.set_ylabel(r"$f_{\mathrm{eq,150}}$ RMSE (MPa)")
    ax0.set_title(r"Feature ablation (values above bars: $R^{\mathrm{2}}$)", fontsize=9.0)
    ax0.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    V.soft_grid(ax0, axis="y")
    ax0.grid(False, axis="x")

    # (b) Audit 2/5: LOSO 23-Cohort Residual Forest Plot
    ax1 = axes[0, 1]
    loso_df = audit_payload["loso_cohorts"]
    y_c = np.arange(len(loso_df))
    ax1.axvline(0.0, color=V.NEUTRALS["black"], ls="--", lw=0.9)
    ax1.errorbar(
        loso_df["TabPFN_feq_bias"], y_c, xerr=loso_df["TabPFN_feq_ci95"],
        fmt="o", color=V.MODEL_COLORS["TabPFN"], ecolor=V.PALETTE["coral"],
        markersize=3.8, elinewidth=0.9, capsize=2.0, label="TabPFN v2",
    )
    ax1.scatter(loso_df["CAT_feq_bias"], y_c, marker="D", s=16, color=V.MODEL_COLORS["CAT"],
                alpha=0.75, edgecolors="white", lw=0.3, label="CatBoost")
    ax1.set_yticks(y_c)
    ax1.set_yticklabels([f"{_clean_cohort_label(s)} ($n={n}$)" for s, n in zip(loso_df["Study_ID"], loso_df["n"])], fontsize=5.8)
    ax1.set_xlabel(r"LOSO cohort mean residual $\pm 95\%$ CI (MPa)")
    ax1.set_title("Leave-one-cohort-out bias forest (23 labs)", fontsize=9.0)
    ax1.legend(loc="lower right", fontsize=7.0)
    V.soft_grid(ax1, axis="x")
    ax1.grid(False, axis="y")

    # (c) Audit 3: Provenance Unbiasedness (Table/Vector vs. Raster)
    ax2 = axes[1, 0]
    p_test = audit_payload["audit_3_provenance"]["tests"]["TabPFN_feq_150"]
    tv_e = np.asarray(p_test["signed_err_tv"], dtype=float)
    ra_e = np.asarray(p_test["signed_err_raster"], dtype=float)
    parts = ax2.violinplot([tv_e, ra_e], positions=[0, 1], widths=0.62, showmeans=False, showextrema=False)
    for body, clr in zip(parts["bodies"], [V.PALETTE["navy"], V.PALETTE["amber"]]):
        body.set_facecolor(clr)
        body.set_alpha(0.32)
        body.set_edgecolor(clr)
    bp = ax2.boxplot([tv_e, ra_e], positions=[0, 1], widths=0.22, patch_artist=True, showfliers=False,
                     medianprops=dict(color="white", lw=1.4))
    for patch, clr in zip(bp["boxes"], [V.PALETTE["navy"], V.PALETTE["amber"]]):
        patch.set_facecolor(clr)
        patch.set_alpha(0.85)
    rng = np.random.default_rng(C.SEED)
    for pos, arr, clr in [(0, tv_e, V.PALETTE["navy"]), (1, ra_e, V.PALETTE["amber"])]:
        ax2.scatter(rng.normal(pos, 0.06, len(arr)), arr, s=11, c=clr, alpha=0.45, edgecolors="white", lw=0.2)
    ax2.axhline(0.0, color=V.NEUTRALS["black"], ls="--", lw=0.8)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([f"Table / Vector\n($n={len(tv_e)}$)", f"Raster / Digitized\n($n={len(ra_e)}$)"], fontsize=8)
    ax2.set_ylabel(r"OOF residual on $f_{\mathrm{eq,150}}$ (MPa)")
    ax2.set_title("Provenance unbiasedness audit (TabPFN v2)", fontsize=9.0)
    ax2.text(
        0.5, 0.94,
        f"Mann-Whitney $p = {p_test['mwu_p_signed']:.3f}$\nCliff's $\\delta = {p_test['cliffs_delta_signed']:+.3f}$ ({p_test['cliffs_mag_signed']})",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=V.NEUTRALS["grid"], lw=0.6),
    )
    V.soft_grid(ax2, axis="y")
    ax2.grid(False, axis="x")

    # (d) Audit 2A & 4: Tier-2 & fc_std Sensitivity
    ax3 = axes[1, 1]
    t8 = audit_payload["table_8"]
    conds = [
        ("Tier-1 Core\n($n=235$, $f_c$)", "Tier-1 Core Main (n=235)"),
        ("Tier 1+2\n($n=277$, $f_c$)", "Tier-1+2 Unnotched (n=277)"),
        ("Tier 1+2\n(eval on 235)", "Tier-1+2 Eval on Core-235"),
        ("Core ($n=235$)\nwith $f_{c,\\mathrm{std}}$", "fc_std (equiv. 100 mm cube)"),
    ]
    x_d = np.arange(len(conds))
    for offset, m_key in [(-w / 2, "TabPFN"), (w / 2, "CAT")]:
        vals = []
        for _, cond_str in conds:
            sub = t8[(t8["Condition"] == cond_str) & (t8["Model_Key"] == m_key)]
            vals.append(float(sub["feq_RMSE_MPa"].iloc[0]) if len(sub) else np.nan)
        bars = ax3.bar(x_d + offset, vals, width=w, color=V.MODEL_COLORS[m_key], edgecolor="white",
                       label=C.MODEL_LABELS[m_key])
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.12, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                         color=V.NEUTRALS["black"])
    ax3.set_xticks(x_d)
    ax3.set_xticklabels([c[0] for c in conds], fontsize=7.4)
    ax3.set_ylim(0.0, 9.2)
    ax3.set_ylabel(r"$f_{\mathrm{eq,150}}$ RMSE (MPa)")
    ax3.set_title(r"Evidence-tier & $f_{c,\mathrm{std}}$ sensitivity", fontsize=9.0)
    ax3.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    V.soft_grid(ax3, axis="y")
    ax3.grid(False, axis="x")

    V.label_panels(axes, x=-0.14, y=1.06)
    fig.subplots_adjust(hspace=0.38, wspace=0.34)
    V.save_pub_fig(fig, "Fig12_fourfold_audits")


# =============================================================================
# FIG 13: DUAL-TARGET ATTRIBUTION INVERSION & CROSS-PARADIGM SHAP CONSISTENCY
# =============================================================================
def plot_fig13(xai_payload: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=V.fig_size("double", aspect=0.44))
    xai = xai_payload["xai"]

    # (a) Feature Group Attribution Inversion
    ax0 = axes[0]
    gs = xai["group_shares"]
    bars_cfg = [
        ("Strategy I (TabPFN v2)", gs["S1_DirectT150_TabPFN"]),
        ("Strategy I (CatBoost)", gs["S1_DirectT150_CatBoost"]),
        ("Strategy II (TabPFN v2)", gs["S2_feq150_TabPFN"]),
        ("Strategy II (CatBoost)", gs["S2_feq150_CatBoost"]),
    ]
    y = np.arange(len(bars_cfg))[::-1]
    grp_cols = [
        ("Steel Fiber Attributes", V.PALETTE["teal"]),
        ("Matrix & Test Controls", V.PALETTE["amber"]),
        ("Absolute Beam Geometry", V.PALETTE["coral"]),
    ]
    lefts = np.zeros(len(bars_cfg))
    for g_name, clr in grp_cols:
        vals = np.array([b[1][g_name] for b in bars_cfg], dtype=float)
        ax0.barh(y, vals, left=lefts, color=clr, edgecolor="white", height=0.56, label=g_name)
        for yi, lf, v in zip(y, lefts, vals):
            if v >= 9.0:
                ax0.text(lf + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center",
                         fontsize=7.6, fontweight="bold", color="white")
        lefts += vals
    ax0.set_yticks(y)
    ax0.set_yticklabels([b[0] for b in bars_cfg], fontsize=8)
    ax0.set_xlim(0, 100)
    ax0.set_xlabel("Share of global mean |SHAP| attribution (%)")
    ax0.set_title("Attribution inversion: Geometry $\\rightarrow$ Steel fibers", fontsize=9.2)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7.0)
    V.soft_grid(ax0, axis="x")
    ax0.grid(False, axis="y")

    # (b) Cross-Paradigm SHAP Consistency (CatBoost vs. TabPFN v2 on feq,150)
    ax1 = axes[1]
    rk = xai["rank_df_s2"]
    x_v = rk["CatBoost_Share_%"].values
    y_v = rk["TabPFN_Share_%"].values
    lim = max(x_v.max(), y_v.max()) * 1.15
    V.add_identity_line(ax1, (0.0, lim), color=V.NEUTRALS["mid"], lw=1.0)
    ax1.scatter(x_v, y_v, s=46, c=V.PALETTE["navy"], edgecolors="white", lw=0.6, zorder=4)
    for _, r in rk.head(7).iterrows():
        ax1.annotate(
            C.label(r["Feature"], short=True),
            (r["CatBoost_Share_%"], r["TabPFN_Share_%"]),
            xytext=(4, 3), textcoords="offset points", fontsize=7.5, fontweight="bold",
            color=V.PALETTE["coral"],
        )
    rho = xai["cross_paradigm_spearman_rho"]
    pval = xai["cross_paradigm_spearman_p"]
    ax1.text(
        0.05, 0.94,
        f"Spearman $\\rho = {rho:.3f}$\n$p = {pval:.1e}$",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=V.NEUTRALS["grid"], lw=0.6),
    )
    ax1.set_xlabel("CatBoost TreeSHAP importance share (%)")
    ax1.set_ylabel("TabPFN v2 Permutation SHAP share (%)")
    ax1.set_title(r"Cross-paradigm consistency ($f_{\mathrm{eq,150}}$)", fontsize=9.2)
    V.keep_full_frame(ax1)
    V.soft_grid(ax1)

    V.label_panels(axes, x=-0.15, y=1.05)
    fig.subplots_adjust(wspace=0.32, bottom=0.18)
    V.save_pub_fig(fig, "Fig13_feature_importance_inversion")


# =============================================================================
# FIG 14: GLOBAL SHAP BEESWARM (a. feq,150; b. Reconstructed T_150)
# =============================================================================
def _draw_beeswarm(
    ax,
    shap_mat: np.ndarray,
    df_feat: pd.DataFrame,
    feature_cols: List[str],
    top_k: int = 12,
    xlabel: str = "",
) -> Any:
    """Custom publication-grade Beeswarm plot strictly adhering to viz_style."""
    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k][::-1]
    rng = np.random.default_rng(C.SEED)

    sc_last = None
    ax.axvline(0.0, color=V.NEUTRALS["black"], lw=0.9, ls="--", zorder=1)
    for row_i, feat_i in enumerate(order):
        col = feature_cols[feat_i]
        sv = shap_mat[:, feat_i]
        raw = df_feat[col]
        if pd.api.types.is_numeric_dtype(raw):
            vals = raw.to_numpy(dtype=float)
        else:
            vals = pd.Categorical(raw.astype(str)).codes.astype(float)
        lo, hi = np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)
        c_norm = np.clip((vals - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        # Density-modulated vertical jitter
        jit = rng.normal(0.0, 0.14, size=len(sv))
        sc_last = ax.scatter(
            sv, np.full_like(sv, row_i, dtype=float) + np.clip(jit, -0.32, 0.32),
            c=c_norm, cmap=V.CMAP_SHAP, vmin=0.0, vmax=1.0,
            s=14, alpha=0.80, edgecolors="none", zorder=3,
        )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([C.label(feature_cols[i], short=True) for i in order], fontsize=8.2)
    ax.set_xlabel(xlabel)
    V.soft_grid(ax, axis="x")
    ax.grid(False, axis="y")
    return sc_last


def plot_fig14(df_core: pd.DataFrame, xai_payload: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=V.fig_size("double", aspect=0.48))
    xai = xai_payload["xai"]

    sc0 = _draw_beeswarm(
        axes[0], xai["shap_cat_s2"], df_core, xai["features_s2"],
        top_k=12, xlabel=r"SHAP value on $f_{\mathrm{eq,150}}$ (MPa)",
    )
    axes[0].set_title(r"Global attribution: $f_{\mathrm{eq,150}}$", fontsize=9.5)

    sc1 = _draw_beeswarm(
        axes[1], xai["shap_cat_s2_recon_t"], df_core, xai["features_s2"],
        top_k=12, xlabel=r"SHAP value on reconstructed $T_{\mathrm{150}}$ (J)",
    )
    axes[1].set_title(r"Global attribution: reconstructed $T_{\mathrm{150}}$", fontsize=9.5)

    cb = V.colorbar(fig, sc1, axes[1], label="Feature value", shrink=0.85, pad=0.03)
    cb.set_ticks([0.05, 0.95])
    cb.set_ticklabels(["Low", "High"])

    V.label_panels(axes, x=-0.18, y=1.04)
    fig.subplots_adjust(wspace=0.38)
    V.save_pub_fig(fig, "Fig14_shap_beeswarm")


# =============================================================================
# FIG 15: 235-SAMPLE SHAP HEATMAP + 6-PANEL 1D-ALE CURVES (95% BOOTSTRAP CI)
# =============================================================================
def plot_fig15(df_core: pd.DataFrame, xai_payload: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=V.fig_size("double", aspect=0.72))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.45], wspace=0.28)

    xai = xai_payload["xai"]
    ale_tab = xai_payload["ale"]["TabPFN"]
    ale_cat = xai_payload["ale"]["CAT"]

    # Left: Ordered 235-sample SHAP Heatmap (top 10 features) + f(x) curve on top
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.0, 3.6], hspace=0.06)
    ax_fx = fig.add_subplot(left_gs[0, 0])
    ax_hm = fig.add_subplot(left_gs[1, 0], sharex=ax_fx)

    pred_cat = xai["pred_catboost_s2_all"]
    s_order = np.argsort(pred_cat)
    shap_s2 = xai["shap_cat_s2"][s_order]
    top10 = np.argsort(np.mean(np.abs(shap_s2), axis=0))[::-1][:10]
    mat = shap_s2[:, top10].T
    vmax = float(np.percentile(np.abs(mat), 97))

    ax_fx.plot(np.arange(len(s_order)), pred_cat[s_order], color=V.PALETTE["navy"], lw=1.4)
    ax_fx.axhline(pred_cat.mean(), color=V.NEUTRALS["mid"], ls="--", lw=0.8)
    ax_fx.set_ylabel(r"$\hat{f}_{\mathrm{eq,150}}$", fontsize=8.5)
    ax_fx.tick_params(labelbottom=False)
    V.soft_grid(ax_fx, axis="y")
    V.add_panel_label(ax_fx, "(a)", x=-0.18, y=1.08)

    im = ax_hm.imshow(mat, aspect="auto", cmap=V.CMAP_DIV, vmin=-vmax, vmax=vmax)
    ax_hm.set_yticks(range(len(top10)))
    ax_hm.set_yticklabels([C.label(xai["features_s2"][i], short=True) for i in top10], fontsize=7.6)
    ax_hm.set_xlabel("Specimens ordered by predicted strength ($n=235$)")
    V.style_heatmap_axis(ax_hm)
    V.colorbar(fig, im, ax_hm, label="SHAP (MPa)", shrink=0.75, pad=0.03)

    # Right: 3x2 1D-ALE curves with 95% Bootstrap CI & Inflection Arrows
    right_gs = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[0, 1], hspace=0.46, wspace=0.30)
    ale_feats = ["Vf", "Aspect_Ratio", "RI", "Lf_over_b", "fc_raw", "phi_def"]
    tags = ["(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]

    for idx, (feat, tag) in enumerate(zip(ale_feats, tags)):
        ax = fig.add_subplot(right_gs[idx // 2, idx % 2])
        dt = ale_tab[feat]
        dc = ale_cat[feat]
        ax.axhline(0.0, color=V.NEUTRALS["mid"], ls=":", lw=0.8)
        ax.fill_between(dt["x_mid"], dt["ci_lo"], dt["ci_hi"], color=V.PALETTE["coral"], alpha=0.18, lw=0)
        ax.plot(dt["x_mid"], dt["ale"], color=V.PALETTE["coral"], lw=1.7, label="TabPFN v2 (95% CI)")
        ax.plot(dc["x_mid"], dc["ale"], color=V.PALETTE["teal"], lw=1.2, ls="--", label="CatBoost")
        # Rug plot of actual data distribution
        x_obs = df_core[feat].values
        ymin = min(dt["ci_lo"].min(), dc["ale"].min())
        ax.plot(x_obs, np.full_like(x_obs, ymin - 0.12 * (dt["ci_hi"].max() - ymin + 0.5)),
                "|", color=V.NEUTRALS["black"], markersize=3, alpha=0.25)

        # Inflection annotation on Vf & Lf/b
        if feat in ("Vf", "Lf_over_b"):
            inf_x = dt["inflection_x"]
            ax.axvline(inf_x, color=V.PALETTE["navy"], ls="--", lw=0.9, alpha=0.8)
            ax.text(inf_x, ax.get_ylim()[1] * 0.88, f" {inf_x:.2f}", fontsize=6.8,
                    fontweight="bold", color=V.PALETTE["navy"], va="top")

        ax.set_xlabel(C.label(feat), fontsize=8.4)
        if idx % 2 == 0:
            ax.set_ylabel("ALE (MPa)", fontsize=8.4)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.88)
        V.soft_grid(ax)
        V.add_panel_label(ax, tag, x=-0.22, y=1.08, fontsize=9.5)

    V.save_pub_fig(fig, "Fig15_shap_heatmap_and_ale")


# =============================================================================
# FIG 16: 100-MIX VIRTUAL PARAMETRIC FIBER SWEEP (5 MORPHOLOGIES x Vf)
# =============================================================================
def plot_fig16(xai_payload: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 5, figsize=V.fig_size("double", aspect=0.52), sharex=True, sharey="row")
    sw = xai_payload["sweeps"]["sweep_100"]
    vf = sw["vf_grid"]
    shapes = ["Straight", "Hooked", "Twisted", "Corrugated", "Hybrid"]

    for row_i, (tgt_key, y_lbl) in enumerate([("feq", C.label("feq_150")), ("T150", C.label("T_150"))]):
        for col_i, sh in enumerate(shapes):
            ax = axes[row_i, col_i]
            mat = sw["TabPFN"][sh][tgt_key]  # shape (100, 36)
            clr = V.SHAPE_COLORS[sh]
            # 100 individual translucent matrix trajectories
            for r in range(mat.shape[0]):
                ax.plot(vf, mat[r], color=clr, alpha=0.07, lw=0.6)
            q25, med, q75 = np.percentile(mat, [25, 50, 75], axis=0)
            mean_v = mat.mean(axis=0)
            ax.fill_between(vf, q25, q75, color=clr, alpha=0.22, lw=0)
            ax.plot(vf, mean_v, color=clr, lw=2.0, label="Mean")
            ax.plot(vf, med, color=V.NEUTRALS["black"], lw=1.0, ls="--", label="Median")

            if row_i == 0:
                ax.set_title(sh, fontsize=9.2, color=clr)
            else:
                ax.set_xlabel(C.label("Vf"), fontsize=8.5)
            if col_i == 0:
                ax.set_ylabel(y_lbl, fontsize=9.0)
            V.soft_grid(ax)

    V.add_panel_label(axes[0, 0], "(a)", x=-0.34, y=1.08)
    V.add_panel_label(axes[1, 0], "(b)", x=-0.34, y=1.08)
    axes[0, -1].legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.88)
    fig.subplots_adjust(hspace=0.16, wspace=0.10)
    V.save_pub_fig(fig, "Fig16_100mix_fiber_sweep")


# =============================================================================
# FIG 17: FIXED BENCHMARK PARAMETRIC STUDY (SHAPE, ASPECT RATIO & ALIGNMENT)
# =============================================================================
def plot_fig17(xai_payload: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=V.fig_size("double", aspect=0.40))
    fb = xai_payload["sweeps"]["fixed_benchmarks"]
    std_b = fb["Standard_140MPa"]
    stm_b = fb["Steam_180MPa"]

    # (a) Five fiber morphologies at Vf = 2.0% (Standard 140 MPa vs. Steam 180 MPa)
    ax0 = axes[0]
    shapes = ["Straight", "Corrugated", "Hooked", "Twisted", "Hybrid"]
    vf_idx2 = int(np.argmin(np.abs(std_b["vf_fine"] - 2.0)))
    v_std = [float(std_b["shape_curves"][s]["feq"][vf_idx2]) for s in shapes]
    v_stm = [float(stm_b["shape_curves"][s]["feq"][vf_idx2]) for s in shapes]
    x = np.arange(len(shapes))
    w = 0.36
    ax0.bar(x - w / 2, v_std, width=w, color=V.PALETTE["steel"], edgecolor="white", label="Standard (140 MPa)")
    ax0.bar(x + w / 2, v_stm, width=w, color=V.PALETTE["coral"], edgecolor="white", label="Steam (180 MPa)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(shapes, rotation=28, ha="right", fontsize=7.8)
    ax0.set_ylabel(C.label("feq_150"))
    ax0.set_title(r"Morphology ranking ($V_f=2\%$)", fontsize=9.2)
    ax0.legend(loc="upper left", fontsize=7.0)
    V.soft_grid(ax0, axis="y")
    ax0.grid(False, axis="x")

    # (b) Aspect ratio gradient (50, 65, 80, 100) under Steam 180 MPa
    ax1 = axes[1]
    ar_cols = [V.PALETTE["slate"], V.PALETTE["steel"], V.PALETTE["teal"], V.PALETTE["coral"]]
    for ar_v, clr in zip(stm_b["ar_levels"], ar_cols):
        ax1.plot(stm_b["vf_fine"], stm_b["ar_curves"][ar_v], color=clr, lw=1.7,
                 marker="o", markersize=3.2, label=rf"$L_f/d_f = {int(ar_v)}$")
    ax1.set_xlabel(C.label("Vf"))
    ax1.set_ylabel(C.label("feq_150"))
    ax1.set_title("Aspect ratio gradient (180 MPa)", fontsize=9.2)
    ax1.legend(loc="lower right", fontsize=7.2)
    V.soft_grid(ax1)

    # (c) Random vs. Aligned orientation gain (%) across Vf
    ax2 = axes[2]
    vf_a = stm_b["vf_align"]
    x_a = np.arange(len(vf_a))
    ax2.bar(x_a - w / 2, stm_b["align_random"], width=w, color=V.PALETTE["slate"], edgecolor="white", label="Random")
    bars_al = ax2.bar(x_a + w / 2, stm_b["align_aligned"], width=w, color=V.PALETTE["teal"], edgecolor="white", label="Aligned")
    for i, (b_bar, g_pct) in enumerate(zip(bars_al, stm_b["align_gain_pct"])):
        ax2.text(i, max(stm_b["align_random"][i], stm_b["align_aligned"][i]) + 0.5,
                 f"{g_pct:+.1f}%", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold", color=V.PALETTE["teal"])
    ax2.set_xticks(x_a)
    ax2.set_xticklabels([f"{v:.1f}%" for v in vf_a], fontsize=8)
    ax2.set_ylim(0, max(stm_b["align_aligned"].max(), stm_b["align_random"].max()) * 1.22)
    ax2.set_xlabel(C.label("Vf"))
    ax2.set_ylabel(C.label("feq_150"))
    ax2.set_title("Alignment toughening gain", fontsize=9.2)
    ax2.legend(loc="upper left", fontsize=7.2)
    V.soft_grid(ax2, axis="y")
    ax2.grid(False, axis="x")

    V.label_panels(axes, x=-0.17, y=1.06)
    fig.subplots_adjust(wspace=0.32)
    V.save_pub_fig(fig, "Fig17_fixed_mix_parametric")


# =============================================================================
# FIG 18: 2D CONTOUR OPTIMIZATION + PySR PARETO FRONT + FORMULA VALIDATION
# =============================================================================
def plot_fig18(df_core: pd.DataFrame, xai_payload: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=V.fig_size(210.0, height_mm=145.0))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.54, hspace=0.44)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])

    contours = xai_payload["contours"]
    pysr = xai_payload["pysr"]

    contour_specs = [
        (axes[0, 0], "Vf_vs_AR", (1.8, 3.0, 75, 100), "(a)"),
        (axes[0, 1], "Lf_vs_df", (18, 32, 0.16, 0.32), "(b)"),
        (axes[0, 2], "phidef_vs_fc", (0.35, 0.85, 165, 205), "(c)"),
        (axes[1, 0], "Lfb_vs_Vf", (0.16, 0.32, 1.8, 3.0), "(d)"),
    ]

    for ax, key, win_box, tag in contour_specs:
        s = contours[key]
        cf = ax.contourf(s["X"], s["Y"], s["Z_tabpfn"], levels=14, cmap=V.CMAP_SEQ)
        cs = ax.contour(s["X"], s["Y"], s["Z_tabpfn"], levels=7, colors="white", linewidths=0.65, alpha=0.85)
        ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.0f", colors="white")

        # Overlay actual experimental observations
        ax.scatter(
            df_core[s["x_col"]], df_core[s["y_col"]],
            s=10, c="white", edgecolors=V.NEUTRALS["black"], lw=0.35, alpha=0.55, zorder=4,
        )
        # Highlight optimal engineering window
        wx0, wx1, wy0, wy1 = win_box
        rect = mpatches.Rectangle(
            (wx0, wy0), wx1 - wx0, wy1 - wy0,
            fill=False, edgecolor=V.PALETTE["amber"], ls="--", lw=1.4, zorder=5,
        )
        ax.add_patch(rect)
        ax.set_xlabel(C.label(s["x_col"]), fontsize=8.5)
        ax.set_ylabel(C.label(s["y_col"]), fontsize=8.5, labelpad=3)
        V.keep_full_frame(ax)
        ax.grid(False)
        cb = V.colorbar(fig, cf, ax, label=r"$f_{\mathrm{eq,150}}$", shrink=0.86, pad=0.025, aspect=18)
        cb.set_label(r"$f_{\mathrm{eq,150}}$", fontsize=8.0, fontweight="bold", labelpad=3)
        cb.ax.tick_params(labelsize=7.4)
        V.add_panel_label(ax, tag, x=-0.16, y=1.08)

    # (e) PySR Complexity vs. Loss Pareto Front
    ax_p = axes[1, 1]
    pdf = pysr["pareto_df"].sort_values("complexity")
    ax_p.plot(pdf["complexity"], pdf["loss"], color=V.PALETTE["navy"], lw=1.6, marker="o",
              markersize=4.5, label="Pareto frontier")
    sel_c = pysr["selected_complexity"]
    sel_row = pdf.loc[(pdf["complexity"] - sel_c).abs().idxmin()]
    ax_p.scatter([sel_row["complexity"]], [sel_row["loss"]], color=V.PALETTE["coral"],
                 s=110, marker="*", edgecolors="white", lw=0.6, zorder=6,
                 label=f"Selected elbow ($C={int(sel_row['complexity'])}$)")
    ax_p.set_xlabel("Symbolic expression complexity", fontsize=8.5)
    ax_p.set_ylabel(r"MSE loss ($\mathrm{MPa}^{\mathrm{2}}$)", fontsize=8.5, labelpad=3)
    ax_p.set_title("PySR Pareto front", fontsize=9.0, pad=6)
    ax_p.legend(loc="upper right", fontsize=7.2)
    V.soft_grid(ax_p)
    V.add_panel_label(ax_p, "(e)", x=-0.16, y=1.08)

    # (f) PySR Closed-Form Formula 1:1 Study-Grouped OOF Parity Validation
    ax_v = axes[1, 2]
    obs = df_core[C.TARGET_FEQ].values
    pred_f = np.asarray(pysr["oof_pred_feq"], dtype=float)
    hi_l = float(max(obs.max(), pred_f.max()) * 1.08)
    V.add_error_band(ax_v, (0.0, hi_l), 20, color=V.NEUTRALS["mid"], alpha=0.14, ls="--", label=r"$\pm 20\%$ band")
    V.add_identity_line(ax_v, (0.0, hi_l), color=V.NEUTRALS["black"], lw=1.0)
    ax_v.scatter(obs, pred_f, c=V.MODEL_COLORS["PySR"], s=24, alpha=0.80, edgecolors="white", lw=0.45, zorder=4)
    mf = pysr["metrics_feq_study5"]
    V.annotate_metrics(ax_v, {r"$R^{\mathrm{2}}$": mf["R2"], "RMSE": mf["RMSE"], "MAE": mf["MAE"]},
                       loc=(0.04, 0.96), fmt="{:.2f}", fontsize=7.4)
    ax_v.set_xlabel(f"Observed {C.label('feq_150')}", fontsize=8.5)
    ax_v.set_ylabel(f"Formula {C.label('feq_150')}", fontsize=8.5, labelpad=3)
    ax_v.set_title("Explicit formula Study-CV", fontsize=9.0, pad=6)
    V.keep_full_frame(ax_v)
    V.soft_grid(ax_v)
    V.add_panel_label(ax_v, "(f)", x=-0.16, y=1.08)

    V.save_pub_fig(fig, "Fig18_contours_formula_design")


# =============================================================================
# MAIN MASTER PLOTTING DISPATCHER
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    C.ensure_dirs()
    V.set_pub_style("paper")

    logger.info("=" * 82)
    logger.info("STAGE 5 | GENERATING ALL 17 PUBLICATION FIGURES (Fig02 -> Fig18, 600 DPI + PDF)")
    logger.info("=" * 82)

    df_full = pd.read_parquet(C.FEATURES_PARQUET)
    df_core = df_full.loc[C.core_mask(df_full)].reset_index(drop=True)
    oof_df = pd.read_parquet(C.CACHE_DIR / "benchmark_oof_predictions.parquet")
    with open(C.CACHE_DIR / "benchmark_results_summary.json", "r", encoding="utf-8") as f:
        bench_summary = json.load(f)
    audit_payload = joblib.load(C.CACHE_DIR / "audit_uq_results.joblib")
    xai_payload = joblib.load(C.CACHE_DIR / "xai_design_results.joblib")

    champ_key = bench_summary.get("champion_overall_study5_feq150", "TabPFN")
    # Use flagship TabPFN v2 for Fig10/Fig11 when 95% posterior CQR intervals are cached
    uq_focus_key = "TabPFN" if "TabPFN_feq_150_cqr" in audit_payload["pi_store"]["intervals"] else champ_key
    logger.info(
        f"Study-5Fold Top Model: {C.MODEL_LABELS.get(champ_key, champ_key)} | "
        f"Flagship UQ Parity Model: {C.MODEL_LABELS.get(uq_focus_key, uq_focus_key)}"
    )

    tasks: List[Tuple[str, Any]] = [
        ("Fig02_dataset_overview", lambda: plot_fig02(df_full, df_core)),
        ("Fig03_correlation_confounding", lambda: plot_fig03(df_core)),
        ("Fig04_size_collapse", lambda: plot_fig04(df_core)),
        ("Fig05_fold_balance", lambda: plot_fig05(oof_df)),
        ("Fig06_cv_protocol_schematic", plot_fig06),
        ("Fig07_article_framework", plot_fig07),
        ("Fig08_radar_feq150", lambda: plot_fig08(bench_summary)),
        ("Fig09_strategy_showdown_leakage", lambda: plot_fig09(bench_summary)),
        ("Fig10_error_histograms", lambda: plot_fig10(oof_df, uq_focus_key)),
        ("Fig11_parity_scatter", lambda: plot_fig11(oof_df, audit_payload, uq_focus_key)),
        ("Fig12_fourfold_audits", lambda: plot_fig12(audit_payload)),
        ("Fig13_feature_importance_inversion", lambda: plot_fig13(xai_payload)),
        ("Fig14_shap_beeswarm", lambda: plot_fig14(df_core, xai_payload)),
        ("Fig15_shap_heatmap_and_ale", lambda: plot_fig15(df_core, xai_payload)),
        ("Fig16_100mix_fiber_sweep", lambda: plot_fig16(xai_payload)),
        ("Fig17_fixed_mix_parametric", lambda: plot_fig17(xai_payload)),
        ("Fig18_contours_formula_design", lambda: plot_fig18(df_core, xai_payload)),
    ]

    for fig_name, fn in tasks:
        tf = time.perf_counter()
        fn()
        logger.info(f"  [OK] {fig_name:<36} ({time.perf_counter()-tf:.2f}s)")

    logger.info("=" * 82)
    logger.info(
        f"STAGE 5 COMPLETED! All 17 figures (PNG 600 DPI + PDF) verified & saved to {C.FIGURES_DIR} "
        f"in {time.perf_counter()-t0:.1f}s."
    )
    logger.info("=" * 82)


if __name__ == "__main__":
    main()
