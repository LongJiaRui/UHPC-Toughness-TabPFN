# -*- coding: utf-8 -*-
"""
viz_style.py
============
Unified Construction and Building Materials / Nature-family figure style.

* Colour-blind-friendly academic palette (7 core colours + derived colormaps)
* Times New Roman typography (fallback DejaVu Serif) with STIX mathtext
* Exact font-size hierarchy: title 11 bold | label 10 bold | ticks/legend 8.5
* Open (top/right-less) axes by default; full 0.8-pt frame on demand
* Soft dashed grid (alpha = 0.30)
* Bold panel tags (a), (b), (c) in the upper-left corner
* save_pub_fig(): 600-dpi PNG + editable vector PDF into outputs/figures/,
  with an automatic text audit (no CJK glyphs, no raw CSV variable names)

Usage
-----
    from viz_style import set_pub_style, save_pub_fig, PALETTE, fig_size
    set_pub_style()
    fig, ax = plt.subplots(figsize=fig_size("single"))
    ...
    save_pub_fig(fig, "Fig04_size_collapse")
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from string import ascii_lowercase
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from config import (FIGURES_DIR, FEATURE_LABELS, FEATURE_SYMBOLS, METRIC_LABELS,
                        MODEL_LABELS, MODEL_ORDER, ensure_dirs)
except ImportError:  # executed as package module
    from src.config import (FIGURES_DIR, FEATURE_LABELS, FEATURE_SYMBOLS, METRIC_LABELS,
                            MODEL_LABELS, MODEL_ORDER, ensure_dirs)

# =============================================================================
# 1. COLOUR SYSTEM
# =============================================================================
PALETTE: Dict[str, str] = {
    "navy":   "#1B365D",   # Deep Navy
    "steel":  "#2E86AB",   # Steel Blue
    "coral":  "#C84B31",   # Coral Crimson
    "teal":   "#1D7874",   # Emerald Teal
    "amber":  "#D97706",   # Warm Amber
    "purple": "#6D597A",   # Muted Purple
    "slate":  "#475569",   # Neutral Slate
}
PALETTE_LIST: List[str] = list(PALETTE.values())

# Auxiliary neutrals
NEUTRALS: Dict[str, str] = {
    "black": "#1F2937", "grid": "#CBD5E1", "light": "#E2E8F0",
    "paper": "#FFFFFF", "mid": "#94A3B8",
}

# Fixed model -> colour mapping (identical in every figure of the paper)
MODEL_COLORS: Dict[str, str] = {
    "GBDT":   PALETTE["slate"],
    "XGB":    PALETTE["steel"],
    "CAT":    PALETTE["teal"],
    "LGBM":   PALETTE["amber"],
    "ERT":    PALETTE["purple"],
    "DNN":    PALETTE["navy"],
    "TabPFN": PALETTE["coral"],     # flagship = the warm accent
    "TabICL": "#9C6644",
    "PySR":   "#3F6212",
}
MODEL_MARKERS: Dict[str, str] = {
    "GBDT": "o", "XGB": "s", "CAT": "D", "LGBM": "^",
    "ERT": "v", "DNN": "P", "TabPFN": "*", "TabICL": "X", "PySR": "h",
}
STRATEGY_COLORS: Dict[str, str] = {"S1": PALETTE["slate"], "S2": PALETTE["coral"]}
TARGET_COLORS: Dict[str, str] = {"feq_150": PALETTE["steel"], "T_150": PALETTE["navy"]}
SHAPE_COLORS: Dict[str, str] = {
    "Straight": PALETTE["steel"], "Hooked": PALETTE["coral"], "Twisted": PALETTE["teal"],
    "Corrugated": PALETTE["amber"], "Hybrid": PALETTE["purple"], "Unknown": PALETTE["slate"],
}
CV_COLORS: Dict[str, str] = {
    "random": PALETTE["amber"], "report": PALETTE["steel"],
    "study": PALETTE["navy"], "loso": PALETTE["teal"],
}
TIER_COLORS: Dict[str, str] = {"main": PALETTE["navy"], "sensitivity": PALETTE["amber"]}


def _register_cmap(name: str, colors: Sequence[str], n: int = 256) -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list(name, [to_rgb(c) for c in colors], N=n)
    try:
        mpl.colormaps.register(cmap, name=name, force=True)
    except Exception:  # noqa: BLE001
        pass
    return cmap


# Diverging (correlation, SHAP sign): navy - white - crimson
CMAP_DIV = _register_cmap("uhpc_div", [PALETTE["navy"], PALETTE["steel"], "#F8FAFC",
                                       "#E9A28F", PALETTE["coral"]])
# Sequential (density, contour response): white - teal - navy
CMAP_SEQ = _register_cmap("uhpc_seq", ["#F8FAFC", "#A7D3CF", PALETTE["teal"], PALETTE["navy"]])
# Sequential warm (error, uncertainty): white - amber - crimson
CMAP_WARM = _register_cmap("uhpc_warm", ["#FFFBEB", "#FBBF24", PALETTE["amber"], PALETTE["coral"]])
# SHAP feature-value colouring: low (steel) -> high (crimson)
CMAP_SHAP = _register_cmap("uhpc_shap", [PALETTE["steel"], "#B8A9C9", PALETTE["coral"]])


def get_colors(n: int) -> List[str]:
    """First n palette colours (cycled if n > 7)."""
    return [PALETTE_LIST[i % len(PALETTE_LIST)] for i in range(n)]


def model_color(key: str) -> str:
    return MODEL_COLORS.get(key, PALETTE["slate"])


# =============================================================================
# 2. TYPOGRAPHY & FIGURE GEOMETRY
# =============================================================================
FONT_SIZES: Dict[str, float] = {
    "title": 11, "label": 10, "tick": 8.5, "legend": 8.5,
    "panel": 11, "annot": 8, "small": 7.5,
}
LINE_WIDTHS: Dict[str, float] = {"axes": 0.8, "frame": 0.8, "grid": 0.5, "line": 1.5}

MM_PER_INCH = 25.4
# Elsevier (CBM) artwork widths: single 90 mm, 1.5-column 140 mm, double 190 mm
COLUMN_WIDTH_MM: Dict[str, float] = {"single": 90.0, "onehalf": 140.0, "double": 190.0}
GOLDEN = 0.618


def mm2in(mm: float) -> float:
    return mm / MM_PER_INCH


def fig_size(width: str | float = "double", aspect: float = GOLDEN,
             height_mm: Optional[float] = None) -> Tuple[float, float]:
    """Figure size in inches. width: 'single'|'onehalf'|'double' or mm value."""
    w_mm = COLUMN_WIDTH_MM[width] if isinstance(width, str) else float(width)
    h_mm = height_mm if height_mm is not None else w_mm * aspect
    return mm2in(w_mm), mm2in(h_mm)


def _available_fonts() -> set:
    return {f.name for f in font_manager.fontManager.ttflist}


def _pick_serif() -> Tuple[str, str]:
    """Return (serif family, mathtext fontset)."""
    if "Times New Roman" in _available_fonts():
        return "Times New Roman", "stix"     # STIX glyphs are Times-metric compatible
    warnings.warn("Times New Roman not found - falling back to DejaVu Serif.")
    return "DejaVu Serif", "dejavuserif"


def set_pub_style(context: str = "paper") -> None:
    """Apply the global CBM / Nature publication style (call once per script)."""
    family, mathset = _pick_serif()
    scale = {"paper": 1.0, "talk": 1.25}.get(context, 1.0)
    fs = {k: v * scale for k, v in FONT_SIZES.items()}

    mpl.rcdefaults()
    mpl.rcParams.update({
        # ---------------- fonts ----------------
        "font.family": "serif",
        "font.serif": [family, "Times New Roman", "Times", "DejaVu Serif"],
        "font.size": fs["tick"],
        "mathtext.fontset": mathset,
        "mathtext.default": "it",       # italic symbols; digits/units via \mathrm{} or plain text
        "axes.unicode_minus": False,
        "axes.titlesize": fs["title"],
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.labelsize": fs["label"],
        "axes.labelweight": "bold",
        "axes.labelpad": 3.5,
        "xtick.labelsize": fs["tick"],
        "ytick.labelsize": fs["tick"],
        "legend.fontsize": fs["legend"],
        "legend.title_fontsize": fs["legend"],
        "figure.titlesize": fs["title"] + 1,
        "figure.titleweight": "bold",
        # ---------------- axes / spines ----------------
        "axes.linewidth": LINE_WIDTHS["axes"],
        "axes.edgecolor": NEUTRALS["black"],
        "axes.labelcolor": NEUTRALS["black"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": NEUTRALS["paper"],
        "axes.prop_cycle": mpl.cycler(color=PALETTE_LIST),
        "axes.axisbelow": True,
        "axes.xmargin": 0.03,
        "axes.ymargin": 0.05,
        # ---------------- grid ----------------
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.linestyle": "--",
        "grid.linewidth": LINE_WIDTHS["grid"],
        "grid.alpha": 0.30,
        "grid.color": NEUTRALS["mid"],
        # ---------------- ticks ----------------
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "xtick.major.width": LINE_WIDTHS["axes"], "ytick.major.width": LINE_WIDTHS["axes"],
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.color": NEUTRALS["black"], "ytick.color": NEUTRALS["black"],
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        # ---------------- lines / markers ----------------
        "lines.linewidth": LINE_WIDTHS["line"],
        "lines.markersize": 4.5,
        "lines.markeredgewidth": 0.6,
        "scatter.edgecolors": "white",
        "patch.linewidth": 0.6,
        "errorbar.capsize": 2.5,
        # ---------------- legend ----------------
        "legend.frameon": False,
        "legend.borderaxespad": 0.4,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
        "legend.labelspacing": 0.35,
        # ---------------- images ----------------
        "image.cmap": "uhpc_seq",
        # ---------------- figure / export ----------------
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "figure.constrained_layout.use": False,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "pdf.fonttype": 42,          # TrueType -> editable text in Illustrator
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "pdf.compression": 6,
    })


# =============================================================================
# 3. AXIS DECORATION HELPERS
# =============================================================================
def despine(ax, top: bool = True, right: bool = True, left: bool = False,
            bottom: bool = False) -> None:
    """Remove selected spines (default: top & right)."""
    for side, rm in {"top": top, "right": right, "left": left, "bottom": bottom}.items():
        ax.spines[side].set_visible(not rm)


def keep_full_frame(ax, lw: float = LINE_WIDTHS["frame"], color: str = NEUTRALS["black"]) -> None:
    """Restore a thin closed frame (scatter 1:1 plots, heatmaps, contours)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_edgecolor(color)


def soft_grid(ax, axis: str = "both", alpha: float = 0.30, on: bool = True) -> None:
    if not on:
        ax.grid(False)
        return
    ax.grid(True, axis=axis, linestyle="--", linewidth=LINE_WIDTHS["grid"],
            alpha=alpha, color=NEUTRALS["mid"])
    ax.set_axisbelow(True)


def style_heatmap_axis(ax) -> None:
    """Heatmap convention: closed 0.8-pt frame, no grid, no tick marks."""
    keep_full_frame(ax)
    ax.grid(False)
    ax.tick_params(length=0)


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.04,
                    fontsize: float = FONT_SIZES["panel"], **kw):
    """Bold panel tag such as '(a)' at the upper-left corner (axes coords)."""
    return ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
                   fontweight="bold", va="bottom", ha="left",
                   color=NEUTRALS["black"], **kw)


def label_panels(axes: Iterable, start: int = 0, fmt: str = "({})",
                 x: float = -0.14, y: float = 1.04, **kw) -> None:
    """Tag every axis sequentially: (a), (b), (c)..."""
    flat = list(axes.flat) if hasattr(axes, "flat") else list(axes)
    for i, ax in enumerate(flat):
        add_panel_label(ax, fmt.format(ascii_lowercase[start + i]), x=x, y=y, **kw)


def add_identity_line(ax, lims: Optional[Tuple[float, float]] = None,
                      color: str = NEUTRALS["black"], lw: float = 1.0, **kw):
    """1:1 reference line spanning current (or given) limits, equal aspect."""
    if lims is None:
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        lims = (lo, hi)
    ax.plot(lims, lims, ls="-", color=color, lw=lw, zorder=1, **kw)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    return lims


def add_error_band(ax, lims: Tuple[float, float], pct: float, color: str = NEUTRALS["mid"],
                   alpha: float = 0.12, ls: str = "--", label: Optional[str] = None):
    """+/- pct % error band around the 1:1 line (e.g. 15 or 20)."""
    import numpy as np
    x = np.linspace(lims[0], lims[1], 200)
    k = pct / 100.0
    ax.fill_between(x, x * (1 - k), x * (1 + k), color=color, alpha=alpha, lw=0, zorder=0,
                    label=label)
    ax.plot(x, x * (1 + k), ls=ls, color=color, lw=0.8, zorder=1)
    ax.plot(x, x * (1 - k), ls=ls, color=color, lw=0.8, zorder=1)


def annotate_metrics(ax, metrics: Dict[str, float], loc: Tuple[float, float] = (0.04, 0.96),
                     fmt: str = "{:.3f}", fontsize: float = FONT_SIZES["annot"]) -> None:
    """Metric box, e.g. {'$R^2$': 0.91, 'RMSE': 2.13} -> upper-left text."""
    txt = "\n".join(f"{k} = {fmt.format(v)}" for k, v in metrics.items())
    ax.text(*loc, txt, transform=ax.transAxes, va="top", ha="left", fontsize=fontsize,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=NEUTRALS["grid"], lw=0.6,
                      alpha=0.9))


def legend_outside(ax, loc: str = "upper center", ncol: int = 4,
                   bbox: Tuple[float, float] = (0.5, -0.18), **kw):
    return ax.legend(loc=loc, ncol=ncol, bbox_to_anchor=bbox, frameon=False, **kw)


def colorbar(fig, mappable, ax, label: str = "", shrink: float = 0.9, pad: float = 0.02,
             **kw):
    cb = fig.colorbar(mappable, ax=ax, shrink=shrink, pad=pad, **kw)
    cb.outline.set_linewidth(LINE_WIDTHS["frame"])
    cb.ax.tick_params(labelsize=FONT_SIZES["tick"], width=LINE_WIDTHS["axes"], length=2.5)
    if label:
        cb.set_label(label, fontsize=FONT_SIZES["label"], fontweight="bold")
    return cb


# =============================================================================
# 4. TEXT AUDIT  (English-only, no raw CSV variable names)
# =============================================================================
_CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
_MATH_RE = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")
# raw identifiers that must never be printed (any snake_case column name + extras)
_BANNED_RAW = sorted({k for k in FEATURE_LABELS if "_" in k} |
                     {"Lf_over_b", "Lf_over_h", "L_over_h", "fc_raw", "w_b", "Study_ID",
                      "Report_ID", "Sample_ID", "Dataset_Tier", "Data_Source", "fc_Type",
                      "Fiber_Components", "Strength_Source"}, key=len, reverse=True)
_BANNED_RE = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, _BANNED_RAW))
                        + r")(?![A-Za-z0-9])")


def audit_figure_text(fig) -> List[str]:
    """Return a list of violations (CJK glyphs or raw variable names) in a figure."""
    issues = []
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        if _CJK_RE.search(s):
            issues.append(f"CJK text: {s!r}")
        plain = _MATH_RE.sub("", s)           # mathtext segments are legitimate
        m = _BANNED_RE.search(plain)
        if m:
            issues.append(f"raw variable name '{m.group(1)}' in: {s!r}")
    return issues


# =============================================================================
# 5. EXPORT
# =============================================================================
def save_pub_fig(fig, name: str, formats: Sequence[str] = ("png", "pdf"), dpi: int = 600,
                 out_dir: Path = FIGURES_DIR, close: bool = True, strict: bool = True,
                 tight: bool = True, **savefig_kw) -> Dict[str, Path]:
    """
    Export a figure to outputs/figures/<name>.png (600 dpi) and <name>.pdf (vector).

    strict=True raises if the figure contains Chinese glyphs or raw CSV variable
    names (e.g. 'fc_raw', 'w_b', 'Lf_over_b'); strict=False only warns.
    """
    ensure_dirs()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(name).stem

    issues = audit_figure_text(fig)
    if issues:
        msg = f"[save_pub_fig] '{name}' violates the English-label rule:\n  - " + \
              "\n  - ".join(issues)
        if strict:
            plt.close(fig)
            raise ValueError(msg)
        warnings.warn(msg)

    kw = dict(bbox_inches="tight" if tight else None, pad_inches=0.03,
              facecolor="white", metadata=None)
    kw.update(savefig_kw)
    paths: Dict[str, Path] = {}
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        meta = {"Creator": "UHPC_Toughness / matplotlib"} if fmt == "pdf" else None
        local = dict(kw, metadata=meta)
        if fmt in ("png", "tif", "tiff", "jpg"):
            local["dpi"] = dpi
            if fmt in ("tif", "tiff"):
                local["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(p, format=fmt, **local)
        paths[fmt] = p
    print(f"[save_pub_fig] saved: " + " | ".join(str(p) for p in paths.values()))
    if close:
        plt.close(fig)
    return paths


# =============================================================================
# 6. STYLE PREVIEW (python src/viz_style.py)
# =============================================================================
def _preview() -> None:
    import numpy as np
    set_pub_style()
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=fig_size("double", aspect=0.36))

    # (a) model palette bars
    ax = axes[0]
    keys = MODEL_ORDER
    vals = np.sort(rng.uniform(0.70, 0.93, len(keys)))
    ax.bar(range(len(keys)), vals, color=[model_color(k) for k in keys], width=0.68,
           edgecolor="white", lw=0.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([MODEL_LABELS[k] for k in keys], rotation=35, ha="right")
    ax.set_ylabel(METRIC_LABELS["R2"])
    ax.set_ylim(0.6, 1.0)
    ax.set_title("Model palette")
    soft_grid(ax, axis="y")
    ax.grid(False, axis="x")

    # (b) 1:1 scatter with full frame
    ax = axes[1]
    y = rng.uniform(5, 40, 120)
    yp = y * rng.normal(1, 0.1, y.size)
    ax.scatter(y, yp, s=16, color=PALETTE["steel"], alpha=0.85, lw=0.4)
    lims = add_identity_line(ax, (0, 45))
    add_error_band(ax, lims, 20)
    keep_full_frame(ax)
    ax.set_xlabel("Observed " + FEATURE_LABELS["feq_150"])
    ax.set_ylabel("Predicted " + FEATURE_LABELS["feq_150"])
    ax.set_title("Parity plot")
    annotate_metrics(ax, {METRIC_LABELS["R2"]: 0.912, "RMSE": 2.134})

    # (c) diverging heatmap
    ax = axes[2]
    m = np.corrcoef(rng.normal(size=(6, 50)))
    im = ax.imshow(m, cmap="uhpc_div", vmin=-1, vmax=1, aspect="auto")
    ticks = [FEATURE_SYMBOLS[k] for k in ("Vf", "Aspect_Ratio", "RI", "phi_def",
                                          "Lf_over_b", "fc_raw")]
    ax.set_xticks(range(6))
    ax.set_xticklabels(ticks, rotation=45, ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels(ticks)
    style_heatmap_axis(ax)
    colorbar(fig, im, ax, label=r"Spearman $\rho$", shrink=0.85)
    ax.set_title("Correlation")

    label_panels(axes, x=-0.22)
    fig.tight_layout(w_pad=1.5)
    save_pub_fig(fig, "00_style_preview")


if __name__ == "__main__":
    _preview()
