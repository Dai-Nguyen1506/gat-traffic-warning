r"""Generate ALL 10 surgical, publication-grade 300 DPI single-column English figures
for the IEEE two-column paper (`width=\columnwidth`), standardized on High-Density
Traffic State terminology ($H_i(t)$) and structured cleanly into:
  - Fig. 1 (Sec. III.D): Detailed Two-Tier ST-GATv2 Architecture & Dynamic Attention Mechanism
  - Fig. 2 (Sec. IV.A):  High-Density Criterion Demarcation (Q(o), V(o) Zone, Real Workday N22)
  - Fig. 3 (Sec. IV.B):  RQ1 Full 4-Panel Trajectories (-60 -> +90m, Raw + G1 + G2 + G3)
  - Fig. 4 (Sec. IV.B):  RQ1 Group 4 STID Cyclical Encodings (24h & 7d vs P(H=1))
  - Fig. 5 (Sec. IV.B):  RQ1 Statistical Validation (15m ROC-AUC & Per-Group PR-AUC + LRT)
  - Fig. 6 (Sec. IV.B):  RQ1 Spatial Proof (PEMS08 Network Map, Static BC Rejection, Dynamic In/Out)
  - Fig. 7 (Sec. IV.C):  RQ2 Primary PEMS08 Results (5-60m Horizons, Any-step, 48h N22 Case Study)
  - Fig. 8 (Sec. IV.D):  Held-Out PEMS04 Validation (Cross-City Ablation, Zero-Shot, Any-step)
  - Fig. 9 (Sec. IV.D):  Cross-City Diagnostic Verification: Test PFI (4-Group & 14-Feature Log-Log)
  - Fig. 10 (Sec. IV.D): Cross-City Diagnostic Verification: Dynamic GATv2 Edge Attention
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from src.bottlenecks import (
    CSD_FEATURE_NAMES,
    calibrate_congestion_thresholds,
    classify_traffic_phases,
    extract_precongestion_features,
    extract_time_features,
    load_cleaned_pems,
    merge_phase_spans,
    summarize_station_congestion,
)
from src.data import FEATURE_CONFIGS, prepare_pems_bundle
from src.explain import extract_gatv2_edge_attention
from src.models import STGATv2
from src.train import predict_anchors

FIG_DIR = ROOT / "reports" / "figures"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
CLEAN_DIR = ROOT / "datasets" / "cleaned"
RAW_DIR = ROOT / "datasets" / "data"

PAL = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "coral": "#D64545",
    "amber": "#E69F00",
    "teal": "#1E8E7E",
    "purple": "#7C6BA8",
    "slate": "#334155",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "bg": "#F8FAFC",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 9.2,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.9,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "savefig.dpi": 300,
    }
)


def _save(fig: plt.Figure, fname: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fname}")


# ---------------------------------------------------------------------------
# Fig. 1 (Sec. III.D) — Rich 2-Part ST-GATv2 Architecture & Dynamic Attention Mechanism
# ---------------------------------------------------------------------------
_FIG01_TIKZ_TEX = r"""\documentclass[border=4pt,10pt]{standalone}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc}

\definecolor{navy}{HTML}{1B365D}
\definecolor{myblue}{HTML}{2B6CB0}
\definecolor{coral}{HTML}{D64545}
\definecolor{amber}{HTML}{D97706}
\definecolor{teal}{HTML}{1E8E7E}
\definecolor{slate}{HTML}{334155}
\definecolor{muted}{HTML}{94A3B8}
\definecolor{bgnavy}{HTML}{EEF2F7}
\definecolor{bgblue}{HTML}{EFF6FF}
\definecolor{bgcoral}{HTML}{FEF2F2}
\definecolor{bgteal}{HTML}{ECFDF5}
\definecolor{bgamber}{HTML}{FFFBEB}
\definecolor{bgnodemid}{HTML}{DBEAFE}
\definecolor{bgcard}{HTML}{F8FAFC}
\definecolor{bordergray}{HTML}{CBD5E1}

\begin{document}
\begin{tikzpicture}[font=\sffamily, >=Stealth]

\node[anchor=south, font=\sffamily\bfseries\normalsize, text=black] at (6.92, 12.18)
    {(a) End-to-End Two-Tier Early Warning Pipeline on Frozen \texttt{ST-GATv2}};

\node[draw=navy, fill=bgnavy, rounded corners=4pt, line width=1.15pt,
      text width=3.95cm, minimum height=1.74cm, align=center, inner sep=4pt] (inp) at (2.25, 11.00)
    {\textcolor{navy}{\small\textbf{Causal Input Tensor}}\\[5pt]
     \textcolor{slate}{\footnotesize $12$ steps $\times\; N$ stations $\times\; C$\\[2pt]Raw ($3$) $+$ G1--G4 ($\le 14$)}};

\node[draw=myblue, fill=bgblue, rounded corners=4pt, line width=1.15pt,
      text width=3.90cm, minimum height=1.74cm, align=center, inner sep=4pt] (lstm) at (6.92, 11.00)
    {\textcolor{myblue}{\small\textbf{Shared Temporal LSTM}}\\[5pt]
     \textcolor{slate}{\footnotesize 1-layer LSTM ($d = 32$)\\[2pt]$+$ LayerNorm $\rightarrow \mathbf{h}_i^{(0)}$}};

\node[draw=coral, fill=bgcoral, rounded corners=4pt, line width=1.15pt,
      text width=3.95cm, minimum height=1.74cm, align=center, inner sep=4pt] (gat) at (11.60, 11.00)
    {\textcolor{coral}{\small\textbf{2-Layer Multi-Head GATv2}}\\[5pt]
     \textcolor{slate}{\footnotesize $K = 4$ heads, Self / In / Out\\[2pt]Residual $+$ LayerNorm $+$ Drop}};

\draw[-{Stealth[length=5.5pt]}, line width=1.3pt, color=slate, shorten >=2pt, shorten <=2pt] (inp.east) -- (lstm.west);
\draw[-{Stealth[length=5.5pt]}, line width=1.3pt, color=slate, shorten >=2pt, shorten <=2pt] (lstm.east) -- (gat.west);

\node[draw=navy, fill=bgcard, rounded corners=4pt, line width=1.15pt,
      text width=5.30cm, minimum height=1.72cm, align=center, inner sep=4pt] (t1) at (2.92, 7.82)
    {\textcolor{navy}{\small\textbf{Tier 1: Multi-Step Forecast Head}}\\[5pt]
     \textcolor{slate}{\footnotesize Continuous $h = 1 \dots 12$ ($5$--$60$~min)\\[2pt]{[}Flow $\hat{q}$,\; Occ $\hat{o}$,\; Speed $\hat{v}${]} (\texttt{L1Loss})}};

\node[draw=teal, fill=bgteal, rounded corners=4pt, line width=1.15pt,
      text width=6.60cm, minimum height=1.72cm, align=center, inner sep=4pt] (t2) at (10.30, 7.82)
    {\textcolor{teal}{\small\textbf{Tier 2: Immediate Binary Alert ($t$)}}\\[5pt]
     \textcolor{slate}{\scriptsize Any-step: $\max_{1\le h\le W}\mathbb{I}[\hat{v}_{t+h} < v_{\mathrm{hd}} \land \hat{o}_{t+h} \ge o_{\mathrm{sat}}]$\\[3pt]\footnotesize Output $A_i(t; W) \in \{0{:}\;\text{Normal},\; 1{:}\;\text{Alert}\}$}};

\draw[-{Stealth[length=5.5pt]}, color=coral, line width=1.35pt, rounded corners=3pt, shorten >=2pt, shorten <=2pt]
    (gat.south) -- ++(0,-0.62) -| ($(t1.north) + (1.45, 0)$);
\node[font=\footnotesize\bfseries, text=coral, fill=white, inner sep=2pt]
    at (9.15, 9.48) {Spatial embedding $\mathbf{h}_i^{(2)}$};

\draw[-{Stealth[length=5.5pt]}, color=myblue, line width=1.15pt, dashed, rounded corners=3pt, shorten >=2pt, shorten <=2pt]
    (lstm.south) -- ++(0,-0.32) -| ($(t1.north) + (-1.20, 0)$);
\node[font=\footnotesize\itshape, text=myblue, fill=white, inner sep=2pt]
    at (4.02, 9.80) {Residual skip $\mathbf{h}_i^{(0)}$};

\draw[-{Stealth[length=5.5pt]}, color=teal, line width=1.5pt, shorten >=2pt, shorten <=2pt]
    (t1.east) -- node[above=3pt, font=\small\bfseries, text=teal] {$\hat{o},\,\hat{v}$} (t2.west);

\node[anchor=south, font=\sffamily\bfseries\normalsize, text=black] at (6.92, 6.26)
    {(b) Zoom-In: Typed Dynamic GATv2 Attention at Target Station $i$};

\draw[draw=bordergray, fill=bgcard, dashed, rounded corners=5pt, line width=0.95pt]
    (0.15, 2.15) rectangle (13.70, 6.14);
\node[anchor=north, font=\small\bfseries, text=slate] at (6.92, 6.04)
    {Inductive Typed Directed Freeway Subgraph (Shared Weights Across Any City)};

\node[circle, draw=amber, fill=bgamber, line width=1.5pt, minimum size=2.02cm, inner sep=1pt, align=center,
      font=\footnotesize\bfseries, text=amber!85!black] (nu) at (2.05, 3.68) {$u$\\Upstream};
\node[circle, draw=navy, fill=bgnodemid, line width=1.6pt, minimum size=2.02cm, inner sep=1pt, align=center,
      font=\footnotesize\bfseries, text=navy] (ni) at (6.92, 3.68) {$i$\\Target};
\node[circle, draw=coral, fill=bgcoral, line width=1.5pt, minimum size=2.02cm, inner sep=1pt, align=center,
      font=\footnotesize\bfseries, text=coral] (nd) at (11.80, 3.68) {$d$\\Downstream};

\draw[-{Stealth[length=6pt]}, color=amber, line width=1.8pt, shorten >=2pt, shorten <=2pt] (nu.east) -- (ni.west);
\node[draw=amber, fill=white, rounded corners=3pt, line width=0.8pt, align=center,
      font=\footnotesize\bfseries, text=amber!85!black, inner sep=3pt]
    at (4.48, 4.32) {\texttt{In} (Upstream)\\[1pt]$r_{\mathrm{In}},\,\alpha_{i,u}$};

\draw[-{Stealth[length=6pt]}, color=coral, line width=2.0pt, shorten >=2pt, shorten <=2pt] (nd.west) -- (ni.east);
\node[draw=coral, fill=white, rounded corners=3pt, line width=0.85pt, align=center,
      font=\footnotesize\bfseries, text=coral, inner sep=3pt]
    at (9.36, 4.32) {\texttt{Out} (Spillback)\\[1pt]$r_{\mathrm{Out}},\,\alpha_{i,d}\!\uparrow$};

\draw[-{Stealth[length=5pt]}, color=navy, line width=1.35pt, shorten >=1.5pt, shorten <=1.5pt]
    (ni.north west) .. controls (6.32, 5.10) and (7.52, 5.10) .. (ni.north east);
\node[font=\footnotesize\bfseries, text=navy] at (6.92, 5.36) {\texttt{Self} ($r_{\mathrm{Self}},\,\alpha_{i,i}$)};

\draw[-{Stealth[length=4.5pt]}, dotted, line width=1.1pt, color=muted] (3.45, 2.52) -- (10.40, 2.52);
\node[font=\footnotesize, text=slate] at (6.92, 2.31)
    {\textit{Physical traffic flow direction (queue shockwaves propagate backward } $d \rightarrow i$\textit{)}};

\node[draw=navy, fill=white, rounded corners=4pt, line width=1.15pt,
      text width=13.25cm, align=center, inner sep=6pt, anchor=north] (eqbox) at (6.92, 1.96)
    {\textcolor{navy}{\small\textbf{Dynamic Edge-Typed GATv2 Scoring \& Aggregation (K = 4 Heads)}}\\[5pt]
     \textcolor{slate}{\footnotesize
      \begin{tabular}{@{}l@{}}
      1.\ \textbf{Score:} \quad $e_{ij}^{(k)} = \mathbf{a}_k^\top \mathrm{LeakyReLU}\!\big(\mathbf{W}_{\ell}^{(k)}\mathbf{h}_i + \mathbf{W}_{r}^{(k)}\mathbf{h}_j + \mathbf{r}_{e_{ij}}^{(k)}\big)$ \\[4pt]
      2.\ \textbf{Attention:} \quad $\alpha_{ij}^{(k)} = \mathrm{softmax}_j\!\big(e_{ij}^{(k)}\big)$ \quad $\rightarrow$ adapts dynamically to pre-high-density signals \\[4pt]
      3.\ \textbf{Update:} \quad $\mathbf{h}_i' = \mathrm{LayerNorm}\!\Big(\mathbf{h}_i + \mathrm{Concat}_k\big(\sum_{j \in \{\mathrm{Self},\mathrm{In},\mathrm{Out}\}} \alpha_{ij}^{(k)} \mathbf{W}_r^{(k)} \mathbf{h}_j\big)\Big)$
      \end{tabular}}};

\end{tikzpicture}
\end{document}
"""


def make_fig01_stgatv2_architecture() -> None:
    if shutil.which("pdflatex") and shutil.which("pdftoppm"):
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        out_prefix = FIG_DIR / "col_fig01_stgatv2_architecture"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tex_file = tmp_path / "fig1_arch.tex"
            tex_file.write_text(_FIG01_TIKZ_TEX, encoding="utf-8")
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig1_arch.tex"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", "fig1_arch.pdf", str(out_prefix)], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
        print("Saved col_fig01_stgatv2_architecture.png (TikZ)")
        return

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.4, 6.2), gridspec_kw={"height_ratios": [1.08, 1.15]}
    )

    ax1.set_xlim(0, 10.2)
    ax1.set_ylim(0, 5.3)
    ax1.axis("off")
    ax1.set_title("(a) End-to-End Two-Tier Early Warning Pipeline on Frozen ST-GATv2", fontweight="bold", pad=4)

    def _box(ax, x, y, w, h, title, sub, ec, fc, title_col=None, fs_t=7.1, fs_s=6.0):
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            edgecolor=ec, facecolor=fc, linewidth=1.35, zorder=2
        )
        ax.add_patch(rect)
        tc = title_col or ec
        if sub:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=tc, zorder=3)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs_s, color=PAL["slate"], zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=tc, zorder=3)

    def _arr(ax, x0, y0, x1, y1, col=PAL["slate"], lw=1.35, rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=5,head_width=3.2",
            connectionstyle=f"arc3,rad={rad}",
            color=col, linewidth=lw, linestyle=ls, zorder=4
        )
        ax.add_patch(arr)

    _box(ax1, 0.15, 3.15, 2.90, 1.75, "Causal Input Tensor", r"12 steps $\times$ $N$ stations $\times$ $C$" + "\n" + r"Raw (3) + G1–G4 ($\leq$ 14)", PAL["navy"], "#EEF2F7")
    _box(ax1, 3.55, 3.15, 2.85, 1.75, "Shared Temporal LSTM", "1-layer LSTM ($d = 32$)\n+ LayerNorm $\\rightarrow \\mathbf{h}_i^{(0)}$", PAL["blue"], "#EFF6FF")
    _box(ax1, 6.90, 3.15, 3.15, 1.75, "2-Layer Multi-Head GATv2", "$K = 4$ heads, Self / In / Out\nResidual + LayerNorm + Drop", PAL["coral"], "#FEF2F2")
    _arr(ax1, 3.10, 4.02, 3.50, 4.02)
    _arr(ax1, 6.45, 4.02, 6.85, 4.02)

    _box(ax1, 0.15, 0.25, 4.50, 1.70, "Tier 1: Multi-Step Forecast Head", r"Continuous $h = 1\dots 12$ (5–60 min)" + "\n" + r"[Flow $\hat{q}$, Occ $\hat{o}$, Speed $\hat{v}$] (L1Loss)", PAL["navy"], "#F8FAFC")
    _box(ax1, 5.45, 0.25, 4.60, 1.70, "Tier 2: Immediate Binary Alert (t)", r"Any-step: $\max_h\ \mathbb{I}[\hat{v} < v_{\mathrm{hd}} \wedge \hat{o} \geq o_{\mathrm{sat}}]$" + "\n" + r"Output $A_i(t; W) \in \{0:\mathrm{Normal},\; 1:\mathrm{Alert}\}$", PAL["teal"], "#ECFDF5")

    ax1.plot([8.45, 8.45, 3.45], [3.08, 2.52, 2.52], color=PAL["coral"], lw=1.45, zorder=3)
    _arr(ax1, 3.45, 2.55, 3.45, 2.02, col=PAL["coral"], lw=1.45)
    ax1.text(6.65, 2.66, r"Spatial embedding $\mathbf{h}_i^{(2)}$", fontsize=6.6, color=PAL["coral"], fontweight="bold", ha="center", va="bottom")

    ax1.plot([4.95, 4.95, 1.65], [3.08, 2.74, 2.74], color=PAL["blue"], lw=1.25, ls="--", zorder=3)
    _arr(ax1, 1.65, 2.77, 1.65, 2.02, col=PAL["blue"], lw=1.25, ls="--")
    ax1.text(2.45, 2.84, r"Residual skip $\mathbf{h}_i^{(0)}$", fontsize=6.4, color=PAL["blue"], style="italic", ha="center", va="bottom")

    _arr(ax1, 4.72, 1.10, 5.38, 1.10, col=PAL["teal"], lw=1.65)
    ax1.text(5.05, 1.38, r"$\hat{o},\ \hat{v}$", fontsize=7.0, fontweight="bold", color=PAL["teal"], ha="center")

    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(0, 5.5)
    ax2.axis("off")
    ax2.set_title("(b) Zoom-In: Typed Dynamic GATv2 Attention at Target Station $i$", fontweight="bold", pad=4)

    ax2.add_patch(FancyBboxPatch((0.15, 2.18), 9.90, 3.08, boxstyle="round,pad=0.08,rounding_size=0.16", edgecolor="#CBD5E1", facecolor="#F8FAFC", lw=0.9, ls="--", zorder=0))
    ax2.text(5.10, 5.08, "Inductive Typed Directed Freeway Subgraph (Shared Weights Across Any City)", ha="center", va="top", fontsize=7.1, fontweight="bold", color=PAL["slate"])

    nodes = [
        (1.45, 3.52, "$u$\nUpstream", PAL["amber"], "#FFFBEB"),
        (5.10, 3.52, "$i$\nTarget", PAL["navy"], "#DBEAFE"),
        (8.75, 3.52, "$d$\nDownstream", PAL["coral"], "#FEE2E2"),
    ]
    for nx_p, ny_p, nlbl, ec, fc in nodes:
        c = Circle((nx_p, ny_p), radius=0.80, edgecolor=ec, facecolor=fc, lw=1.7, zorder=3)
        ax2.add_patch(c)
        ax2.text(nx_p, ny_p, nlbl, ha="center", va="center", fontsize=6.8, fontweight="bold", color=ec, zorder=4)

    _arr(ax2, 2.30, 3.60, 4.25, 3.60, col=PAL["amber"], lw=2.0)
    ax2.text(3.28, 4.18, "In (Upstream)\n" + r"$r_{\mathrm{In}},\ \alpha_{i,u}$", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#B45309", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PAL["amber"], lw=0.7))

    _arr(ax2, 7.90, 3.60, 5.95, 3.60, col=PAL["coral"], lw=2.4)
    ax2.text(6.92, 4.18, "Out (Spillback)\n" + r"$r_{\mathrm{Out}},\ \alpha_{i,d}\uparrow$", ha="center", va="center", fontsize=6.7, fontweight="bold", color=PAL["coral"], bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PAL["coral"], lw=0.8))

    ax2.annotate("", xy=(7.6, 2.48), xytext=(2.6, 2.48), arrowprops=dict(arrowstyle="->", color=PAL["muted"], lw=1.2, ls=":"))
    ax2.text(5.10, 2.31, r"Physical traffic flow direction  (queue shockwaves propagate backward $d \rightarrow i$)", ha="center", va="center", fontsize=6.4, color=PAL["slate"], style="italic")

    _arr(ax2, 4.74, 4.30, 5.46, 4.30, col=PAL["navy"], lw=1.55, rad=-0.85)
    ax2.text(5.10, 4.74, r"Self ($r_{\mathrm{Self}},\ \alpha_{i,i}$)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=PAL["navy"])

    _box(
        ax2, 0.15, 0.16, 9.90, 1.72,
        "Dynamic Edge-Typed GATv2 Scoring & Aggregation (4 Heads)",
        r"1. Score: $e_{ij}^{(k)} = \mathbf{a}_k^\top\,\mathrm{LeakyReLU}(\mathbf{W}_\ell^{(k)}\mathbf{h}_i + \mathbf{W}_r^{(k)}\mathbf{h}_j + \mathbf{r}_{e_{ij}}^{(k)})$" + "\n"
        r"2. Attention: $\alpha_{ij}^{(k)} = \mathrm{softmax}_j(e_{ij}^{(k)}) \rightarrow$ adapts to pre-high-density signals" + "\n"
        r"3. Update: $\mathbf{h}_i' = \mathrm{LayerNorm}(\mathbf{h}_i + \mathrm{Concat}_k(\sum_j \alpha_{ij}^{(k)} \mathbf{W}_r^{(k)} \mathbf{h}_j))$",
        PAL["navy"], "#FFFFFF", fs_t=7.3, fs_s=6.0
    )

    fig.tight_layout(h_pad=0.8)
    _save(fig, "col_fig01_stgatv2_architecture.png")


# ---------------------------------------------------------------------------
# Fig. 2 (Sec. IV.A) — Visual Verification of High-Density Criterion on PEMS08
# ---------------------------------------------------------------------------
def make_fig02_fundamental_and_workday(bundle08: dict) -> None:
    data = bundle08["data_raw"]
    flow, occ, spd = data[:, :, 0], data[:, :, 1], data[:, :, 2]
    th = calibrate_congestion_thresholds(flow, occ, spd)
    _, hd, _ = classify_traffic_phases(spd, occ, th)

    fl_r, oc_r, sp_r, hd_r = flow.ravel(), occ.ravel(), spd.ravel(), hd.ravel()
    r_occ_spd = float(np.corrcoef(oc_r, sp_r)[0, 1])
    n_empty_slow = int(((sp_r < th.v_cong) & (oc_r < th.o_sat)).sum())

    rng = np.random.default_rng(42)
    samp = rng.choice(len(fl_r), size=30000, replace=False)

    ob = np.linspace(0.0, 0.42, 43)
    bc, bq, bv = [], [], []
    for k in range(42):
        mk = (oc_r >= ob[k]) & (oc_r < ob[k + 1])
        if mk.sum() >= 250:
            bc.append(0.5 * (ob[k] + ob[k + 1]))
            bq.append(float(fl_r[mk].mean()))
            bv.append(float(sp_r[mk].mean()))

    fig, axes = plt.subplots(3, 1, figsize=(5.4, 7.6), gridspec_kw={"height_ratios": [1.08, 1.08, 0.92]})

    # (a) Fundamental Diagram Q(o) scatter colored by Speed + Capacity Drop
    ax = axes[0]
    sc = ax.scatter(oc_r[samp], fl_r[samp], c=sp_r[samp], cmap="RdYlBu", vmin=18, vmax=68, s=3.0, alpha=0.34, rasterized=True)
    ax.plot(bc, bq, color=PAL["navy"], lw=2.3, label="Mean Flow Q(o)")
    ax.axvline(th.o_sat, color="#0F172A", ls="--", lw=1.25, label=f"$o_{{\\mathrm{{sat}}}} = {th.o_sat:.4f}$")
    ax.axvline(th.o_crit, color=PAL["coral"], ls=":", lw=1.45, label=f"$o_{{\\mathrm{{crit}}}} = {th.o_crit:.4f}$")
    ax.annotate(
        "Capacity Drop (-13.7%)\nFlow falls under overload",
        xy=(0.34, 382), xytext=(0.345, 130),
        fontsize=7.6, fontweight="bold", color=PAL["coral"], ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["coral"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.1),
    )
    ax.grid(True, alpha=0.55)
    ax.set_xlim(0, 0.46)
    ax.set_ylim(0, 880)
    ax.set_xlabel("Occupancy (fraction)")
    ax.set_ylabel("Flow (veh/5m)")
    ax.set_title("(a) PEMS08 Fundamental Diagram Q(o): Capacity Peak & Drop", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])
    cbar = fig.colorbar(sc, ax=ax, pad=0.018, fraction=0.042)
    cbar.outline.set_visible(False)
    cbar.set_label("Speed (mph)", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.3)

    # (b) Speed-Occupancy V(o) EXPLICITLY demarcating High-Density Region vs Empty-Road Slow
    ax = axes[1]
    oc_s, sp_s, hd_s = oc_r[samp], sp_r[samp], hd_r[samp]
    m_empty = (sp_s < th.v_cong) & (oc_s < th.o_sat)
    m_free = (~hd_s) & (~m_empty)
    ax.add_patch(Rectangle((th.o_sat, 5), 0.45 - th.o_sat, th.v_cong - 5, facecolor=PAL["coral"], alpha=0.08, lw=0, zorder=0))
    ax.scatter(oc_s[m_free], sp_s[m_free], s=3.2, alpha=0.24, color="#94A3B8", label="Normal / Transitional (H = 0)", rasterized=True)
    ax.scatter(oc_s[hd_s], sp_s[hd_s], s=5.0, alpha=0.52, color=PAL["coral"], label=f"High-Density: v<{th.v_cong:.1f} & o≥{th.o_sat:.4f}", rasterized=True)
    ax.scatter(oc_s[m_empty], sp_s[m_empty], s=11, alpha=0.90, color="#1E293B", marker="x", label=f"Slow on empty road (filtered: {n_empty_slow:,})", rasterized=True)
    ax.plot(bc, bv, color=PAL["navy"], lw=2.3, zorder=5, label=f"Mean Speed V(o) (r = {r_occ_spd:.2f})")
    ax.axhline(th.v_cong, color=PAL["coral"], ls="--", lw=1.3)
    ax.axvline(th.o_sat, color="#0F172A", ls=":", lw=1.3)
    ax.text(0.44, 10.0, "High-Density Zone\n(H = 1)", ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["coral"], bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["coral"], alpha=0.92))
    ax.grid(True, alpha=0.55)
    ax.set_xlim(0, 0.45)
    ax.set_ylim(5, 78)
    ax.set_xlabel("Occupancy (fraction)")
    ax.set_ylabel("Speed (mph)")
    ax.set_title("(b) Speed–Occupancy V(o): Demarcating High-Density Region", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"], markerscale=1.35)

    # (c) Real Workday Verification (Thu 2016-07-07, Station N22)
    ax = axes[2]
    s0, s1 = 6 * 288, 7 * 288
    hrs_24 = np.arange(288) * 5.0 / 60.0
    for i_s, (a, b) in enumerate(merge_phase_spans(hrs_24, hd[s0:s1, 22], 2.5 / 60)):
        ax.axvspan(a, b, color=PAL["coral"], alpha=0.18, lw=0, label="Detected High-Density (H = 1)" if i_s == 0 else None)
    ax.plot(hrs_24, spd[s0:s1, 22], color=PAL["navy"], lw=1.7, label="Actual Speed (mph)")
    ax.axhline(th.v_cong, color=PAL["coral"], ls="--", lw=1.2, label=f"$v_{{\\mathrm{{hd}}}} = {th.v_cong:.1f}$ mph")
    ax.grid(axis="y", alpha=0.65)
    ax.set_xlim(0, 24)
    ax.set_ylim(14, 88)
    ax.set_xticks(range(0, 25, 4), [f"{h:02d}:00" for h in range(0, 25, 4)])
    ax.set_xlabel("Time of Day — Real Workday (Thu 2016-07-07, Station N22)")
    ax.set_ylabel("Speed (mph)")
    ax.set_title("(c) Criterion Applied to Real Workday: High-Density Spans", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, fontsize=6.9, frameon=False, bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout(h_pad=1.15)
    _save(fig, "col_fig02_fundamental_and_workday.png")


# ---------------------------------------------------------------------------
# Fig. 3 (Sec. IV.B) — RQ1 Full-Cycle Trajectories (-60 -> +90m, All 4 Panels)
# ---------------------------------------------------------------------------
def make_fig03_trajectories_all4(bundle08: dict) -> None:
    data = bundle08["data_raw"]
    flow, occ, spd = data[:, :, 0], data[:, :, 1], data[:, :, 2]
    T, N = spd.shape
    th = calibrate_congestion_thresholds(flow, occ, spd)
    _, hd, _ = classify_traffic_phases(spd, occ, th)
    csd = extract_precongestion_features(data, window=12)

    window, post = 12, 18
    fresh = []
    for u in range(N):
        ev = np.where(hd[window : T - post, u] & (~hd[window - 1 : T - post - 1, u]))[0] + window
        for t0 in ev:
            if (~hd[t0 - window : t0, u]).all():
                fresh.append((int(t0), u))
    rel = np.arange(-window, post + 1)
    mins = rel * 5
    curves = {m: [] for m in ["occ", "spd", *CSD_FEATURE_NAMES]}
    for off in rel:
        curves["occ"].append(float(np.mean([occ[t0 + off, u] for t0, u in fresh])))
        curves["spd"].append(float(np.mean([spd[t0 + off, u] for t0, u in fresh])))
        for fi, fn in enumerate(CSD_FEATURE_NAMES):
            curves[fn].append(float(np.mean([csd[t0 + off, u, fi] for t0, u in fresh])))

    spd_c = np.array(curves["spd"])
    occ_c = np.array(curves["occ"])
    sl_c = np.array(curves["spd_slope"])
    pre_spans = merge_phase_spans(mins, ((spd_c < th.v_sync) | (occ_c >= th.o_sat)) & (mins < 0), 2.5)
    hd_spans = merge_phase_spans(mins, (spd_c < th.v_cong) & (mins >= 0), 2.5)
    rec_spans = merge_phase_spans(mins, (sl_c > 0) & (mins > 0), 2.5)

    def _prep(ax_t):
        ax_t.grid(axis="y", alpha=0.6)
        ax_t.set_axisbelow(True)
        for a, b in pre_spans:
            ax_t.axvspan(a, b, color=PAL["amber"], alpha=0.14, lw=0)
        for a, b in hd_spans:
            ax_t.axvspan(a, b, color=PAL["coral"], alpha=0.10, lw=0)
        for a, b in rec_spans:
            ax_t.axvspan(a, b, color=PAL["teal"], alpha=0.09, lw=0)
        ax_t.axvline(0, color=PAL["coral"], ls="--", lw=1.25)
        ax_t.set_xlim(-62, 92)
        ax_t.set_xticks([-60, -30, 0, 30, 60, 90])

    fig, axes = plt.subplots(4, 1, figsize=(5.4, 8.6), sharex=True)

    # (a) Raw Speed & Occupancy
    ax = axes[0]
    _prep(ax)
    l1 = ax.plot(mins, spd_c, color=PAL["navy"], lw=2.0, marker="o", ms=2.6, label="Mean Speed (mph)")
    ax.axhline(th.v_cong, color=PAL["navy"], ls=":", lw=0.9, alpha=0.6)
    ax.set_ylabel("Speed (mph)", color=PAL["navy"], fontsize=8.2)
    ax2 = ax.twinx()
    l2 = ax2.plot(mins, occ_c, color=PAL["coral"], lw=1.9, ls="-.", marker="s", ms=2.4, label="Mean Occupancy")
    ax2.set_ylabel("Occupancy", color=PAL["coral"], fontsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="center left", fontsize=6.9, borderpad=0.32, frameon=True, facecolor="white", edgecolor=PAL["grid"])
    ax.set_title(f"(a) Raw Variables (n = {len(fresh):,} Onsets): Sync → High-Density → Recovery", fontweight="bold", fontsize=9.1)

    # (b) Group 1: ALL 3 Detrended Volatilities
    ax = axes[1]
    _prep(ax)
    for fn, lbl, col, mk in [
        ("occ_rstd", "occ_rstd (2.29x at t=0)", PAL["navy"], "o"),
        ("spd_rstd", "spd_rstd (2.37x at t=0)", PAL["amber"], "s"),
        ("flow_rstd", "flow_rstd (1.12x at t=0)", PAL["muted"], "^"),
    ]:
        arr = np.array(curves[fn])
        ax.plot(mins, arr / arr[0], color=col, lw=2.0, marker=mk, ms=2.6, label=lbl)
    ax.axhline(1.0, color=PAL["muted"], ls=":", lw=0.9)
    ax.set_ylabel("Rel. to -60m (×)", fontsize=8.2)
    ax.set_title("(b) Group 1: Detrended Volatility (All 3 Indicators)", fontweight="bold", fontsize=9.1)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    # (c) Group 2: Both Multivariate CSD Couplings
    ax = axes[2]
    _prep(ax)
    ax.plot(mins, curves["occ_spd_corr"], color=PAL["teal"], lw=2.0, marker="s", ms=2.6, label="occ_spd_corr (-corr(o, v): +0.55 → +0.91)")
    ax.plot(mins, curves["flow_occ_decouple"], color=PAL["navy"], lw=1.9, ls="-.", marker="o", ms=2.5, label="flow_occ_decouple (-corr(q, o): -0.65 → +0.14)")
    ax.axhline(0.0, color=PAL["slate"], ls=":", lw=0.9)
    ax.set_ylim(-0.92, 1.15)
    ax.set_ylabel("Neg. Corr. [-1, 1]", fontsize=8.2)
    ax.set_title("(c) Group 2: Multivariate CSD Coupling & Decoupling", fontweight="bold", fontsize=9.1)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    # (d) Group 3: Both Signed Directional Slopes
    ax = axes[3]
    _prep(ax)
    l1 = ax.plot(mins, sl_c, color=PAL["coral"], lw=2.0, marker="o", ms=2.6, label="spd_slope (<0 drop; >0 recovery)")
    ax.axhline(0, color=PAL["slate"], ls=":", lw=1.0)
    ax.set_ylim(-2.85, 2.05)
    ax.set_ylabel("spd_slope\n(mph/5m)", color=PAL["coral"], fontsize=8.0)
    ax2 = ax.twinx()
    l2 = ax2.plot(mins, curves["occ_slope"], color=PAL["blue"], lw=1.9, ls="-.", marker="s", ms=2.4, label="occ_slope (>0 buildup; <0 clearing)")
    ax2.set_ylim(-0.0062, 0.0172)
    ax2.set_ylabel("occ_slope\n(/5m)", color=PAL["blue"], fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Time Relative to High-Density Onset t = 0 (min)  [Yellow: Sync | Red: High-Density | Green: Recovery]", fontsize=7.6)
    ax.set_title("(d) Group 3: Signed Directional Slopes (Blocks Recovery False Alerts)", fontweight="bold", fontsize=9.1)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper left", fontsize=7.1, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=0.75)
    _save(fig, "col_fig03_rq1_trajectories_all4.png")


# ---------------------------------------------------------------------------
# Fig. 4 (Sec. IV.B) — RQ1 Group 4 STID Cyclical Encodings (24h & 7d vs P(H=1))
# ---------------------------------------------------------------------------
def make_fig04_stid_cycles(bundle08: dict) -> None:
    data = bundle08["data_raw"]
    flow, occ, spd = data[:, :, 0], data[:, :, 1], data[:, :, 2]
    T, N = spd.shape
    th = calibrate_congestion_thresholds(flow, occ, spd)
    _, hd, _ = classify_traffic_phases(spd, occ, th)
    time4 = extract_time_features(T, N, start_dow=4)

    t_idx = np.arange(T)
    hr_all = (t_idx % 288) // 12
    dow_all = ((t_idx // 288) + 4) % 7

    hr_rate = np.array([hd[hr_all == h].mean() * 100.0 for h in range(24)])
    tod_sin_h = np.array([time4[hr_all == h, 0, 0].mean() for h in range(24)])
    tod_cos_h = np.array([time4[hr_all == h, 0, 1].mean() for h in range(24)])

    dow_rate = np.array([hd[dow_all == d].mean() * 100.0 for d in range(7)])
    dow_sin_d = np.array([time4[dow_all == d, 0, 2].mean() for d in range(7)])
    dow_cos_d = np.array([time4[dow_all == d, 0, 3].mean() for d in range(7)])

    h_am, h_pm, d_pk = 7, 17, int(np.argmax(dow_rate))

    fig = plt.figure(figsize=(5.4, 7.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.34)
    g24 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.25, 0.92], hspace=0.10)
    g7d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.25, 0.92], hspace=0.10)

    ax_ht, ax_hb = fig.add_subplot(g24[0]), fig.add_subplot(g24[1])
    ax_dt, ax_db = fig.add_subplot(g7d[0]), fig.add_subplot(g7d[1])

    hrs = np.arange(24)
    ax_ht.grid(axis="y", alpha=0.6)
    ax_ht.set_axisbelow(True)
    bar_cols_h = [PAL["coral"] if (h in range(7, 10) or h in range(14, 19)) else "#94A3B8" for h in hrs]
    ax_ht.bar(hrs, hr_rate, width=0.72, color=bar_cols_h, alpha=0.88, edgecolor="white", lw=0.5)
    for hx in (h_am, h_pm):
        ax_ht.axvline(hx, color=PAL["coral"], ls=":", lw=1.0, alpha=0.75)
        ax_ht.text(hx, hr_rate[hx] + 0.16, f"{hr_rate[hx]:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["coral"])
    ax_ht.annotate(
        f"Night 00–04h:\nAvg {hr_rate[:5].mean():.2f}%",
        xy=(2.0, 0.10), xytext=(2.6, 4.3), ha="center", fontsize=7.4, color=PAL["slate"],
        bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec=PAL["grid"]),
        arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.85),
    )
    ax_ht.set_xlim(-0.7, 23.7)
    ax_ht.set_ylim(0, hr_rate.max() * 1.25)
    ax_ht.set_ylabel("P(H=1) (%)", fontsize=8.2)
    ax_ht.set_title("(a) 24-Hour Cycle: High-Density Rate P(H = 1) vs. tod_sin / cos", fontweight="bold")
    ax_ht.legend(handles=[Patch(facecolor=PAL["coral"], alpha=0.88, label="Peak (07–09h, 14–18h)"), Patch(facecolor="#94A3B8", alpha=0.88, label="Off-Peak")], frameon=False, loc="upper left", fontsize=7.4)
    plt.setp(ax_ht.get_xticklabels(), visible=False)

    ax_hb.grid(axis="y", alpha=0.6)
    ax_hb.axhline(0, color=PAL["muted"], ls=":", lw=0.85)
    for hx in (h_am, h_pm):
        ax_hb.axvline(hx, color=PAL["coral"], ls=":", lw=1.0, alpha=0.75)
    ax_hb.plot(hrs, tod_sin_h, color=PAL["navy"], lw=2.0, marker="o", ms=2.6, label="tod_sin (sin 2πt/24h)")
    ax_hb.plot(hrs, tod_cos_h, color=PAL["teal"], lw=1.9, ls="--", marker="s", ms=2.5, label="tod_cos (cos 2πt/24h)")
    ax_hb.set_ylim(-1.25, 1.76)
    ax_hb.set_yticks([-1, 0, 1])
    ax_hb.set_xlim(-0.7, 23.7)
    ax_hb.set_xticks(range(0, 24, 3), [f"{h:02d}h" for h in range(0, 24, 3)])
    ax_hb.set_ylabel("STID [-1, 1]", fontsize=8.0)
    ax_hb.set_xlabel("Hour of Day (Seamless 23h ↔ 00h Wrap)", fontsize=8.2)
    ax_hb.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    days = np.arange(7)
    day_lbls = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ax_dt.grid(axis="y", alpha=0.6)
    ax_dt.set_axisbelow(True)
    bar_cols_d = [PAL["coral"] if d < 5 else "#94A3B8" for d in days]
    ax_dt.bar(days, dow_rate, width=0.56, color=bar_cols_d, alpha=0.88, edgecolor="white", lw=0.6)
    ax_dt.axvline(d_pk, color=PAL["coral"], ls=":", lw=1.0, alpha=0.75)
    for di, val in enumerate(dow_rate):
        ax_dt.text(di, val + 0.08, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=PAL["coral"] if di < 5 else PAL["slate"])
    ax_dt.set_xlim(-0.55, 6.55)
    ax_dt.set_ylim(0, dow_rate.max() * 1.42)
    ax_dt.set_ylabel("P(H=1) (%)", fontsize=8.2)
    ax_dt.set_title("(b) 7-Day Cycle: Weekday vs. Weekend & dow_sin / cos", fontweight="bold")
    ax_dt.legend(handles=[Patch(facecolor=PAL["coral"], alpha=0.88, label="Weekdays (avg 2.38%)"), Patch(facecolor="#94A3B8", alpha=0.88, label="Weekend (avg 0.87%)")], frameon=False, loc="upper left", ncol=2, fontsize=7.3)
    plt.setp(ax_dt.get_xticklabels(), visible=False)

    ax_db.grid(axis="y", alpha=0.6)
    ax_db.axhline(0, color=PAL["muted"], ls=":", lw=0.85)
    ax_db.axvline(d_pk, color=PAL["coral"], ls=":", lw=1.0, alpha=0.75)
    ax_db.plot(days, dow_sin_d, color=PAL["navy"], lw=2.0, marker="o", ms=3.8, label="dow_sin (sin 2πd/7)")
    ax_db.plot(days, dow_cos_d, color=PAL["teal"], lw=1.9, ls="--", marker="s", ms=3.5, label="dow_cos (cos 2πd/7)")
    ax_db.set_ylim(-1.25, 1.76)
    ax_db.set_yticks([-1, 0, 1])
    ax_db.set_xlim(-0.55, 6.55)
    ax_db.set_xticks(days, day_lbls)
    ax_db.set_ylabel("STID [-1, 1]", fontsize=8.0)
    ax_db.set_xlabel("Day of Week (Seamless Sun ↔ Mon Wrap)", fontsize=8.2)
    ax_db.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    _save(fig, "col_fig04_stid_time_cycles.png")


# ---------------------------------------------------------------------------
# Fig. 5 (Sec. IV.B) — RQ1 Statistical Validation (ROC-AUC + Per-Group PR-AUC + LRT)
# ---------------------------------------------------------------------------
def make_fig05_rq1_validation() -> None:
    auc_all = [0.9318, 0.9044, 0.7784, 0.8490, 0.8217, 0.8101, 0.8113, 0.6878, 0.5635]
    auc_fast = [0.8613, 0.7983, 0.7774, 0.7304, 0.6439, 0.6557, 0.6372, 0.6782, 0.5618]
    xlbls = ["occ\nrstd", "spd\nrstd", "flow\nrstd", "occ_spd\ncorr", "flow_occ\ndecouple", "occ\nslope", "spd\nslope", "tod\n(sin,cos)", "dow\n(sin,cos)"]

    lrt_data = {
        "lead": ["5 min\n(p=2.70e-56)", "15 min\n(p=2.63e-130)", "30 min\n(p=8.85e-241)"],
        "Raw (3)": [0.1888, 0.1483, 0.1168],
        "+G1 (Volat.)": [0.2245, 0.1689, 0.1346],
        "+G2 (Coupl.)": [0.2156, 0.1637, 0.1261],
        "+G3 (Slope)": [0.2091, 0.1612, 0.1251],
        "+G4 (STID)": [0.1832, 0.1489, 0.1168],
        "All 4 Groups (14)": [0.2486, 0.1817, 0.1448],
        "gain": ["+31.7%", "+22.5%", "+24.0%"],
    }

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.9))

    ax = axes[0]
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    x = np.arange(len(xlbls))
    w = 0.37
    b1 = ax.bar(x - w / 2, auc_all, width=w, color=PAL["navy"], label="All clean free-flow (60m)")
    b2 = ax.bar(x + w / 2, auc_fast, width=w, color=PAL["teal"], label="Fast free-flow (Speed ≥ 55 mph)")
    for bar_a, bar_f in zip(b1, b2):
        nudge = 0.05 if abs(bar_a.get_height() - bar_f.get_height()) < 0.03 else 0.0
        ax.text(bar_a.get_x() + bar_a.get_width() / 2 - nudge, bar_a.get_height() + 0.012, f"{bar_a.get_height():.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["navy"])
        ax.text(bar_f.get_x() + bar_f.get_width() / 2 + nudge, bar_f.get_height() + 0.012, f"{bar_f.get_height():.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["teal"])
    ax.axhline(0.5, color=PAL["muted"], ls="--", lw=0.9)
    for sep in (2.5, 4.5, 6.5):
        ax.axvline(sep, color="#CBD5E1", ls="--", lw=0.9)
    for cx, glbl in [(1.0, "G1\nVolat."), (3.5, "G2\nCoupl."), (5.5, "G3\nSlope"), (7.5, "G4\nSTID")]:
        ax.text(cx, 0.99, glbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["slate"])
    ax.set_xticks(x, xlbls, fontsize=6.8)
    ax.set_ylim(0.40, 1.32)
    ax.set_ylabel("ROC-AUC (Δt = 15m)")
    ax.set_title("(a) Univariate 15-min ROC-AUC Across All 4 Signal Groups", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=PAL["grid"], fontsize=7.0)

    ax = axes[1]
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    x2 = np.arange(3)
    w2 = 0.132
    series = [
        ("Raw (3)", "#CBD5E1"),
        ("+G1 (Volat.)", PAL["blue"]),
        ("+G2 (Coupl.)", PAL["teal"]),
        ("+G3 (Slope)", PAL["amber"]),
        ("+G4 (STID)", PAL["purple"]),
        ("All 4 Groups (14)", PAL["navy"]),
    ]
    offs = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w2
    for idx_s, (key, col) in enumerate(series):
        vals = lrt_data[key]
        ec = "#94A3B8" if idx_s == 0 else "white"
        ax.bar(x2 + offs[idx_s], vals, width=w2 * 0.94, color=col, edgecolor=ec, lw=0.5, label=key)
        if idx_s == 0:
            for k in range(3):
                ax.text(x2[k] + offs[idx_s], vals[k] + 0.005, f"{vals[k]:.3f}", ha="center", va="bottom", fontsize=6.6, color=PAL["slate"])
        elif idx_s == len(series) - 1:
            for k in range(3):
                ax.text(x2[k] + offs[idx_s], vals[k] + 0.005, f"{vals[k]:.3f}\n({lrt_data['gain'][k]})", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x2, lrt_data["lead"], fontsize=7.8)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("Validation PR-AUC (60/20/20)")
    ax.set_title("(b) Per-Group & Unified 14-Channel PR-AUC + LRT (df = 11)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=1.2)
    _save(fig, "col_fig05_rq1_statistical_validation.png")


# ---------------------------------------------------------------------------
# Fig. 6 (Sec. IV.B) — RQ1 Spatial Network Map, Static BC Rejection & Dynamic In/Out
# ---------------------------------------------------------------------------
def make_fig06_spatial_graph() -> None:
    data, edges_df = load_cleaned_pems("PEMS08", clean_dir=CLEAN_DIR, raw_dir=RAW_DIR)
    th = calibrate_congestion_thresholds(data[:, :, 0], data[:, :, 1], data[:, :, 2])
    _, hd, sy = classify_traffic_phases(data[:, :, 2], data[:, :, 1], th)
    st_df, G = summarize_station_congestion(data, edges_df, hd, sy)
    rho_b, p_b = spearmanr(st_df["betweenness"], st_df["congestion_freq"])

    fig, axes = plt.subplots(3, 1, figsize=(5.4, 8.0), gridspec_kw={"height_ratios": [1.18, 1.0, 0.96]})

    # (a) Directed PEMS08 Freeway Network Map
    ax = axes[0]
    df_idx = st_df.set_index("node_id")
    pos_raw = nx.kamada_kawai_layout(G.to_undirected())
    pos = {n: (xy[0] * 1.55, xy[1]) for n, xy in pos_raw.items()}
    hot_set = set(st_df.loc[st_df["congestion_freq"] >= 0.01, "node_id"].tolist())
    quiet_edges = [(u, v) for u, v in G.edges() if (u not in hot_set) and (v not in hot_set)]
    hot_edges = [(u, v) for u, v in G.edges() if (u in hot_set) or (v in hot_set)]
    nx.draw_networkx_edges(G, pos, edgelist=quiet_edges, ax=ax, alpha=0.35, edge_color="#CBD5E1", arrows=True, arrowsize=4.5, width=0.65, connectionstyle="arc3,rad=0.05")
    nx.draw_networkx_edges(G, pos, edgelist=hot_edges, ax=ax, alpha=0.72, edge_color="#64748B", arrows=True, arrowsize=6.0, width=0.95, connectionstyle="arc3,rad=0.05")
    quiet_nodes = [n for n in G.nodes() if n not in hot_set]
    hot_nodes = sorted(hot_set, key=lambda u: df_idx.loc[u, "congestion_freq"])
    nx.draw_networkx_nodes(G, pos, nodelist=quiet_nodes, node_size=14, node_color="#CBD5E1", edgecolors="white", linewidths=0.35, ax=ax)
    hf = np.array([df_idx.loc[n, "congestion_freq"] * 100 for n in hot_nodes])
    sc = nx.draw_networkx_nodes(G, pos, nodelist=hot_nodes, node_size=26 + 5.2 * hf, node_color=hf, cmap="OrRd", vmin=1, vmax=32, edgecolors="#1E293B", linewidths=0.6, ax=ax)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.032, pad=0.015)
    cbar.outline.set_visible(False)
    cbar.set_label("High-Dens. (%) — 47 ≥1%", fontsize=7.2)
    cbar.ax.tick_params(labelsize=7.2)
    for n, dx, dy in [(22, -0.32, 0.44), (14, -0.26, -0.34), (4, 0.44, 0.06), (9, 0.46, 0.28), (13, -0.44, -0.22), (65, 0.48, -0.02)]:
        ax.annotate(
            f"N{n} ({df_idx.loc[n, 'congestion_freq']*100:.1f}%)",
            xy=pos[n], xytext=(pos[n][0] + dx, pos[n][1] + dy),
            fontsize=6.9, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["coral"], lw=0.75),
            arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=0.85),
        )
    ax.set_title("(a) Directed PEMS08 Network Map (170 Stations, 277 Edges)", fontweight="bold")
    ax.axis("off")

    # (b) Static Betweenness Rejection Scatter
    ax = axes[1]
    ax.grid(True, alpha=0.6)
    ax.set_axisbelow(True)
    x_b, y_c = st_df["betweenness"].to_numpy(), st_df["congestion_freq"].to_numpy() * 100.0
    ax.scatter(x_b, y_c, s=26, color="#94A3B8", alpha=0.68, edgecolors="white", lw=0.4, label="Other stations (165)")
    xl = np.linspace(0, x_b.max(), 40)
    ax.plot(xl, np.polyval(np.polyfit(x_b, y_c, 1), xl), color=PAL["slate"], ls="--", lw=1.1, label="Linear trend (near flat)")
    ex_pos = [(22, -0.017, -0.4), (14, 0.006, 2.2), (13, -0.016, 2.2), (9, 0.008, 1.4), (65, 0.008, -2.5)]
    for idx_ex, (nid, dx, dy) in enumerate(ex_pos):
        r_ex = st_df.loc[st_df["node_id"] == nid].iloc[0]
        bx, cy = float(r_ex["betweenness"]), float(r_ex["congestion_freq"]) * 100.0
        ax.scatter([bx], [cy], s=52, color=PAL["coral"], edgecolors="white", lw=0.8, zorder=5, label="Severe bottlenecks (low BC)" if idx_ex == 0 else None)
        ax.annotate(f"N{nid} ({cy:.1f}%)", xy=(bx, cy), xytext=(bx + dx, cy + dy), fontsize=7.2, fontweight="bold", color=PAL["coral"], arrowprops=dict(arrowstyle="-", color=PAL["coral"], lw=0.8))
    ax.text(
        0.97, 0.42, f"Static Graph (N = 170)\nSpearman ρ = {rho_b:.4f}\np = {p_b:.4f} (Reject static BC)",
        transform=ax.transAxes, ha="right", va="center", fontsize=7.4, fontweight="bold", color=PAL["slate"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=PAL["grid"]),
    )
    ax.set_xlim(-0.004, 0.088)
    ax.set_ylim(-1.2, 34.8)
    ax.set_xlabel("Static Weighted Betweenness Centrality")
    ax.set_ylabel("High-Density Rate (%)")
    ax.set_title("(b) Static Topology Rejected: Betweenness Misses Bottlenecks", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    # (c) Dynamic Directed Graph In & Out
    ax = axes[2]
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    xg = np.arange(3)
    wg = 0.20
    v_loc = [0.2486, 0.1817, 0.1448]
    v_in = [0.2520, 0.1849, 0.1469]
    v_out = [0.2506, 0.1859, 0.1519]
    v_both = [0.2533, 0.1907, 0.1528]
    gains = ["+1.88%", "+4.96%", "+5.48%"]
    pvals = ["5 min\n(p=1.03e-05)", "15 min\n(p=6.81e-40)", "30 min\n(p=2.98e-85)"]

    ax.bar(xg - 1.5 * wg, v_loc, width=wg * 0.94, color="#CBD5E1", edgecolor="#94A3B8", lw=0.5, label="Local only (14 signals)")
    ax.bar(xg - 0.5 * wg, v_in, width=wg * 0.94, color=PAL["amber"], label="+ Upstream In")
    ax.bar(xg + 0.5 * wg, v_out, width=wg * 0.94, color=PAL["teal"], label="+ Downstream Out")
    ax.bar(xg + 1.5 * wg, v_both, width=wg * 0.94, color=PAL["navy"], label="+ Both (In + Out)")
    for k in range(3):
        ax.text(xg[k] - 1.5 * wg, v_loc[k] + 0.005, f"{v_loc[k]:.3f}", ha="center", va="bottom", fontsize=6.7, color=PAL["slate"])
        ax.text(xg[k] + 1.5 * wg, v_both[k] + 0.005, f"{v_both[k]:.3f}\n({gains[k]})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(xg, pvals, fontsize=7.8)
    ax.set_ylim(0, 0.368)
    ax.set_ylabel("Validation PR-AUC")
    ax.set_title("(c) Dynamic Directed Graph: In & Out Gains + LRT (df = 6)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=1.15)
    _save(fig, "col_fig06_spatial_network_graph.png")


# ---------------------------------------------------------------------------
# Helper: evaluate saved checkpoint on a PeMS bundle
# ---------------------------------------------------------------------------
def _eval_preds(bundle: dict, ck_path: Path, fidx: list[int]):
    device = torch.device("cpu")
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    m = STGATv2(
        len(fidx), bundle["edge_index"], bundle["edge_type"],
        hidden_dim=ck["hidden_dim"], num_lstm_layers=ck["num_lstm_layers"],
        num_gat_layers=ck["num_gat_layers"], num_heads=ck["num_heads"],
        horizon_steps=ck["horizon_steps"], dropout=ck["dropout"],
    )
    m.load_state_dict({k: v for k, v in ck["state_dict"].items() if k not in ("edge_index", "edge_type")}, strict=False)
    m.eval()
    ft = torch.from_numpy(np.ascontiguousarray(bundle["feats_scaled"][:, :, fidx], dtype=np.float32))
    tt = torch.from_numpy(np.ascontiguousarray(bundle["targets_scaled"], dtype=np.float32))
    yp, yt = predict_anchors(m, ft, tt, bundle["t_test"], 12, 12, device, batch_size=256)
    mean = bundle["target_mean"].reshape(1, 1, 1, 3)
    std = bundle["target_std"].reshape(1, 1, 1, 3)
    return yp * std + mean, yt * std + mean


# ---------------------------------------------------------------------------
# Fig. 7 (Sec. IV.C) — RQ2 Primary PEMS08 Results (5-60m Speed, Any-step, 48h N22)
# ---------------------------------------------------------------------------
def make_fig07_pems08_rq2(bundle08: dict) -> None:
    p8_raw, y8 = _eval_preds(bundle08, MODEL_DIR / "stgatv2_pems08_raw3.pt", FEATURE_CONFIGS["Raw (3)"])
    p8_base, _ = _eval_preds(bundle08, MODEL_DIR / "stgatv2_pems08_base7.pt", FEATURE_CONFIGS["Base (7)"])
    p8_full, _ = _eval_preds(bundle08, MODEL_DIR / "stgatv2_pems08_full14.pt", FEATURE_CONFIGS["Full (14)"])
    w08 = pd.read_csv(OUT_DIR / "nb04_window_warning.csv").set_index("Cấu hình")

    steps = np.arange(1, 13) * 5
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 7.6), gridspec_kw={"height_ratios": [1.0, 1.0, 1.05]})

    # (a) PEMS08 5-60m Multi-Step Speed MAE
    ax = axes[0]
    ax.grid(True, alpha=0.6)
    for lbl, yp, col, ls, mk, lw in [
        ("Raw (3)", p8_raw, PAL["muted"], "--", "o", 1.8),
        ("Base (7)", p8_base, PAL["purple"], "-.", "s", 1.8),
        ("Full (14)", p8_full, PAL["navy"], "-", "^", 2.3),
    ]:
        c = np.abs(yp[..., 2] - y8[..., 2]).mean(axis=(0, 1))
        ax.plot(steps, c, color=col, ls=ls, lw=lw, marker=mk, ms=3.6, label=lbl)
    c_f8 = np.abs(p8_full[..., 2] - y8[..., 2]).mean(axis=(0, 1))
    ax.annotate("60m: -9.52% vs Raw\n(1.911 → 1.729 mph)", xy=(60, c_f8[-1]), xytext=(38, 1.10), fontsize=7.5, fontweight="bold", color=PAL["navy"], ha="center", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["navy"], lw=0.85), arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.05))
    ax.set_xticks([5, 15, 30, 45, 60])
    ax.set_xlabel("Forecasting Horizon Δt (min)")
    ax.set_ylabel("PEMS08 Speed MAE")
    ax.set_title("(a) PEMS08 Tier-1 Multi-Step Speed MAE Across 12 Horizons", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    # (b) PEMS08 Tier-2 Any-step Binary Early Warning F1 & Precision
    ax = axes[1]
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    wins = ["15p", "30p", "60p"]
    xlbls = ["15-min Window", "30-min Window", "60-min Window"]
    x = np.arange(3)
    w = 0.24
    f_raw = [w08.loc["Raw (3)", f"F1 {k}"] for k in wins]
    f_g2 = [w08.loc["Base + Nhóm 2 (9)", f"F1 {k}"] for k in wins]
    f_full = [w08.loc["Full (14)", f"F1 {k}"] for k in wins]
    p_full = [w08.loc["Full (14)", f"Prec {k} (%)"] for k in wins]
    p_raw = [w08.loc["Raw (3)", f"Prec {k} (%)"] for k in wins]

    b1 = ax.bar(x - w, f_raw, width=w * 0.92, color="#CBD5E1", edgecolor="#64748B", lw=0.5, label="F1: Raw (3)")
    b2 = ax.bar(x, f_g2, width=w * 0.92, color=PAL["teal"], alpha=0.88, label="F1: Base+G2 (peak)")
    b3 = ax.bar(x + w, f_full, width=w * 0.92, color=PAL["navy"], label="F1: Full (14)")
    for i in range(3):
        ax.text(x[i], f_g2[i] + 0.012, f"{f_g2[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["teal"])
        ax.text(x[i] + w, f_full[i] + 0.012, f"{f_full[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["navy"])
    ax.set_ylim(0.50, 1.12)
    ax.set_xticks(x, xlbls)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("Binary Warning F1", color=PAL["navy"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_p = ax2.plot(x, p_full, color=PAL["coral"], lw=2.2, marker="^", ms=5.5, label="Prec: Full (14) [#1]")
    ax2.plot(x, p_raw, color="#FCA5A5", lw=1.4, ls=":", marker="o", ms=3.8, label="Prec: Raw (3)")
    for i in range(3):
        ax2.text(x[i], p_full[i] + 0.35, f"{p_full[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PAL["coral"])
    ax2.set_ylim(85.0, 98.2)
    ax2.set_yticks([92, 94, 96, 98])
    ax2.set_ylabel("Precision (%)", color=PAL["coral"])
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="lower left", ncol=2, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.94, edgecolor=PAL["grid"])
    ax.set_title("(b) PEMS08 Tier-2 Any-step Binary Early Warning (F1 & Precision)", fontweight="bold")

    # (c) Real 48h Test Forecast Case Study at Primary Bottleneck N22
    ax = axes[2]
    th8 = bundle08["train_thresholds"]
    top_node, h_idx = 22, 2
    sp_true = y8[:, top_node, h_idx, 2]
    oc_true = y8[:, top_node, h_idx, 1]
    sp_base = p8_base[:, top_node, h_idx, 2]
    sp_full = p8_full[:, top_node, h_idx, 2]
    hd_true = (sp_true < th8.v_cong) & (oc_true >= th8.o_sat)

    win = min(576, len(sp_true))
    best_start, best_cnt = 0, -1
    for s in range(0, len(sp_true) - win + 1, 24):
        cnt = int(hd_true[s : s + win].sum())
        if cnt > best_cnt:
            best_cnt, best_start = cnt, s
    sl = slice(best_start, best_start + win)
    hrs = np.arange(win) * 5.0 / 60.0

    for i_s, (a, b_sp) in enumerate(merge_phase_spans(hrs, hd_true[sl], 2.5 / 60.0)):
        ax.axvspan(a, b_sp, color=PAL["coral"], alpha=0.14, lw=0, label="True High-Density (H=1)" if i_s == 0 else None)
    ax.plot(hrs, sp_true[sl], color="#0F172A", lw=1.6, label="Ground Truth")
    ax.plot(hrs, sp_base[sl], color=PAL["purple"], lw=1.25, ls="--", alpha=0.88, label=f"Base (7) MAE={np.abs(sp_base[sl]-sp_true[sl]).mean():.2f}")
    ax.plot(hrs, sp_full[sl], color=PAL["teal"], lw=1.45, alpha=0.95, label=f"Full (14) MAE={np.abs(sp_full[sl]-sp_true[sl]).mean():.2f}")
    ax.axhline(th8.v_cong, color=PAL["coral"], ls=":", lw=1.05)
    ax.grid(axis="y", alpha=0.6)
    ax.set_xlim(0, hrs[-1])
    ax.set_ylim(12, 89)
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.set_xlabel("48-Hour Test Window at Bottleneck N22 (Δt = 15 min)")
    ax.set_ylabel("Speed (mph)")
    ax.set_title("(c) PEMS08 48h Test Forecast Case Study at N22 (Base 7 vs. Full 14)", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=1.18)
    _save(fig, "col_fig07_pems08_rq2_results.png")


# ---------------------------------------------------------------------------
# Fig. 8 (Sec. IV.D) — PEMS04 vs PEMS08 Train-Only High-Density Threshold Calibration
# ---------------------------------------------------------------------------
def make_fig08_pems04_thresholds(bundle08: dict, bundle04: dict) -> None:
    def _binned(bundle: dict):
        t_tr = bundle["t_train_end"]
        d = bundle["data_raw"][:t_tr]
        fl, oc, sp = d[:, :, 0].ravel(), d[:, :, 1].ravel(), d[:, :, 2].ravel()
        bins = np.linspace(0.0, 0.42, 43)
        cx, qm, vm = [], [], []
        for k in range(len(bins) - 1):
            mk = (oc >= bins[k]) & (oc < bins[k + 1])
            if mk.sum() >= 200:
                cx.append(0.5 * (bins[k] + bins[k + 1]))
                qm.append(float(fl[mk].mean()))
                vm.append(float(sp[mk].mean()))
        return np.array(cx), np.array(qm), np.array(vm)

    x8, q8, v8 = _binned(bundle08)
    x4, q4, v4 = _binned(bundle04)
    th8, th4 = bundle08["train_thresholds"], bundle04["train_thresholds"]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.2), sharex=True)

    ax = axes[0]
    ax.grid(True, alpha=0.6)
    ax.plot(x8, q8, color=PAL["navy"], lw=2.2, marker="o", ms=3.0, label=f"PEMS08 Train ($o_{{\\mathrm{{sat}}}} = {th8.o_sat:.4f}$)")
    ax.plot(x4, q4, color=PAL["coral"], lw=2.1, ls="--", marker="s", ms=2.8, label=f"PEMS04 Train ($o_{{\\mathrm{{sat}}}} = {th4.o_sat:.4f}$)")
    ax.axvline(th8.o_sat, color=PAL["navy"], ls=":", lw=1.35)
    ax.axvline(th4.o_sat, color=PAL["coral"], ls=":", lw=1.35)
    ax.annotate(
        f"Auto-adapted $o_{{\\mathrm{{sat}}}}$:\n{th8.o_sat:.4f} → {th4.o_sat:.4f}",
        xy=(th4.o_sat, 420), xytext=(0.245, 520),
        fontsize=8.0, fontweight="bold", color=PAL["coral"], ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["coral"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.1),
    )
    ax.set_ylim(0, 590)
    ax.set_ylabel("Mean Flow Q(o) (veh/5m)")
    ax.set_title("(a) Train-Only $Q(o)$: Automatic $o_{\\mathrm{sat}}$ Adaptation on PEMS04", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    ax = axes[1]
    ax.grid(True, alpha=0.6)
    ax.axvspan(th4.o_sat, 0.42, ymin=0.0, ymax=(th4.v_cong - 12) / (73 - 12), color=PAL["coral"], alpha=0.08, label="High-Density Zone (PEMS04)")
    ax.plot(x8, v8, color=PAL["navy"], lw=2.2, marker="o", ms=3.0, label=f"PEMS08 ($v_{{\\mathrm{{hd}}}} = {th8.v_cong:.2f}$ mph)")
    ax.plot(x4, v4, color=PAL["coral"], lw=2.1, ls="--", marker="s", ms=2.8, label=f"PEMS04 ($v_{{\\mathrm{{hd}}}} = {th4.v_cong:.2f}$ mph)")
    ax.axhline(th8.v_cong, color=PAL["navy"], ls=":", lw=1.1, alpha=0.8)
    ax.axhline(th4.v_cong, color=PAL["coral"], ls="-.", lw=1.1, alpha=0.8)
    ax.axvline(th8.o_sat, color=PAL["navy"], ls=":", lw=1.2)
    ax.axvline(th4.o_sat, color=PAL["coral"], ls=":", lw=1.2)
    ax.text(
        0.97, 0.56,
        f"Consistent FHWA <60% FFS:\n{th8.v_cong:.2f} vs. {th4.v_cong:.2f} mph",
        transform=ax.transAxes, ha="right", va="center", fontsize=7.8, fontweight="bold", color=PAL["slate"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec=PAL["grid"]),
    )
    ax.set_xlim(0.0, 0.42)
    ax.set_ylim(12, 73)
    ax.set_xlabel("Occupancy (fraction)")
    ax.set_ylabel("Mean Speed V(o) (mph)")
    ax.set_title("(b) Train-Only V(o): Consistent High-Density Speed Boundary", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=1.0)
    _save(fig, "col_fig08_pems04_thresholds.png")


# ---------------------------------------------------------------------------
# Fig. 9 (Sec. IV.D) — Held-Out PEMS04 Validation (Cross-City Ablation, Zero-Shot, Any-step)
# ---------------------------------------------------------------------------
def make_fig09_pems04_cross_city(bundle04: dict) -> None:
    df08 = pd.read_csv(OUT_DIR / "nb04_ablation_summary.csv")
    df04 = pd.read_csv(OUT_DIR / "nb05_pems04_ablation_summary.csv")
    w04 = pd.read_csv(OUT_DIR / "nb05_pems04_window_warning.csv").set_index("Cấu hình")

    p4_zs, y4 = _eval_preds(bundle04, MODEL_DIR / "stgatv2_pems08_full14.pt", FEATURE_CONFIGS["Full (14)"])
    p4_raw, _ = _eval_preds(bundle04, MODEL_DIR / "stgatv2_pems04_raw3.pt", FEATURE_CONFIGS["Raw (3)"])
    p4_base, _ = _eval_preds(bundle04, MODEL_DIR / "stgatv2_pems04_base7.pt", FEATURE_CONFIGS["Base (7)"])
    p4_full, _ = _eval_preds(bundle04, MODEL_DIR / "stgatv2_pems04_full14.pt", FEATURE_CONFIGS["Full (14)"])

    fig, axes = plt.subplots(3, 1, figsize=(5.4, 7.6))

    # (a) Symmetric Cross-City 6-Config Std-MAE Reduction (%)
    ax = axes[0]
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    cfgs = df08["Cấu hình"].tolist()[1:]
    eng_lbls = ["Base\n(7)", "+G1\nVolat.", "+G2\nCoupl.", "+G3\nSlope", "Full\n(14)"]
    r08 = float(df08.loc[df08["Cấu hình"] == "Raw (3)", "Std-MAE (3 biến)"].iloc[0])
    r04 = float(df04.loc[df04["Cấu hình"] == "Raw (3)", "Std-MAE (3 biến)"].iloc[0])
    g08 = [-(float(df08.loc[df08["Cấu hình"] == c, "Std-MAE (3 biến)"].iloc[0]) - r08) / r08 * 100.0 for c in cfgs]
    g04 = [-(float(df04.loc[df04["Cấu hình"] == c, "Std-MAE (3 biến)"].iloc[0]) - r04) / r04 * 100.0 for c in cfgs]
    x = np.arange(len(cfgs))
    w = 0.37
    b8 = ax.bar(x - w / 2, g08, width=w * 0.94, color=PAL["navy"], alpha=0.92, label="PEMS08 (Primary, 170 stations)")
    b4 = ax.bar(x + w / 2, g04, width=w * 0.94, color=PAL["coral"], alpha=0.88, label="PEMS04 (Held-Out, 307 stations)")
    for i, (bar8, bar4) in enumerate(zip(b8, b4)):
        fw = "bold" if i == len(cfgs) - 1 else "normal"
        ax.text(bar8.get_x() + bar8.get_width() / 2 - 0.02, bar8.get_height() + 0.18, f"-{bar8.get_height():.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight=fw, color=PAL["navy"])
        ax.text(bar4.get_x() + bar4.get_width() / 2 + 0.04, bar4.get_height() + 0.18, f"-{bar4.get_height():.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight=fw, color=PAL["coral"])
    ax.set_xticks(x, eng_lbls)
    ax.set_ylim(0, max(g08) * 1.32)
    ax.set_ylabel("Std-MAE Drop vs Raw (%)")
    ax.set_title("(a) Symmetric 6-Config Hierarchy Replicates on Held-Out PEMS04", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    # (b) PEMS04 Multi-Step Speed MAE: Zero-Shot vs Locally Trained
    ax = axes[1]
    ax.grid(True, alpha=0.6)
    steps = np.arange(1, 13) * 5
    for lbl, yp, col, ls, mk, lw in [
        ("Zero-Shot Full (14) [0 ep]", p4_zs, PAL["amber"], ":", "d", 1.9),
        ("Raw (3) [Trained]", p4_raw, PAL["muted"], "--", "o", 1.8),
        ("Base (7) [Trained]", p4_base, PAL["purple"], "-.", "s", 1.8),
        ("Full (14) [Trained]", p4_full, PAL["coral"], "-", "^", 2.3),
    ]:
        c = np.abs(yp[..., 2] - y4[..., 2]).mean(axis=(0, 1))
        ax.plot(steps, c, color=col, ls=ls, lw=lw, marker=mk, ms=3.5, label=lbl)
    c_f4 = np.abs(p4_full[..., 2] - y4[..., 2]).mean(axis=(0, 1))
    ax.annotate("60m: -6.79% vs Raw\n(-7.94% vs Zero-Shot)", xy=(60, c_f4[-1]), xytext=(38, 1.32), fontsize=7.5, fontweight="bold", color=PAL["coral"], ha="center", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["coral"], lw=0.85), arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.05))
    ax.set_xticks([5, 15, 30, 45, 60])
    ax.set_xlabel("Forecasting Horizon Δt (min)")
    ax.set_ylabel("PEMS04 Speed MAE")
    ax.set_title("(b) Held-Out PEMS04 Speed MAE: Zero-Shot vs. Locally Trained", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    # (c) PEMS04 Tier-2 Any-step Binary Early Warning (F1 & Precision)
    ax = axes[2]
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    wins = ["15p", "30p", "60p"]
    xlbls = ["15-min Window", "30-min Window", "60-min Window"]
    xw = np.arange(3)
    ww = 0.24
    f_raw = [w04.loc["Raw (3)", f"F1 {k}"] for k in wins]
    f_g2 = [w04.loc["Base + Nhóm 2 (9)", f"F1 {k}"] for k in wins]
    f_full = [w04.loc["Full (14)", f"F1 {k}"] for k in wins]
    p_full = [w04.loc["Full (14)", f"Prec {k} (%)"] for k in wins]
    p_raw = [w04.loc["Raw (3)", f"Prec {k} (%)"] for k in wins]

    ax.bar(xw - ww, f_raw, width=ww * 0.92, color="#FCA5A5", edgecolor=PAL["coral"], lw=0.5, label="F1: Raw (3)")
    ax.bar(xw, f_g2, width=ww * 0.92, color=PAL["amber"], alpha=0.90, label="F1: Base+G2 (peak)")
    ax.bar(xw + ww, f_full, width=ww * 0.92, color=PAL["coral"], label="F1: Full (14)")
    for i in range(3):
        ax.text(xw[i], f_g2[i] + 0.012, f"{f_g2[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#B45309")
        ax.text(xw[i] + ww, f_full[i] + 0.012, f"{f_full[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["coral"])
    ax.set_ylim(0.52, 1.16)
    ax.set_xticks(xw, xlbls)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("Binary Warning F1", color=PAL["coral"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xw, p_full, color=PAL["navy"], lw=2.2, marker="^", ms=5.5, label="Prec: Full (14) [#1]")
    ax2.plot(xw, p_raw, color="#94A3B8", lw=1.4, ls=":", marker="o", ms=3.8, label="Prec: Raw (3)")
    for i in range(3):
        ax2.text(xw[i], p_full[i] + 0.35, f"{p_full[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PAL["navy"])
    ax2.set_ylim(85.5, 98.5)
    ax2.set_yticks([92, 94, 96, 98])
    ax2.set_ylabel("Precision (%)", color=PAL["navy"])
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="lower left", ncol=2, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.94, edgecolor=PAL["grid"])
    ax.set_title("(c) Held-Out PEMS04 Tier-2 Any-step Warning (F1 & Precision)", fontweight="bold")

    fig.tight_layout(h_pad=1.18)
    _save(fig, "col_fig09_pems04_cross_city.png")


# ---------------------------------------------------------------------------
# Fig. 10 (Sec. IV.D) — Cross-City Diagnostic: Test PFI (4-Group & 14-Feature Log-Log)
# ---------------------------------------------------------------------------
def make_fig10_pfi_cross_city() -> None:
    f08 = pd.read_csv(OUT_DIR / "nb04_permutation_importance.csv")
    f04 = pd.read_csv(OUT_DIR / "nb05_pems04_pfi.csv")
    m = f08[["feature", "group", "delta_std_mae"]].rename(columns={"delta_std_mae": "p8"}).merge(
        f04[["feature", "delta_std_mae"]].rename(columns={"delta_std_mae": "p4"}), on="feature"
    )
    rho14, p14 = spearmanr(m["p8"], m["p4"])

    grp_labels = ["G2: Multivar.\nCoupling", "G1: Detrended\nVolatility", "G3: Signed\nSlope", "G4: STID Time\nCycles"]
    v08 = [0.00423, 0.00514, 0.02478, 0.06865]
    v04 = [0.00231, 0.00585, 0.02282, 0.05263]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.7), gridspec_kw={"height_ratios": [1.0, 1.3]})

    ax = axes[0]
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    y = np.arange(4)
    h = 0.36
    b8 = ax.barh(y + h / 2, v08, height=h, color=PAL["navy"], alpha=0.92, label="PEMS08 (170 stations)")
    b4 = ax.barh(y - h / 2, v04, height=h, color=PAL["coral"], alpha=0.88, label="PEMS04 (307 stations)")
    xmax = max(max(v08), max(v04))
    for bars, col in [(b8, PAL["navy"]), (b4, PAL["coral"])]:
        for bar in bars:
            w_val = bar.get_width()
            ax.text(w_val + xmax * 0.02, bar.get_y() + bar.get_height() / 2, f"+{w_val:.5f}", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_yticks(y, grp_labels, fontsize=8.5)
    ax.set_xlim(0, xmax * 1.35)
    ax.set_xlabel("Test PFI ΔStd-MAE (5 Repeats)")
    ax.set_title("(a) Identical 4-Group Ranking Across Both Cities", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    ax = axes[1]
    ax.grid(True, which="major", alpha=0.55)
    ax.set_xscale("log")
    ax.set_yscale("log")
    grp_style = {
        "Raw (3 biến gốc)": ("Raw (3)", PAL["slate"], "D"),
        "Nhóm 4 — STID (Chu kỳ thời gian)": ("G4: STID", PAL["purple"], "s"),
        "Nhóm 3 — Độ dốc có dấu": ("G3: Signed Slope", PAL["amber"], "^"),
        "Nhóm 1 — Dao động khử dốc": ("G1: Detr. Volat.", PAL["blue"], "o"),
        "Nhóm 2 — Liên kết đa biến": ("G2: Multiv. Coupl.", PAL["teal"], "P"),
    }
    ax.plot([4e-4, 4e-1], [4e-4, 4e-1], color="#94A3B8", ls="--", lw=1.1, zorder=1)
    for gkey, (glbl, col, mk) in grp_style.items():
        sub = m[m["group"] == gkey]
        ax.scatter(sub["p8"], sub["p4"], color=col, marker=mk, s=58, edgecolor="white", lw=0.6, zorder=3, label=glbl)
    offsets = {
        "Flow": (-14, 9), "Occupancy": (7, -4), "Speed": (7, -9),
        "tod_cos": (7, -4), "tod_sin": (-38, 7), "occ_slope": (7, -6),
        "spd_slope": (-44, 7), "dow_sin": (7, -4), "occ_rstd": (-22, 9),
        "flow_rstd": (-46, 5), "flow_occ_decouple": (7, -6),
        "spd_rstd": (-36, 4), "occ_spd_corr": (9, 2), "dow_cos": (-14, -13),
    }
    for r in m.itertuples(index=False):
        dx, dy = offsets.get(r.feature, (6, 4))
        ax.annotate(r.feature, xy=(r.p8, r.p4), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=PAL["slate"], fontweight="bold" if r.feature in ("occ_slope", "spd_slope", "occ_rstd", "tod_cos") else "normal")
    ax.text(0.04, 0.95, f"All 14 / 14 > 0\nSpearman ρ = {rho14:.4f}\n(p = {p14:.2e})", transform=ax.transAxes, ha="left", va="top", fontsize=8.2, fontweight="bold", color=PAL["navy"], bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec=PAL["navy"], lw=0.9))
    ax.set_xlim(5.2e-4, 4.8e-1)
    ax.set_ylim(2.8e-4, 4.8e-1)
    ax.set_xlabel("PEMS08 Feature Importance ΔStd-MAE (log)")
    ax.set_ylabel("PEMS04 Feature Importance ΔStd-MAE (log)")
    ax.set_title("(b) Cross-City Consistency of All 14 Features", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=1.2)
    _save(fig, "col_fig10_pfi_cross_city.png")


# ---------------------------------------------------------------------------
# Fig. 11 (Sec. IV.D) — Cross-City Diagnostic: Dynamic GATv2 Edge Attention
# ---------------------------------------------------------------------------
def make_fig11_gatv2_cross_city(bundle08: dict, bundle04: dict) -> None:
    device = torch.device("cpu")
    fidx14 = FEATURE_CONFIGS["Full (14)"]

    ck4 = torch.load(MODEL_DIR / "stgatv2_pems04_full14.pt", map_location=device, weights_only=False)
    m4 = STGATv2(14, bundle04["edge_index"], bundle04["edge_type"], hidden_dim=32, num_lstm_layers=1, num_gat_layers=2, num_heads=4, horizon_steps=12, dropout=0.10)
    m4.load_state_dict(ck4["state_dict"])
    m4.eval()
    attn4 = extract_gatv2_edge_attention(m4, bundle04, fidx14, target_horizon_step=3, top_node=None, batch_size=256)

    ck8 = torch.load(MODEL_DIR / "stgatv2_pems08_full14.pt", map_location=device, weights_only=False)
    m8 = STGATv2(14, bundle08["edge_index"], bundle08["edge_type"], hidden_dim=32, num_lstm_layers=1, num_gat_layers=2, num_heads=4, horizon_steps=12, dropout=0.10)
    m8.load_state_dict(ck8["state_dict"])
    m8.eval()
    attn8 = extract_gatv2_edge_attention(m8, bundle08, fidx14, target_horizon_step=3, top_node=22, batch_size=256)

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.7), gridspec_kw={"height_ratios": [1.0, 1.25]})

    # (a) PEMS04 direction shift (153 bottlenecks)
    ax = axes[0]
    sm = attn4["summary_means"]
    cats = ["Self\n(Local)", "In\n(Upstream)", "Out\n(Downstream)"]
    norm_v = [sm["self_normal"], sm["in_normal"], sm["out_normal"]]
    hd_v = [sm["self_pre_cong"], sm["in_pre_cong"], sm["out_pre_cong"]]
    xc = np.arange(3)
    w = 0.34
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    b1 = ax.bar(xc - w / 2, norm_v, width=w, color="#CBD5E1", edgecolor="#94A3B8", lw=0.6, label="Normal (H = 0)")
    b2 = ax.bar(xc + w / 2, hd_v, width=w, color=PAL["coral"], alpha=0.90, label="Pre-High-Density (H = 1)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PAL["slate"])
    ax.annotate(
        "+22.5% rel.\n(+0.041)",
        xy=(2 + w / 2, hd_v[2] + 0.056), xytext=(2.06, 0.42),
        fontsize=8.0, fontweight="bold", color=PAL["coral"], ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["coral"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.2),
    )
    ax.set_xticks(xc, cats)
    ax.set_ylim(0, 0.60)
    ax.set_ylabel(r"Mean Attention ($\sum\alpha_{ij}$)")
    ax.set_title(f"(a) Held-Out PEMS04 ({len(attn4['bn_summary_df'])} Bottlenecks): Out Spillback Surge", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.0)

    # (b) Per-edge attention at PEMS08 N22
    ax = axes[1]
    tdf = attn8["top_edges_df"].copy()
    dir_map = {"Self": "Self", "In": "In (Up)", "Out": "Out (Down)"}
    edge_lbls = [f"N{int(r.src)} → N{int(r.dst)} ({dir_map.get(r.direction.split()[0], r.direction.split()[0])})" for r in tdf.itertuples(index=False)]
    ye = np.arange(len(tdf))
    h_bar = 0.36
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    ax.barh(ye + h_bar / 2, tdf["alpha_normal"], height=h_bar, color="#CBD5E1", edgecolor="#94A3B8", lw=0.5, label="Normal")
    ax.barh(ye - h_bar / 2, tdf["alpha_pre_cong"], height=h_bar, color=PAL["navy"], alpha=0.90, label="Pre-High-Density")
    xmax_e = float(max(tdf["alpha_normal"].max(), tdf["alpha_pre_cong"].max()))
    for idx_r, r in enumerate(tdf.itertuples(index=False)):
        diff = r.alpha_pre_cong - r.alpha_normal
        col_d = PAL["coral"] if diff > 0.005 else PAL["slate"]
        ax.text(max(r.alpha_normal, r.alpha_pre_cong) + xmax_e * 0.025, idx_r, f"{diff:+.4f}", va="center", fontsize=7.9, fontweight="bold" if diff > 0.005 else "normal", color=col_d)
    ax.set_yticks(ye, edge_lbls, fontsize=8.0)
    ax.set_xlim(0, xmax_e * 1.35)
    ax.set_xlabel(r"GATv2 Dynamic Edge Attention Weight $\alpha_{ij}$")
    ax.set_title("(b) PEMS08 Bottleneck N22: All 4/4 Out Edges Rise (+66.7%)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=PAL["grid"])

    fig.tight_layout(h_pad=1.2)
    _save(fig, "col_fig11_gatv2_attention_cross_city.png")


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    for old in FIG_DIR.glob("col_fig*.png"):
        old.unlink()

    b08 = prepare_pems_bundle("PEMS08", clean_dir=CLEAN_DIR, raw_dir=RAW_DIR)
    b04 = prepare_pems_bundle("PEMS04", clean_dir=CLEAN_DIR, raw_dir=RAW_DIR)

    make_fig01_stgatv2_architecture()
    make_fig02_fundamental_and_workday(b08)
    make_fig03_trajectories_all4(b08)
    make_fig04_stid_cycles(b08)
    make_fig05_rq1_validation()
    make_fig06_spatial_graph()
    make_fig07_pems08_rq2(b08)
    make_fig08_pems04_thresholds(b08, b04)
    make_fig09_pems04_cross_city(b04)
    make_fig10_pfi_cross_city()
    make_fig11_gatv2_cross_city(b08, b04)
    print("ALL 11 SURGICAL HIGH-DENSITY 300 DPI IEEE FIGURES GENERATED SUCCESSFULLY.")
