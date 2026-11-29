"""Generate 5 English 300 DPI IEEE-publication-grade figures in reports/figures/ from saved data & checkpoints."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from src.bottlenecks import (
    calibrate_congestion_thresholds,
    classify_traffic_phases,
    extract_precongestion_features,
)
from src.data import FEATURE_CONFIGS, prepare_pems_bundle
from src.explain import extract_gatv2_edge_attention
from src.models import STGATv2
from src.train import predict_anchors

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
CLEAN_DIR = ROOT / "datasets" / "cleaned"
RAW_DIR = ROOT / "datasets" / "data"

PAL = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "coral": "#D64545",
    "amber": "#D97706",
    "teal": "#1E8E7E",
    "purple": "#7C6BA8",
    "slate": "#334155",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "savefig.dpi": 300,
        "font.size": 10.0,
    }
)


def _bin_fd(data_tr: np.ndarray, bin_width: float = 0.01, min_cnt: int = 200):
    fl = data_tr[:, :, 0].ravel()
    oc = data_tr[:, :, 1].ravel()
    sp = data_tr[:, :, 2].ravel()
    edges = np.arange(0.0, 0.42 + bin_width, bin_width)
    bc, bq, bv = [], [], []
    for k in range(len(edges) - 1):
        m = (oc >= edges[k]) & (oc < edges[k + 1])
        if int(m.sum()) >= min_cnt:
            bc.append(0.5 * (edges[k] + edges[k + 1]))
            bq.append(float(fl[m].mean()))
            bv.append(float(sp[m].mean()))
    return np.array(bc), np.array(bq), np.array(bv)


def make_fig1_fundamental_thresholds(bundle08: dict, bundle04: dict) -> None:
    """Figure 1: Self-Calibrating Fundamental Diagram Q(o) & V(o) on Train (60%) — PEMS08 vs PEMS04."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))
    th08 = bundle08["train_thresholds"]
    th04 = bundle04["train_thresholds"]
    bc8, bq8, bv8 = _bin_fd(bundle08["data_raw"][: bundle08["t_train_end"]])
    bc4, bq4, bv4 = _bin_fd(bundle04["data_raw"][: bundle04["t_train_end"]])

    # (A) Flow-Occupancy Q(o)
    ax = axes[0]
    ax.grid(True, alpha=0.65)
    ax.plot(bc8, bq8, color=PAL["navy"], lw=2.3, marker="o", ms=3.5, label=f"PEMS08 Train ($o_{{\\mathrm{{sat}}}}={th08.o_sat:.4f}$)")
    ax.plot(bc4, bq4, color=PAL["coral"], lw=2.3, ls="--", marker="s", ms=3.5, label=f"PEMS04 Train ($o_{{\\mathrm{{sat}}}}={th04.o_sat:.4f}$)")
    ax.axvline(th08.o_sat, color=PAL["navy"], ls=":", lw=1.4)
    ax.axvline(th04.o_sat, color=PAL["coral"], ls=":", lw=1.4)
    ax.annotate(
        f"Auto-adapted $o_{{\\mathrm{{sat}}}}$\n{th08.o_sat:.4f} -> {th04.o_sat:.4f}",
        xy=(th04.o_sat, 420),
        xytext=(0.24, 515),
        fontsize=8.6,
        fontweight="bold",
        color=PAL["coral"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=PAL["coral"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.2),
    )
    ax.annotate(
        "Capacity Drop\n(Flow non-monotonic)",
        xy=(0.35, 310),
        xytext=(0.31, 180),
        fontsize=8.3,
        color=PAL["slate"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=PAL["grid"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=1.1),
    )
    ax.set_xlim(0.0, 0.42)
    ax.set_ylim(0, 585)
    ax.set_xlabel("Occupancy (fraction)")
    ax.set_ylabel("Mean Flow Q(o) (veh / 5 min)")
    ax.set_title("(a) Train-Only Fundamental Diagram Q(o): Self-Calibrating o_sat", fontweight="bold", fontsize=10.2)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="lower right", fontsize=8.3)

    # (B) Speed-Occupancy V(o)
    ax = axes[1]
    ax.grid(True, alpha=0.65)
    ax.fill_between([th04.o_sat, 0.42], 12, th04.v_cong, color="#FEE2E2", alpha=0.32, label="True-Congestion Regime (PEMS04)")
    ax.plot(bc8, bv8, color=PAL["navy"], lw=2.3, marker="o", ms=3.5, label=f"PEMS08 Train ($v_{{\\mathrm{{cong}}}}={th08.v_cong:.2f}$ mph)")
    ax.plot(bc4, bv4, color=PAL["coral"], lw=2.3, ls="--", marker="s", ms=3.5, label=f"PEMS04 Train ($v_{{\\mathrm{{cong}}}}={th04.v_cong:.2f}$ mph)")
    ax.axhline(th08.v_cong, color=PAL["navy"], ls=":", lw=1.2, alpha=0.8)
    ax.axhline(th04.v_cong, color=PAL["coral"], ls="-.", lw=1.2, alpha=0.8)
    ax.axvline(th08.o_sat, color=PAL["navy"], ls=":", lw=1.3)
    ax.axvline(th04.o_sat, color=PAL["coral"], ls=":", lw=1.3)
    ax.text(
        0.405,
        th04.v_cong + 2.2,
        f"Consistent FHWA <60% FFS:\nPEMS08 = {th08.v_cong:.2f} | PEMS04 = {th04.v_cong:.2f} mph",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=PAL["slate"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PAL["grid"]),
    )
    ax.set_xlim(0.0, 0.42)
    ax.set_ylim(12, 74)
    ax.set_xlabel("Occupancy (fraction)")
    ax.set_ylabel("Mean Speed V(o) (mph)")
    ax.set_title("(b) Speed-Occupancy Curve V(o) & Adaptive Congestion Boundary", fontweight="bold", fontsize=10.2)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper right", fontsize=8.1)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_fundamental_thresholds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_fundamental_thresholds.png")


def make_fig2_rq1_signals_and_graph(bundle08: dict) -> None:
    """Figure 2: (a) Full-cycle -60m..+90m pre-congestion trajectory (n=3,199 fresh onsets); (b) PR-AUC validation across feature groups + dynamic In+Out graph."""
    data = bundle08["data_raw"]
    T, N, _ = data.shape
    th_full = calibrate_congestion_thresholds(data[:, :, 0], data[:, :, 1], data[:, :, 2])
    _, cg, _ = classify_traffic_phases(data[:, :, 2], data[:, :, 1], th_full)
    csd = extract_precongestion_features(data, window=12)

    # Fresh breakdowns (identical to NB03: window=12, post_steps=18)
    window, post_steps = 12, 18
    fresh_on = []
    for u in range(N):
        ev = np.where(cg[window : T - post_steps, u] & (~cg[window - 1 : T - post_steps - 1, u]))[0] + window
        for t0 in ev:
            if (~cg[t0 - window : t0, u]).all():
                fresh_on.append((int(t0), u))

    rel_steps = np.arange(-window, post_steps + 1)
    rel_min = rel_steps * 5
    occ_rstd = np.array([np.mean([csd[t0 + off, u, 0] for t0, u in fresh_on]) for off in rel_steps])
    spd_slope = np.array([np.mean([csd[t0 + off, u, 6] for t0, u in fresh_on]) for off in rel_steps])
    occ_rstd_rel = occ_rstd / occ_rstd[0]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6))

    # (a) Event-aligned trajectory: detrended volatility vs signed speed slope
    ax = axes[0]
    ax.grid(True, alpha=0.65)
    ax.axvspan(-60, 0, color="#FEF3C7", alpha=0.45, label="Pre-Congestion Build-up (-60 to 0 min)")
    ax.axvspan(30, 90, color="#DCFCE7", alpha=0.45, label="Recovery Phase (+30 to +90 min)")
    ax.axvline(0, color=PAL["coral"], ls="--", lw=1.4)
    l1 = ax.plot(rel_min, occ_rstd_rel, color=PAL["navy"], lw=2.4, marker="o", ms=3.5, label="Detrended Volatility occ_rstd (rel. to -60m)")
    ax.set_xlabel("Time Relative to Congestion Onset t = 0 (min)")
    ax.set_ylabel("Relative Volatility (occ_rstd / baseline)", color=PAL["navy"], fontweight="bold")
    ax.tick_params(axis="y", labelcolor=PAL["navy"])
    ax.set_ylim(0.75, 3.65)
    ax.set_xlim(-62, 92)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(PAL["coral"])
    l2 = ax2.plot(rel_min, spd_slope, color=PAL["coral"], lw=2.3, ls="-.", marker="s", ms=3.4, label="Signed Speed Slope spd_slope (mph / 5 min)")
    ax2.axhline(0.0, color=PAL["coral"], ls=":", lw=1.0, alpha=0.7)
    ax2.set_ylabel("Signed Speed Slope (mph / 5 min)", color=PAL["coral"], fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=PAL["coral"])
    ax2.set_ylim(-2.6, 1.55)

    ax.annotate(
        f"Onset (t=0):\n{occ_rstd_rel[window]:.2f}x volatility spike",
        xy=(0, occ_rstd_rel[window]),
        xytext=(-34, 1.52),
        fontsize=8.0,
        fontweight="bold",
        color=PAL["navy"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["navy"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.1),
    )
    ax2.annotate(
        f"Recovery (+60m):\nslope flips +{spd_slope[window + 12]:.2f}\n(blocks false alarms)",
        xy=(60, spd_slope[window + 12]),
        xytext=(54, -1.75),
        fontsize=7.9,
        fontweight="bold",
        color=PAL["coral"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["coral"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.1),
    )

    lines_all = l1 + l2
    labels_all = [l.get_label() for l in lines_all]
    ax.legend(lines_all, labels_all, loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor=PAL["grid"])
    ax.set_title(f"(a) Full-Cycle Event Trajectory on PEMS08 (n = {len(fresh_on):,} Fresh Onsets)", fontweight="bold", fontsize=10.0)

    # (b) RQ1 Validation PR-AUC progression (exact verified NB03 numbers)
    ax = axes[1]
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    horizons = ["5 min", "15 min", "30 min"]
    x = np.arange(len(horizons))
    w = 0.24
    raw_pr = [0.1888, 0.1483, 0.1168]
    loc14_pr = [0.2486, 0.1817, 0.1448]
    dyn_pr = [0.2533, 0.1907, 0.1528]

    b1 = ax.bar(x - w, raw_pr, width=w * 0.94, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="Raw (3 sensors)")
    b2 = ax.bar(x, loc14_pr, width=w * 0.94, color=PAL["blue"], alpha=0.92, label="Local 14 Features (+22.5% to +31.7%)")
    b3 = ax.bar(x + w, dyn_pr, width=w * 0.94, color=PAL["navy"], label="+ Dynamic Directed In+Out (+1.9% to +5.5%)")

    for bars, fw in [(b1, "normal"), (b2, "normal"), (b3, "bold")]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=PAL["slate"])

    ax.text(
        0.97,
        0.74,
        "Static Topology Rejected:\nWeighted Betweenness\nSpearman r = 0.065 (p = 0.397)\nvs. Dynamic In+Out p < 1e-84",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color=PAL["slate"],
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec=PAL["grid"]),
    )
    ax.set_xticks(x, horizons)
    ax.set_ylim(0, 0.305)
    ax.set_ylabel("Validation PR-AUC (PEMS08, 60/20/20)")
    ax.set_title("(b) Stepwise RQ1 Gains: 14 Local Features & Dynamic Directed Graph", fontweight="bold", fontsize=10.0)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper right", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_rq1_signals_and_graph.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_rq1_signals_and_graph.png")


def make_fig3_cross_map_ablation(bundle04: dict) -> None:
    """Figure 3: (a) Symmetric 6-config Std-MAE reduction PEMS08 vs PEMS04; (b) PEMS04 5-60m MAE Speed curves incl. Zero-Shot."""
    df08 = pd.read_csv(OUT_DIR / "nb04_ablation_summary.csv")
    df04 = pd.read_csv(OUT_DIR / "nb05_pems04_ablation_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))

    # (a) Cross-map % Std-MAE reduction vs Raw(3)
    ax = axes[0]
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    cfgs = df08["Cấu hình"].tolist()[1:]
    eng_lbls = ["Base\n(7)", "+G1\nVolat. (10)", "+G2\nCoupl. (9)", "+G3\nSlope (9)", "Full\n(14)"]
    r08 = float(df08.loc[df08["Cấu hình"] == "Raw (3)", "Std-MAE (3 biến)"].iloc[0])
    r04 = float(df04.loc[df04["Cấu hình"] == "Raw (3)", "Std-MAE (3 biến)"].iloc[0])
    g08 = [-(float(df08.loc[df08["Cấu hình"] == c, "Std-MAE (3 biến)"].iloc[0]) - r08) / r08 * 100.0 for c in cfgs]
    g04 = [-(float(df04.loc[df04["Cấu hình"] == c, "Std-MAE (3 biến)"].iloc[0]) - r04) / r04 * 100.0 for c in cfgs]

    x = np.arange(len(cfgs))
    w = 0.36
    b8 = ax.bar(x - w / 2, g08, width=w, color=PAL["navy"], alpha=0.92, label="PEMS08 (170 stations — Primary)")
    b4 = ax.bar(x + w / 2, g04, width=w, color=PAL["coral"], alpha=0.88, label="PEMS04 (307 stations — Held-Out)")
    ymax = max(max(g08), max(g04))
    for i, (bar8, bar4) in enumerate(zip(b8, b4)):
        fw = "bold" if i == len(cfgs) - 1 else "normal"
        ax.text(bar8.get_x() + bar8.get_width() / 2, bar8.get_height() + 0.18, f"-{bar8.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=PAL["navy"])
        ax.text(bar4.get_x() + bar4.get_width() / 2, bar4.get_height() + 0.18, f"-{bar4.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=PAL["coral"])
    ax.set_xticks(x, eng_lbls, fontsize=8.4)
    ax.set_ylim(0, ymax * 1.24)
    ax.set_ylabel("Test Std-MAE Reduction vs. Raw (3) (%)")
    ax.set_title("(a) Symmetric 6-Config Feature Ablation Across Both Cities", fontweight="bold", fontsize=10.1)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper left", fontsize=8.2)

    # (b) PEMS04 multi-step MAE Speed curves (5..60m) for Zero-Shot Full(14), Raw(3), Base(7), Full(14)
    device = torch.device("cpu")
    targets04_t = torch.from_numpy(np.ascontiguousarray(bundle04["targets_scaled"], dtype=np.float32))
    curves = {}
    for label, ck_path, fidx in [
        ("Zero-Shot Full (14) [0 ep]", MODEL_DIR / "stgatv2_pems08_full14.pt", FEATURE_CONFIGS["Full (14)"]),
        ("Raw (3) [Trained]", MODEL_DIR / "stgatv2_pems04_raw3.pt", FEATURE_CONFIGS["Raw (3)"]),
        ("Base (7) [Trained]", MODEL_DIR / "stgatv2_pems04_base7.pt", FEATURE_CONFIGS["Base (7)"]),
        ("Full (14) [Trained]", MODEL_DIR / "stgatv2_pems04_full14.pt", FEATURE_CONFIGS["Full (14)"]),
    ]:
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        m = STGATv2(
            len(fidx), bundle04["edge_index"], bundle04["edge_type"],
            hidden_dim=ck["hidden_dim"], num_lstm_layers=ck["num_lstm_layers"],
            num_gat_layers=ck["num_gat_layers"], num_heads=ck["num_heads"],
            horizon_steps=ck["horizon_steps"], dropout=ck["dropout"],
        )
        m.load_state_dict({k: v for k, v in ck["state_dict"].items() if k not in ("edge_index", "edge_type")}, strict=False)
        m.eval()
        ft = torch.from_numpy(np.ascontiguousarray(bundle04["feats_scaled"][:, :, fidx], dtype=np.float32))
        yp, yt = predict_anchors(m, ft, targets04_t, bundle04["t_test"], 12, 12, device, batch_size=256)
        mean = bundle04["target_mean"].reshape(1, 1, 1, 3)
        std = bundle04["target_std"].reshape(1, 1, 1, 3)
        ae_spd = np.abs((yp * std + mean)[..., 2] - (yt * std + mean)[..., 2]).mean(axis=(0, 1))
        curves[label] = ae_spd

    ax = axes[1]
    ax.grid(True, alpha=0.65)
    steps_min = np.arange(1, 13) * 5
    for lbl, col, ls, mk, lw in [
        ("Zero-Shot Full (14) [0 ep]", PAL["amber"], ":", "d", 2.0),
        ("Raw (3) [Trained]", PAL["muted"], "--", "o", 2.0),
        ("Base (7) [Trained]", PAL["purple"], "-.", "s", 2.0),
        ("Full (14) [Trained]", PAL["navy"], "-", "^", 2.5),
    ]:
        ax.plot(steps_min, curves[lbl], color=col, ls=ls, lw=lw, marker=mk, ms=4.0, label=lbl)
    ax.annotate(
        "60 min: -6.79% vs Raw\n(-7.94% Std-MAE vs Zero-Shot)",
        xy=(60, curves["Full (14) [Trained]"][-1]),
        xytext=(38, 1.38),
        fontsize=8.0,
        fontweight="bold",
        color=PAL["navy"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PAL["navy"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.1),
    )
    ax.set_xticks([5, 15, 30, 45, 60])
    ax.set_xlabel("Forecasting Horizon Δt (min)")
    ax.set_ylabel("PEMS04 Test MAE Speed (mph)")
    ax.set_title("(b) PEMS04 Multi-Step Speed MAE Across 12 Horizons (5–60 min)", fontweight="bold", fontsize=10.1)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper left", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig3_cross_map_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_cross_map_ablation.png")


def make_fig4_pfi_consistency() -> None:
    """Figure 4: (a) Cross-map group PFI bar comparison; (b) Log-log scatter of all 14 features (Spearman rho = 0.9956)."""
    f08 = pd.read_csv(OUT_DIR / "nb04_permutation_importance.csv")
    f04 = pd.read_csv(OUT_DIR / "nb05_pems04_pfi.csv")
    m = f08[["feature", "group", "delta_std_mae"]].rename(columns={"delta_std_mae": "p8"}).merge(
        f04[["feature", "delta_std_mae"]].rename(columns={"delta_std_mae": "p4"}), on="feature"
    )
    rho14, p14 = spearmanr(m["p8"], m["p4"])

    # Exact verified group PFI from NB04/NB05
    grp_labels = [
        "Group 2:\nMultivar. Coupling",
        "Group 1:\nDetrended Volat.",
        "Group 3:\nSigned Slope",
        "Group 4:\nSTID Time Cycles",
    ]
    v08 = [0.00423, 0.00514, 0.02478, 0.06865]
    v04 = [0.00231, 0.00585, 0.02282, 0.05263]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))

    # (a) Group PFI comparison
    ax = axes[0]
    ax.grid(axis="x", alpha=0.65)
    ax.set_axisbelow(True)
    y = np.arange(len(grp_labels))
    h = 0.35
    b8 = ax.barh(y + h / 2, v08, height=h, color=PAL["navy"], alpha=0.92, label="PEMS08 (170 stations)")
    b4 = ax.barh(y - h / 2, v04, height=h, color=PAL["coral"], alpha=0.88, label="PEMS04 (307 stations)")
    xmax = max(max(v08), max(v04))
    for bars, col in [(b8, PAL["navy"]), (b4, PAL["coral"])]:
        for bar in bars:
            w_val = bar.get_width()
            ax.text(w_val + xmax * 0.02, bar.get_y() + bar.get_height() / 2, f"+{w_val:.5f}", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_yticks(y, grp_labels, fontsize=8.8)
    ax.set_xlim(0, xmax * 1.32)
    ax.set_xlabel("Test Permutation Importance ΔStd-MAE (5 Repeats)")
    ax.set_title("(a) Identical 4-Group Ranking Across Both Cities", fontweight="bold", fontsize=10.1)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="lower right", fontsize=8.3)

    # (b) Log-log scatter of all 14 features (PEMS08 vs PEMS04)
    ax = axes[1]
    ax.grid(True, which="major", alpha=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    grp_style = {
        "Raw (3 biến gốc)": ("Raw (3)", PAL["slate"], "D"),
        "Nhóm 4 — STID (Chu kỳ thời gian)": ("G4: STID", PAL["purple"], "s"),
        "Nhóm 3 — Độ dốc có dấu": ("G3: Signed Slope", PAL["amber"], "^"),
        "Nhóm 1 — Dao động khử dốc": ("G1: Detrended Volat.", PAL["blue"], "o"),
        "Nhóm 2 — Liên kết đa biến": ("G2: Multivar. Coupl.", PAL["teal"], "P"),
    }
    ax.plot([4e-4, 4e-1], [4e-4, 4e-1], color="#94A3B8", ls="--", lw=1.2, zorder=1)
    for gkey, (glbl, col, mk) in grp_style.items():
        sub = m[m["group"] == gkey]
        ax.scatter(sub["p8"], sub["p4"], color=col, marker=mk, s=62, edgecolor="white", lw=0.6, zorder=3, label=glbl)

    offsets = {
        "Flow": (-8, 9),
        "Occupancy": (7, -5),
        "Speed": (7, -10),
        "tod_cos": (7, -4),
        "tod_sin": (-36, 7),
        "occ_slope": (7, -6),
        "spd_slope": (-42, 7),
        "dow_sin": (7, -4),
        "occ_rstd": (-22, 9),
        "flow_rstd": (-44, 6),
        "flow_occ_decouple": (7, -6),
        "spd_rstd": (-36, -11),
        "occ_spd_corr": (7, -8),
        "dow_cos": (-34, -10),
    }
    for r in m.itertuples(index=False):
        dx, dy = offsets.get(r.feature, (6, 4))
        ax.annotate(
            r.feature,
            xy=(r.p8, r.p4),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color=PAL["slate"],
            fontweight="bold" if r.feature in ("occ_slope", "spd_slope", "occ_rstd", "tod_cos") else "normal",
        )

    ax.text(
        0.04,
        0.95,
        f"All 14 / 14 features > 0\nSpearman r = {rho14:.4f}\n(p = {p14:.2e})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=PAL["navy"],
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec=PAL["navy"], lw=0.9),
    )
    ax.set_xlim(6e-4, 4.8e-1)
    ax.set_ylim(3.5e-4, 4.8e-1)
    ax.set_xlabel("PEMS08 Feature Importance ΔStd-MAE (log scale)")
    ax.set_ylabel("PEMS04 Feature Importance ΔStd-MAE (log scale)")
    ax.set_title("(b) Cross-Map Rank Consistency of All 14 Features", fontweight="bold", fontsize=10.1)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="lower right", fontsize=7.5, ncol=1)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig4_pfi_consistency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_pfi_consistency.png")


def make_fig5_gatv2_attention(bundle08: dict, bundle04: dict) -> None:
    """Figure 5: (a) PEMS04 GATv2 edge attention (153 bottlenecks, Out +22.5%); (b) PEMS08 #1 Bottleneck N22 per-edge attention (4/4 Out edges rise, +66.7%)."""
    device = torch.device("cpu")
    fidx14 = FEATURE_CONFIGS["Full (14)"]

    # Load PEMS04 Full(14) & extract attention
    ck4 = torch.load(MODEL_DIR / "stgatv2_pems04_full14.pt", map_location=device, weights_only=False)
    m4 = STGATv2(14, bundle04["edge_index"], bundle04["edge_type"], hidden_dim=32, num_lstm_layers=1, num_gat_layers=2, num_heads=4, horizon_steps=12, dropout=0.10)
    m4.load_state_dict(ck4["state_dict"])
    m4.eval()
    attn4 = extract_gatv2_edge_attention(m4, bundle04, fidx14, target_horizon_step=3, top_node=None, batch_size=256)

    # Load PEMS08 Full(14) & extract attention at #1 bottleneck N22
    ck8 = torch.load(MODEL_DIR / "stgatv2_pems08_full14.pt", map_location=device, weights_only=False)
    m8 = STGATv2(14, bundle08["edge_index"], bundle08["edge_type"], hidden_dim=32, num_lstm_layers=1, num_gat_layers=2, num_heads=4, horizon_steps=12, dropout=0.10)
    m8.load_state_dict(ck8["state_dict"])
    m8.eval()
    attn8 = extract_gatv2_edge_attention(m8, bundle08, fidx14, target_horizon_step=3, top_node=22, batch_size=256)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))

    # (a) PEMS04 aggregated attention across 153 bottlenecks
    ax = axes[0]
    sm = attn4["summary_means"]
    cats = ["Self\n(Local Node)", "In\n(Upstream Inflow)", "Out\n(Downstream Spillback)"]
    norm_v = [sm["self_normal"], sm["in_normal"], sm["out_normal"]]
    cong_v = [sm["self_pre_cong"], sm["in_pre_cong"], sm["out_pre_cong"]]
    xc = np.arange(3)
    w = 0.34
    ax.grid(axis="y", alpha=0.65)
    ax.set_axisbelow(True)
    b1 = ax.bar(xc - w / 2, norm_v, width=w, color="#CBD5E1", edgecolor="#94A3B8", lw=0.6, label="Normal Regime (C = 0)")
    b2 = ax.bar(xc + w / 2, cong_v, width=w, color=PAL["coral"], alpha=0.90, label="Pre-Congestion (C = 1)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.011, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PAL["slate"])
    ax.annotate(
        "+22.5% rel.\n(+0.041)",
        xy=(2 + w / 2, cong_v[2]),
        xytext=(2.05, 0.335),
        fontsize=8.3,
        fontweight="bold",
        color=PAL["coral"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["coral"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=1.2),
    )
    ax.set_xticks(xc, cats, fontsize=8.8)
    ax.set_ylim(0, max(norm_v + cong_v) * 1.24)
    ax.set_ylabel("Mean Aggregated Edge Attention (sum α_ij)")
    ax.set_title(f"(a) GATv2 Direction Shift on PEMS04 ({len(attn4['bn_summary_df'])} Bottlenecks)", fontweight="bold", fontsize=10.1)
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    # (b) Per-edge attention at PEMS08 #1 bottleneck N22
    ax = axes[1]
    tdf = attn8["top_edges_df"].copy()
    dir_map = {"Self": "Self", "In": "In (Up)", "Out": "Out (Down)"}
    edge_lbls = [
        f"N{int(r.src)} -> N{int(r.dst)} ({dir_map.get(r.direction.split()[0], r.direction.split()[0])})"
        for r in tdf.itertuples(index=False)
    ]
    ye = np.arange(len(tdf))
    h_bar = 0.36
    ax.grid(axis="x", alpha=0.65)
    ax.set_axisbelow(True)
    ax.barh(ye + h_bar / 2, tdf["alpha_normal"], height=h_bar, color="#CBD5E1", edgecolor="#94A3B8", lw=0.5, label="Normal Regime")
    ax.barh(ye - h_bar / 2, tdf["alpha_pre_cong"], height=h_bar, color=PAL["navy"], alpha=0.90, label="Pre-Congestion")
    xmax_e = float(max(tdf["alpha_normal"].max(), tdf["alpha_pre_cong"].max()))
    for idx_r, r in enumerate(tdf.itertuples(index=False)):
        diff = r.alpha_pre_cong - r.alpha_normal
        col_d = PAL["coral"] if diff > 0.005 else PAL["slate"]
        ax.text(max(r.alpha_normal, r.alpha_pre_cong) + xmax_e * 0.025, idx_r, f"{diff:+.3f}", va="center", fontsize=8.0, fontweight="bold" if diff > 0.005 else "normal", color=col_d)
    ax.set_yticks(ye, edge_lbls, fontsize=8.3)
    ax.set_xlim(0, xmax_e * 1.32)
    ax.set_xlabel("GATv2 Dynamic Edge Attention Weight α_ij")
    ax.set_title("(b) Bottleneck N22 (PEMS08): All 4/4 Downstream Out Edges Rise (+66.7%)", fontweight="bold", fontsize=10.0)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper right", fontsize=8.2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig5_gatv2_attention.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_gatv2_attention.png")


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    b08 = prepare_pems_bundle("PEMS08", clean_dir=CLEAN_DIR, raw_dir=RAW_DIR)
    b04 = prepare_pems_bundle("PEMS04", clean_dir=CLEAN_DIR, raw_dir=RAW_DIR)
    make_fig1_fundamental_thresholds(b08, b04)
    make_fig2_rq1_signals_and_graph(b08)
    make_fig3_cross_map_ablation(b04)
    make_fig4_pfi_consistency()
    make_fig5_gatv2_attention(b08, b04)
    print("ALL 5 ENGLISH IEEE FIGURES GENERATED SUCCESSFULLY.")
