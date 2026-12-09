"""Generate publication-grade figures; use --slides-only for the two presentation dashboards."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from src.bottlenecks import (
    calibrate_congestion_thresholds,
    calibrate_persistence_duration,
    compute_raw_high_density,
    load_cleaned_pems,
    merge_phase_spans,
)
from src.data import prepare_pems_dataset
from src.models import BiDiffGRUForecaster, GBDT2WayForecaster
from src.plots_nb04 import MODEL_ORDER, MODEL_PALETTE, MODEL_SHORT, TRAINED_MODEL_ORDER, select_full_day_window
from src.train import (
    _find_clean_episodes,
    load_inductive_weights,
    predict_alerts_from_forecasts,
    predict_forecaster,
)

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _set_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _set_slide_dashboard_style() -> None:
    _set_ieee_style()
    plt.rcParams.update(
        {
            "font.size": 17.0,
            "axes.titlesize": 18.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 17.0,
            "legend.fontsize": 12.0,
            "xtick.labelsize": 15.0,
            "ytick.labelsize": 15.0,
        }
    )


def make_fig01_fundamental_thresholds() -> None:
    _set_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    rng = np.random.default_rng(42)

    for ax, city in zip(axes, ["PEMS08", "PEMS04"]):
        raw, _ = load_cleaned_pems(city)
        tr = raw[: int(round(raw.shape[0] * 0.60))]
        th = calibrate_congestion_thresholds(tr)
        oc = tr[..., 1].ravel()
        sp = tr[..., 2].ravel()
        idx = rng.choice(len(oc), size=min(30000, len(oc)), replace=False)
        hd = (sp[idx] < th.v_hd) & (oc[idx] >= th.o_sat)

        occ_bins = np.arange(0.0, 0.45, 0.005)
        bx, bsp = [], []
        for o0 in occ_bins:
            m = (oc >= o0) & (oc < o0 + 0.005)
            if int(m.sum()) >= 50:
                bx.append(o0 + 0.0025)
                bsp.append(float(np.mean(sp[m])))

        ax.scatter(oc[idx][~hd], sp[idx][~hd], s=2.5, alpha=0.16, color="#5d6d7e", rasterized=True, label="Normal / Free-Flow")
        ax.scatter(oc[idx][hd], sp[idx][hd], s=4.5, alpha=0.38, color="#c0392b", rasterized=True, label="High-Density Quadrant")
        ax.plot(bx, bsp, color="#111111", linewidth=2.0, label="Mean Speed $\\bar{v}(o)$")
        ax.axhline(th.v_hd, color="#c0392b", linestyle="--", linewidth=1.4, label=f"$v_{{\\mathrm{{hd}}}} = {th.v_hd:.2f}$ mph")
        ax.axvline(th.o_sat, color="#1f4e79", linestyle="-.", linewidth=1.4, label=f"$o_{{\\mathrm{{sat}}}} = {th.o_sat:.4f}$")
        ax.set_title(f"{city} (N={raw.shape[1]})")
        ax.set_xlabel("Occupancy (ratio)")
        ax.set_ylabel("Speed (mph)")
        ax.set_xlim(0, min(0.50, float(np.percentile(oc, 99.8))))
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_fundamental_thresholds.png", bbox_inches="tight")
    plt.close(fig)


def make_fig02_persistence_sensitivity() -> None:
    _set_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax = axes[0]
    for city, col, mk in [("PEMS08", "#1f4e79", "o"), ("PEMS04", "#c0392b", "s")]:
        raw, _ = load_cleaned_pems(city)
        tr = raw[: int(round(raw.shape[0] * 0.60))]
        th = calibrate_congestion_thresholds(tr)
        h_raw = compute_raw_high_density(tr, th.v_hd, th.o_sat)
        pers = calibrate_persistence_duration(h_raw, mass_floor=0.95)
        tbl = pers["table"]
        ax.plot(
            tbl["duration_min"],
            tbl["retained_mass_pct"],
            marker=mk,
            color=col,
            linewidth=1.8,
            label=f"{city} Retained Mass ($D_{{\\min}}={pers['D_min']}$ / {pers['D_min_minutes']}m)",
        )
    ax.axhline(95.0, color="#27ae60", linestyle=":", linewidth=1.5, label="95% Mass Floor")
    ax.set_title("(a) Self-Calibrated Persistence Duration $D_{\\min}$")
    ax.set_xlabel("Minimum Episode Duration (minutes)")
    ax.set_ylabel("Retained Congestion Mass (%)")
    ax.set_ylim(75, 102)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    ax = axes[1]
    s8 = pd.read_csv("outputs/nb03_sensitivity_pems08.csv")
    s4 = pd.read_csv("outputs/nb05_pems04_sensitivity.csv")
    labels = [
        f"{r['Perturbed_Factor'][:5]} ({r['Speed_Ratio']:.2f}/{r['Cap_Ratio']:.2f}/D{int(r['D_min_steps'])})"
        for _, r in s8.iterrows()
    ]
    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, s8["Jaccard_vs_Base_pct"], height=h, color="#1f4e79", label="PEMS08")
    ax.barh(y + h / 2, s4["Jaccard_vs_Base_pct"], height=h, color="#c0392b", alpha=0.85, label="PEMS04")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(65, 108)
    ax.set_xlabel("Jaccard Overlap vs. City Baseline (%)")
    ax.set_title("(b) Single-Factor Threshold Sensitivity")
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_persistence_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def make_fig03_framework_architecture() -> None:
    """Pipeline diagram covering Asymmetric Pinball + 2-Way Diffusion across BiDiff-GRU & GBDT-2Way."""
    _set_ieee_style()
    fig, ax = plt.subplots(figsize=(11.8, 4.1))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)

    def _box(x, y, w, h, text, fc="#eaf2f8", ec="#1f4e79", lw=1.4, fontsize=8.3, bold=False):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.55", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#1b2631",
        )

    def _arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.35))

    _box(1.0, 12.0, 15.0, 14.0, "Input Window\nBase (7) Channels\n[B, 12, N, 7]\n+ Directed Graph\n(P_f, P_b)", fc="#f4f6f7", ec="#34495e")

    # Top branch: BiDiff-GRU
    _arrow(16.6, 22.0, 20.5, 27.5)
    _box(21.2, 21.0, 25.0, 14.5, "Neural Graph Branch: BiDiff-GRU\nShared 1-Layer GRU (d=48)\n+ 2x Bidirectional Diffusion\n[h, P_f h, P_b h] -> Residual Head\n(26.5K params, set_graph)", fc="#d6eaf8", ec="#1f4e79", bold=True)

    # Bottom branch: GBDT-2Way
    _arrow(16.6, 16.0, 20.5, 10.5)
    _box(21.2, 2.5, 25.0, 14.5, "Industry Tabular Branch: GBDT-2Way\n37 Inductive 2-Way Lag Features\n(Self + P_f X + P_b X + STID)\n24 HistGradientBoosting Trees\n(12 Horizons x Occ / Speed)", fc="#e8f8f5", ec="#16a085", bold=True)

    # Merge into Asymmetric Pinball
    _arrow(46.8, 28.0, 50.6, 21.5)
    _arrow(46.8, 9.8, 50.6, 16.5)
    _box(51.2, 11.5, 16.0, 15.0, "Asymmetric Pinball\nLoss (P10 / P90)\nOcc: q = 0.90 (Upper)\nSpd: q = 0.10 (Lower)\n(vs. L1 Median Ablation)", fc="#fdebd0", ec="#d35400", bold=True)

    _arrow(67.8, 19.0, 71.0, 19.0)
    _box(71.6, 11.5, 14.0, 15.0, "Direct Thresholding\nSpeed_hat < v_hd\n& Occ_hat >= o_sat\n(Self-Calibrated RQ1\nNo Post-Hoc Shift)", fc="#fadbd8", ec="#c0392b")

    _arrow(86.2, 19.0, 88.8, 19.0)
    _box(89.3, 11.5, 9.7, 15.0, "Binary Alert\n15 / 30 / 60m\n+ 0-Epoch\nZero-Shot\nTransfer", fc="#d5f5e3", ec="#1e8449", bold=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_framework_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig04_benchmark_tradeoff() -> None:
    _set_ieee_style()
    df8 = pd.read_csv("outputs/nb04_pems08_benchmark.csv")
    df4_zs = pd.read_csv("outputs/nb05_pems04_zeroshot.csv")
    df4_loc = pd.read_csv("outputs/nb05_pems04_benchmark.csv")

    panels = [
        ("PEMS08 (Local, N=170)", df8),
        ("PEMS04 (Zero-Shot, N=307)", df4_zs),
        ("PEMS04 (Local, N=307)", df4_loc),
    ]
    models = TRAINED_MODEL_ORDER
    short_names = ["BiDiff-L1", "GBDT-L1", "GRU-Pinball", "BiDiff-Pinball", "GBDT-Pinball"]
    colors = [MODEL_PALETTE[m] for m in models]

    fig, axes = plt.subplots(2, 3, figsize=(13.4, 6.8), sharex="col", sharey="row")
    horizons = [15, 30, 60]
    x = np.arange(len(horizons))
    w = 0.145
    offsets = [((i - 2.0) * (w + 0.008) + (-0.025 if i < 2 else 0.025)) for i in range(5)]

    for col_i, (title, df) in enumerate(panels):
        for row_i, (metric, ylab) in enumerate([("Episode_DR_pct", "Episode DR (%)"), ("FAR_pct", "False Alarm Rate (%)")]):
            ax = axes[row_i, col_i]
            for m_i, (m_full, m_short, col) in enumerate(zip(models, short_names, colors)):
                sub = df[df["Model"] == m_full].set_index("Horizon_min").reindex(horizons)
                vals = sub[metric].to_numpy(dtype=float)
                is_l1 = "(L1)" in m_full
                ax.bar(
                    x + offsets[m_i],
                    vals,
                    width=w,
                    color=col,
                    edgecolor="#1E293B" if not is_l1 else "#64748B",
                    linewidth=0.45,
                    hatch="///" if is_l1 else None,
                    label=m_short,
                )
            ax.grid(axis="y", alpha=0.22, linestyle="--")
            if row_i == 0:
                ax.set_title(title)
                ax.set_ylim(0, 105)
            else:
                ax.set_ylim(0, 2.55)
                ax.set_xticks(x)
                ax.set_xticklabels([f"{h}m" for h in horizons])
                ax.set_xlabel("Prediction Horizon")
            if col_i == 0:
                ax.set_ylabel(ylab)

    axes[0, 0].text(
        0.02, 0.94, "Persistence: DR = 0.0%, FAR = 0.0%",
        transform=axes[0, 0].transAxes, ha="left", va="top",
        fontsize=7.5, color="#64748B", style="italic",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_benchmark_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def make_fig05_quantile_vs_l1_trajectory() -> None:
    """Clean focused 4-hour onset case study on PEMS08 N22 (Speed + Occupancy + Binary Alert Firing)."""
    from src.models import GRUOnlyForecaster
    from src.plots_nb04 import plot_early_warning_onset_and_leadtime

    prep = prepare_pems_dataset("PEMS08")
    raw_p8, _ = load_cleaned_pems("PEMS08")
    m_gru = load_inductive_weights(GRUOnlyForecaster(in_features=7, d_model=48), "outputs/models/pems08_gru_pinball.pt")
    m_l1 = load_inductive_weights(BiDiffGRUForecaster(prep.p_f, prep.p_b, in_features=7, d_model=48), "outputs/models/pems08_bidiff_gru_l1.pt")
    m_q = load_inductive_weights(BiDiffGRUForecaster(prep.p_f, prep.p_b, in_features=7, d_model=48), "outputs/models/pems08_bidiff_gru_pinball.pt")
    m_gl1 = GBDT2WayForecaster.load("outputs/models/pems08_gbdt_l1.joblib")
    m_gq = GBDT2WayForecaster.load("outputs/models/pems08_gbdt_pinball.joblib")

    p_gru = predict_forecaster(m_gru, prep.test_ds, prep.scaler_mean, prep.scaler_std, batch_size=256)
    p_l1 = predict_forecaster(m_l1, prep.test_ds, prep.scaler_mean, prep.scaler_std, batch_size=256)
    p_q = predict_forecaster(m_q, prep.test_ds, prep.scaler_mean, prep.scaler_std, batch_size=256)
    p_gl1 = m_gl1.predict_raw(prep.test_ds, prep.p_f, prep.p_b, prep.scaler_mean, prep.scaler_std)
    p_gq = m_gq.predict_raw(prep.test_ds, prep.p_f, prep.p_b, prep.scaler_mean, prep.scaler_std)

    preds = {
        "BiDiff-GRU (L1)": p_l1,
        "GBDT-2Way (L1)": p_gl1,
        "GRU-Only (Pinball)": p_gru,
        "BiDiff-GRU (Pinball)": p_q,
        "GBDT-2Way (Pinball)": p_gq,
    }
    alerts = {k: predict_alerts_from_forecasts(v, prep.thresholds.v_hd, prep.thresholds.o_sat) for k, v in preds.items()}
    top_node = int(np.argmax(prep.test_ds.h_curr.numpy().mean(axis=0)))

    plot_early_warning_onset_and_leadtime(
        raw_p8, prep.h_sust_full, prep.test_ds.sample_times.numpy(),
        preds, alerts, node_idx=top_node,
        v_hd=prep.thresholds.v_hd, o_sat=prep.thresholds.o_sat,
        out_path=FIG_DIR / "fig05_quantile_vs_l1_trajectory.png",
        city_label="PEMS08", show=False,
    )


def make_fig06_zeroshot_forecast_onset() -> None:
    """Clean 3-row Zero-Shot vs Local physical forecast & onset alert firing timeline on PEMS04 N79."""
    from src.plots_nb05 import plot_pems04_onset_transfer_timeline

    prep = prepare_pems_dataset("PEMS04")
    raw_p4, _ = load_cleaned_pems("PEMS04")
    top_n = int(np.argmax(prep.test_ds.h_curr.numpy().mean(axis=0)))

    zs_bd_l1 = load_inductive_weights(BiDiffGRUForecaster(prep.p_f, prep.p_b, in_features=7, d_model=48), "outputs/models/pems08_bidiff_gru_l1.pt", prep.p_f, prep.p_b)
    zs_bd_q = load_inductive_weights(BiDiffGRUForecaster(prep.p_f, prep.p_b, in_features=7, d_model=48), "outputs/models/pems08_bidiff_gru_pinball.pt", prep.p_f, prep.p_b)
    zs_gq = GBDT2WayForecaster.load("outputs/models/pems08_gbdt_pinball.joblib")
    loc_gq = GBDT2WayForecaster.load("outputs/models/pems04_gbdt_pinball.joblib")
    loc_bd_q = load_inductive_weights(BiDiffGRUForecaster(prep.p_f, prep.p_b, in_features=7, d_model=48), "outputs/models/pems04_bidiff_gru_pinball.pt", prep.p_f, prep.p_b)

    p_zs_l1 = predict_forecaster(zs_bd_l1, prep.test_ds, prep.scaler_mean, prep.scaler_std, batch_size=256)
    p_zs_bd = predict_forecaster(zs_bd_q, prep.test_ds, prep.scaler_mean, prep.scaler_std, batch_size=256)
    p_zs_gq = zs_gq.predict_raw(prep.test_ds, prep.p_f, prep.p_b, prep.scaler_mean, prep.scaler_std)
    p_loc_gq = loc_gq.predict_raw(prep.test_ds, prep.p_f, prep.p_b, prep.scaler_mean, prep.scaler_std)
    p_loc_bd = predict_forecaster(loc_bd_q, prep.test_ds, prep.scaler_mean, prep.scaler_std, batch_size=256)

    preds_c = {
        "BiDiff-GRU (L1 Zero-Shot)": p_zs_l1,
        "GBDT-2Way (Zero-Shot)": p_zs_gq,
        "GBDT-2Way (Local)": p_loc_gq,
        "BiDiff-GRU (Local)": p_loc_bd,
    }
    alerts_c = {
        "BiDiff-GRU (L1 Zero-Shot)": predict_alerts_from_forecasts(p_zs_l1, prep.thresholds.v_hd, prep.thresholds.o_sat),
        "BiDiff-GRU (Zero-Shot)": predict_alerts_from_forecasts(p_zs_bd, prep.thresholds.v_hd, prep.thresholds.o_sat),
        "GBDT-2Way (Zero-Shot)": predict_alerts_from_forecasts(p_zs_gq, prep.thresholds.v_hd, prep.thresholds.o_sat),
        "GBDT-2Way (Local)": predict_alerts_from_forecasts(p_loc_gq, prep.thresholds.v_hd, prep.thresholds.o_sat),
        "BiDiff-GRU (Local)": predict_alerts_from_forecasts(p_loc_bd, prep.thresholds.v_hd, prep.thresholds.o_sat),
    }

    plot_pems04_onset_transfer_timeline(
        raw_p4, prep.h_sust_full, prep.test_ds.sample_times.numpy(),
        preds_c, alerts_c, node_idx=top_n,
        v_hd=prep.thresholds.v_hd, o_sat=prep.thresholds.o_sat,
        out_path=FIG_DIR / "fig06_zeroshot_forecast_onset.png",
        show=False,
    )


def make_slide15_benchmark_dashboard() -> None:
    """Create the centered four-panel benchmark dashboard used on presentation slide 15."""
    _set_slide_dashboard_style()
    bench = pd.read_csv("outputs/nb04_pems08_benchmark.csv")
    horizons = sorted(bench["Horizon_min"].unique())
    x = np.arange(len(horizons))
    models = [m for m in TRAINED_MODEL_ORDER if m in set(bench["Model"].unique())]
    fig, axes = plt.subplots(1, 4, figsize=(24.0, 6.2))

    max_far = max(float(bench["FAR_pct"].max()) * 1.18, 1.42)
    max_lead = max(float(bench["Mean_Lead_min"].max()) * 1.16, 44.0)
    specs = [
        (axes[0], "Episode_DR_pct", "(a) Episode Detection Rate", "Episode DR (%)", (0, 104)),
        (axes[1], "FAR_pct", "(b) False Alarm Rate", "FAR (%)", (-0.03, max_far)),
        (axes[2], "Mean_Lead_min", "(c) Mean Lead-Time", "Lead-Time (min)", (0, max_lead)),
    ]

    for ax, metric, title, ylabel, ylim in specs:
        for model in models:
            sub = bench[bench["Model"] == model].set_index("Horizon_min").reindex(horizons)
            values = sub[metric].to_numpy(dtype=float)
            is_l1 = "(L1)" in model
            color = MODEL_PALETTE.get(model, "#475569")
            ax.plot(
                x, values,
                marker="s" if is_l1 else "o",
                linestyle="--" if is_l1 else "-",
                linewidth=1.8 if is_l1 else 2.3,
                markersize=7.0,
                color=color,
                label=MODEL_SHORT.get(model, model),
            )
            if model in ("BiDiff-GRU (Pinball)", "GBDT-2Way (Pinball)"):
                for xi, value in zip(x, values):
                    if metric == "Episode_DR_pct":
                        offset = 2.4 if model == "GBDT-2Way (Pinball)" else -3.4
                    elif metric == "FAR_pct":
                        offset = 0.07 if model == "BiDiff-GRU (Pinball)" else -0.08
                    else:
                        offset = 1.6 if model == "BiDiff-GRU (Pinball)" else -1.8
                    ax.annotate(
                        f"{value:.2f}" if metric == "FAR_pct" else f"{value:.1f}",
                        (xi, value + offset),
                        ha="center",
                        va="center",
                        fontsize=13.5,
                        fontweight="bold",
                        color=color,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}m" for h in horizons])
        ax.set_xlim(-0.2, len(horizons) - 0.7)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("Prediction Horizon")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    ax = axes[3]
    sub30 = bench[(bench["Horizon_min"] == 30) & (bench["Model"] != "Persistence")]
    label_offsets = {
        "GBDT-2Way (Pinball)": (-0.10, -8, "right"),
        "BiDiff-GRU (Pinball)": (0.10, -20, "right"),
        "GRU-Only (Pinball)": (0.12, 8, "right"),
        "BiDiff-GRU (L1)": (0.14, -7, "left"),
        "GBDT-2Way (L1)": (0.14, 8, "left"),
    }
    short_names = {
        "GBDT-2Way (Pinball)": "GBDT-PB",
        "BiDiff-GRU (Pinball)": "BiDiff-PB",
        "GRU-Only (Pinball)": "GRU-PB",
        "BiDiff-GRU (L1)": "BiDiff-L1",
        "GBDT-2Way (L1)": "GBDT-L1",
    }
    for _, row in sub30.iterrows():
        model = row["Model"]
        far = float(row["FAR_pct"])
        dr = float(row["Episode_DR_pct"])
        color = MODEL_PALETTE.get(model, "#475569")
        is_pinball = "(Pinball)" in model
        ax.scatter(far, dr, s=90 if is_pinball else 60, color=color, edgecolor="#1E293B", linewidth=0.7, zorder=3)
        dx, dy, align = label_offsets.get(model, (0.03, 3, "left"))
        ax.annotate(
            f"{short_names.get(model, model)}\nF1={float(row['All_F1']):.3f}, Lead={float(row['Mean_Lead_min']):.1f}m",
            (far, dr),
            xytext=(far + dx, dr + dy),
            textcoords="data",
            ha=align,
            va="center",
            fontsize=12.5,
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7},
        )
    ax.axhspan(80, 105, color="#EFF6FF", alpha=0.55, zorder=0)
    ax.axhline(80, color="#3B82F6", linestyle=":", linewidth=1.0)
    ax.set_xlim(-0.02, max(float(sub30["FAR_pct"].max()) * 1.22, 1.22))
    ax.set_ylim(5, 110)
    ax.set_title("(d) 30-min Detection vs. False Alarms")
    ax.set_xlabel("FAR (%) [lower is better]")
    ax.set_ylabel("Episode DR (%) [higher is better]")
    ax.grid(alpha=0.25, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False, fontsize=12.0)
    fig.tight_layout(rect=(0.01, 0.0, 0.99, 0.88), w_pad=0.65)
    fig.savefig(FIG_DIR / "fig07_slide15_benchmark_dashboard.png", bbox_inches="tight")
    plt.close(fig)


def make_slide17_transfer_dashboard() -> None:
    """Create the centered four-panel transfer dashboard with All F1 in the first panel."""
    _set_slide_dashboard_style()
    zero_shot = pd.read_csv("outputs/nb05_pems04_zeroshot.csv")
    local = pd.read_csv("outputs/nb05_pems04_benchmark.csv")
    combined = pd.concat([zero_shot, local], ignore_index=True)
    combined = combined[combined["Model"] != "Persistence"]
    models = [m for m in TRAINED_MODEL_ORDER if m in set(combined["Model"].unique())]
    data = combined[combined["Horizon_min"] == 30]

    fig, axes = plt.subplots(1, 4, figsize=(24.0, 6.2), sharey=True)
    min_f1 = max(0.68, float(data["All_F1"].min()) - 0.03)
    max_f1 = min(0.92, float(data["All_F1"].max()) + 0.035)
    max_far = max(float(data["FAR_pct"].max()) * 1.24, 1.95)
    max_lead = max(float(data["Mean_Lead_min"].max()) * 1.20, 24.5)
    specs = [
        (axes[0], "All_F1", "(a) All F1", "All F1", (min_f1, max_f1)),
        (axes[1], "Episode_DR_pct", "(b) Episode Detection Rate", "Episode DR (%)", (-4, 109)),
        (axes[2], "FAR_pct", "(c) False Alarm Rate", "FAR (%)", (-0.12, max_far)),
        (axes[3], "Mean_Lead_min", "(d) Mean Lead-Time", "Mean Lead-Time (min)", (8.5, max_lead)),
    ]

    for ax, metric, title, xlabel, xlim in specs:
        values_by_regime = {}
        for regime in ("Zero-Shot", "Local"):
            values_by_regime[regime] = [
                float(data[(data["Model"] == model) & (data["Regime"] == regime)][metric].iloc[0])
                for model in models
            ]
        zero_values = values_by_regime["Zero-Shot"]
        local_values = values_by_regime["Local"]
        span = xlim[1] - xlim[0]
        label_pad = span * 0.025

        for yi, (zero_value, local_value) in enumerate(zip(zero_values, local_values)):
            ax.plot([zero_value, local_value], [yi, yi], color="#64748B", linewidth=2.0, alpha=0.75, zorder=2)
            zero_label = f"{zero_value:.3f}" if metric == "All_F1" else (f"{zero_value:.2f}" if metric == "FAR_pct" else f"{zero_value:.1f}")
            local_label = f"{local_value:.3f}" if metric == "All_F1" else (f"{local_value:.2f}" if metric == "FAR_pct" else f"{local_value:.1f}")
            if zero_value <= local_value:
                ax.text(zero_value - label_pad, yi, zero_label, ha="right", va="center", fontsize=13.5, color="#B45309", fontweight="bold")
                ax.text(local_value + label_pad, yi, local_label, ha="left", va="center", fontsize=13.5, color="#1E3A8A", fontweight="bold")
            else:
                ax.text(local_value - label_pad, yi, local_label, ha="right", va="center", fontsize=13.5, color="#1E3A8A", fontweight="bold")
                ax.text(zero_value + label_pad, yi, zero_label, ha="left", va="center", fontsize=13.5, color="#B45309", fontweight="bold")

        ax.axhspan(1.5, len(models) - 0.45, color="#EFF6FF", alpha=0.45, zorder=0)
        ax.axhline(1.5, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        ax.scatter(zero_values, np.arange(len(models)), s=80, color="#F59E0B", edgecolor="#78350F", linewidth=0.8, zorder=4, label="Zero-Shot")
        ax.scatter(local_values, np.arange(len(models)), s=80, marker="D", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.8, zorder=5, label="Local")
        ax.set_yticks(np.arange(len(models)))
        if ax is axes[0]:
            ax.set_yticklabels(models)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_ylim(-0.55, len(models) - 0.45)
        ax.set_xlim(*xlim)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.25, linestyle="--")

    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=12.0)
    fig.tight_layout(rect=(0.01, 0.0, 0.99, 0.88), w_pad=0.65)
    fig.savefig(FIG_DIR / "fig08_slide17_transfer_dashboard.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--slides-only" in sys.argv[1:]:
        make_slide15_benchmark_dashboard()
        make_slide17_transfer_dashboard()
        print("Generated slide 15 and slide 17 dashboards")
        sys.exit(0)
    make_fig01_fundamental_thresholds()
    print("Generated fig01")
    make_fig02_persistence_sensitivity()
    print("Generated fig02")
    make_fig03_framework_architecture()
    print("Generated fig03")
    make_fig04_benchmark_tradeoff()
    print("Generated fig04")
    make_fig05_quantile_vs_l1_trajectory()
    print("Generated fig05")
    make_fig06_zeroshot_forecast_onset()
    print("Generated fig06")
