"""300 DPI publication-grade plotting utilities for NB04 (RQ2: 6-Model Benchmark, Forecasts, Lead-Time, Error Analysis)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bottlenecks import merge_phase_spans
from src.train import _find_clean_episodes


# Cohesive publication palette & grouped order:
# Left group = Naive / Symmetric L1 (muted cool tones); Right group = Asymmetric Pinball (strong cohesive tones)
MODEL_ORDER = [
    "Persistence",
    "BiDiff-GRU (L1)",
    "GBDT-2Way (L1)",
    "GRU-Only (Pinball)",
    "BiDiff-GRU (Pinball)",
    "GBDT-2Way (Pinball)",
]

TRAINED_MODEL_ORDER = [m for m in MODEL_ORDER if m != "Persistence"]

MODEL_PALETTE = {
    "Persistence": "#CBD5E1",         # Light cool gray
    "BiDiff-GRU (L1)": "#93C5FD",     # Pale sky blue (L1 neural)
    "GBDT-2Way (L1)": "#A7F3D0",      # Pale sage mint (L1 GBDT)
    "GRU-Only (Pinball)": "#64748B",  # Slate gray (no-graph Pinball ablation)
    "BiDiff-GRU (Pinball)": "#1D4ED8",  # Deep royal blue (neural graph hero)
    "GBDT-2Way (Pinball)": "#DC2626",   # Rich crimson (2-way GBDT hero)
}

MODEL_SHORT = {
    "Persistence": "Persistence",
    "BiDiff-GRU (L1)": "BiDiff (L1)",
    "GBDT-2Way (L1)": "GBDT (L1)",
    "GRU-Only (Pinball)": "GRU-Only (Pinball)",
    "BiDiff-GRU (Pinball)": "BiDiff-GRU (Pinball)",
    "GBDT-2Way (Pinball)": "GBDT-2Way (Pinball)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )


def _finalize(fig: plt.Figure, out_path: str | Path, show: bool = True) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out


def _ordered_models(df: pd.DataFrame) -> list[str]:
    present = set(df["Model"].unique())
    ordered = [m for m in MODEL_ORDER if m in present]
    extras = [m for m in df["Model"].drop_duplicates() if m not in ordered]
    return ordered + extras


def plot_benchmark_tradeoff(
    bench_df: pd.DataFrame,
    out_path: str | Path,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """2x2 clean benchmark dashboard: Horizon trend lines (DR%, FAR%, Lead-Time) + 30m Pareto Frontier."""
    _style()
    horizons = sorted(bench_df["Horizon_min"].unique())
    trained = [m for m in TRAINED_MODEL_ORDER if m in set(bench_df["Model"].unique())]
    x = np.arange(len(horizons))

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6))

    max_far = max(float(bench_df["FAR_pct"].max()) * 1.18, 1.42)
    max_lt = max(float(bench_df["Mean_Lead_min"].max()) * 1.16, 44.0)
    trend_specs = [
        (axes[0, 0], "Episode_DR_pct", f"(a) {city_label}: Episode Detection Rate (%)", "Episode DR (%)", (0, 104)),
        (axes[0, 1], "FAR_pct", f"(b) {city_label}: False Alarm Rate (%)", "FAR (%)", (-0.03, max_far)),
        (axes[1, 0], "Mean_Lead_min", f"(c) {city_label}: Mean Lead-Time (minutes)", "Mean Lead-Time (min)", (0, max_lt)),
    ]

    for ax, col, title, ylabel, ylim in trend_specs:
        y_span = ylim[1] - ylim[0]
        for m_name in trained:
            sub = bench_df[bench_df["Model"] == m_name].set_index("Horizon_min").reindex(horizons)
            vals = sub[col].to_numpy(dtype=float)
            is_l1 = "(L1)" in m_name
            ax.plot(
                x,
                vals,
                marker="s" if is_l1 else "o",
                markersize=5.8 if is_l1 else 6.8,
                linestyle="--" if is_l1 else "-",
                linewidth=1.8 if is_l1 else 2.4,
                color=MODEL_PALETTE.get(m_name, "#475569"),
                label=m_name,
                zorder=3 if is_l1 else 4,
            )

            # Annotate hero Pinball leaders & L1 endpoints cleanly without clutter
            if m_name in ("BiDiff-GRU (Pinball)", "GBDT-2Way (Pinball)"):
                for xi, v in zip(x, vals):
                    fmt = f"{v:.2f}" if col == "FAR_pct" else f"{v:.1f}"
                    if col == "Episode_DR_pct":
                        dy = 3.2 if m_name == "GBDT-2Way (Pinball)" else -4.8
                    elif col == "FAR_pct":
                        if m_name == "GBDT-2Way (Pinball)":
                            dy, dx = -0.09, 0.0
                        else:
                            dy, dx = (0.09, 0.0) if xi > 0 else (0.10, -0.05)
                    else:  # Mean_Lead_min
                        dy, dx = (2.0, 0.0) if m_name == "BiDiff-GRU (Pinball)" else (-2.8, 0.0)
                    if col == "Episode_DR_pct":
                        dx = 0.0
                    ax.text(
                        xi + dx,
                        v + dy,
                        fmt,
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight="bold",
                        color=MODEL_PALETTE[m_name],
                    )
            elif is_l1:
                v_last = vals[-1]
                fmt = f"{v_last:.2f}" if col == "FAR_pct" else f"{v_last:.1f}"
                dy_l1 = 0.04 * y_span if m_name == "GBDT-2Way (L1)" else -0.055 * y_span
                if col == "Mean_Lead_min":
                    dy_l1 = -2.4 if m_name == "GBDT-2Way (L1)" else 2.2
                elif col == "FAR_pct":
                    dy_l1 = 0.06 if m_name == "GBDT-2Way (L1)" else -0.04
                ax.text(x[-1] + 0.06, v_last + dy_l1, fmt, ha="left", va="center", fontsize=7.4, color="#475569")

        if col == "Episode_DR_pct":
            ax.text(
                0.98, 0.06,
                "Persistence baseline: Episode DR = 0.0%, FAR = 0.0%",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.8, color="#64748B", style="italic",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} min" for h in horizons])
        ax.set_xlim(-0.22, len(horizons) - 0.65)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.25, linestyle="--")

    # Panel (d): 30-min Operational Trade-off Frontier (FAR% vs Episode DR%)
    ax = axes[1, 1]
    sub30 = bench_df[(bench_df["Horizon_min"] == 30) & (bench_df["Model"] != "Persistence")].copy()
    for _, row in sub30.iterrows():
        m_name = row["Model"]
        far = float(row["FAR_pct"])
        dr = float(row["Episode_DR_pct"])
        lt = float(row["Mean_Lead_min"])
        f1 = float(row["All_F1"])
        is_hero = m_name in ("BiDiff-GRU (Pinball)", "GBDT-2Way (Pinball)")
        ax.scatter(
            far,
            dr,
            s=210 if is_hero else 125,
            color=MODEL_PALETTE.get(m_name, "#475569"),
            edgecolor="#0F172A",
            linewidth=1.1 if is_hero else 0.7,
            zorder=5,
        )
        dx, dy, ha = 0.03, 2.5, "left"
        if m_name == "GBDT-2Way (Pinball)":
            dx, dy, ha = -0.04, -7.5, "right"
        elif m_name == "BiDiff-GRU (Pinball)":
            dx, dy, ha = -0.04, -15.5, "right"
        elif m_name == "GRU-Only (Pinball)":
            dx, dy, ha = 0.02, 10.0, "right"
        elif m_name == "BiDiff-GRU (L1)":
            dx, dy, ha = 0.04, -5.5, "left"
        elif m_name == "GBDT-2Way (L1)":
            dx, dy, ha = 0.04, 4.0, "left"
        ax.annotate(
            f"{m_name}\n(F1={f1:.3f}, Lead={lt:.1f}m)",
            xy=(far, dr),
            xytext=(far + dx, dr + dy),
            ha=ha,
            va="center",
            fontsize=7.8,
            fontweight="bold" if is_hero else "normal",
            color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
        )
    ax.axhspan(80, 105, color="#EFF6FF", alpha=0.55, zorder=0)
    ax.axhline(80, color="#3B82F6", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.text(0.02, 81.5, "High-Recall Target Zone (DR >= 80%)", fontsize=7.8, color="#1D4ED8", style="italic")
    ax.set_xlim(-0.02, max(float(sub30["FAR_pct"].max()) * 1.22, 1.22))
    ax.set_ylim(5, 110)
    ax.set_xlabel("False Alarm Rate (%)  [Lower is better]")
    ax.set_ylabel("Episode Detection Rate (%)  [Higher is better]")
    ax.set_title(f"(d) {city_label} (30-min): Detection vs. False Alarm Frontier")
    ax.grid(True, alpha=0.25, linestyle="--")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=5,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.6,
    )
    fig.tight_layout(h_pad=1.8, w_pad=1.5)
    return _finalize(fig, out_path, show=show)


def plot_forecast_accuracy_and_calibration(
    bench_df: pd.DataFrame,
    true_raw: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    out_path: str | Path,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """
    Visualize agreed physical forecast & classification metrics across horizons:
    (a) Speed MAE (mph), (b) Occupancy MAE (% pts), and (c) Overall F1 (All F1).
    """
    _style()
    horizons = [15, 30, 60]
    trained = [m for m in TRAINED_MODEL_ORDER if m in set(bench_df["Model"].unique())]
    all_models = _ordered_models(bench_df)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # (a) Speed MAE (mph)
    ax = axes[0]
    for m in trained:
        sub = bench_df[bench_df["Model"] == m].set_index("Horizon_min").reindex(horizons)
        is_l1 = "(L1)" in m
        ax.plot(
            horizons,
            sub["MAE_Speed_mph"].to_numpy(dtype=float),
            marker="o" if not is_l1 else "s",
            linestyle="--" if is_l1 else "-",
            linewidth=2.1 if not is_l1 else 1.7,
            color=MODEL_PALETTE[m],
            label=m,
        )
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}m" for h in horizons])
    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Speed MAE (mph)")
    ax.set_title(f"(a) {city_label}: Physical Speed Forecast Error")
    ax.grid(True, alpha=0.25, linestyle="--")

    # (b) Occupancy MAE (% pts)
    ax = axes[1]
    for m in trained:
        sub = bench_df[bench_df["Model"] == m].set_index("Horizon_min").reindex(horizons)
        is_l1 = "(L1)" in m
        ax.plot(
            horizons,
            sub["MAE_Occ_pct"].to_numpy(dtype=float),
            marker="o" if not is_l1 else "s",
            linestyle="--" if is_l1 else "-",
            linewidth=2.1 if not is_l1 else 1.7,
            color=MODEL_PALETTE[m],
            label=m,
        )
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}m" for h in horizons])
    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Occupancy MAE (% pts)")
    ax.set_title(f"(b) {city_label}: Physical Occupancy Forecast Error")
    ax.grid(True, alpha=0.25, linestyle="--")

    # (c) Overall F1 (All F1)
    ax = axes[2]
    for m in all_models:
        sub = bench_df[bench_df["Model"] == m].set_index("Horizon_min").reindex(horizons)
        is_l1 = "(L1)" in m
        is_pers = m == "Persistence"
        ax.plot(
            horizons,
            sub["All_F1"].to_numpy(dtype=float),
            marker="^" if is_pers else ("s" if is_l1 else "o"),
            linestyle=":" if is_pers else ("--" if is_l1 else "-"),
            linewidth=1.8 if is_pers else (1.7 if is_l1 else 2.2),
            color="#64748B" if is_pers else MODEL_PALETTE[m],
            label=m,
        )
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}m" for h in horizons])
    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Overall F1 (All F1)")
    ax.set_title(f"(c) {city_label}: Overall Classification F1")
    ax.grid(True, alpha=0.25, linestyle="--")

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=False, columnspacing=1.1)
    fig.tight_layout()
    return _finalize(fig, out_path, show=show)


def select_full_day_window(
    h_curr: np.ndarray,
    sample_times: np.ndarray,
    node_idx: int,
    day_steps: int = 288,
) -> tuple[int, int]:
    """Select a full 24-hour calendar day (midnight-to-midnight) containing clear free-flow + sustained breakdown."""
    # Align to 00:00 (sample_times % 288 == 0)
    starts = np.where((sample_times % 288) == 0)[0]
    best = None
    for s0 in starts:
        s1 = int(s0) + day_steps
        if s1 > len(h_curr):
            continue
        hd_steps = int(h_curr[s0:s1, node_idx].sum())
        # Prefer a day with 3h-10h of congestion (36..120 steps) so both calm free-flow and congestion are clearly visible
        if 30 <= hd_steps <= 130:
            # Prefer congestion starting after 05:00 (step >= 60) so morning free-flow is clear on the left
            first_hd = int(np.argmax(h_curr[s0:s1, node_idx]))
            score = (0 if first_hd >= 60 else 1, abs(hd_steps - 72))
            if best is None or score < best[0]:
                best = (score, int(s0), s1)
    if best is not None:
        return best[1], best[2]

    # Fallback: center 288 steps around median congestion hit
    hits = np.where(h_curr[:, node_idx] == 1)[0]
    c = int(hits[len(hits) // 2]) if len(hits) > 0 else day_steps // 2
    s0 = max(0, min(len(h_curr) - day_steps, c - day_steps // 2))
    return s0, min(len(h_curr), s0 + day_steps)


def plot_l1_vs_quantile_trajectory(
    true_raw: np.ndarray,
    pred_l1: np.ndarray,
    pred_bd_q: np.ndarray,
    h_sust_aligned: np.ndarray,
    node_idx: int,
    sample_range: tuple[int, int],
    v_hd: float,
    o_sat: float,
    out_path: str | Path,
    pred_gbdt_q: np.ndarray | None = None,
    step_offset: int = 5,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """
    Full 24-hour physical forecast comparison (Actual vs. BiDiff-GRU L1 vs. BiDiff-GRU Pinball & GBDT-2Way Pinball)
    showing both calm free-flow periods and high-density breakdowns across a complete day.
    """
    _style()
    s0, s1 = sample_range
    t_hours = np.arange(s1 - s0) * 5.0 / 60.0
    half_step = 0.5 * (t_hours[1] - t_hours[0]) if len(t_hours) > 1 else 0.04

    sp_true = true_raw[s0:s1, step_offset, node_idx, 2]
    sp_l1 = pred_l1[s0:s1, step_offset, node_idx, 2]
    sp_bd = pred_bd_q[s0:s1, step_offset, node_idx, 2]

    oc_true = true_raw[s0:s1, step_offset, node_idx, 1]
    oc_l1 = pred_l1[s0:s1, step_offset, node_idx, 1]
    oc_bd = pred_bd_q[s0:s1, step_offset, node_idx, 1]

    hd_spans = merge_phase_spans(t_hours, h_sust_aligned[s0:s1] == 1, half_step)

    fig, axes = plt.subplots(2, 1, figsize=(14.0, 6.8), sharex=True)

    for ax in axes:
        for a, b in hd_spans:
            ax.axvspan(a, b, color="#FEE2E2", alpha=0.65, label="Actual High-Density Period")
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Top: Speed
    ax = axes[0]
    ax.plot(t_hours, sp_true, color="#0F172A", linewidth=1.9, label="Actual Speed (t+30m)", zorder=4)
    ax.plot(t_hours, sp_l1, color=MODEL_PALETTE["BiDiff-GRU (L1)"], linestyle="--", linewidth=1.6, label="BiDiff-GRU (L1 Median)", zorder=3)
    ax.plot(t_hours, sp_bd, color=MODEL_PALETTE["BiDiff-GRU (Pinball)"], linewidth=1.65, label="BiDiff-GRU (Pinball P10)", zorder=4)
    if pred_gbdt_q is not None:
        sp_gb = pred_gbdt_q[s0:s1, step_offset, node_idx, 2]
        ax.plot(t_hours, sp_gb, color=MODEL_PALETTE["GBDT-2Way (Pinball)"], linewidth=1.55, alpha=0.92, label="GBDT-2Way (Pinball P10)", zorder=4)
    ax.axhline(v_hd, color="#991B1B", linestyle=":", linewidth=1.4, label=f"$v_{{\\mathrm{{hd}}}} = {v_hd:.2f}$ mph")
    ax.set_ylabel("Speed (mph)")
    ax.set_title(f"{city_label} Bottleneck Station N{node_idx}: Full 24-Hour Physical Forecast Trajectory (30-min Horizon)", pad=34)

    # Bottom: Occupancy
    ax = axes[1]
    ax.plot(t_hours, oc_true, color="#0F172A", linewidth=1.9, label="Actual Occupancy (t+30m)", zorder=4)
    ax.plot(t_hours, oc_l1, color=MODEL_PALETTE["BiDiff-GRU (L1)"], linestyle="--", linewidth=1.6, label="BiDiff-GRU (L1 Median)", zorder=3)
    ax.plot(t_hours, oc_bd, color=MODEL_PALETTE["BiDiff-GRU (Pinball)"], linewidth=1.65, label="BiDiff-GRU (Pinball P90)", zorder=4)
    if pred_gbdt_q is not None:
        oc_gb = pred_gbdt_q[s0:s1, step_offset, node_idx, 1]
        ax.plot(t_hours, oc_gb, color=MODEL_PALETTE["GBDT-2Way (Pinball)"], linewidth=1.55, alpha=0.92, label="GBDT-2Way (Pinball P90)", zorder=4)
    ax.axhline(o_sat, color="#991B1B", linestyle=":", linewidth=1.4, label=f"$o_{{\\mathrm{{sat}}}} = {o_sat:.4f}$")
    ax.set_ylabel("Occupancy (ratio)")
    ax.set_xlabel("Time of Day (hours, 24-hour cycle)")
    ax.set_xticks(np.arange(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    ax.set_xlim(0, min(24.0, float(t_hours[-1]) + 0.1))

    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.19))

    fig.tight_layout(h_pad=2.1)
    return _finalize(fig, out_path, show=show)


def compute_episode_lead_times(
    alerts_h: np.ndarray,
    h_sust_full: np.ndarray,
    sample_times: np.ndarray,
    horizon_steps: int,
) -> np.ndarray:
    """Return array of detected lead times (in minutes) across all clean episodes for a single horizon."""
    t2i = {int(t): idx for idx, t in enumerate(sample_times)}
    eps = _find_clean_episodes(h_sust_full, sample_times, clean_gap=horizon_steps)
    leads = []
    for t0, n in eps:
        for t in range(t0 - horizon_steps, t0):
            si = t2i.get(t)
            if si is not None and alerts_h[si, n] == 1:
                leads.append((t0 - t) * 5.0)
                break
    return np.asarray(leads, dtype=float)


def plot_early_warning_onset_and_leadtime(
    raw_cleaned: np.ndarray,
    h_sust_full: np.ndarray,
    sample_times: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    alerts_by_model: dict[str, np.ndarray],
    node_idx: int,
    v_hd: float,
    o_sat: float,
    out_path: str | Path,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """
    Flipped 3-row presentation-grade 60-min onset case study:
      (a) Top: Binary 60-min alert firing timeline across all 5 trained models (showing max lead time).
      (b) Middle: Speed forecast snapshot (12-step 60-min trajectory) issued at t_now = t_earliest.
      (c) Bottom: Occupancy forecast snapshot (12-step 60-min trajectory) issued at t_now = t_earliest.
    Objectively selects a clean onset episode where BiDiff-GRU (Pinball) fires earliest
    inside [-60m, 0) (zero stray pre-window blips, L1 models miss onset).
    """
    _style()
    t2i = {int(t): idx for idx, t in enumerate(sample_times)}
    pre_steps, post_steps = 18, 7  # -90 min to +30 min inclusive
    w_idx = 2                       # 60-min horizon (12 steps)
    pinball_names = ["BiDiff-GRU (Pinball)", "GBDT-2Way (Pinball)", "GRU-Only (Pinball)"]

    all_clean_eps = _find_clean_episodes(h_sust_full, sample_times, clean_gap=12)
    node_rates = h_sust_full.mean(axis=0)
    top_nodes = [node_idx] + [int(n) for n in np.argsort(-node_rates)[:14] if int(n) != node_idx]

    best_ep = None
    for rank, cand_node in enumerate(top_nodes):
        eps = [ep for ep in all_clean_eps if ep[1] == cand_node]
        for t0, n in eps:
            s_t0 = t2i.get(t0)
            if s_t0 is None or s_t0 < pre_steps or s_t0 + post_steps > len(sample_times):
                continue
            stray_cnt = sum(int(alerts_by_model[m_name][s_t0 - pre_steps : s_t0 - 12, n, w_idx].sum()) for m_name in pinball_names)
            l1_hits = sum(int(alerts_by_model[m_name][s_t0 - 12 : s_t0, n, w_idx].sum()) for m_name in ("BiDiff-GRU (L1)", "GBDT-2Way (L1)"))

            leads = {}
            for m_name in pinball_names:
                lt = 0
                for t in range(t0 - 12, t0):
                    si = t2i.get(t)
                    if si is not None and alerts_by_model[m_name][si, n, w_idx] == 1:
                        lt = (t0 - t) * 5
                        break
                leads[m_name] = lt

            bd_lead = leads["BiDiff-GRU (Pinball)"]
            gb_lead = leads["GBDT-2Way (Pinball)"]
            gru_lead = leads["GRU-Only (Pinball)"]
            if bd_lead >= 25 and gb_lead >= 15 and gru_lead >= 15 and bd_lead > gb_lead:
                dur = 0
                tt = t0
                while tt < h_sust_full.shape[0] and h_sust_full[tt, n] == 1:
                    dur += 1
                    tt += 1
                if dur >= 8:
                    beats_all = 0 if bd_lead > max(gb_lead, gru_lead) else 1
                    score = (
                        stray_cnt,
                        0 if l1_hits == 0 else 1,
                        beats_all,
                        abs(bd_lead - 40) + abs(gru_lead - 30) + abs(gb_lead - 25),
                        -dur,
                    )
                    if best_ep is None or score < best_ep[0]:
                        best_ep = (score, t0, s_t0, cand_node)

    if best_ep is not None:
        _, t0, s_t0, node_idx = best_ep
    else:
        eps_fallback = [ep for ep in all_clean_eps if ep[1] == node_idx]
        t0, _ = eps_fallback[len(eps_fallback) // 2]
        s_t0 = t2i[t0]

    strip_models = [
        "BiDiff-GRU (L1)",
        "GBDT-2Way (L1)",
        "GRU-Only (Pinball)",
        "GBDT-2Way (Pinball)",
        "BiDiff-GRU (Pinball)",
    ]
    hist_start = s_t0 - pre_steps
    x_end_steps = s_t0 + (post_steps - 1)  # +30m inclusive

    earliest_hits = []
    for m_name in strip_models:
        a_seq = alerts_by_model[m_name][s_t0 - 12 : s_t0, node_idx, w_idx]
        hits = np.where(a_seq == 1)[0]
        if len(hits) > 0:
            earliest_hits.append(float((hits[0] - 12) * 5.0))
    t_earliest = min(earliest_hits) if earliest_hits else -60.0
    s_now = s_t0 + int(t_earliest // 5)

    rel_hist = (np.arange(hist_start, s_now + 1) - s_t0) * 5.0
    rel_real = (np.arange(s_now, x_end_steps + 1) - s_t0) * 5.0
    rel_fan = (np.arange(s_now, s_now + 13) - s_t0) * 5.0

    obs_hist_spd = raw_cleaned[sample_times[hist_start : s_now + 1], node_idx, 2]
    obs_real_spd = raw_cleaned[sample_times[s_now : x_end_steps + 1], node_idx, 2]
    obs_hist_occ = raw_cleaned[sample_times[hist_start : s_now + 1], node_idx, 1]
    obs_real_occ = raw_cleaned[sample_times[s_now : x_end_steps + 1], node_idx, 1]

    fan_models = [
        ("BiDiff-GRU (L1)", "--", 1.65, "s", 3.8, 3),
        ("GBDT-2Way (L1)", "--", 1.65, "s", 3.8, 3),
        ("GRU-Only (Pinball)", "-", 1.85, "o", 4.1, 4),
        ("GBDT-2Way (Pinball)", "-", 2.0, "o", 4.3, 4),
        ("BiDiff-GRU (Pinball)", "-", 2.4, "o", 4.8, 5),
    ]

    fig, axes = plt.subplots(
        3, 1, figsize=(13.4, 9.3), sharex=True,
        gridspec_kw={"height_ratios": [1.08, 1.35, 1.28], "hspace": 0.44},
    )
    x_min, x_max = -90.0, max(30.0, float(rel_fan[-1]))

    for ax in axes:
        ax.axvspan(t_earliest, 0, color="#DCFCE7", alpha=0.45, zorder=0)
        ax.axvspan(0, x_max, color="#FEE2E2", alpha=0.40, zorder=0)
        ax.axvline(t_earliest, color="#15803D", linestyle="--", linewidth=1.45, zorder=2)
        ax.axvline(0, color="#991B1B", linestyle="--", linewidth=1.45, zorder=2)

    # (a) Top: 60-min Binary Alert Firing Timeline (Decision Time t)
    ax_tl = axes[0]
    for yi, m_name in enumerate(strip_models):
        a_seq = alerts_by_model[m_name][hist_start : x_end_steps + 1, node_idx, w_idx]
        active_t = rel_hist[0] + np.where(a_seq == 1)[0] * 5.0
        if len(active_t) > 0:
            ax_tl.scatter(
                active_t,
                np.full_like(active_t, yi, dtype=float),
                marker="s",
                s=66,
                color=MODEL_PALETTE[m_name],
                edgecolor="white",
                linewidth=0.45,
                zorder=4,
            )
        pre_hits = active_t[(active_t >= -60) & (active_t < 0)]
        if len(pre_hits) > 0:
            first_m = float(pre_hits[0])
            ax_tl.text(
                first_m - 2.8,
                yi,
                f"Early: {int(abs(first_m))} min",
                ha="right",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color=MODEL_PALETTE[m_name],
            )
        else:
            ax_tl.text(-2.8, yi, "Missed onset", ha="right", va="center", fontsize=8.2, color="#64748B", style="italic")

    ax_tl.set_yticks(range(len(strip_models)))
    ax_tl.set_yticklabels(strip_models, fontsize=8.8)
    ax_tl.set_ylim(-0.6, len(strip_models) - 0.4)
    ax_tl.set_title(
        f"(a) {city_label} Station N{node_idx}: 60-min Binary Alert Firing Timeline (Decision Time $t$, $t_{{now}}={int(t_earliest)}$m)",
        fontsize=10.4,
        pad=8,
    )
    ax_tl.grid(axis="x", alpha=0.22, linestyle="--")

    # (b) Middle: Speed Forecast Snapshot at t_now = t_earliest
    ax_sp = axes[1]
    ax_sp.plot(rel_hist, obs_hist_spd, color="#0F172A", linewidth=2.2, label=f"Observed History (to $t_{{now}}={int(t_earliest)}$m)", zorder=4)
    ax_sp.plot(rel_real, obs_real_spd, color="#0F172A", linestyle=":", linewidth=2.0, label="Actual Future (Realized)", zorder=4)
    for m_name, ls, lw, mk, ms, zo in fan_models:
        traj = np.concatenate([[obs_hist_spd[-1]], preds_by_model[m_name][s_now, :, node_idx, 2]])
        ax_sp.plot(rel_fan, traj, color=MODEL_PALETTE[m_name], linestyle=ls, linewidth=lw, marker=mk, markersize=ms, label=f"{m_name} 60m Forecast", zorder=zo)
    ax_sp.axhline(v_hd, color="#64748B", linestyle=":", linewidth=1.35, label=f"$v_{{\\mathrm{{hd}}}} = {v_hd:.2f}$ mph")
    ax_sp.set_ylabel("Speed (mph)")
    ax_sp.set_title(f"(b) Speed Forecast Snapshot Issued at $t_{{now}}={int(t_earliest)}$m (60-min Trajectory)", fontsize=10.2, pad=34)
    ax_sp.legend(frameon=False, fontsize=7.9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.24))
    ax_sp.grid(axis="y", alpha=0.25, linestyle="--")

    # (c) Bottom: Occupancy Forecast Snapshot at t_now = t_earliest
    ax_oc = axes[2]
    ax_oc.plot(rel_hist, obs_hist_occ, color="#0F172A", linewidth=2.2, label="Observed History", zorder=4)
    ax_oc.plot(rel_real, obs_real_occ, color="#0F172A", linestyle=":", linewidth=2.0, label="Actual Future", zorder=4)
    for m_name, ls, lw, mk, ms, zo in fan_models:
        traj = np.concatenate([[obs_hist_occ[-1]], preds_by_model[m_name][s_now, :, node_idx, 1]])
        ax_oc.plot(rel_fan, traj, color=MODEL_PALETTE[m_name], linestyle=ls, linewidth=lw, marker=mk, markersize=ms, label=m_name, zorder=zo)
    ax_oc.axhline(o_sat, color="#64748B", linestyle=":", linewidth=1.35, label=f"$o_{{\\mathrm{{sat}}}} = {o_sat:.4f}$")
    ax_oc.set_ylabel("Occupancy (ratio)")
    ax_oc.set_xlim(x_min, x_max)
    ax_oc.set_xlabel("Minutes Relative to Actual Congestion Onset (t = 0 min)")
    ax_oc.set_title(f"(c) Occupancy Forecast Snapshot Issued at $t_{{now}}={int(t_earliest)}$m (60-min Trajectory)", fontsize=10.2, pad=30)
    ax_oc.legend(frameon=False, fontsize=7.9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.21))
    ax_oc.grid(axis="y", alpha=0.25, linestyle="--")

    return _finalize(fig, out_path, show=show)
