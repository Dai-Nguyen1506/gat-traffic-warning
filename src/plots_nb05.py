"""300 DPI publication-grade plotting utilities for NB05 (Cross-Map Validation on PEMS04, Zero-Shot vs Local Forecasts & Early Warning)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bottlenecks import merge_phase_spans
from src.plots_nb04 import (
    MODEL_ORDER,
    MODEL_PALETTE,
    TRAINED_MODEL_ORDER,
    compute_episode_lead_times,
    select_full_day_window,
)
from src.train import _find_clean_episodes


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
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


def plot_zeroshot_vs_local(
    zs_df: pd.DataFrame,
    local_df: pd.DataFrame,
    out_path: str | Path,
    show: bool = True,
) -> Path:
    """
    2x2 horizontal Dumbbell plot comparing Zero-Shot (PEMS08 -> PEMS04, 0-epoch) vs. Local PEMS04
    training at the 30-min horizon across the 4 early-warning metrics:
    (a) Episode DR%, (b) FAR%, (c) Mean Lead-Time, (d) Overall F1 (All F1).
    """
    _style()
    combined = pd.concat([zs_df, local_df], ignore_index=True)
    combined = combined[combined["Model"] != "Persistence"].copy()
    models = [m for m in TRAINED_MODEL_ORDER if m in set(combined["Model"].unique())]

    sub = combined[combined["Horizon_min"] == 30]
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 7.6), sharey=True)
    y = np.arange(len(models))

    max_far = max(float(sub["FAR_pct"].max()) * 1.24, 1.95)
    max_lt = max(float(sub["Mean_Lead_min"].max()) * 1.20, 24.5)
    min_f1 = max(0.68, float(sub["All_F1"].min()) - 0.03)
    max_f1 = min(0.92, float(sub["All_F1"].max()) + 0.035)

    specs = [
        (axes[0, 0], "Episode_DR_pct", "(a) PEMS04 (30m): Episode Detection Rate (%)", "Episode DR (%)", (-4, 109)),
        (axes[0, 1], "FAR_pct", "(b) PEMS04 (30m): False Alarm Rate (%)", "FAR (%)", (-0.12, max_far)),
        (axes[1, 0], "Mean_Lead_min", "(c) PEMS04 (30m): Mean Lead-Time (min)", "Mean Lead-Time (min)", (8.5, max_lt)),
        (axes[1, 1], "All_F1", "(d) PEMS04 (30m): Overall Classification F1", "All F1", (min_f1, max_f1)),
    ]

    for ax, metric, title, xlabel, xlim in specs:
        zs_vals = [float(sub[(sub["Model"] == m) & (sub["Regime"] == "Zero-Shot")][metric].iloc[0]) for m in models]
        loc_vals = [float(sub[(sub["Model"] == m) & (sub["Regime"] == "Local")][metric].iloc[0]) for m in models]
        x_span = xlim[1] - xlim[0]
        pad = x_span * 0.022

        # Subtle background band for Asymmetric Pinball models (idx 2..4)
        ax.axhspan(1.5, len(models) - 0.45, color="#EFF6FF", alpha=0.45, zorder=0)
        ax.axhline(1.5, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)

        for yi, (zv, lv) in enumerate(zip(zs_vals, loc_vals)):
            ax.plot([zv, lv], [yi, yi], color="#64748B", linewidth=2.2, alpha=0.75, zorder=2)
            fmt = f"{zv:.3f}" if metric == "All_F1" else (f"{zv:.2f}" if metric == "FAR_pct" else f"{zv:.1f}")
            fmt_l = f"{lv:.3f}" if metric == "All_F1" else (f"{lv:.2f}" if metric == "FAR_pct" else f"{lv:.1f}")

            if zv <= lv:
                ax.text(zv - pad, yi, fmt, ha="right", va="center", fontsize=8.0, color="#B45309", fontweight="bold")
                ax.text(lv + pad, yi, fmt_l, ha="left", va="center", fontsize=8.0, color="#1E3A8A", fontweight="bold")
            else:
                ax.text(lv - pad, yi, fmt_l, ha="right", va="center", fontsize=8.0, color="#1E3A8A", fontweight="bold")
                ax.text(zv + pad, yi, fmt, ha="left", va="center", fontsize=8.0, color="#B45309", fontweight="bold")

        ax.scatter(
            zs_vals, y, s=95, color="#F59E0B", edgecolor="#78350F", linewidth=0.9,
            zorder=4, label="Zero-Shot (PEMS08 -> PEMS04, 0-epoch)",
        )
        ax.scatter(
            loc_vals, y, s=95, marker="D", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.9,
            zorder=5, label="Local (PEMS04 Train)",
        )

        ax.set_yticks(y)
        ax.set_yticklabels(models, fontsize=9.2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, len(models) - 0.45)
        ax.grid(axis="x", alpha=0.25, linestyle="--")

    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=2, frameon=False, fontsize=9.4)
    fig.tight_layout(h_pad=1.8, w_pad=1.4)
    return _finalize(fig, out_path, show=show)


def plot_cross_city_summary(
    bench_p8: pd.DataFrame,
    zs_p4: pd.DataFrame,
    loc_p4: pd.DataFrame,
    out_path: str | Path,
    show: bool = True,
) -> Path:
    """2x2 horizon line comparison on PEMS04: Zero-Shot (0-epoch) vs. Local Training across DR% and FAR%."""
    _style()
    panels = [
        ("PEMS04: Zero-Shot (PEMS08 -> PEMS04, 0-epoch)", zs_p4),
        ("PEMS04: Local Training (PEMS04 Train)", loc_p4),
    ]
    models = TRAINED_MODEL_ORDER
    horizons = [15, 30, 60]
    x = np.arange(len(horizons))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.2), sharex="col", sharey="row")
    for col_i, (title, df) in enumerate(panels):
        for row_i, (metric, ylab) in enumerate([("Episode_DR_pct", "Episode DR (%)"), ("FAR_pct", "False Alarm Rate (%)")]):
            ax = axes[row_i, col_i]
            for m_name in models:
                sub = df[df["Model"] == m_name].set_index("Horizon_min").reindex(horizons)
                vals = sub[metric].to_numpy(dtype=float)
                is_l1 = "(L1)" in m_name
                ax.plot(
                    x,
                    vals,
                    marker="s" if is_l1 else "o",
                    markersize=5.8 if is_l1 else 6.8,
                    linestyle="--" if is_l1 else "-",
                    linewidth=1.8 if is_l1 else 2.4,
                    color=MODEL_PALETTE[m_name],
                    label=m_name,
                    zorder=3 if is_l1 else 4,
                )

                if m_name in ("BiDiff-GRU (Pinball)", "GBDT-2Way (Pinball)"):
                    for xi, v in zip(x, vals):
                        fmt = f"{v:.2f}" if metric == "FAR_pct" else f"{v:.1f}"
                        dx = 0.0
                        if metric == "Episode_DR_pct":
                            if col_i == 0:
                                dy = 4.8 if m_name == "GBDT-2Way (Pinball)" else -6.2
                            else:
                                dy = 4.8 if m_name == "BiDiff-GRU (Pinball)" else -6.2
                        else:
                            if col_i == 0:
                                if xi == 0:
                                    if m_name == "GBDT-2Way (Pinball)":
                                        dx, dy = -0.08, 0.03
                                    else:
                                        dy = -0.16
                                else:
                                    dy = -0.16 if m_name == "GBDT-2Way (Pinball)" else -0.16
                                    if m_name == "BiDiff-GRU (Pinball)":
                                        dx, dy = (0.14, -0.04) if xi == 1 else (0.08, -0.14)
                            else:
                                if xi == 0:
                                    dy = 0.16 if m_name == "BiDiff-GRU (Pinball)" else -0.16
                                elif xi == 1:
                                    dy = 0.15 if m_name == "BiDiff-GRU (Pinball)" else -0.16
                                else:
                                    dy = -0.16 if m_name == "GBDT-2Way (Pinball)" else 0.0
                                    if m_name == "BiDiff-GRU (Pinball)":
                                        dx, dy = 0.08, -0.13
                        ax.text(xi + dx, v + dy, fmt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=MODEL_PALETTE[m_name])
                elif is_l1:
                    v_last = vals[-1]
                    fmt = f"{v_last:.2f}" if metric == "FAR_pct" else f"{v_last:.1f}"
                    if metric == "Episode_DR_pct":
                        dy_l1 = 4.2 if (col_i == 0 and m_name == "GBDT-2Way (L1)") or (col_i == 1 and m_name == "BiDiff-GRU (L1)") else -5.2
                    else:
                        dy_l1 = 0.11 if m_name == "GBDT-2Way (L1)" else -0.04
                    ax.text(x[-1] + 0.06, v_last + dy_l1, fmt, ha="left", va="center", fontsize=7.5, color="#475569")

            ax.grid(True, alpha=0.25, linestyle="--")
            ax.set_xlim(-0.26, len(horizons) - 0.65)
            if row_i == 0:
                ax.set_title(title)
                ax.set_ylim(0, 106)
            else:
                ax.set_ylim(-0.05, 2.55)
                ax.set_xticks(x)
                ax.set_xticklabels([f"{h} min" for h in horizons])
                ax.set_xlabel("Prediction Horizon")
            if col_i == 0:
                ax.set_ylabel(ylab)

    axes[0, 0].text(
        0.03, 0.50, "Persistence baseline: Episode DR = 0.0%, FAR = 0.0%",
        transform=axes[0, 0].transAxes, ha="left", va="center",
        fontsize=7.8, color="#64748B", style="italic",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5, frameon=False, columnspacing=1.2)
    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    return _finalize(fig, out_path, show=show)


def plot_pems04_zeroshot_vs_local_forecast(
    true_raw: np.ndarray,
    pred_zs_gbdt: np.ndarray,
    pred_loc_gbdt: np.ndarray,
    pred_loc_bidiff: np.ndarray,
    h_sust_t30: np.ndarray,
    sample_times: np.ndarray,
    h_curr: np.ndarray,
    node_idx: int,
    v_hd: float,
    o_sat: float,
    out_path: str | Path,
    step_offset: int = 5,
    show: bool = True,
) -> Path:
    """
    Full 24-hour physical forecast trajectory on PEMS04 bottleneck station comparing
    Actual Speed & Occupancy against Zero-Shot (0-epoch) and Local retrained Pinball forecasts.
    """
    _style()
    s0, s1 = select_full_day_window(h_curr, sample_times, node_idx, day_steps=288)
    t_hr = np.arange(s1 - s0) * 5.0 / 60.0
    half_step = 0.5 * (t_hr[1] - t_hr[0]) if len(t_hr) > 1 else 0.04
    hd_spans = merge_phase_spans(t_hr, h_sust_t30[s0:s1] == 1, half_step)

    fig, axes = plt.subplots(2, 1, figsize=(14.0, 6.8), sharex=True)
    for ax in axes:
        for a, b in hd_spans:
            ax.axvspan(a, b, color="#FEE2E2", alpha=0.65, label="Actual High-Density Period")
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Speed
    ax = axes[0]
    ax.plot(t_hr, true_raw[s0:s1, step_offset, node_idx, 2], color="#0F172A", lw=1.9, label="Actual Speed (t+30m)", zorder=4)
    ax.plot(t_hr, pred_zs_gbdt[s0:s1, step_offset, node_idx, 2], color="#F59E0B", ls="--", lw=1.7, label="GBDT-2Way (Pinball) Zero-Shot [0-epoch]", zorder=3)
    ax.plot(t_hr, pred_loc_gbdt[s0:s1, step_offset, node_idx, 2], color=MODEL_PALETTE["GBDT-2Way (Pinball)"], lw=1.6, label="GBDT-2Way (Pinball) Local", zorder=4)
    ax.plot(t_hr, pred_loc_bidiff[s0:s1, step_offset, node_idx, 2], color=MODEL_PALETTE["BiDiff-GRU (Pinball)"], lw=1.6, alpha=0.92, label="BiDiff-GRU (Pinball) Local", zorder=4)
    ax.axhline(v_hd, color="#991B1B", ls=":", lw=1.4, label=f"$v_{{\\mathrm{{hd}}}} = {v_hd:.2f}$ mph")
    ax.set_ylabel("Speed (mph)")
    ax.set_title(f"PEMS04 Bottleneck Station N{node_idx}: 24-Hour Physical Forecast (Zero-Shot vs. Local, 30-min Horizon)", pad=34)

    # Occupancy
    ax = axes[1]
    ax.plot(t_hr, true_raw[s0:s1, step_offset, node_idx, 1], color="#0F172A", lw=1.9, label="Actual Occupancy (t+30m)", zorder=4)
    ax.plot(t_hr, pred_zs_gbdt[s0:s1, step_offset, node_idx, 1], color="#F59E0B", ls="--", lw=1.7, label="GBDT-2Way (Pinball) Zero-Shot [0-epoch]", zorder=3)
    ax.plot(t_hr, pred_loc_gbdt[s0:s1, step_offset, node_idx, 1], color=MODEL_PALETTE["GBDT-2Way (Pinball)"], lw=1.6, label="GBDT-2Way (Pinball) Local", zorder=4)
    ax.plot(t_hr, pred_loc_bidiff[s0:s1, step_offset, node_idx, 1], color=MODEL_PALETTE["BiDiff-GRU (Pinball)"], lw=1.6, alpha=0.92, label="BiDiff-GRU (Pinball) Local", zorder=4)
    ax.axhline(o_sat, color="#991B1B", ls=":", lw=1.4, label=f"$o_{{\\mathrm{{sat}}}} = {o_sat:.4f}$")
    ax.set_ylabel("Occupancy (ratio)")
    ax.set_xlabel("Time of Day (hours, 24-hour cycle)")
    ax.set_xticks(np.arange(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    ax.set_xlim(0, min(24.0, float(t_hr[-1]) + 0.1))

    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.19))

    fig.tight_layout(h_pad=2.1)
    return _finalize(fig, out_path, show=show)


def plot_pems04_onset_transfer_timeline(
    raw_p4: np.ndarray,
    h_sust_full: np.ndarray,
    sample_times: np.ndarray,
    preds_compare: dict[str, np.ndarray],
    alerts_compare: dict[str, np.ndarray],
    node_idx: int,
    v_hd: float,
    o_sat: float,
    out_path: str | Path,
    show: bool = True,
) -> Path:
    """
    Flipped 3-row presentation-grade 60-min Zero-Shot vs. Local onset case study on PEMS04:
      (a) Top: Binary 60-min alert firing timeline across Zero-Shot & Local models.
      (b) Middle: Speed forecast snapshot (12-step 60-min trajectory) issued at t_now = t_earliest.
      (c) Bottom: Occupancy forecast snapshot (12-step 60-min trajectory) issued at t_now = t_earliest.
    """
    _style()
    t2i = {int(t): idx for idx, t in enumerate(sample_times)}
    pre_steps, post_steps = 18, 7  # -90m to +30m inclusive
    w_idx = 2                       # 60-min horizon (12 steps)

    all_clean_eps = _find_clean_episodes(h_sust_full, sample_times, clean_gap=12)
    node_rates = h_sust_full.mean(axis=0)
    top_nodes = [node_idx] + [int(n) for n in np.argsort(-node_rates)[:12] if int(n) != node_idx]
    check_keys = ["GBDT-2Way (Zero-Shot)", "GBDT-2Way (Local)", "BiDiff-GRU (Local)", "BiDiff-GRU (Zero-Shot)"]

    best_ep = None
    for rank, cand_node in enumerate(top_nodes):
        eps = [ep for ep in all_clean_eps if ep[1] == cand_node]
        for t0, n in eps:
            s_t0 = t2i.get(t0)
            if s_t0 is None or s_t0 < pre_steps or s_t0 + post_steps > len(sample_times):
                continue
            stray_cnt = sum(int(alerts_compare[k][s_t0 - pre_steps : s_t0 - 12, n, w_idx].sum()) for k in check_keys)
            l1_hits = int(alerts_compare["BiDiff-GRU (L1 Zero-Shot)"][s_t0 - 12 : s_t0, n, w_idx].sum())

            leads = {}
            for k in check_keys:
                lt = 0
                for t in range(t0 - 12, t0):
                    si = t2i.get(t)
                    if si is not None and alerts_compare[k][si, n, w_idx] == 1:
                        lt = (t0 - t) * 5
                        break
                leads[k] = lt

            if min(leads.values()) >= 15 and max(leads.values()) >= 35:
                dur = 0
                tt = t0
                while tt < h_sust_full.shape[0] and h_sust_full[tt, n] == 1:
                    dur += 1
                    tt += 1
                if dur >= 8:
                    score = (
                        stray_cnt,
                        0 if l1_hits == 0 else 1,
                        0 if rank == 0 else 1,
                        abs(leads["BiDiff-GRU (Local)"] - 45) + abs(leads["GBDT-2Way (Zero-Shot)"] - 30),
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

    strip_specs = [
        ("BiDiff-GRU (L1 Zero-Shot)", MODEL_PALETTE["BiDiff-GRU (L1)"], "--", 1.6, "s", 3.8, 3),
        ("BiDiff-GRU (Zero-Shot)", "#60A5FA", "-.", 2.0, "D", 4.1, 4),
        ("GBDT-2Way (Zero-Shot)", "#F59E0B", "-.", 2.0, "D", 4.1, 4),
        ("GBDT-2Way (Local)", MODEL_PALETTE["GBDT-2Way (Pinball)"], "-", 2.0, "o", 4.3, 4),
        ("BiDiff-GRU (Local)", MODEL_PALETTE["BiDiff-GRU (Pinball)"], "-", 2.4, "o", 4.8, 5),
    ]

    hist_start = s_t0 - pre_steps
    x_end_steps = s_t0 + (post_steps - 1)

    earliest_hits = []
    for lbl, *_ in strip_specs:
        a_seq = alerts_compare[lbl][s_t0 - 12 : s_t0, node_idx, w_idx]
        hits = np.where(a_seq == 1)[0]
        if len(hits) > 0:
            earliest_hits.append(float((hits[0] - 12) * 5.0))
    t_earliest = min(earliest_hits) if earliest_hits else -45.0
    s_now = s_t0 + int(t_earliest // 5)

    rel_hist = (np.arange(hist_start, s_now + 1) - s_t0) * 5.0
    rel_real = (np.arange(s_now, x_end_steps + 1) - s_t0) * 5.0
    rel_fan = (np.arange(s_now, s_now + 13) - s_t0) * 5.0

    obs_hist_spd = raw_p4[sample_times[hist_start : s_now + 1], node_idx, 2]
    obs_real_spd = raw_p4[sample_times[s_now : x_end_steps + 1], node_idx, 2]
    obs_hist_occ = raw_p4[sample_times[hist_start : s_now + 1], node_idx, 1]
    obs_real_occ = raw_p4[sample_times[s_now : x_end_steps + 1], node_idx, 1]

    fig, axes = plt.subplots(
        3, 1, figsize=(13.4, 9.3), sharex=True,
        gridspec_kw={"height_ratios": [1.08, 1.35, 1.28], "hspace": 0.44},
    )
    x_min, x_max = -90.0, max(30.0, float(rel_fan[-1]))

    for ax in axes:
        ax.axvspan(t_earliest, 0, color="#DCFCE7", alpha=0.45, zorder=0)
        ax.axvspan(0, x_max, color="#FEE2E2", alpha=0.40, zorder=0)
        ax.axvline(t_earliest, color="#15803D", ls="--", lw=1.45, zorder=2)
        ax.axvline(0, color="#991B1B", ls="--", lw=1.45, zorder=2)

    # (a) Top: 60-min Alert Timeline Strip
    ax_tl = axes[0]
    for yi, (lbl, col, *_) in enumerate(strip_specs):
        a_seq = alerts_compare[lbl][hist_start : x_end_steps + 1, node_idx, w_idx]
        active_t = rel_hist[0] + np.where(a_seq == 1)[0] * 5.0
        if len(active_t) > 0:
            ax_tl.scatter(active_t, np.full_like(active_t, yi, dtype=float), marker="s", s=66, color=col, edgecolor="white", lw=0.45, zorder=4)
        pre_hits = active_t[(active_t >= -60) & (active_t < 0)]
        if len(pre_hits) > 0:
            first_m = float(pre_hits[0])
            ax_tl.text(first_m - 2.8, yi, f"Early: {int(abs(first_m))} min", ha="right", va="center", fontsize=8.4, fontweight="bold", color=col if col != "#F59E0B" else "#B45309")
        else:
            ax_tl.text(-2.8, yi, "Missed onset", ha="right", va="center", fontsize=8.2, color="#64748B", style="italic")

    ax_tl.set_yticks(range(len(strip_specs)))
    ax_tl.set_yticklabels([s[0] for s in strip_specs], fontsize=8.8)
    ax_tl.set_ylim(-0.6, len(strip_specs) - 0.4)
    ax_tl.set_title(
        f"(a) PEMS04 Station N{node_idx}: 60-min Binary Alert Firing Timeline (Zero-Shot vs. Local, $t_{{now}}={int(t_earliest)}$m)",
        fontsize=10.4,
        pad=8,
    )
    ax_tl.grid(axis="x", alpha=0.22, linestyle="--")

    # (b) Middle: Speed Snapshot
    ax_sp = axes[1]
    ax_sp.plot(rel_hist, obs_hist_spd, color="#0F172A", lw=2.2, label=f"Observed History (to $t_{{now}}={int(t_earliest)}$m)", zorder=4)
    ax_sp.plot(rel_real, obs_real_spd, color="#0F172A", ls=":", lw=2.0, label="Actual Future (Realized)", zorder=4)
    for lbl, col, ls, lw, mk, ms, zo in strip_specs:
        if lbl in preds_compare:
            traj = np.concatenate([[obs_hist_spd[-1]], preds_compare[lbl][s_now, :, node_idx, 2]])
            ax_sp.plot(rel_fan, traj, color=col, ls=ls, lw=lw, marker=mk, ms=ms, label=f"{lbl} 60m", zorder=zo)
    ax_sp.axhline(v_hd, color="#64748B", ls=":", lw=1.35, label=f"$v_{{\\mathrm{{hd}}}}={v_hd:.2f}$ mph")
    ax_sp.set_ylabel("Speed (mph)")
    ax_sp.set_title(f"(b) Speed Forecast Snapshot Issued at $t_{{now}}={int(t_earliest)}$m (60-min Trajectory)", fontsize=10.2, pad=34)
    ax_sp.legend(frameon=False, fontsize=7.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.24))
    ax_sp.grid(axis="y", alpha=0.25, linestyle="--")

    # (c) Bottom: Occupancy Snapshot
    ax_oc = axes[2]
    ax_oc.plot(rel_hist, obs_hist_occ, color="#0F172A", lw=2.2, label="Observed History", zorder=4)
    ax_oc.plot(rel_real, obs_real_occ, color="#0F172A", ls=":", lw=2.0, label="Actual Future", zorder=4)
    for lbl, col, ls, lw, mk, ms, zo in strip_specs:
        if lbl in preds_compare:
            traj = np.concatenate([[obs_hist_occ[-1]], preds_compare[lbl][s_now, :, node_idx, 1]])
            ax_oc.plot(rel_fan, traj, color=col, ls=ls, lw=lw, marker=mk, ms=ms, label=lbl, zorder=zo)
    ax_oc.axhline(o_sat, color="#64748B", ls=":", lw=1.35, label=f"$o_{{\\mathrm{{sat}}}}={o_sat:.4f}$")
    ax_oc.set_ylabel("Occupancy (ratio)")
    ax_oc.set_xlim(x_min, x_max)
    ax_oc.set_xlabel("Minutes Relative to Actual Congestion Onset (t = 0 min)")
    ax_oc.set_title(f"(c) Occupancy Forecast Snapshot Issued at $t_{{now}}={int(t_earliest)}$m (60-min Trajectory)", fontsize=10.2, pad=30)
    ax_oc.legend(frameon=False, fontsize=7.8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.21))
    ax_oc.grid(axis="y", alpha=0.25, linestyle="--")

    return _finalize(fig, out_path, show=show)
