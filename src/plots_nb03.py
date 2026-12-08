"""300 DPI plotting utilities for NB03 (RQ1: EDA, Self-Calibrated Thresholding, and Persistence)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

from src.bottlenecks import CongestionThresholds, merge_phase_spans


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _finalize(fig: plt.Figure, out_path: str | Path, show: bool = True) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out


def plot_sensor_eda_and_cycles(
    data_train: np.ndarray,
    out_path: str | Path,
    start_dow: int = 4,
    show: bool = True,
) -> Path:
    """
    Plot 3-column EDA in Flow -> Speed -> Occupancy order on Train (60%):
      - Row 1: Marginal distribution with Median marker.
      - Row 2: Diurnal & weekly cycle (Weekday mean vs. Weekend mean + P10-P90 band).
    """
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.4))
    # Explicit Flow -> Speed -> Occupancy ordering
    specs = [
        (0, "Flow (veh/5 min)", "#1f4e79", ".1f"),
        (2, "Speed (mph)", "#1e8449", ".1f"),
        (1, "Occupancy (ratio)", "#b03a2e", ".3f"),
    ]

    T_tr, N, _ = data_train.shape
    n_days = T_tr // 288
    reshaped = data_train[: n_days * 288].reshape(n_days, 288, N, 3)
    dows = (np.arange(n_days) + start_dow) % 7
    wkday_mask = dows < 5
    wkend_mask = dows >= 5
    tod_hours = np.arange(288) * 5.0 / 60.0

    for col_idx, (ch, name, color, fmt) in enumerate(specs):
        # Row 1: Distribution
        ax_top = axes[0, col_idx]
        vals = data_train[..., ch].ravel()
        ax_top.hist(vals, bins=50, color=color, alpha=0.80, edgecolor="white", linewidth=0.4)
        med = float(np.median(vals))
        ax_top.axvline(med, color="#111111", linestyle="--", linewidth=1.3, label=f"Median = {med:{fmt}}")
        ax_top.set_title(f"Distribution: {name}")
        ax_top.set_xlabel(name)
        ax_top.set_ylabel("Count")
        ax_top.legend(frameon=False, loc="best")

        # Row 2: Diurnal & Weekly Cycle
        ax_bot = axes[1, col_idx]
        ch_days = reshaped[..., ch]
        wkday_mean = ch_days[wkday_mask].mean(axis=(0, 2))
        wkend_mean = ch_days[wkend_mask].mean(axis=(0, 2))
        p10_tod = np.percentile(ch_days, 10, axis=(0, 2))
        p90_tod = np.percentile(ch_days, 90, axis=(0, 2))

        ax_bot.fill_between(tod_hours, p10_tod, p90_tod, color=color, alpha=0.16, label="P10–P90 Band")
        ax_bot.plot(tod_hours, wkday_mean, color=color, linewidth=2.0, label="Weekday Mean")
        ax_bot.plot(tod_hours, wkend_mean, color="#2c3e50", linewidth=1.6, linestyle="--", label="Weekend Mean")
        ax_bot.set_title(f"Diurnal & Weekly Cycle: {name}")
        ax_bot.set_xlabel("Hour of Day")
        ax_bot.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax_bot.set_ylabel(name)
        ax_bot.legend(frameon=False, loc="best")

    return _finalize(fig, out_path, show=show)


def plot_fundamental_diagram_and_thresholds(
    data_train: np.ndarray,
    th: CongestionThresholds,
    node_stats: Dict[str, float] | str | Path | None = None,
    out_path: str | Path | None = None,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """Plot Flow-Occupancy (with median flow curve) and Speed-Occupancy (with downward mean speed curve)."""
    # Support calling as (data_train, th, out_path, city_label=...) without node_stats
    if isinstance(node_stats, (str, Path)) and out_path is None:
        out_path = node_stats
        node_stats = None
    assert out_path is not None, "out_path must be provided"

    _style()
    rng = np.random.default_rng(42)
    fl = data_train[..., 0].ravel()
    oc = data_train[..., 1].ravel()
    sp = data_train[..., 2].ravel()
    idx = rng.choice(len(fl), size=min(35000, len(fl)), replace=False)

    # Empirical binned median Flow Q_tilde(o) and mean Speed v_bar(o)
    occ_bins = np.arange(0.0, 0.45, 0.005)
    bin_x, bin_fl, bin_sp = [], [], []
    for o0 in occ_bins:
        m = (oc >= o0) & (oc < o0 + 0.005)
        if int(m.sum()) >= 50:
            bin_x.append(o0 + 0.0025)
            bin_fl.append(float(np.median(fl[m])))
            bin_sp.append(float(np.mean(sp[m])))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    x_max = min(0.50, float(np.percentile(oc, 99.8)))

    # Panel A: Flow vs Occupancy (rising to peak, then Capacity Drop)
    ax = axes[0]
    ax.scatter(oc[idx], fl[idx], s=3, alpha=0.16, color="#3b6998", rasterized=True)
    ax.plot(bin_x, bin_fl, color="#111111", linewidth=2.1, label="Median Flow $\\tilde{Q}(o)$")
    ax.axvline(th.o_sat, color="#c0392b", linestyle="--", linewidth=1.6, label=f"$o_{{\\mathrm{{sat}}}} = {th.o_sat:.4f}$")
    ax.axvline(th.o_crit, color="#7f8c8d", linestyle=":", linewidth=1.5, label=f"$o_{{\\mathrm{{crit}}}} = {th.o_crit:.4f}$")
    ax.axhline(0.90 * th.peak_flow, color="#d35400", linestyle="-.", linewidth=1.2, label=f"$0.90\\,\\tilde{{Q}}_{{\\max}} = {0.90 * th.peak_flow:.0f}$")
    ax.set_title(f"{city_label}: Flow–Occupancy (Capacity Drop)")
    ax.set_xlabel("Occupancy (ratio)")
    ax.set_ylabel("Flow (veh / 5 min)")
    ax.set_xlim(0, x_max)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    # Panel B: Speed vs Occupancy (downward Mean Speed curve + High-Density Quadrant)
    ax = axes[1]
    hd_mask = (sp[idx] < th.v_hd) & (oc[idx] > th.o_sat)
    ax.scatter(oc[idx][~hd_mask], sp[idx][~hd_mask], s=3, alpha=0.16, color="#5d6d7e", rasterized=True, label="Normal / Free-Flow")
    ax.scatter(oc[idx][hd_mask], sp[idx][hd_mask], s=5, alpha=0.38, color="#c0392b", rasterized=True, label="High-Density Quadrant")
    ax.plot(bin_x, bin_sp, color="#111111", linewidth=2.2, label="Mean Speed $\\bar{v}(o)$")
    ax.axhline(th.v_hd, color="#c0392b", linestyle="--", linewidth=1.6, label=f"$v_{{\\mathrm{{hd}}}} = {th.v_hd:.2f}$ mph")
    ax.axvline(th.o_sat, color="#c0392b", linestyle="--", linewidth=1.6)
    ax.set_title(f"{city_label}: Speed–Occupancy Regime Partition")
    ax.set_xlabel("Occupancy (ratio)")
    ax.set_ylabel("Speed (mph)")
    ax.set_xlim(0, x_max)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    return _finalize(fig, out_path, show=show)


def plot_persistence_and_sensitivity(
    pers_table: pd.DataFrame,
    sens_df: pd.DataFrame,
    d_min: int,
    out_path: str | Path,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """Plot 95% mass-preserving D_min selection curve and threshold sensitivity analysis."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    ax = axes[0]
    d_vals = pers_table["d_steps"].to_numpy()
    mass_vals = pers_table["retained_mass_pct"].to_numpy()
    filt_vals = pers_table["filtered_events_pct"].to_numpy()
    ax.plot(d_vals * 5, mass_vals, marker="o", color="#1f4e79", linewidth=2.0, label="Retained Congestion Mass (%)")
    ax.plot(d_vals * 5, filt_vals, marker="s", color="#b03a2e", linewidth=1.8, linestyle="--", label="Filtered Transient Blips (%)")
    ax.axhline(95.0, color="#27ae60", linestyle=":", linewidth=1.5, label="95% Mass Floor")
    ax.axvline(d_min * 5, color="#1f4e79", linestyle="-.", linewidth=1.3, label=f"Selected $D_{{\\min}} = {d_min}$ ({d_min * 5} min)")
    ax.set_title(f"{city_label}: 95% Mass-Preserving Persistence Rule")
    ax.set_xlabel("Minimum Episode Duration (minutes)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="center right")

    ax = axes[1]
    labels = [
        f"{r['Perturbed_Factor'][:5]} ({r['Speed_Ratio']:.2f}/{r['Cap_Ratio']:.2f}/D{int(r['D_min_steps'])})"
        for _, r in sens_df.iterrows()
    ]
    y_pos = np.arange(len(labels))
    jacc = sens_df["Jaccard_vs_Base_pct"].to_numpy()
    bar_colors = ["#1f4e79" if abs(j - 100.0) < 1e-6 else "#5d8aa8" for j in jacc]
    ax.barh(y_pos, jacc, color=bar_colors, height=0.62)
    for y, val, rate in zip(y_pos, jacc, sens_df["Sustained_Rate_pct"].to_numpy()):
        ax.text(min(val + 1.0, 99.0), y, f"{val:.1f}% (rate {rate:.2f}%)", va="center", ha="left", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 126)
    ax.set_xlabel("Jaccard Overlap vs. Baseline (%)")
    ax.set_title(f"{city_label}: Single-Factor Threshold Sensitivity")

    return _finalize(fig, out_path, show=show)


def _build_sensor_graph(edges_df: pd.DataFrame, num_nodes: int) -> tuple[nx.DiGraph, dict]:
    """Build directed sensor graph and deterministic Kamada-Kawai layout."""
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))
    for row in edges_df[["from", "to", "cost"]].itertuples(index=False):
        u, v, c = int(row[0]), int(row[1]), float(row[2])
        if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
            G.add_edge(u, v, cost=c)
    pos = nx.kamada_kawai_layout(G.to_undirected(), weight=None)
    return G, pos


def plot_bottleneck_distribution(
    h_sust_train: np.ndarray,
    out_path: str | Path,
    top_k: int = 20,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """Plot full continuous distribution across all stations (no arbitrary cutoff) and top-K bottlenecks."""
    _style()
    rates = h_sust_train.mean(axis=0) * 100.0
    sorted_rates = np.sort(rates)[::-1]
    top_idx = np.argsort(rates)[::-1][:top_k]
    n_nonzero = int((rates > 0.0).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))

    ax = axes[0]
    ranks = np.arange(1, len(rates) + 1)
    ax.fill_between(ranks, 0, sorted_rates, color="#3b6998", alpha=0.25)
    ax.plot(ranks, sorted_rates, color="#1f4e79", linewidth=1.8, label="All 170 Stations (Sorted)")
    ax.axvline(n_nonzero, color="#7f8c8d", linestyle="--", linewidth=1.2, label=f"Non-Zero Activity: {n_nonzero}/{len(rates)} stations")
    ax.set_title(f"{city_label}: Sustained High-Density Rate Across All Stations")
    ax.set_xlabel("Station Rank (sorted descending)")
    ax.set_ylabel("Sustained High-Density Rate (%)")
    ax.set_xlim(1, len(rates))
    ax.set_ylim(0, float(sorted_rates.max()) * 1.08)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    labels = [f"N{int(i)}" for i in top_idx]
    vals = rates[top_idx]
    y_pos = np.arange(len(labels))
    bar_colors = plt.cm.YlOrRd(np.linspace(0.88, 0.35, len(vals)))
    ax.barh(y_pos, vals, color=bar_colors, height=0.72, edgecolor="#5d6d7e", linewidth=0.35)
    for y, v in zip(y_pos, vals):
        ax.text(v + 0.4, y, f"{v:.2f}%", va="center", ha="left", fontsize=7.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, float(vals.max()) * 1.18)
    ax.set_xlabel("Sustained High-Density Rate (%)")
    ax.set_title(f"{city_label}: Top {top_k} Recurrent Bottleneck Stations")

    return _finalize(fig, out_path, show=show)


def plot_bottleneck_graph(
    edges_df: pd.DataFrame,
    h_sust_train: np.ndarray,
    out_path: str | Path,
    top_k: int = 10,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """Visualize directed freeway sensor graph with continuous shading (no arbitrary 1% cutoff)."""
    _style()
    num_nodes = h_sust_train.shape[1]
    rates = h_sust_train.mean(axis=0) * 100.0
    G, pos = _build_sensor_graph(edges_df, num_nodes)

    zero_nodes = [n for n in range(num_nodes) if rates[n] <= 0.0]
    pos_nodes = [n for n in range(num_nodes) if rates[n] > 0.0]
    pos_rates = np.array([rates[n] for n in pos_nodes], dtype=float)

    norm = mcolors.PowerNorm(gamma=0.45, vmin=0.0, vmax=max(32.0, float(rates.max())))
    cmap = plt.cm.YlOrRd

    fig, ax = plt.subplots(figsize=(11.8, 7.2))
    ax.set_axis_off()

    # Continuous edge color & width based on mean endpoint rate (no hard cutoff)
    edge_list = list(G.edges())
    edge_means = np.array([0.5 * (rates[u] + rates[v]) for u, v in edge_list], dtype=float)
    edge_colors = [
        "#c0c9cf" if m <= 0.0 else cmap(norm(m))
        for m in edge_means
    ]
    edge_widths = [0.75 + 1.45 * norm(m) for m in edge_means]
    nx.draw_networkx_edges(
        G, pos, edgelist=edge_list, ax=ax,
        edge_color=edge_colors, width=edge_widths, alpha=0.72,
        arrows=True, arrowsize=7, arrowstyle="-|>", node_size=45,
    )

    # Zero-activity nodes in light neutral gray; all non-zero nodes on continuous gradient
    nx.draw_networkx_nodes(
        G, pos, nodelist=zero_nodes, ax=ax,
        node_size=30, node_color="#e5e8e8", edgecolors="#95a5a6", linewidths=0.55,
    )
    pos_sizes = 38.0 + 11.5 * pos_rates
    nx.draw_networkx_nodes(
        G, pos, nodelist=pos_nodes, ax=ax,
        node_size=pos_sizes,
        node_color=[cmap(norm(v)) for v in pos_rates],
        edgecolors="#2c3e50",
        linewidths=0.7,
    )
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    # Label top-K stations with anti-overlap repulsion and leader lines
    top_idx = [int(i) for i in np.argsort(rates)[::-1][:top_k]]
    centroid = np.mean(np.array(list(pos.values())), axis=0)
    label_pos = {}
    for k, idx in enumerate(top_idx):
        p = np.array(pos[idx], dtype=float)
        vec = p - centroid
        nrm = float(np.linalg.norm(vec))
        direction = vec / nrm if nrm > 1e-6 else np.array([0.0, 1.0])
        angle_nudge = (k % 3 - 1) * 0.35
        c, s = np.cos(angle_nudge), np.sin(angle_nudge)
        rot = np.array([[c, -s], [s, c]]) @ direction
        label_pos[idx] = p + 0.14 * rot

    for _ in range(80):
        for i in range(len(top_idx)):
            for j in range(i + 1, len(top_idx)):
                a, b = top_idx[i], top_idx[j]
                diff = label_pos[a] - label_pos[b]
                dx, dy = diff[0], diff[1]
                if abs(dx) < 0.25 and abs(dy) < 0.085:
                    push_y = 0.015 if dy >= 0 else -0.015
                    push_x = 0.018 if dx >= 0 else -0.018
                    label_pos[a][0] += push_x
                    label_pos[b][0] -= push_x
                    label_pos[a][1] += push_y
                    label_pos[b][1] -= push_y

    for idx in top_idx:
        x0, y0 = pos[idx]
        lx, ly = label_pos[idx]
        ax.annotate(
            f"N{idx} ({rates[idx]:.1f}%)",
            xy=(x0, y0),
            xytext=(lx, ly),
            fontsize=8.0,
            fontweight="bold",
            color="#1b2631",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#c0392b", alpha=0.92, linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=7,
        )

    cbar = fig.colorbar(sm, ax=ax, fraction=0.028, pad=0.02, shrink=0.78)
    cbar.set_label("Sustained High-Density Rate (%, non-linear scale)", fontsize=9.5)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e5e8e8", markeredgecolor="#95a5a6", markersize=6.5, label=f"No High-Density Events (0%, n={len(zero_nodes)})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f39c12", markeredgecolor="#2c3e50", markersize=7.5, label=f"Continuous Intensity (>0%, n={len(pos_nodes)})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#922b21", markeredgecolor="#2c3e50", markersize=9.5, label="Core Bottleneck Hubs (Top 10 Labeled)"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.5)

    n_comp = nx.number_weakly_connected_components(G)
    ax.set_title(
        f"{city_label}: Continuous High-Density Distribution on Directed Sensor Graph "
        f"({num_nodes} nodes, {G.number_of_edges()} edges, {n_comp} component)",
        fontsize=11.5,
        pad=10,
    )

    return _finalize(fig, out_path, show=show)


def plot_station_formula_verification(
    data_train: np.ndarray,
    h_raw_train: np.ndarray,
    h_sust_train: np.ndarray,
    th: CongestionThresholds,
    node_idx: int,
    day_idx: int,
    out_path: str | Path,
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """Visually verify how the dual-threshold & persistence formula isolates sustained congestion at a top bottleneck."""
    _style()
    s, e = day_idx * 288, (day_idx + 1) * 288
    hours = np.arange(288) * 5.0 / 60.0
    occ = data_train[s:e, node_idx, 1]
    spd = data_train[s:e, node_idx, 2]
    sust = h_sust_train[s:e, node_idx].astype(bool)
    raw = h_raw_train[s:e, node_idx].astype(bool)
    blips = raw & (~sust)
    single_only = ((spd < th.v_hd) ^ (occ > th.o_sat)) & (~raw)

    half_step = 2.5 / 60.0
    sust_spans = merge_phase_spans(hours, sust, half_step)

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 5.8), sharex=True)

    # Panel 1: Speed trajectory
    ax = axes[0]
    for k, (x0, x1) in enumerate(sust_spans):
        ax.axvspan(x0, x1, color="#e74c3c", alpha=0.22, label="Sustained High-Density ($H=1$)" if k == 0 else None)
    if np.any(single_only):
        ax.scatter(hours[single_only], spd[single_only], color="#f39c12", s=26, zorder=5, label="Single-Condition Only (Excluded)")
    if np.any(blips):
        ax.scatter(hours[blips], spd[blips], color="#8e44ad", marker="x", s=40, zorder=6, label="Transient Blip Filtered by $D_{\\min}$")
    ax.plot(hours, spd, color="#1f4e79", linewidth=1.6, label="Observed Speed (mph)")
    ax.axhline(th.v_hd, color="#c0392b", linestyle="--", linewidth=1.4, label=f"$v_{{\\mathrm{{hd}}}} = {th.v_hd:.2f}$ mph")
    ax.set_ylabel("Speed (mph)")
    ax.set_title(
        f"{city_label} Top-1 Bottleneck N{node_idx} (Train Day {day_idx + 1}, 24h): "
        f"Visual Verification of High-Density Separation",
        pad=26,
    )
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4, fontsize=8.4)

    # Panel 2: Occupancy trajectory
    ax = axes[1]
    for k, (x0, x1) in enumerate(sust_spans):
        ax.axvspan(x0, x1, color="#e74c3c", alpha=0.22)
    if np.any(single_only):
        ax.scatter(hours[single_only], occ[single_only], color="#f39c12", s=26, zorder=5)
    if np.any(blips):
        ax.scatter(hours[blips], occ[blips], color="#8e44ad", marker="x", s=40, zorder=6)
    ax.plot(hours, occ, color="#b03a2e", linewidth=1.6, label="Observed Occupancy (ratio)")
    ax.axhline(th.o_sat, color="#1f4e79", linestyle="--", linewidth=1.4, label=f"$o_{{\\mathrm{{sat}}}} = {th.o_sat:.4f}$")
    ax.set_xlabel("Hour of Day")
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 24])
    ax.set_xlim(0, 24)
    ax.set_ylabel("Occupancy (ratio)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left")

    return _finalize(fig, out_path, show=show)


def plot_graph_spatiotemporal_evolution(
    edges_df: pd.DataFrame,
    data_train: np.ndarray,
    h_sust_train: np.ndarray,
    time_steps: Sequence[int],
    stage_labels: Sequence[str],
    out_path: str | Path,
    highlight_nodes: Sequence[int] = (22, 13, 9),
    city_label: str = "PEMS08",
    show: bool = True,
) -> Path:
    """Plot side-by-side graph snapshots showing occupancy darkening & congestion spreading over time."""
    _style()
    num_nodes = data_train.shape[1]
    G, pos = _build_sensor_graph(edges_df, num_nodes)
    n_panels = len(time_steps)

    occ_max = float(np.percentile(data_train[list(time_steps), :, 1], 99.5))
    occ_max = max(0.30, min(0.40, occ_max))
    norm = mcolors.Normalize(vmin=0.0, vmax=occ_max)
    cmap = plt.cm.YlOrRd

    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 5.1))
    if n_panels == 1:
        axes = [axes]

    sc = None
    for ax, t, title_tag in zip(axes, time_steps, stage_labels):
        ax.set_axis_off()
        occ_t = data_train[t, :, 1]
        sust_t = h_sust_train[t].astype(bool)
        n_active = int(sust_t.sum())
        mean_occ = float(occ_t.mean())

        # Edges tinted subtly by mean occupancy of connected stations
        edge_list = list(G.edges())
        e_occ = [0.5 * (occ_t[u] + occ_t[v]) for u, v in edge_list]
        e_cols = [cmap(norm(v)) if v > 0.12 else "#cfd8dc" for v in e_occ]
        e_w = [1.5 if v > 0.14 else 0.7 for v in e_occ]
        nx.draw_networkx_edges(
            G, pos, edgelist=edge_list, ax=ax,
            edge_color=e_cols, width=e_w, alpha=0.68,
            arrows=True, arrowsize=5.5, arrowstyle="-|>", node_size=30,
        )

        # All nodes colored continuously by instantaneous occupancy
        sizes = np.where(sust_t, 95.0, 26.0 + 160.0 * np.clip(occ_t, 0.0, occ_max))
        edge_border = ["#111111" if flag else "#7f8c8d" for flag in sust_t]
        line_w = [1.4 if flag else 0.45 for flag in sust_t]
        nx.draw_networkx_nodes(
            G, pos, nodelist=list(range(num_nodes)), ax=ax,
            node_size=sizes,
            node_color=[cmap(norm(v)) for v in occ_t],
            edgecolors=edge_border,
            linewidths=line_w,
        )

        # Label the 3 distinct cluster hubs with clean offsets (zero overlap)
        hub_offsets = {22: (0.16, 0.08), 13: (-0.16, -0.09), 9: (0.04, 0.14), 128: (0.18, 0.11)}
        for idx in highlight_nodes:
            if sust_t[idx] or idx == 22:
                x0, y0 = pos[int(idx)]
                dx, dy = hub_offsets.get(int(idx), (0.0, 0.09))
                ax.annotate(
                    f"N{idx}",
                    xy=(x0, y0),
                    xytext=(x0 + dx, y0 + dy),
                    fontsize=7.6, fontweight="bold", color="#1b2631",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#c0392b" if sust_t[idx] else "#95a5a6", alpha=0.90, linewidth=0.7),
                    arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.75, shrinkA=1, shrinkB=4),
                    zorder=6,
                )

        hr = (t % 288) * 5 // 60
        mn = ((t % 288) * 5) % 60
        node_word = "node" if n_active == 1 else "nodes"
        ax.set_title(
            f"{title_tag} ({hr:02d}:{mn:02d})\n"
            f"Mean Occ = {mean_occ:.3f} | High-Density = {n_active} {node_word}",
            fontsize=9.8,
            pad=6,
        )

    fig.subplots_adjust(right=0.91, wspace=0.04)
    cax = fig.add_axes([0.925, 0.16, 0.016, 0.68])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Instantaneous Occupancy (ratio)", fontsize=9.5)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#fdebd0", markeredgecolor="#7f8c8d", markersize=6.5, label="Normal Regime (Occupancy Color)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c0392b", markeredgecolor="#111111", markeredgewidth=1.4, markersize=8.5, label="Active Sustained High-Density (H=1)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=8.8, bbox_to_anchor=(0.48, 0.01))
    fig.suptitle(f"{city_label}: Spatio-Temporal Density Buildup & Corridor Propagation (Train Day {time_steps[0] // 288 + 1})", fontsize=12.0, y=0.99)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out
