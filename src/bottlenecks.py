"""RQ1 Self-Calibrated High-Density Traffic Thresholding and Persistence Filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def load_cleaned_pems(
    dataset_name: str,
    clean_dir: str | Path = "datasets/cleaned",
    raw_dir: str | Path = "datasets/data",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load Chen-2003-cleaned PeMS tensor (T, N, 3) [Flow, Occ, Speed] and deduplicated directed edges."""
    clean_path = Path(clean_dir) / f"{dataset_name}_clean.npz"
    csv_path = Path(raw_dir) / dataset_name / f"{dataset_name}.csv"
    npz_obj = np.load(clean_path)
    key = "data" if "data" in npz_obj.files else npz_obj.files[0]
    data = npz_obj[key].astype(np.float32)

    edges_df = pd.read_csv(csv_path)
    edges_df.columns = [c.strip().lower() for c in edges_df.columns]
    edges_df["from"] = edges_df["from"].astype(int)
    edges_df["to"] = edges_df["to"].astype(int)
    edges_df["cost"] = edges_df["cost"].astype(float)
    num_nodes = data.shape[1]
    valid = (
        (edges_df["from"] >= 0)
        & (edges_df["from"] < num_nodes)
        & (edges_df["to"] >= 0)
        & (edges_df["to"] < num_nodes)
        & (edges_df["from"] != edges_df["to"])
    )
    edges_df = (
        edges_df[valid]
        .sort_values("cost", ascending=True)
        .drop_duplicates(subset=["from", "to"], keep="first")
        .reset_index(drop=True)
    )
    return data, edges_df


@dataclass
class CongestionThresholds:
    """Self-calibrated high-density regime thresholds derived strictly from Train data."""

    v_ff: float
    v_hd: float
    o_crit: float
    peak_flow: float
    o_sat: float
    speed_ratio: float = 0.60
    cap_ratio: float = 0.90


def calibrate_congestion_thresholds(
    data_train: np.ndarray,
    low_occ_cutoff: float = 0.05,
    speed_ratio: float = 0.60,
    cap_ratio: float = 0.90,
    bin_width: float = 0.005,
    min_bin_count: int = 50,
) -> CongestionThresholds:
    """
    Calibrate network-wide high-density thresholds purely from Train [T_train, N, 3]:
      1. v_ff = median(Speed | Occ < 0.05)
      2. v_hd = speed_ratio * v_ff
      3. Bin Occ by bin_width, compute median Flow Q_tilde(o) for bins with count >= min_bin_count
      4. o_crit = argmax_o Q_tilde(o), o_sat = min{o <= o_crit : Q_tilde(o) >= cap_ratio * Q_tilde(o_crit)}.
    """
    fl_r = data_train[..., 0].ravel()
    oc_r = data_train[..., 1].ravel()
    sp_r = data_train[..., 2].ravel()

    free_mask = oc_r < low_occ_cutoff
    v_ff = float(np.median(sp_r[free_mask])) if np.any(free_mask) else float(np.median(sp_r))
    v_hd = float(speed_ratio * v_ff)

    grid = np.arange(0.0, 0.45, bin_width)
    c_occ: List[float] = []
    med_fl: List[float] = []
    for o0 in grid:
        m = (oc_r >= o0) & (oc_r < o0 + bin_width)
        if int(m.sum()) >= min_bin_count:
            c_occ.append(float(o0 + 0.5 * bin_width))
            med_fl.append(float(np.median(fl_r[m])))

    c_occ_arr = np.asarray(c_occ, dtype=np.float64)
    med_fl_arr = np.asarray(med_fl, dtype=np.float64)
    idx_peak = int(np.argmax(med_fl_arr))
    o_crit = float(c_occ_arr[idx_peak])
    peak_flow = float(med_fl_arr[idx_peak])

    rising = np.where((np.arange(len(c_occ_arr)) <= idx_peak) & (med_fl_arr >= cap_ratio * peak_flow))[0]
    o_sat = float(c_occ_arr[rising[0]]) if len(rising) > 0 else o_crit

    return CongestionThresholds(
        v_ff=v_ff,
        v_hd=v_hd,
        o_crit=o_crit,
        peak_flow=peak_flow,
        o_sat=o_sat,
        speed_ratio=float(speed_ratio),
        cap_ratio=float(cap_ratio),
    )


def compute_raw_high_density(
    data: np.ndarray,
    v_hd: float | np.ndarray,
    o_sat: float | np.ndarray,
) -> np.ndarray:
    """Compute instantaneous binary high-density mask (Speed < v_hd) & (Occ > o_sat)."""
    occ = data[..., 1]
    spd = data[..., 2]
    return ((spd < v_hd) & (occ > o_sat)).astype(np.uint8)


def check_per_node_speed_agreement(
    data_train: np.ndarray,
    v_hd: float,
    o_sat: float,
    low_occ_cutoff: float = 0.05,
    speed_ratio: float = 0.60,
    min_free_samples: int = 20,
) -> Dict[str, float | Dict[str, float]]:
    """
    Compare network-wide (v_hd, o_sat) against per-node speed thresholding (v_hd_i = speed_ratio * v_ff_i, o_sat)
    on Train data using Jaccard agreement.
    """
    occ = data_train[..., 1]
    spd = data_train[..., 2]
    num_nodes = data_train.shape[1]
    v_ff_net = float(v_hd / speed_ratio)

    v_ff_nodes = np.empty(num_nodes, dtype=np.float64)
    for i in range(num_nodes):
        m = occ[:, i] < low_occ_cutoff
        if int(m.sum()) >= min_free_samples:
            v_ff_nodes[i] = float(np.median(spd[m, i]))
        else:
            v_ff_nodes[i] = v_ff_net

    v_hd_nodes = (speed_ratio * v_ff_nodes)[None, :]
    h_net = (spd < v_hd) & (occ > o_sat)
    h_node = (spd < v_hd_nodes) & (occ > o_sat)

    inter = float(np.logical_and(h_net, h_node).sum())
    union = float(np.logical_or(h_net, h_node).sum())
    jaccard_pct = (100.0 * inter / union) if union > 0 else 100.0

    return {
        "v_ff_node_min": float(np.min(v_ff_nodes)),
        "v_ff_node_p10": float(np.percentile(v_ff_nodes, 10)),
        "v_ff_node_median": float(np.median(v_ff_nodes)),
        "v_ff_node_p90": float(np.percentile(v_ff_nodes, 90)),
        "v_ff_node_max": float(np.max(v_ff_nodes)),
        "rate_net_pct": float(100.0 * h_net.mean()),
        "rate_node_pct": float(100.0 * h_node.mean()),
        "jaccard_pct": float(jaccard_pct),
    }


def _extract_run_lengths(h_binary: np.ndarray) -> np.ndarray:
    """Extract lengths of all contiguous 1-runs along axis 0 across all nodes."""
    T, N = h_binary.shape
    lengths: List[int] = []
    for n in range(N):
        col = h_binary[:, n]
        if not np.any(col):
            continue
        padded = np.concatenate([[0], col.astype(np.int8), [0]])
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        lengths.extend((ends - starts).tolist())
    return np.asarray(lengths, dtype=np.int64)


def calibrate_persistence_duration(
    h_raw_train: np.ndarray,
    mass_floor: float = 0.95,
    max_d_table: int = 6,
) -> Dict[str, object]:
    """
    95% Mass-Preserving Persistence Rule:
      D_min = max{d >= 1 : sum_{L(e) >= d} L(e) / sum L(e) >= mass_floor}.
    """
    lengths = _extract_run_lengths(h_raw_train)
    total_mass = float(lengths.sum()) if len(lengths) > 0 else 1.0
    total_events = int(len(lengths))

    rows = []
    best_d = 1
    for d in range(1, max_d_table + 1):
        kept = lengths[lengths >= d]
        kept_mass = float(kept.sum())
        retained_mass_pct = 100.0 * kept_mass / total_mass
        filtered_events_pct = 100.0 * (1.0 - (len(kept) / max(total_events, 1)))
        rows.append(
            {
                "d_steps": int(d),
                "duration_min": int(d * 5),
                "retained_events": int(len(kept)),
                "filtered_events_pct": float(filtered_events_pct),
                "retained_mass_pct": float(retained_mass_pct),
            }
        )
        if retained_mass_pct >= 100.0 * mass_floor:
            best_d = int(d)

    return {
        "D_min": int(best_d),
        "D_min_minutes": int(best_d * 5),
        "total_raw_events": int(total_events),
        "total_raw_steps": int(total_mass),
        "table": pd.DataFrame(rows),
    }


def filter_sustained_events(h_raw: np.ndarray, d_min: int) -> np.ndarray:
    """Keep only contiguous runs of 1s along axis 0 with length >= d_min."""
    if d_min <= 1:
        return h_raw.astype(np.uint8).copy()
    T, N = h_raw.shape
    out = np.zeros((T, N), dtype=np.uint8)
    for n in range(N):
        col = h_raw[:, n]
        if not np.any(col):
            continue
        padded = np.concatenate([[0], col.astype(np.int8), [0]])
        diffs = np.diff(padded)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        for s, e in zip(starts, ends):
            if (e - s) >= d_min:
                out[s:e, n] = 1
    return out


def run_threshold_sensitivity(
    data_train: np.ndarray,
    base_speed_ratio: float = 0.60,
    base_cap_ratio: float = 0.90,
    base_d_min: int = 2,
    speed_ratios: Sequence[float] = (0.55, 0.60, 0.65),
    cap_ratios: Sequence[float] = (0.85, 0.90, 0.95),
    d_grid: Sequence[int] = (1, 2, 3),
) -> pd.DataFrame:
    """Single-factor sensitivity analysis around (speed_ratio, cap_ratio, D_min) on Train data."""
    base_th = calibrate_congestion_thresholds(
        data_train, speed_ratio=base_speed_ratio, cap_ratio=base_cap_ratio
    )
    base_raw = compute_raw_high_density(data_train, base_th.v_hd, base_th.o_sat)
    base_sust = filter_sustained_events(base_raw, base_d_min).astype(bool)

    configs: List[Tuple[str, float, float, int]] = []
    for sr in speed_ratios:
        configs.append(("Speed Ratio", float(sr), float(base_cap_ratio), int(base_d_min)))
    for cr in cap_ratios:
        if abs(cr - base_cap_ratio) > 1e-9:
            configs.append(("Capacity Ratio", float(base_speed_ratio), float(cr), int(base_d_min)))
    for d in d_grid:
        if int(d) != int(base_d_min):
            configs.append(("Persistence D_min", float(base_speed_ratio), float(base_cap_ratio), int(d)))

    rows = []
    for factor, sr, cr, d in configs:
        th = calibrate_congestion_thresholds(data_train, speed_ratio=sr, cap_ratio=cr)
        raw = compute_raw_high_density(data_train, th.v_hd, th.o_sat)
        sust = filter_sustained_events(raw, d)
        lengths = _extract_run_lengths(sust)
        sust_bool = sust.astype(bool)
        inter = float(np.logical_and(base_sust, sust_bool).sum())
        union = float(np.logical_or(base_sust, sust_bool).sum())
        jacc = (100.0 * inter / union) if union > 0 else 100.0

        rows.append(
            {
                "Perturbed_Factor": factor,
                "Speed_Ratio": sr,
                "Cap_Ratio": cr,
                "D_min_steps": d,
                "v_hd_mph": round(th.v_hd, 2),
                "o_sat": round(th.o_sat, 4),
                "Sustained_Rate_pct": round(100.0 * float(sust.mean()), 3),
                "Event_Count": int(len(lengths)),
                "Mean_Duration_min": round(float(lengths.mean() * 5.0), 2) if len(lengths) > 0 else 0.0,
                "Jaccard_vs_Base_pct": round(jacc, 2),
            }
        )
    return pd.DataFrame(rows)


def extract_time_features(T: int, N: int, start_dow: int = 0) -> np.ndarray:
    """
    Calendar-aligned cyclical STID time encodings in [-1, 1] of shape (T, N, 4):
    [tod_sin, tod_cos, dow_sin, dow_cos] with 288 5-minute steps per day.
    """
    t = np.arange(T, dtype=np.float64)
    tod = 2.0 * np.pi * (t % 288) / 288.0
    dow = 2.0 * np.pi * (((t // 288) + start_dow) % 7) / 7.0
    tf = np.stack([np.sin(tod), np.cos(tod), np.sin(dow), np.cos(dow)], axis=-1).astype(np.float32)
    return np.broadcast_to(tf[:, None, :], (T, N, 4)).copy()


def merge_phase_spans(x_vals: np.ndarray, mask: np.ndarray, half_step: float) -> List[Tuple[float, float]]:
    """Merge contiguous boolean steps into [start, end] spans for clean chart shading."""
    spans: List[Tuple[float, float]] = []
    in_seg, start = False, 0.0
    for k, flag in enumerate(mask):
        if flag and not in_seg:
            start, in_seg = float(x_vals[k] - half_step), True
        elif not flag and in_seg:
            spans.append((start, float(x_vals[k - 1] + half_step)))
            in_seg = False
    if in_seg:
        spans.append((start, float(x_vals[-1] + half_step)))
    return spans


def summarize_sensor_distributions(data_train: np.ndarray) -> pd.DataFrame:
    """Summarize cleaned sensor distributions in Flow -> Speed -> Occupancy order."""
    specs = [
        (0, "Flow (veh/5m)"),
        (2, "Speed (mph)"),
        (1, "Occupancy (ratio)"),
    ]
    rows = []
    for ch, name in specs:
        arr = data_train[..., ch].ravel()
        rows.append(
            {
                "Variable": name,
                "Mean": round(float(arr.mean()), 4),
                "Std": round(float(arr.std()), 4),
                "P10": round(float(np.percentile(arr, 10)), 4),
                "Median": round(float(np.median(arr)), 4),
                "P90": round(float(np.percentile(arr, 90)), 4),
                "P99": round(float(np.percentile(arr, 99)), 4),
            }
        )
    return pd.DataFrame(rows)


def summarize_top_bottlenecks(h_sust: np.ndarray, top_k: int = 10) -> pd.DataFrame:
    """Return top-K stations ranked by sustained high-density rate (%)."""
    rates = h_sust.mean(axis=0) * 100.0
    top_idx = np.argsort(rates)[::-1][:top_k]
    return pd.DataFrame(
        {
            "Station_ID": [f"N{int(i)}" for i in top_idx],
            "Node_Index": [int(i) for i in top_idx],
            "Sustained_HD_Rate_pct": [round(float(rates[i]), 3) for i in top_idx],
        }
    )
