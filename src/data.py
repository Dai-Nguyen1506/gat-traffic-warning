"""Zero-leakage PyTorch data pipeline for PeMS (60/20/20 split, Base 7 features, inductive diffusion matrices)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.bottlenecks import (
    CongestionThresholds,
    calibrate_congestion_thresholds,
    calibrate_persistence_duration,
    compute_raw_high_density,
    extract_time_features,
    filter_sustained_events,
    load_cleaned_pems,
)

BASE_FEATURE_NAMES = ["Flow", "Occupancy", "Speed", "tod_sin", "tod_cos", "dow_sin", "dow_cos"]

# Calendar start day-of-week (0=Mon .. 6=Sun): PEMS08 starts Fri 2016-07-01 (4), PEMS04 starts Mon 2018-01-01 (0)
DATASET_START_DOW: Dict[str, int] = {
    "PEMS08": 4,
    "PEMS04": 0,
}


def build_diffusion_matrices(
    edges_df: pd.DataFrame,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Build bidirectional random-walk diffusion transition matrices (Li et al., ICLR 2018):
      - W[u, v] = exp(-(cost / sigma)^2) for directed edges u -> v
      - P_f = D_out^{-1} W      (forward / upstream-to-downstream)
      - P_b = D_in^{-1} W^T     (backward / downstream-to-upstream spillback)
    Zero-degree rows remain zero so isolated nodes do not produce NaNs.
    """
    costs = edges_df["cost"].to_numpy(dtype=np.float64)
    pos_costs = costs[costs > 0]
    sigma = float(np.std(pos_costs)) if len(pos_costs) > 1 else 1.0
    sigma = max(sigma, 1e-6)

    w_mat = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for row in edges_df[["from", "to", "cost"]].itertuples(index=False):
        u, v, c = int(row[0]), int(row[1]), float(row[2])
        if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
            w_mat[u, v] = float(np.exp(-((c / sigma) ** 2)))

    def _row_normalize(mat: np.ndarray) -> np.ndarray:
        row_sum = mat.sum(axis=1, keepdims=True)
        norm = np.divide(mat, row_sum, out=np.zeros_like(mat), where=row_sum > 0)
        return norm.astype(np.float32)

    p_f = torch.from_numpy(_row_normalize(w_mat))
    p_b = torch.from_numpy(_row_normalize(w_mat.T))
    meta = {
        "n_nodes": int(num_nodes),
        "n_directed_edges": int((w_mat > 0).sum()),
        "sigma_cost": float(sigma),
    }
    return p_f, p_b, meta


class TrafficWindowDataset(Dataset):
    """Windowed spatio-temporal samples for forecasting and binary early-warning evaluation."""

    def __init__(
        self,
        x_hist: np.ndarray,
        y_fut_norm: np.ndarray,
        y_fut_raw: np.ndarray,
        y_win: np.ndarray,
        h_curr: np.ndarray,
        sample_times: np.ndarray,
    ) -> None:
        self.x_hist = torch.from_numpy(x_hist.astype(np.float32))
        self.y_fut_norm = torch.from_numpy(y_fut_norm.astype(np.float32))
        self.y_fut_raw = torch.from_numpy(y_fut_raw.astype(np.float32))
        self.y_win = torch.from_numpy(y_win.astype(np.float32))
        self.h_curr = torch.from_numpy(h_curr.astype(np.uint8))
        self.sample_times = torch.from_numpy(sample_times.astype(np.int64))

    def __len__(self) -> int:
        return int(self.x_hist.shape[0])

    def __getitem__(self, idx: int):
        return (
            self.x_hist[idx],
            self.y_fut_norm[idx],
            self.y_fut_raw[idx],
            self.y_win[idx],
            self.h_curr[idx],
        )


@dataclass
class PreparedDataset:
    dataset_name: str
    num_nodes: int
    thresholds: CongestionThresholds
    d_min: int
    scaler_mean: np.ndarray  # shape (3,)
    scaler_std: np.ndarray   # shape (3,)
    p_f: torch.Tensor
    p_b: torch.Tensor
    graph_meta: Dict[str, float]
    train_ds: TrafficWindowDataset
    val_ds: TrafficWindowDataset
    test_ds: TrafficWindowDataset
    h_sust_full: np.ndarray  # shape (T, N)
    splits: Dict[str, Tuple[int, int]]


def _build_windows(
    feat_norm: np.ndarray,
    raw_data: np.ndarray,
    h_sust: np.ndarray,
    t_start: int,
    t_end: int,
    hist_len: int = 12,
    pred_len: int = 12,
    windows: Tuple[int, int, int] = (3, 6, 12),
) -> TrafficWindowDataset:
    """
    Create strictly non-overlapping split windows:
    anchor t satisfies (t - hist_len + 1 >= t_start) and (t + pred_len < t_end).
    """
    anchors = np.arange(t_start + hist_len - 1, t_end - pred_len, dtype=np.int64)
    n_samples = len(anchors)
    N = raw_data.shape[1]

    x_hist = np.empty((n_samples, hist_len, N, feat_norm.shape[-1]), dtype=np.float32)
    y_fut_norm = np.empty((n_samples, pred_len, N, 3), dtype=np.float32)
    y_fut_raw = np.empty((n_samples, pred_len, N, 3), dtype=np.float32)
    y_win = np.empty((n_samples, N, len(windows)), dtype=np.float32)
    h_curr = np.empty((n_samples, N), dtype=np.uint8)

    for idx, t in enumerate(anchors):
        x_hist[idx] = feat_norm[t - hist_len + 1 : t + 1]
        y_fut_norm[idx] = feat_norm[t + 1 : t + 1 + pred_len, :, :3]
        y_fut_raw[idx] = raw_data[t + 1 : t + 1 + pred_len, :, :3]
        h_curr[idx] = h_sust[t]
        for w_i, w_k in enumerate(windows):
            y_win[idx, :, w_i] = h_sust[t + 1 : t + 1 + w_k].max(axis=0)

    return TrafficWindowDataset(x_hist, y_fut_norm, y_fut_raw, y_win, h_curr, anchors)


def prepare_pems_dataset(
    dataset_name: str,
    clean_dir: str | Path = "datasets/cleaned",
    raw_dir: str | Path = "datasets/data",
    hist_len: int = 12,
    pred_len: int = 12,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    mass_floor: float = 0.95,
) -> PreparedDataset:
    """
    Load cleaned PeMS tensor, calibrate thresholds/D_min/scaler strictly on Train (60%),
    and construct Train/Val/Test datasets with zero temporal leakage.
    """
    data_raw, edges_df = load_cleaned_pems(dataset_name, clean_dir=clean_dir, raw_dir=raw_dir)
    T, N, _ = data_raw.shape

    t_train_end = int(round(T * train_ratio))
    t_val_end = int(round(T * (train_ratio + val_ratio)))
    splits = {
        "train": (0, t_train_end),
        "val": (t_train_end, t_val_end),
        "test": (t_val_end, T),
    }

    data_train = data_raw[:t_train_end]
    thresholds = calibrate_congestion_thresholds(data_train)
    h_raw_train = compute_raw_high_density(data_train, thresholds.v_hd, thresholds.o_sat)
    pers_info = calibrate_persistence_duration(h_raw_train, mass_floor=mass_floor)
    d_min = int(pers_info["D_min"])

    h_raw_full = compute_raw_high_density(data_raw, thresholds.v_hd, thresholds.o_sat)
    h_sust_full = filter_sustained_events(h_raw_full, d_min=d_min)

    scaler_mean = data_train.mean(axis=(0, 1)).astype(np.float32)
    scaler_std = np.maximum(data_train.std(axis=(0, 1)), 1e-6).astype(np.float32)
    raw_norm = (data_raw - scaler_mean[None, None, :]) / scaler_std[None, None, :]

    start_dow = DATASET_START_DOW.get(dataset_name, 0)
    time_feat = extract_time_features(T, N, start_dow=start_dow)
    feat_norm = np.concatenate([raw_norm, time_feat], axis=-1).astype(np.float32)

    p_f, p_b, graph_meta = build_diffusion_matrices(edges_df, num_nodes=N)

    train_ds = _build_windows(feat_norm, data_raw, h_sust_full, 0, t_train_end, hist_len, pred_len)
    val_ds = _build_windows(feat_norm, data_raw, h_sust_full, t_train_end, t_val_end, hist_len, pred_len)
    test_ds = _build_windows(feat_norm, data_raw, h_sust_full, t_val_end, T, hist_len, pred_len)

    return PreparedDataset(
        dataset_name=dataset_name,
        num_nodes=N,
        thresholds=thresholds,
        d_min=d_min,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        p_f=p_f,
        p_b=p_b,
        graph_meta=graph_meta,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        h_sust_full=h_sust_full,
        splits=splits,
    )
