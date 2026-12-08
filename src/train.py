"""Training, Caching, Asymmetric Pinball Loss, ITS Early-Warning Evaluation, & Error Analysis."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import PreparedDataset
from src.models import GBDT2WayForecaster


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AsymmetricPinballLoss(nn.Module):
    """
    Multivariate Pinball Loss (Koenker & Bassett, 1978):
      - Flow:      q = 0.50 (median)
      - Occupancy: q = 0.90 (upper 90th percentile for congestion build-up)
      - Speed:     q = 0.10 (lower 10th percentile for breakdown drop)
    """

    def __init__(self, quantiles: Sequence[float] = (0.50, 0.90, 0.10)) -> None:
        super().__init__()
        self.register_buffer("q", torch.tensor(quantiles, dtype=torch.float32).view(1, 1, 1, -1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        err = target - pred
        loss = torch.maximum(self.q * err, (self.q - 1.0) * err)
        return loss.mean()


def denormalize_predictions(
    pred_norm: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
) -> np.ndarray:
    """Invert Train-only z-score standardization back to physical [Flow, Occ, Speed] units."""
    return pred_norm * scaler_std[None, None, None, :] + scaler_mean[None, None, None, :]


def load_inductive_weights(
    model: nn.Module,
    ckpt_path: str | Path,
    p_f: Optional[torch.Tensor] = None,
    p_b: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> nn.Module:
    """Load saved weights into an inductive model and optionally swap target graph matrices."""
    state = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    if p_f is not None and p_b is not None:
        filtered = {k: v for k, v in state.items() if k not in ("p_f", "p_b", "pft", "pbt")}
        model.load_state_dict(filtered, strict=False)
        if hasattr(model, "set_graph"):
            model.set_graph(p_f, p_b)
    else:
        model.load_state_dict(state)
    return model.to(device)


def predict_forecaster(
    model: nn.Module,
    dataset,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    """Run deterministic inference and return physical-unit predictions [S, H, N, 3]."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for x_hist, *_ in loader:
            out = model(x_hist.to(device)).cpu().numpy()
            preds.append(out)
    pred_norm = np.concatenate(preds, axis=0)
    return denormalize_predictions(pred_norm, scaler_mean, scaler_std)


def predict_alerts_from_forecasts(
    pred_raw: np.ndarray,
    v_hd: float,
    o_sat: float,
    windows: Tuple[int, int, int] = (3, 6, 12),
) -> np.ndarray:
    """
    Apply self-calibrated physical thresholds directly to predicted trajectories (no post-hoc shift):
    Alert[s, n, w] = 1 iff any step in 1..W satisfies (Speed_hat < v_hd) & (Occ_hat >= o_sat).
    """
    occ_hat = pred_raw[..., 1]
    spd_hat = pred_raw[..., 2]
    hd_step = (spd_hat < v_hd) & (occ_hat >= o_sat)  # [S, H, N]
    S, _, N = hd_step.shape
    alerts = np.zeros((S, N, len(windows)), dtype=np.uint8)
    for w_i, w_k in enumerate(windows):
        alerts[:, :, w_i] = hd_step[:, :w_k, :].any(axis=1).astype(np.uint8)
    return alerts


def train_forecaster(
    model: nn.Module,
    prep: PreparedDataset,
    criterion: nn.Module,
    ckpt_path: str | Path,
    epochs: int = 15,
    patience: int = 4,
    batch_size: int = 256,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str = "cpu",
    force_retrain: bool = False,
) -> Dict[str, object]:
    """Train a PyTorch forecasting model with AdamW + Val early stopping, or load cached weights."""
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    if not force_retrain and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        return {
            "loaded_from_cache": True,
            "best_val_loss": float("nan"),
            "best_epoch": -1,
            "epochs_ran": 0,
            "train_seconds": 0.0,
            "history": pd.DataFrame(),
        }

    set_seed(seed)
    train_loader = DataLoader(prep.train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(prep.val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for x_hist, y_fut_norm, *_ in train_loader:
            x_hist = x_hist.to(device)
            y_fut_norm = y_fut_norm.to(device)
            optimizer.zero_grad()
            pred = model(x_hist)
            loss = criterion(pred, y_fut_norm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            bs = x_hist.shape[0]
            tr_loss += float(loss.item()) * bs
            n_tr += bs

        model.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for x_hist, y_fut_norm, *_ in val_loader:
                pred = model(x_hist.to(device))
                loss = criterion(pred, y_fut_norm.to(device))
                bs = x_hist.shape[0]
                va_loss += float(loss.item()) * bs
                n_va += bs

        tr_loss /= max(n_tr, 1)
        va_loss /= max(n_va, 1)
        scheduler.step(va_loss)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss})

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_epoch = ep
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return {
        "loaded_from_cache": False,
        "best_val_loss": float(best_val),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history)),
        "train_seconds": float(elapsed),
        "history": pd.DataFrame(history),
    }


def train_or_load_gbdt(
    prep: PreparedDataset,
    mode: str,
    ckpt_path: str | Path,
    max_train_rows: int = 200_000,
    max_iter: int = 80,
    max_depth: int = 6,
    learning_rate: float = 0.08,
    seed: int = 42,
    force_retrain: bool = False,
) -> Tuple[GBDT2WayForecaster, Dict[str, object]]:
    """Train GBDT2WayForecaster ('l1' or 'pinball') and save via joblib, or load cached artifact."""
    ckpt_path = Path(ckpt_path)
    if not force_retrain and ckpt_path.exists():
        model = GBDT2WayForecaster.load(ckpt_path)
        return model, {"loaded_from_cache": True, "train_seconds": 0.0}

    t0 = time.perf_counter()
    model = GBDT2WayForecaster(
        mode=mode,
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        seed=seed,
    )
    model.fit(prep.train_ds, prep.p_f, prep.p_b, max_train_rows=max_train_rows)
    model.save(ckpt_path)
    elapsed = time.perf_counter() - t0
    return model, {"loaded_from_cache": False, "train_seconds": float(elapsed)}


def _compute_all_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.logical_and(y_true == 1, y_pred == 1).sum())
    fp = float(np.logical_and(y_true == 0, y_pred == 1).sum())
    fn = float(np.logical_and(y_true == 1, y_pred == 0).sum())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _find_clean_episodes(
    h_sust_full: np.ndarray,
    sample_times: np.ndarray,
    clean_gap: int,
) -> List[Tuple[int, int]]:
    """
    Identify clean sustained breakdown onset (t_0, node) on the evaluated split where:
      - h_sust_full[t_0, node] == 1
      - all preceding `clean_gap` steps [t_0 - clean_gap, t_0 - 1] are 0
      - at least one valid anchor t in [t_0 - clean_gap, t_0 - 1] exists in sample_times.
    """
    t_min = int(sample_times[0]) + 1
    t_max = int(sample_times[-1]) + clean_gap
    t_max = min(t_max, h_sust_full.shape[0] - 1)
    N = h_sust_full.shape[1]

    episodes: List[Tuple[int, int]] = []
    for n in range(N):
        col = h_sust_full[:, n]
        for t0 in range(max(t_min, clean_gap), t_max + 1):
            if col[t0] == 1 and not np.any(col[t0 - clean_gap : t0]):
                episodes.append((t0, n))
    return episodes


def evaluate_early_warning_its(
    model_name: str,
    alerts: np.ndarray,
    dataset,
    h_sust_full: np.ndarray,
    pred_raw: Optional[np.ndarray] = None,
    windows: Tuple[int, int, int] = (3, 6, 12),
    city_name: str = "PEMS08",
    regime: str = "Local",
) -> pd.DataFrame:
    """
    Evaluate binary ITS early-warning performance across 15 / 30 / 60 min windows:
      - All Acc%, All F1
      - Episode DR% (clean_gap = W so Persistence DR = 0.0%)
      - FAR% (P(Alert=1 | H(t)=0 & Y_win=0))
      - Mean Lead-Time (min) over detected clean episodes
      - MAE_Speed (mph) and MAE_Occ_pct (percentage points x100) over 1..W steps
    """
    y_win = dataset.y_win.numpy().astype(np.uint8)
    h_curr = dataset.h_curr.numpy().astype(np.uint8)
    y_fut_raw = dataset.y_fut_raw.numpy()
    sample_times = dataset.sample_times.numpy()
    time_to_idx = {int(t): idx for idx, t in enumerate(sample_times)}

    rows = []
    for w_i, w_k in enumerate(windows):
        a_w = alerts[:, :, w_i].astype(np.uint8)
        y_w = y_win[:, :, w_i]

        all_acc = 100.0 * float((a_w == y_w).mean())
        all_f1 = _compute_all_f1(y_w, a_w)

        neg_mask = (h_curr == 0) & (y_w == 0)
        far_pct = 100.0 * float(a_w[neg_mask].mean()) if np.any(neg_mask) else 0.0

        episodes = _find_clean_episodes(h_sust_full, sample_times, clean_gap=w_k)
        detected = 0
        lead_times: List[float] = []
        for t0, n in episodes:
            first_hit: Optional[int] = None
            for t in range(t0 - w_k, t0):
                s_idx = time_to_idx.get(t)
                if s_idx is not None and a_w[s_idx, n] == 1:
                    first_hit = t
                    break
            if first_hit is not None:
                detected += 1
                lead_times.append(float((t0 - first_hit) * 5))

        ep_dr = 100.0 * (detected / len(episodes)) if len(episodes) > 0 else 0.0
        mean_lt = float(np.mean(lead_times)) if len(lead_times) > 0 else 0.0

        if pred_raw is not None:
            mae_spd = float(np.abs(pred_raw[:, :w_k, :, 2] - y_fut_raw[:, :w_k, :, 2]).mean())
            mae_occ = 100.0 * float(np.abs(pred_raw[:, :w_k, :, 1] - y_fut_raw[:, :w_k, :, 1]).mean())
        else:
            mae_spd = float("nan")
            mae_occ = float("nan")

        rows.append(
            {
                "City": city_name,
                "Regime": regime,
                "Model": model_name,
                "Horizon_min": int(w_k * 5),
                "All_Acc_pct": round(all_acc, 2),
                "All_F1": round(all_f1, 4),
                "Episode_DR_pct": round(ep_dr, 2),
                "FAR_pct": round(far_pct, 2),
                "Mean_Lead_min": round(mean_lt, 2),
                "MAE_Speed_mph": round(mae_spd, 2) if not np.isnan(mae_spd) else np.nan,
                "MAE_Occ_pct": round(mae_occ, 3) if not np.isnan(mae_occ) else np.nan,
                "Clean_Episodes": int(len(episodes)),
                "Detected_Episodes": int(detected),
            }
        )
    return pd.DataFrame(rows)


def analyze_onset_errors(
    model_name: str,
    alerts: np.ndarray,
    dataset,
    h_sust_full: np.ndarray,
    v_hd: float,
    o_sat: float,
    window_idx: int = 1,
    window_steps: int = 6,
) -> pd.DataFrame:
    """
    Error analysis for a target horizon (default 30 min, window_steps=6):
    characterizes Detected vs Missed clean episodes and False Alarms by duration & peak-hour share.
    """
    sample_times = dataset.sample_times.numpy()
    time_to_idx = {int(t): idx for idx, t in enumerate(sample_times)}
    a_w = alerts[:, :, window_idx].astype(np.uint8)
    y_w = dataset.y_win.numpy()[:, :, window_idx].astype(np.uint8)
    h_curr = dataset.h_curr.numpy().astype(np.uint8)

    episodes = _find_clean_episodes(h_sust_full, sample_times, clean_gap=window_steps)
    ep_records = []
    for t0, n in episodes:
        hit = False
        for t in range(t0 - window_steps, t0):
            s_idx = time_to_idx.get(t)
            if s_idx is not None and a_w[s_idx, n] == 1:
                hit = True
                break
        dur = 0
        tt = t0
        while tt < h_sust_full.shape[0] and h_sust_full[tt, n] == 1:
            dur += 1
            tt += 1
        tod_hour = (t0 % 288) * 5.0 / 60.0
        is_peak = (6 <= tod_hour <= 10) or (15 <= tod_hour <= 19)
        ep_records.append(
            {
                "Status": "Detected" if hit else "Missed (FN)",
                "Duration_min": dur * 5.0,
                "Is_Peak_Hour": bool(is_peak),
            }
        )

    ep_df = pd.DataFrame(ep_records)
    summary_rows = []
    for status in ("Detected", "Missed (FN)"):
        sub = ep_df[ep_df["Status"] == status]
        summary_rows.append(
            {
                "Model": model_name,
                "Category": status,
                "Count": int(len(sub)),
                "Share_pct": round(100.0 * len(sub) / max(len(ep_df), 1), 2),
                "Mean_Duration_min": round(float(sub["Duration_min"].mean()), 2) if len(sub) > 0 else 0.0,
                "Peak_Hour_Share_pct": round(100.0 * float(sub["Is_Peak_Hour"].mean()), 2) if len(sub) > 0 else 0.0,
            }
        )

    fp_mask = (h_curr == 0) & (y_w == 0) & (a_w == 1)
    fp_times = np.where(fp_mask)[0]
    if len(fp_times) > 0:
        fp_tod = (sample_times[fp_times] % 288) * 5.0 / 60.0
        fp_peak = np.mean(((6 <= fp_tod) & (fp_tod <= 10)) | ((15 <= fp_tod) & (fp_tod <= 19))) * 100.0
    else:
        fp_peak = 0.0
    neg_total = int(((h_curr == 0) & (y_w == 0)).sum())
    summary_rows.append(
        {
            "Model": model_name,
            "Category": "False Alarm (FP)",
            "Count": int(fp_mask.sum()),
            "Share_pct": round(100.0 * float(fp_mask.sum()) / max(neg_total, 1), 2),
            "Mean_Duration_min": np.nan,
            "Peak_Hour_Share_pct": round(float(fp_peak), 2),
        }
    )
    return pd.DataFrame(summary_rows)
