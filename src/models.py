"""Strictly Inductive Spatio-Temporal Models for Freeway High-Density Early Warning.

Model Suite (Single-Factor Ablation + Industry GBDT Benchmark):
  1. GRUOnlyForecaster   : Shared 1-layer GRU across nodes (no graph diffusion).
  2. BiDiffGRUForecaster : Identical 1-layer GRU + 2-layer Bidirectional Diffusion (P_f, P_b).
  3. GBDT2WayForecaster  : 24 HistGradientBoostingRegressors (12 horizons x Occ/Speed)
                           on strictly inductive 2-way (P_f, P_b) lagged tabular features.

All models are N-independent and support 0-epoch Zero-Shot transfer across highway maps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor


class GRUOnlyForecaster(nn.Module):
    """Graph-free temporal baseline: shared 1-layer GRU across all nodes + residual head."""

    def __init__(
        self,
        in_features: int = 7,
        d_model: int = 48,
        pred_len: int = 12,
        out_channels: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pred_len = int(pred_len)
        self.out_channels = int(out_channels)
        self.gru = nn.GRU(input_size=in_features, hidden_size=d_model, batch_first=True)
        self.norm_enc = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.pred_len * self.out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N, F]
        B, T, N, F_in = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(B * N, T, F_in)
        _, h_n = self.gru(seq)
        h = self.norm_enc(h_n[-1]).view(B, N, -1)
        delta = self.head(h).view(B, N, self.pred_len, self.out_channels).permute(0, 2, 1, 3)
        last_obs = x[:, -1:, :, : self.out_channels]
        return last_obs + delta


class BiDiffGRUForecaster(nn.Module):
    """
    Strictly Inductive Bidirectional Diffusion GRU (BiDiff-GRU):
      - Identical shared 1-layer GRU encoder as GRUOnlyForecaster (pure 1-factor graph ablation).
      - 2 stacked residual Bidirectional Diffusion layers explicitly separating upstream
        inflow (P_f) and downstream queue spillback (P_b) (Li et al., ICLR 2018).
      - Dynamic graph swapping via set_graph(p_f, p_b) for 0-epoch Zero-Shot transfer.
    """

    def __init__(
        self,
        p_f: torch.Tensor,
        p_b: torch.Tensor,
        in_features: int = 7,
        d_model: int = 48,
        pred_len: int = 12,
        out_channels: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pred_len = int(pred_len)
        self.out_channels = int(out_channels)
        self.register_buffer("p_f", p_f.contiguous().float())
        self.register_buffer("p_b", p_b.contiguous().float())

        self.gru = nn.GRU(input_size=in_features, hidden_size=d_model, batch_first=True)
        self.norm_enc = nn.LayerNorm(d_model)

        self.diff1 = nn.Linear(d_model * 3, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.diff2 = nn.Linear(d_model * 3, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.pred_len * self.out_channels),
        )

    def set_graph(self, p_f: torch.Tensor, p_b: torch.Tensor) -> None:
        """Swap normalized diffusion matrices for inductive zero-shot evaluation on another map."""
        device = self.p_f.device
        self.p_f = p_f.contiguous().to(device=device, dtype=torch.float32)
        self.p_b = p_b.contiguous().to(device=device, dtype=torch.float32)

    def _diffuse(self, h: torch.Tensor, lin: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        # h: [B, N, D]
        hf = torch.einsum("nm,bmd->bnd", self.p_f, h)
        hb = torch.einsum("nm,bmd->bnd", self.p_b, h)
        out = lin(torch.cat([h, hf, hb], dim=-1))
        return norm(h + self.drop(self.act(out)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N, F]
        B, T, N, F_in = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(B * N, T, F_in)
        _, h_n = self.gru(seq)
        h = self.norm_enc(h_n[-1]).view(B, N, -1)
        h = self._diffuse(h, self.diff1, self.norm1)
        h = self._diffuse(h, self.diff2, self.norm2)
        delta = self.head(h).view(B, N, self.pred_len, self.out_channels).permute(0, 2, 1, 3)
        last_obs = x[:, -1:, :, : self.out_channels]
        return last_obs + delta


def build_gbdt_2way_features(
    dataset,
    p_f: np.ndarray | torch.Tensor,
    p_b: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """
    Build strictly inductive 2-way spatio-temporal tabular features [S, N, 37]:
      - Self [Flow, Occ, Speed] at lags t, t-1, t-2, t-5, t-11 (15 features)
      - Upstream inflow (P_f @ X) at lags t, t-2, t-5 (9 features)
      - Downstream spillback (P_b @ X) at lags t, t-2, t-5 (9 features)
      - Current cyclic STID [tod_sin, tod_cos, dow_sin, dow_cos] (4 features)
    """
    x = dataset.x_hist.numpy()  # [S, 12, N, 7]
    pf_np = p_f.detach().cpu().numpy() if isinstance(p_f, torch.Tensor) else np.asarray(p_f, dtype=np.float32)
    pb_np = p_b.detach().cpu().numpy() if isinstance(p_b, torch.Tensor) else np.asarray(p_b, dtype=np.float32)

    feats = [x[:, lag, :, :3] for lag in (11, 10, 9, 6, 0)]
    for lag in (11, 9, 6):
        xl = x[:, lag, :, :3]  # [S, N, 3]
        feats.append(np.einsum("nm,smc->snc", pf_np, xl))
        feats.append(np.einsum("nm,smc->snc", pb_np, xl))
    feats.append(x[:, 11, :, 3:7])
    return np.concatenate(feats, axis=-1).astype(np.float32)


class GBDT2WayForecaster:
    """
    Industry-standard Histogram-based GBDT benchmark on 2-way (P_f, P_b) graph-lagged features.
    Trains 24 HistGradientBoostingRegressors (12 horizons x [Occupancy, Speed]):
      - mode='l1'      : loss='absolute_error' (median point forecast)
      - mode='pinball' : loss='quantile' with q=0.90 (Occ) and q=0.10 (Speed)
    """

    def __init__(
        self,
        mode: str = "pinball",
        pred_len: int = 12,
        max_iter: int = 80,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        seed: int = 42,
    ) -> None:
        if mode not in ("l1", "pinball"):
            raise ValueError(f"Unsupported GBDT mode: {mode}. Choose 'l1' or 'pinball'.")
        self.mode = mode
        self.pred_len = int(pred_len)
        self.max_iter = int(max_iter)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.models: Dict[Tuple[int, int], HistGradientBoostingRegressor] = {}

    def fit(
        self,
        train_ds,
        p_f: np.ndarray | torch.Tensor,
        p_b: np.ndarray | torch.Tensor,
        max_train_rows: int = 200_000,
    ) -> "GBDT2WayForecaster":
        x_3d = build_gbdt_2way_features(train_ds, p_f, p_b)
        y_4d = train_ds.y_fut_norm.numpy()  # [S, H, N, 3]
        _, _, F = x_3d.shape
        x_flat = x_3d.reshape(-1, F)

        rng = np.random.default_rng(self.seed)
        n_rows = min(int(max_train_rows), x_flat.shape[0])
        sub_idx = rng.choice(x_flat.shape[0], size=n_rows, replace=False)
        x_sub = x_flat[sub_idx]

        self.models = {}
        channel_specs = ((1, 0.90), (2, 0.10))
        for h_step in range(self.pred_len):
            for ch, q in channel_specs:
                y_sub = y_4d[:, h_step, :, ch].reshape(-1)[sub_idx]
                if self.mode == "l1":
                    reg = HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=self.max_iter,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        random_state=self.seed + h_step * 10 + ch,
                    )
                else:
                    reg = HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q,
                        max_iter=self.max_iter,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        random_state=self.seed + h_step * 10 + ch,
                    )
                reg.fit(x_sub, y_sub)
                self.models[(h_step, ch)] = reg
        return self

    def predict_raw(
        self,
        dataset,
        p_f: np.ndarray | torch.Tensor,
        p_b: np.ndarray | torch.Tensor,
        scaler_mean: np.ndarray,
        scaler_std: np.ndarray,
    ) -> np.ndarray:
        """Predict physical-unit trajectories [S, H, N, 3] on any inductive target graph."""
        x_3d = build_gbdt_2way_features(dataset, p_f, p_b)
        S, N, F = x_3d.shape
        x_flat = x_3d.reshape(-1, F)

        pred_norm = np.zeros((S, self.pred_len, N, 3), dtype=np.float32)
        # Keep channel 0 (Flow) as persistence baseline (unused in threshold alerts or Occ/Speed MAE)
        pred_norm[:, :, :, 0] = dataset.x_hist.numpy()[:, -1:, :, 0]
        for h_step in range(self.pred_len):
            for ch in (1, 2):
                pred_norm[:, h_step, :, ch] = self.models[(h_step, ch)].predict(x_flat).reshape(S, N)

        return pred_norm * scaler_std[None, None, None, :] + scaler_mean[None, None, None, :]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out, compress=3)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "GBDT2WayForecaster":
        return joblib.load(Path(path))
