"""Sequence data for the LSTM autoencoder on MetroPT-3.

Author: Juliana (Data Engineer). Written with AI assistance (Claude).

Turns the cleaned 10-second data into a 1-minute table and finds every valid
trailing window. A window is valid only if all its minutes are consecutive,
belong to one recording segment, have enough readings and contain no frozen
sensor values. Windows are cut from the minute table on demand, batch by batch,
so the full 3D tensor is never held in memory.

Design choices (see the notebook, section 4):
- Reservoirs is left out: in February it correlates with TP3 at r = 1.000.
- Each minute keeps the mean of six analogue signals, plus the maximum of
  DV_pressure and Motor_current, whose short events (dryer discharge, motor
  start) would disappear in a mean.
- Scaling: z-score fitted on training minutes only, then clipped to +-CLIP so a
  single rare event cannot dominate the reconstruction error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current"]
MAX_SIGNALS = ["DV_pressure", "Motor_current"]
FEATURES = [f"{s}_mean" for s in SIGNALS] + [f"{s}_max" for s in MAX_SIGNALS]

# Digital signals for the state-context experiment (E3). COMP and MPG are left out:
# they equal 1 - DV_eletric about 99% of the time and would add nothing.
DIGITAL = ["DV_eletric", "Towers", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]

MIN_ROWS_PER_MINUTE = 4      # a minute normally has 6 readings (10-second cadence)
MINUTE = pd.Timedelta(minutes=1)


def load_raw(path: Path, extra=()) -> pd.DataFrame:
    """Only the columns the LSTM needs (labels are kept for evaluation, never as inputs)."""
    cols = ["timestamp", "segment_id", "sensors_frozen", "is_failure"] + SIGNALS
    return pd.read_parquet(path, columns=cols + [c for c in extra if c not in cols])


def minute_features(digital=()) -> list:
    """Input columns of the minute table: FEATURES plus the share of each digital signal."""
    return FEATURES + [f"{d}_share" for d in digital]


def to_minutes(raw: pd.DataFrame, digital=()) -> pd.DataFrame:
    """One row per minute with the aggregated features and validity information.

    Columns: minute (label = start of the minute), time (= minute + 1 min, when the
    minute is complete), segment_id, n_rows, frozen, is_failure, FEATURES, valid,
    run_id (block of consecutive valid minutes in one segment) and run_pos (position
    inside that block; 0 for invalid minutes).
    """
    minute = raw["timestamp"].dt.floor("min").rename("minute")
    agg = {f"{s}_mean": (s, "mean") for s in SIGNALS}
    agg |= {f"{s}_max": (s, "max") for s in MAX_SIGNALS}
    agg |= {f"{d}_share": (d, "mean") for d in digital}     # share of the minute the signal is active
    out = (raw.groupby([raw["segment_id"], minute], sort=True)
              .agg(n_rows=("timestamp", "size"), frozen=("sensors_frozen", "max"),
                   is_failure=("is_failure", "max"), **agg)
              .reset_index())

    # A minute split over two segments (at a segment boundary): keep the larger part
    out = (out.sort_values(["minute", "n_rows"], ascending=[True, False])
              .drop_duplicates("minute", keep="first")
              .reset_index(drop=True))

    out["valid"] = (out["n_rows"] >= MIN_ROWS_PER_MINUTE) & (out["frozen"] == 0)
    new_run = (out["minute"].diff().ne(MINUTE)
               | out["segment_id"].ne(out["segment_id"].shift())
               | ~out["valid"]
               | ~out["valid"].shift(fill_value=False))
    out["run_id"] = new_run.cumsum()
    out["run_pos"] = out.groupby("run_id").cumcount() + 1
    out.loc[~out["valid"], "run_pos"] = 0
    out["time"] = out["minute"] + MINUTE
    return out


def window_ends(minutes: pd.DataFrame, window: int, *, score_from=None, score_to=None,
                inside: tuple | None = None) -> np.ndarray:
    """Positions (row numbers in `minutes`) of the last minute of every valid window.

    score_from / score_to: keep windows whose score time (end of the last minute)
        lies in [score_from, score_to). The window may start earlier; that is fine
        for scoring, which only looks back in time.
    inside: (a, b) keeps only windows that lie completely inside [a, b); used for
        training and early stopping, so no training window touches another period.
    """
    ok = minutes["run_pos"].to_numpy() >= window
    t = minutes["time"]
    if score_from is not None:
        ok &= (t >= score_from).to_numpy()
    if score_to is not None:
        ok &= (t < score_to).to_numpy()
    if inside is not None:
        a, b = inside
        first_minute = minutes["minute"] - (window - 1) * MINUTE
        ok &= ((first_minute >= a) & (t <= b)).to_numpy()
    return np.flatnonzero(ok)


def windows_overlapping_days(minutes: pd.DataFrame, ends: np.ndarray, window: int,
                             days: pd.DatetimeIndex) -> np.ndarray:
    """Boolean per window end: True if any minute of the window falls on one of `days`."""
    on_day = minutes["minute"].dt.normalize().isin(days).to_numpy().astype(int)
    # number of flagged minutes in the window ending at each position (running sum)
    csum = np.concatenate([[0], np.cumsum(on_day)])
    hits = csum[ends + 1] - csum[ends + 1 - window]
    return hits > 0


@dataclass
class Scaler:
    """z-score per feature, fitted on training minutes, clipped to +-clip."""
    features: list
    mean: np.ndarray
    std: np.ndarray
    clip: float = 5.0

    @classmethod
    def fit(cls, frame: pd.DataFrame, features: list, clip: float = 5.0) -> "Scaler":
        x = frame[features].to_numpy(dtype=float)
        std = x.std(axis=0, ddof=0)
        std[std < 1e-6] = 1.0          # guard against a constant feature
        return cls(list(features), x.mean(axis=0), std, clip)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.features].to_numpy(dtype=float)
        z = np.clip((x - self.mean) / self.std, -self.clip, self.clip)
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"features": self.features, "mean": self.mean.tolist(),
                                    "std": self.std.tolist(), "clip": self.clip}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Scaler":
        d = json.loads(path.read_text())
        return cls(d["features"], np.array(d["mean"]), np.array(d["std"]), d["clip"])


def window_batches(X: np.ndarray, ends: np.ndarray, window: int, batch_size: int):
    """Yield arrays of shape (batch, window, features), cut from X on demand."""
    view = np.lib.stride_tricks.sliding_window_view(X, window, axis=0)   # (n - window + 1, F, window)
    for i in range(0, len(ends), batch_size):
        starts = ends[i:i + batch_size] - window + 1
        yield np.ascontiguousarray(view[starts].transpose(0, 2, 1))


# ---------------------------------------------------------------------------
# Long-context inputs (E7): compressor-cycle descriptors per 10-minute bin
# ---------------------------------------------------------------------------
# Adapted from the cycle features of Davari et al. (2021), who describe each compressor
# cycle by its run time, idle time and the TP3 / motor-current levels. A cycle has no end
# while the compressor stays loaded (as in a large leak), so the same quantities are
# aggregated per fixed 10-minute bin, where they stay defined:
#   load_share     share of the bin under load (DV_eletric)      ~ run / (run + idle)
#   load_starts    number of loaded starts in the bin            ~ cycle frequency
#   TP3_drop_rate  pressure lost per minute (sum of TP3 drops)   ~ air consumption / leak
#   TP3_rise_rate  pressure gained per minute (sum of TP3 rises) ~ refill speed
#   plus TP3 mean/min, motor current mean, oil temperature mean, dryer pressure max,
#   and gap_h = log(1 + hours since the previous valid bin), so the model knows where the
#   recording was interrupted (windows run over the last N bins *of operation*).
BIN_FEATURES = ["load_share", "load_starts", "TP3_mean", "TP3_min", "TP3_drop_rate", "TP3_rise_rate",
                "Motor_current_mean", "Oil_temperature_mean", "DV_pressure_max", "gap_h"]


def to_bins(raw: pd.DataFrame, bin_minutes: int = 10, min_rows: int = 40) -> pd.DataFrame:
    """Valid 10-minute bins only, with BIN_FEATURES, start_time, time (end), run_id, is_failure.

    A bin is valid with at least `min_rows` readings (normally 60) and no frozen value.
    Differences (pressure drops and rises, loaded starts) are taken only between consecutive
    readings of one segment, at most 30 s apart, both not frozen.
    """
    ts = raw["timestamp"]
    ok_pair = (raw["segment_id"].eq(raw["segment_id"].shift()) & ts.diff().dt.total_seconds().le(30)
               & raw["sensors_frozen"].eq(0) & raw["sensors_frozen"].shift().eq(0))
    d_tp3 = raw["TP3"].diff().where(ok_pair)
    work = pd.DataFrame({
        "bin": ts.dt.floor(f"{bin_minutes}min"), "timestamp": ts,
        "frozen": raw["sensors_frozen"], "is_failure": raw["is_failure"],
        "DV_eletric": raw["DV_eletric"], "TP3": raw["TP3"], "Motor_current": raw["Motor_current"],
        "Oil_temperature": raw["Oil_temperature"], "DV_pressure": raw["DV_pressure"],
        "start": (raw["DV_eletric"].diff().eq(1) & ok_pair).astype(int),
        "drop": -d_tp3.clip(upper=0), "rise": d_tp3.clip(lower=0)})
    out = work.groupby("bin").agg(
        n_rows=("timestamp", "size"), frozen=("frozen", "max"), is_failure=("is_failure", "max"),
        load_share=("DV_eletric", "mean"), load_starts=("start", "sum"),
        TP3_mean=("TP3", "mean"), TP3_min=("TP3", "min"), drop=("drop", "sum"), rise=("rise", "sum"),
        Motor_current_mean=("Motor_current", "mean"), Oil_temperature_mean=("Oil_temperature", "mean"),
        DV_pressure_max=("DV_pressure", "max")).reset_index().rename(columns={"bin": "start_time"})
    out["TP3_drop_rate"] = out["drop"] / bin_minutes
    out["TP3_rise_rate"] = out["rise"] / bin_minutes
    out["time"] = out["start_time"] + pd.Timedelta(minutes=bin_minutes)
    out = out[(out["n_rows"] >= min_rows) & (out["frozen"] == 0)].reset_index(drop=True)
    gap_h = (out["start_time"] - out["time"].shift()).dt.total_seconds().div(3600).fillna(0).clip(lower=0)
    out["gap_h"] = np.log1p(gap_h)
    out["run_id"] = (gap_h > 0).cumsum()          # bins without a gap between them share a run
    return out
