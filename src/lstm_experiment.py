"""One runner for all LSTM-autoencoder experiments (E1, E3, E7, split B, seeds, smoothing).

Author: Juliana (Data Engineer). Written with AI assistance (Claude).

Every experiment goes through the same steps, so the variants differ only in what
their ExperimentConfig says:
  1. build the sequence table (1-minute steps, or 10-minute cycle-descriptor bins);
  2. select training / early-stopping / validation windows from the split;
  3. fit the scaler on training steps, train (or reuse cached weights);
  4. score every valid window;
  5. calibrate each score variant on validation (<= 1 false alarm per week);
  6. evaluate on the test period against the 4 UCI failures and the 16 expert incidents.

The alarm and evaluation rules are those of the baseline and of
Juliana_LSTM_Autoencoder.ipynb (15-min persistence, 1-h episodes, 24 h search window,
early warning = lead >= 2 h). Results go to results/lstm_autoencoder/experiments/<exp_id>/.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.alerting import (alarm_events, calibrate_threshold, coverage_before, failure_outcomes,
                          false_alarm_rate, in_intervals, incident_outcomes, merge_contiguous,
                          near_failure_intervals, post_failure_intervals)
from src.failures import EXPERT_INCIDENTS, FAILURES, UNREPORTED_DAYS
from src.lstm_autoencoder import LSTMAutoencoder, reconstruction_errors, set_seed, train_autoencoder
from src.lstm_data import BIN_FEATURES, Scaler, minute_features, to_bins, to_minutes

T = pd.Timestamp

# Split A: the group's shared split (train Feb, threshold on March to 11 April, test from 12 April)
SPLIT_A = {"train": ("2020-02-01", "2020-02-24"), "stop": ("2020-02-24", "2020-03-01"),
           "val": ("2020-03-01", "2020-04-12"), "test_start": "2020-04-12"}
# Split B (LSTM only): training also covers the high-duty regime that starts on 1 March.
# The test period is unchanged, so test results stay comparable with split A.
SPLIT_B = {"train": ("2020-02-01", "2020-03-14"), "stop": ("2020-03-14", "2020-03-21"),
           "val": ("2020-03-21", "2020-04-12"), "test_start": "2020-04-12"}

LEVELS = 1 - np.logspace(-1, -5, 60)      # threshold candidates: validation quantiles 90% ... 99.999%
DETECT_BEFORE = pd.Timedelta(hours=24)
MIN_LEAD_H = 2
EPISODE_GAP = pd.Timedelta(hours=1)
FA_BUDGET = 1
EVALUABLE = [2, 3, 4]                     # F1 has no data in the 24 h before its start (baseline)


@dataclass
class ExperimentConfig:
    exp_id: str
    description: str
    inputs: str = "minute"                # "minute" (1-min steps) or "bins" (10-min cycle descriptors)
    digital: tuple = ()                   # digital signals added as share-of-minute inputs (minute only)
    split: str = "A"
    seed: int = 42
    window: int = 60                      # steps: 60 minutes, or 72 bins = 12 h of operation
    hidden: int = 64
    latent: int = 16
    batch: int = 64
    lr: float = 1e-3
    epochs: int = 50
    patience: int = 5
    clip: float = 5.0
    persist_min: int = 15
    ewma_halflife_min: float = 15.0       # smoothed score variant, alarm on 1 step above threshold
    exclude_unreported: bool = True       # no train/stop/val window touches an unreported day

    @property
    def step_min(self) -> int:
        return 1 if self.inputs == "minute" else 10

    @property
    def persist_steps(self) -> int:
        return math.ceil(self.persist_min / self.step_min)

    @property
    def split_dates(self) -> dict:
        return {"A": SPLIT_A, "B": SPLIT_B}[self.split]


# ---------------------------------------------------------------------------
# Sequence tables
# ---------------------------------------------------------------------------
def build_table(raw: pd.DataFrame, cfg: ExperimentConfig):
    """Table with one row per step: start, time (score time), run_id, can_end, inputs.

    Returns (table, feature list, passthrough features that are not z-scored)."""
    if cfg.inputs == "minute":
        tab = to_minutes(raw, digital=cfg.digital).rename(columns={"minute": "start"})
        tab["can_end"] = tab["run_pos"] >= cfg.window        # 60 consecutive valid minutes
        feats = minute_features(cfg.digital)
        passthrough = [f"{d}_share" for d in cfg.digital]     # already in [0, 1]; LPS is constant in Feb
    else:
        tab = to_bins(raw).rename(columns={"start_time": "start"})
        tab["can_end"] = np.arange(len(tab)) >= cfg.window - 1   # last N valid bins, gaps encoded
        feats = list(BIN_FEATURES)
        passthrough = ["gap_h"]                               # log hours, bounded; mostly 0 in training
    return tab, feats, passthrough


def select_ends(tab: pd.DataFrame, window: int, *, inside=None, score_from=None, score_to=None,
                exclude_days=None) -> np.ndarray:
    """Row positions of window ends, as lstm_data.window_ends, for both table types."""
    ok = tab["can_end"].to_numpy().copy()
    t = tab["time"]
    first = tab["start"].shift(window - 1)                  # start of the window's first step
    if score_from is not None:
        ok &= (t >= score_from).to_numpy()
    if score_to is not None:
        ok &= (t < score_to).to_numpy()
    if inside is not None:
        ok &= ((first >= inside[0]) & (t <= inside[1])).to_numpy()
    ends = np.flatnonzero(ok)
    if exclude_days is not None and len(ends):
        on_day = tab["start"].dt.normalize().isin(exclude_days).to_numpy().astype(int)
        csum = np.concatenate([[0], np.cumsum(on_day)])
        ends = ends[(csum[ends + 1] - csum[ends + 1 - window]) == 0]
    return ends


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_experiment(cfg: ExperimentConfig, raw: pd.DataFrame, out_root: Path, scores_root: Path,
                   retrain: bool = False, log=print) -> dict:
    out = out_root / cfg.exp_id
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    s = cfg.split_dates
    tr, st, va, test_start = [tuple(map(T, s[k])) for k in ("train", "stop", "val")] + [T(s["test_start"])]
    excl = UNREPORTED_DAYS if cfg.exclude_unreported else None

    tab, feats, passthrough = build_table(raw, cfg)
    train_ends = select_ends(tab, cfg.window, inside=tr, exclude_days=excl)
    stop_ends = select_ends(tab, cfg.window, inside=st, exclude_days=excl)
    val_ends = select_ends(tab, cfg.window, score_from=va[0], score_to=va[1], exclude_days=excl)
    log(f"[{cfg.exp_id}] windows: train {len(train_ends):,}  stop {len(stop_ends):,}  val {len(val_ends):,}")

    # Scaler on training steps only (the steps inside the training period)
    train_rows = tab[(tab["start"] >= tr[0]) & (tab["time"] <= tr[1])]
    if cfg.inputs == "minute":
        train_rows = train_rows[train_rows["valid"]]
    scaler_path = out / "scaler.json"
    weights_path, hist_path = out / "model_weights.pth", out / "training_history.csv"
    reuse = weights_path.exists() and hist_path.exists() and scaler_path.exists() and not retrain
    if reuse:
        scaler = Scaler.load(scaler_path)
        assert scaler.features == feats, "cached scaler does not match the inputs"
    else:
        scaler = Scaler.fit(train_rows, feats, clip=cfg.clip)
        for f in passthrough:
            i = feats.index(f)
            scaler.mean[i], scaler.std[i] = 0.0, 1.0
        scaler.save(scaler_path)
    X = scaler.transform(tab)

    set_seed(cfg.seed)
    model = LSTMAutoencoder(len(feats), cfg.hidden, cfg.latent)
    if reuse:
        model.load_state_dict(torch.load(weights_path, weights_only=True))
        history = pd.read_csv(hist_path)
        log(f"[{cfg.exp_id}] reusing saved weights")
    else:
        history = train_autoencoder(model, X, train_ends, stop_ends, cfg.window, epochs=cfg.epochs,
                                    batch_size=cfg.batch, lr=cfg.lr, patience=cfg.patience,
                                    seed=cfg.seed, log=lambda m: log(f"[{cfg.exp_id}] {m}"))
        torch.save(model.state_dict(), weights_path)
        history.to_csv(hist_path, index=False)

    # Score every valid window
    all_ends = select_ends(tab, cfg.window)
    err = reconstruction_errors(model, X, all_ends, cfg.window)
    scores = pd.DataFrame({"time": tab["time"].to_numpy()[all_ends],
                           "run_id": tab["run_id"].to_numpy()[all_ends], "score": err["score"]})
    for i, f in enumerate(feats):
        scores[f"err_{f}"] = err["feature_err"][:, i]
    half = cfg.ewma_halflife_min / cfg.step_min
    scores["score_ewma"] = scores.groupby("run_id")["score"].transform(lambda x: x.ewm(halflife=half).mean())
    val_times = set(tab["time"].to_numpy()[val_ends])
    scores["val_ok"] = scores["time"].isin(val_times)
    scores_root.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(scores_root / f"{cfg.exp_id}.parquet", index=False)

    # Evaluation masks (same definitions as the LSTM notebook, sections 12.3 and 12.7)
    t = scores["time"]
    on_unrep = t.dt.normalize().isin(UNREPORTED_DAYS)
    near_failure = in_intervals(t, near_failure_intervals(FAILURES, DETECT_BEFORE))
    post_failure = in_intervals(t, post_failure_intervals(FAILURES))
    TEST = t >= test_start
    healthy = TEST & ~near_failure & ~post_failure & ~on_unrep
    healthy_all = TEST & ~near_failure & ~post_failure
    incidents = merge_contiguous(EXPERT_INCIDENTS)
    grace = pd.Timedelta(minutes=cfg.persist_min)
    near_inc = in_intervals(t, [(i["start"] - DETECT_BEFORE, i["end"] + grace) for _, i in incidents.iterrows()])
    healthy_21 = healthy & ~near_inc
    extra = incidents["uci_failure"].isna()

    variants = {"persistence": ("score", cfg.persist_steps), "ewma": ("score_ewma", 1)}
    rows, per_failure, per_incident, thr_tables = [], [], [], []
    for vname, (col, persist) in variants.items():
        v = scores.loc[scores["val_ok"], col].dropna()
        cands = np.unique(np.quantile(v, LEVELS))
        thr, table, val_days = calibrate_threshold(scores, col, scores["val_ok"], cands, FA_BUDGET,
                                                   persist, EPISODE_GAP)
        thr_tables.append(table.assign(variant=vname))
        ev = alarm_events(scores, col, thr, persist, EPISODE_GAP)
        ev = ev[ev >= test_start].reset_index(drop=True)
        fo = failure_outcomes(ev, FAILURES, DETECT_BEFORE, MIN_LEAD_H, EVALUABLE)
        io = incident_outcomes(ev, incidents, DETECT_BEFORE, MIN_LEAD_H, grace=grace)
        n_fa, days, rate = false_alarm_rate(ev, scores, col, healthy)
        _, _, rate_all = false_alarm_rate(ev, scores, col, healthy_all)
        n21, days21, rate21 = false_alarm_rate(ev, scores, col, healthy_21)
        row = {"exp_id": cfg.exp_id, "variant": vname, "threshold": round(thr, 4),
               "val_days": val_days, "alarm_events_test": len(ev)}
        for fid, r in fo.iterrows():
            row[f"F{fid} lead (h)"] = r["lead time (h)"]
            row[f"F{fid} outcome"] = r["outcome"]
        row |= {"UCI detected (of 4)": int((fo["outcome"] != "missed").sum()),
                "UCI early warnings (of 3 evaluable)": int(((fo["outcome"] == "early warning") & fo["evaluable"]).sum()),
                "FA/week (UCI-4)": round(rate, 2), "FA/week incl. unreported": round(rate_all, 2),
                "healthy days (UCI-4)": days,
                f"incidents detected (of {len(incidents)})": int((io["outcome"] != "missed").sum()),
                f"extra incidents detected (of {int(extra.sum())})": int((io.loc[extra, "outcome"] != "missed").sum()),
                "incident early warnings": int((io["outcome"] == "early warning").sum()),
                "FA/week (21 incidents)": round(rate21, 2), "FA (21 incidents)": n21}
        rows.append(row)
        per_failure.append(fo.reset_index().assign(exp_id=cfg.exp_id, variant=vname))
        per_incident.append(io.reset_index().assign(exp_id=cfg.exp_id, variant=vname))

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(per_failure).to_csv(out / "outcome_per_failure.csv", index=False)
    pd.concat(per_incident).to_csv(out / "outcome_per_incident_21.csv", index=False)
    pd.concat(thr_tables).to_csv(out / "validation_thresholds.csv", index=False)
    coverage_before(scores, "score", FAILURES, test_start, DETECT_BEFORE, MIN_LEAD_H,
                    step_minutes=cfg.step_min).to_csv(out / "data_coverage_before_failures.csv")

    best = history.loc[history["holdout_loss"].idxmin()]
    info = {"config": asdict(cfg), "features": feats, "passthrough": passthrough,
            "persist_steps": cfg.persist_steps, "split_dates": s,
            "windows": {"train": len(train_ends), "stop": len(stop_ends), "val": len(val_ends),
                        "scored": len(all_ends)},
            "epochs_run": int(history["epoch"].max()), "best_epoch": int(best["epoch"]),
            "best_holdout_loss": float(best["holdout_loss"]), "reused_weights": reuse,
            "torch": torch.__version__, "seconds": round(time.perf_counter() - started, 1)}
    (out / "settings.json").write_text(json.dumps(info, indent=2, default=str))
    log(f"[{cfg.exp_id}] done in {info['seconds']:.0f} s")
    return {"summary": summary, "info": info}
