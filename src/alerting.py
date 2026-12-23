"""Alarm rule and event-level evaluation for a stream of anomaly scores.

Author: Juliana (Data Engineer). Written with AI assistance (Claude).

The rules are the ones of the baseline notebook (Juliana_Baseline_Model.ipynb,
sections 7.6 and 7.7), written for any score cadence:
- an alarm is confirmed when the score stays above the threshold for
  `persist_steps` consecutive scores inside one continuous run of scores;
- confirmations less than `episode_gap` apart form one alarm event;
- the threshold is the smallest candidate with at most `budget` false alarms
  per week on the validation period;
- a failure is detected by the first event between `detect_before` before its
  reported start and its end; lead time = reported start - that event.

`scores` is a DataFrame with a `time` column (when each score is available), a
`run_id` column (scores with the same run_id are consecutive, without gaps) and
one or more score columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def alarm_events(scores: pd.DataFrame, col: str, threshold: float, persist_steps: int,
                 episode_gap: pd.Timedelta) -> pd.Series:
    """Time of every alarm event (first confirmation of each episode)."""
    above = scores[col].gt(threshold)                      # NaN counts as not above
    run = scores["run_id"]
    new_block = above.ne(above.shift(fill_value=False)) | run.ne(run.shift())
    position = above.groupby(new_block.cumsum()).cumcount() + 1
    times = scores.loc[above & (position >= persist_steps), "time"]
    if times.empty:
        return times
    gap = times.diff()
    return times[gap.isna() | (gap > episode_gap)].reset_index(drop=True)


def calibrate_threshold(scores: pd.DataFrame, col: str, val_mask: pd.Series, candidates,
                        budget: float, persist_steps: int, episode_gap: pd.Timedelta):
    """False alarms per week on validation for each candidate, and the chosen threshold."""
    val = scores[["time", "run_id"]].copy()
    val[col] = scores[col].where(val_mask)                 # only validation scores can alarm
    val_days = val.loc[val[col].notna(), "time"].dt.normalize().nunique()
    rows = []
    for thr in candidates:
        n = len(alarm_events(val, col, thr, persist_steps, episode_gap))
        rows.append({"threshold": float(thr), "false_alarms": n, "per_week": n / val_days * 7})
    table = pd.DataFrame(rows)
    ok = table.loc[table["per_week"] <= budget, "threshold"]
    chosen = float(ok.min()) if len(ok) else float(table["threshold"].max())
    return chosen, table, val_days


def in_intervals(times: pd.Series, intervals) -> pd.Series:
    """True where a time lies in any closed interval [lo, hi]."""
    mask = pd.Series(False, index=times.index)
    for lo, hi in intervals:
        mask |= (times >= lo) & (times <= hi)
    return mask


def near_failure_intervals(failures: pd.DataFrame, detect_before: pd.Timedelta):
    """Detection zone of each failure: from `detect_before` before the start to the end."""
    return [(f["start"] - detect_before, f["end"]) for _, f in failures.iterrows()]


def post_failure_intervals(failures: pd.DataFrame):
    """From the end of a failure to its maintenance (only where maintenance is after the end)."""
    return [(f["end"], f["maintenance"]) for _, f in failures.iterrows()
            if pd.notna(f["maintenance"]) and f["maintenance"] > f["end"]]


def coverage_before(scores: pd.DataFrame, col: str, failures: pd.DataFrame, test_start,
                    detect_before: pd.Timedelta, min_lead_h: float,
                    step_minutes: float = 1.0) -> pd.DataFrame:
    """How close to each reported start the scores reach, and whether a failure is evaluable."""
    t = scores["time"]
    has = scores[col].notna() & (t >= test_start)
    rows = []
    for _, f in failures.iterrows():
        last = t[has & (t < f["start"])].max()
        gap_h = (f["start"] - last).total_seconds() / 3600
        early = has & (t >= f["start"] - detect_before) & (t < f["start"] - pd.Timedelta(hours=min_lead_h))
        rows.append({"failure": int(f["failure_id"]),
                     "last score before start": last,
                     "data gap before start (h)": round(gap_h, 1),
                     "scored hours, 24 h to 2 h before": round(early.sum() * step_minutes / 60, 1),
                     "evaluable for early warning": gap_h <= min_lead_h})
    return pd.DataFrame(rows).set_index("failure")


def failure_outcomes(events: pd.Series, failures: pd.DataFrame, detect_before: pd.Timedelta,
                     min_lead_h: float, evaluable) -> pd.DataFrame:
    """First alarm, lead time and outcome (early warning / short warning / late / missed)."""
    out = []
    for _, f in failures.iterrows():
        hits = events[(events >= f["start"] - detect_before) & (events <= f["end"])]
        if hits.empty:
            first, lead, outcome = pd.NaT, np.nan, "missed"
        else:
            first = hits.iloc[0]
            lead = (f["start"] - first).total_seconds() / 3600
            outcome = ("early warning" if lead >= min_lead_h
                       else "short warning" if lead > 0 else "late")
        fid = int(f["failure_id"])
        out.append({"failure": fid, "first alarm": first, "lead time (h)": round(lead, 1),
                    "outcome": outcome, "evaluable": fid in evaluable})
    return pd.DataFrame(out).set_index("failure")


def merge_contiguous(rows: pd.DataFrame, max_gap: pd.Timedelta = pd.Timedelta(minutes=1),
                     id_col: str = "expert_id") -> pd.DataFrame:
    """Merge report rows that touch (e.g. one row per calendar day) into single incidents.

    Returns one row per incident with start, end, the merged ids (as text), the worst
    severity and the UCI failure number if any row maps to one.
    """
    rows = rows.sort_values("start").reset_index(drop=True)
    new = rows["start"] - rows["end"].shift() > max_gap
    new.iloc[0] = True
    rows["incident"] = new.cumsum()
    out = rows.groupby("incident").agg(
        start=("start", "min"), end=("end", "max"),
        rows=(id_col, lambda x: "+".join(f"#{i}" for i in x)),
        severity=("severity", lambda x: "high" if (x == "high").any() else x.iloc[0]),
        uci_failure=("uci_failure", lambda x: x.dropna().iloc[0] if x.notna().any() else pd.NA))
    out.index.name = "incident"
    return out


def incident_outcomes(events: pd.Series, incidents: pd.DataFrame, detect_before: pd.Timedelta,
                      min_lead_h: float, grace: pd.Timedelta = pd.Timedelta(0)) -> pd.DataFrame:
    """Outcome per incident, like failure_outcomes(), for incidents that can lie close together.

    The search window of an incident starts `detect_before` before its start, but never
    before the end of the previous incident, so one alarm cannot be credited to two
    incidents (e.g. an alarm during #4 counting as an early warning for #5 the same day).

    grace: an alarm up to `grace` after an incident's end still belongs to it (a late
    detection). Use the persistence time: an incident shorter than the persistence rule
    can only be confirmed after it has ended.
    """
    out, prev_end = [], pd.Timestamp.min
    for idx, inc in incidents.sort_values("start").iterrows():
        lo = max(inc["start"] - detect_before, prev_end)
        hits = events[(events > lo) & (events <= inc["end"] + grace)]
        if hits.empty:
            first, lead, outcome = pd.NaT, np.nan, "missed"
        else:
            first = hits.iloc[0]
            lead = (inc["start"] - first).total_seconds() / 3600
            outcome = ("early warning" if lead >= min_lead_h
                       else "short warning" if lead > 0 else "late")
        out.append({"incident": idx, "first alarm": first, "lead time (h)": round(lead, 1),
                    "outcome": outcome, "search from": lo})
        prev_end = inc["end"] + grace
    return pd.DataFrame(out).set_index("incident")


def false_alarm_rate(events: pd.Series, scores: pd.DataFrame, col: str, healthy: pd.Series):
    """Alarm events in healthy time, healthy days with scores, and false alarms per week."""
    healthy_times = scores.loc[healthy & scores[col].notna(), "time"]
    n = int(events.isin(healthy_times).sum())
    days = healthy_times.dt.normalize().nunique()
    return n, days, (n / days * 7 if days else np.nan)
