"""Reported failure windows and unreported abnormal days of the MetroPT-3 dataset.

Single source for the ground truth used in every notebook: import from here
instead of typing the dates again.

Author: Juliana (Data Engineer)

Source: failure reports in the UCI dataset description ("Data Description_Metro.pdf").
All four failures are air leaks with severity "high stress". The PDF numbers two
rows "#1"; here they are numbered 1 to 4.
"""

import pandas as pd

# Reported failure windows, one row per failure.
# maintenance: time of the maintenance intervention as printed in the report.
#   F1: not reported (NaT).
#   F2: printed as 2020-04-30 12:00, which is BEFORE the failure. Kept as printed;
#       to be checked against Davari et al. (2021) / Veloso et al. (2022).
FAILURES = pd.DataFrame({
    "failure_id": [1, 2, 3, 4],
    "start": pd.to_datetime(["2020-04-18 00:00", "2020-05-29 23:30",
                             "2020-06-05 10:00", "2020-07-15 14:30"]),
    "end": pd.to_datetime(["2020-04-18 23:59", "2020-05-30 06:00",
                           "2020-06-07 14:30", "2020-07-15 19:00"]),
    "maintenance": pd.to_datetime([None, "2020-04-30 12:00",
                                   "2020-06-08 16:00", "2020-07-16 00:00"]),
    "failure_type": ["Air leak"] * 4,
    "severity": ["High stress"] * 4,
})

# Days with abnormal sensor behaviour but no failure report
# (found in the daily operating profile, EDA notebook section 3.5.7).
# Note: 2020-04-12, 2020-05-13 and 2020-05-20 ARE incidents in EXPERT_INCIDENTS below
# (Davari et al. 2021); only the March days and 2020-05-10 remain without any report.
UNREPORTED_DAYS = pd.to_datetime([
    "2020-03-12", "2020-03-27", "2020-03-28", "2020-03-29",
    "2020-04-12", "2020-05-10", "2020-05-13", "2020-05-20",
])

# SECONDARY ground truth, for sensitivity analysis only (the primary ground truth is FAILURES).
# Source: Davari, Veloso, Ribeiro, Pereira & Gama (2021), "Predictive maintenance based on
# anomaly detection using deep learning for air production unit in the railway industry",
# IEEE DSAA, doi:10.1109/DSAA53316.2021.9564181, Table II: "APU failures reported by the
# expert from April to July 2020". Same research group as the UCI dataset.
# - The four UCI failures are included, split at midnight: F1 = #2, F2 = #12 + #13,
#   F3 = #16 + #17 + #18, F4 = #20 (severity "medium" here, "high stress" on UCI).
# - The table gives no failure type and no maintenance time, and starts in April 2020,
#   so it says nothing about March.
# Rows that touch at midnight (end 23:59, next start 00:00) are one incident: see
# alerting.merge_contiguous().
EXPERT_INCIDENTS = pd.DataFrame({
    "expert_id": list(range(1, 22)),
    "start": pd.to_datetime([
        "2020-04-12 11:50", "2020-04-18 00:00", "2020-04-19 00:00", "2020-04-29 03:20",
        "2020-04-29 22:00", "2020-05-13 14:00", "2020-05-18 05:00", "2020-05-19 10:10",
        "2020-05-19 22:10", "2020-05-20 00:00", "2020-05-23 09:50", "2020-05-29 23:30",
        "2020-05-30 00:00", "2020-06-01 15:00", "2020-06-03 10:00", "2020-06-05 10:00",
        "2020-06-06 00:00", "2020-06-07 00:00", "2020-07-08 17:30", "2020-07-15 14:30",
        "2020-07-17 04:30"]),
    "end": pd.to_datetime([
        "2020-04-12 23:30", "2020-04-18 23:59", "2020-04-19 01:30", "2020-04-29 04:00",
        "2020-04-29 22:20", "2020-05-13 23:59", "2020-05-18 05:30", "2020-05-19 11:00",
        "2020-05-19 23:59", "2020-05-20 20:00", "2020-05-23 10:10", "2020-05-29 23:59",
        "2020-05-30 06:00", "2020-06-01 15:40", "2020-06-03 11:00", "2020-06-05 23:59",
        "2020-06-06 23:59", "2020-06-07 14:30", "2020-07-08 19:00", "2020-07-15 19:00",
        "2020-07-17 05:30"]),
    "severity": ["high"] * 19 + ["medium", "high"],
    "uci_failure": [pd.NA, 1, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA,
                    2, 2, pd.NA, pd.NA, 3, 3, 3, pd.NA, 4, pd.NA],
})
EXPERT_INCIDENTS["uci_failure"] = EXPERT_INCIDENTS["uci_failure"].astype("Int64")
