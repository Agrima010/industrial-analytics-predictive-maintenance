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
UNREPORTED_DAYS = pd.to_datetime([
    "2020-03-12", "2020-03-27", "2020-03-28", "2020-03-29",
    "2020-04-12", "2020-05-10", "2020-05-13", "2020-05-20",
])
