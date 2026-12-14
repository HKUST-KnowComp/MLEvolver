"""Chance-level seed for tabular-playground-series-may-2022: one probability for every row.

Ignores all 31 features. Every row gets the share of positive targets in the public training
set; a constant ranks nothing, so the ROC AUC is 0.5, the chance level. Ids come from
sample_submission.csv.
"""

from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/tabular-playground-series-may-2022/public")


def main() -> None:
    positive_share = float(pd.read_csv(PUBLIC / "train.csv", usecols=["target"])["target"].mean())
    submission = pd.read_csv(PUBLIC / "sample_submission.csv")
    submission["target"] = positive_share
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {positive_share:.6f} for all {len(submission)} rows")


if __name__ == "__main__":
    main()
