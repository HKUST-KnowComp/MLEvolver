"""Chance-level seed for detecting-insults-in-social-commentary: one probability for every comment.

Ignores the comment text. Every comment gets the share of insults in the public training
set; a constant ranks nothing, so the ROC AUC is 0.5, the chance level. Rows and columns
come from sample_submission_null.csv.
"""

from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/detecting-insults-in-social-commentary/public")


def main() -> None:
    insult_share = float(pd.read_csv(PUBLIC / "train.csv", usecols=["Insult"])["Insult"].mean())
    submission = pd.read_csv(PUBLIC / "sample_submission_null.csv")
    submission["Insult"] = insult_share
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {insult_share:.6f} for all {len(submission)} comments")


if __name__ == "__main__":
    main()
