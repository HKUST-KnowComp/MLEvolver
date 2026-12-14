"""Chance-level seed for random-acts-of-pizza: one probability for every request.

Ignores the request text and the requester statistics. Every request gets the share of
successful requests in the public training set; a constant ranks nothing, so the ROC AUC is
0.5, the chance level. Ids come from sampleSubmission.csv.
"""

import json
from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/random-acts-of-pizza/public")


def main() -> None:
    train = json.loads((PUBLIC / "train.json").read_text())
    success_share = sum(bool(r["requester_received_pizza"]) for r in train) / len(train)
    submission = pd.read_csv(PUBLIC / "sampleSubmission.csv")
    submission["requester_received_pizza"] = success_share
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {success_share:.6f} for all {len(submission)} requests")


if __name__ == "__main__":
    main()
