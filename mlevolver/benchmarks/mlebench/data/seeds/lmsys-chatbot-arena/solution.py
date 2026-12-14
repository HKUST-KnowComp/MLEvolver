"""Chance-level seed for lmsys-chatbot-arena: the same outcome shares for every battle.

Ignores the prompt and both responses. Every battle gets the public training set's share of
model-A wins, model-B wins and ties; its log loss is the entropy of the outcomes, the chance
level. Ids and columns come from sample_submission.csv.
"""

from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/lmsys-chatbot-arena/public")
OUTCOMES = ["winner_model_a", "winner_model_b", "winner_tie"]


def main() -> None:
    shares = pd.read_csv(PUBLIC / "train.csv", usecols=OUTCOMES)[OUTCOMES].mean()
    shares = shares / shares.sum()
    submission = pd.read_csv(PUBLIC / "sample_submission.csv")
    for name in OUTCOMES:
        submission[name] = float(shares[name])
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {dict(shares.round(4))} for all {len(submission)} battles")


if __name__ == "__main__":
    main()
