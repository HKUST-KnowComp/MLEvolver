"""Chance-level seed for us-patent-phrase-to-phrase-matching: scores unrelated to the phrases.

Ignores the anchor, target and context. A constant score would leave the Pearson correlation
undefined (the grader then records no score), so every pair gets the public training mean plus
a tiny seeded random offset: values that carry no information, so the correlation is about 0,
the chance level (within about +-0.03 for a test set this size). Ids come from
sample_submission.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PUBLIC = Path("../data/competitions/us-patent-phrase-to-phrase-matching/public")


def main() -> None:
    mean_score = float(pd.read_csv(PUBLIC / "train.csv", usecols=["score"])["score"].mean())
    submission = pd.read_csv(PUBLIC / "sample_submission.csv")
    noise = np.random.default_rng(0).uniform(-0.001, 0.001, size=len(submission))
    submission["score"] = mean_score + noise
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {mean_score:.4f} +- 0.001 (seeded noise) for all {len(submission)} pairs")


if __name__ == "__main__":
    main()
