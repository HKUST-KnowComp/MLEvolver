"""Chance-level seed for the-icml-2013-whale-challenge-right-whale-redux: one probability per clip.

Ignores the audio. Every test clip gets the share of whale calls among the training clips,
read from the training file names inside train2.zip ("..._1.aif" = right whale call) without
unpacking any audio; a constant ranks nothing, so the ROC AUC is 0.5, the chance level. Clip
names come from sampleSubmission.csv.
"""

import zipfile
from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/the-icml-2013-whale-challenge-right-whale-redux/public")


def main() -> None:
    with zipfile.ZipFile(PUBLIC / "train2.zip") as z:
        clips = [n for n in z.namelist() if n.endswith(".aif")]
    whale_share = sum(n.endswith("_1.aif") for n in clips) / len(clips)
    submission = pd.read_csv(PUBLIC / "sampleSubmission.csv")
    submission["probability"] = whale_share
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {whale_share:.6f} for all {len(submission)} clips")


if __name__ == "__main__":
    main()
