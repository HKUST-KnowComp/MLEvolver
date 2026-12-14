"""Chance-level seed for mlsp-2013-birds: one probability for every (recording, species) pair.

Ignores the audio and every feature file. Every pair gets the share of positive
(recording, species) labels in the public training records -- ONE global constant, not a
per-species rate, because a per-species prior would already rank pairs and beat chance. A
constant ranks nothing, so the ROC AUC is 0.5, the chance level. Ids come from
sample_submission.csv (Id = rec_id * 100 + species).
"""

from pathlib import Path

import pandas as pd

PUBLIC = Path("../data/competitions/mlsp-2013-birds/public")
N_SPECIES = 19


def training_positive_rate() -> float:
    n_records, n_labels = 0, 0
    lines = (PUBLIC / "essential_data" / "rec_labels_test_hidden.txt").read_text().splitlines()
    for line in lines[1:]:  # header: rec_id,[labels]
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2 or fields[1] == "?":  # "?" marks a test recording
            continue
        n_records += 1
        n_labels += sum(1 for f in fields[1:] if f)
    return n_labels / (n_records * N_SPECIES)


def main() -> None:
    rate = training_positive_rate()
    submission = pd.read_csv(PUBLIC / "sample_submission.csv")
    submission["Probability"] = rate
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {rate:.6f} for all {len(submission)} (recording, species) pairs")


if __name__ == "__main__":
    main()
