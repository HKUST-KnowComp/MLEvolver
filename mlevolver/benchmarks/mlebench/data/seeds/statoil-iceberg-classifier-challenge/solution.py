"""Chance-level seed for statoil-iceberg-classifier-challenge: one probability for every image.

Ignores the radar bands and the incidence angle. Every image gets the share of icebergs in
the public training set; its log loss is the entropy of the iceberg share, the chance level.
The data ships only as .7z archives, which are unpacked into a temporary directory (never
into the read-only public folder); ids come from the sample submission inside them.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import py7zr

PUBLIC = Path("../data/competitions/statoil-iceberg-classifier-challenge/public")


def unpack(archive: str, into: Path) -> None:
    with py7zr.SevenZipFile(PUBLIC / archive, mode="r") as z:
        z.extractall(path=into)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        unpack("train.json.7z", tmp_dir)
        unpack("sample_submission.csv.7z", tmp_dir)
        train = json.loads(next(tmp_dir.rglob("train.json")).read_text())
        submission = pd.read_csv(next(tmp_dir.rglob("sample_submission.csv")))
    iceberg_share = sum(int(r["is_iceberg"]) for r in train) / len(train)
    submission["is_iceberg"] = iceberg_share
    submission.to_csv("submission.csv", index=False)
    print(f"predicted {iceberg_share:.6f} for all {len(submission)} images")


if __name__ == "__main__":
    main()
