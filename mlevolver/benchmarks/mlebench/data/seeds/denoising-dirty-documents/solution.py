"""Chance-level seed for denoising-dirty-documents: one brightness for every pixel.

Ignores the dirty test images entirely. The constant is the mean pixel value of the public
cleaned training pages, which is the best any input-blind prediction can do under RMSE, so
the submission scores at the competition's chance level (about 0.265; the all-white sample
submission scores 0.286). Pixel ids and order come from sampleSubmission.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PUBLIC = Path("../data/competitions/denoising-dirty-documents/public")


def mean_clean_pixel() -> float:
    total, count = 0.0, 0
    for path in sorted((PUBLIC / "train_cleaned").glob("*.png")):
        pixels = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0
        total += float(pixels.sum())
        count += pixels.size
    return total / count


def main() -> None:
    constant = mean_clean_pixel()
    submission = pd.read_csv(PUBLIC / "sampleSubmission.csv")
    submission["value"] = constant
    submission.to_csv("submission.csv", index=False, float_format="%.6f")
    print(f"predicted {constant:.6f} for all {len(submission)} pixels")


if __name__ == "__main__":
    main()
