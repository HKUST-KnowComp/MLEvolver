import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from mlebench.utils import compress, extract, read_csv


def _extract_or_copy(zip_path, dest) -> None:
    """Adapted for this repo: its downloader already unpacks archives into raw/.

    Upstream mle-bench's prepare expects the original zip. When the zip is present this is
    exactly upstream's extract(); when it has already been unpacked it uses that copy instead,
    COPYING (never moving) into dest so raw/ stays intact and prepare can be re-run.
    """
    zip_path, dest = Path(zip_path), Path(dest)
    if zip_path.exists():
        extract(zip_path, dest)
        return
    src = zip_path.with_suffix("")  # raw/train.zip -> raw/train ; raw/x.csv.zip -> raw/x.csv
    if not src.exists():
        raise FileNotFoundError(f"neither {zip_path} nor its unpacked form {src} exists")
    target = dest / src.name
    if target.resolve() == src.resolve():
        return  # already unpacked in place
    if src.is_dir():
        shutil.copytree(src, target, dirs_exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)



def prepare(raw: Path, public: Path, private: Path):
    _extract_or_copy(raw / "train.zip", raw)
    _extract_or_copy(raw / "test.zip", raw)

    all_train_images = sorted(list((raw / "train").glob("*.jpg")))
    # Original test ratio has Train set - 25,000 samples; Test set - 12,500 samples (33% ratio)
    # We use 0.1 ratio to avoid removing too many samples from train
    train_images, test_images = train_test_split(all_train_images, test_size=0.1, random_state=0)

    # Copy over train images. Rename cat files to cat.0.jpg, cat.1.jpg, etc.
    # Rename dog files to dog.0.jpg, dog.1.jpg, etc.
    cat_ctr = 0
    dog_ctr = 0
    (public / "train").mkdir(exist_ok=True)
    for img in tqdm(train_images):
        if "cat" in img.name:
            shutil.copy(img, public / "train" / f"cat.{cat_ctr}.jpg")
            cat_ctr += 1
        else:
            shutil.copy(img, public / "train" / f"dog.{dog_ctr}.jpg")
            dog_ctr += 1
    assert cat_ctr + dog_ctr == len(
        train_images
    ), f"Expected {len(train_images)} train images but got {cat_ctr + dog_ctr} images."

    # Copy over test images. Rename files to 1.jpg, 2.jpg, etc.
    (public / "test").mkdir(exist_ok=True)
    for i, img in enumerate(tqdm(test_images), start=1):
        shutil.copy(img, public / "test" / f"{i}.jpg")
    assert i == len(test_images), f"Expected {len(test_images)} test images but got {i} images."

    # Compress train and test images, then remove the raw images
    compress(public / "train", public / "train.zip", exist_ok=True)
    compress(public / "test", public / "test.zip", exist_ok=True)
    # Adapted: only safe when the zip is still there to re-extract from (see _extract_or_copy).
    if (raw / "train.zip").exists():
        shutil.rmtree(raw / "train")
    # Adapted: only safe when the zip is still there to re-extract from (see _extract_or_copy).
    if (raw / "test.zip").exists():
        shutil.rmtree(raw / "test")

    # Make answers
    answers = pd.DataFrame(
        {
            "id": [i for i in range(1, len(test_images) + 1)],
            "label": [int("dog" in img.name) for img in test_images],
        }
    )
    answers.to_csv(private / "answers.csv", index=False)
    assert len(answers) == len(
        test_images
    ), f"Expected {len(test_images)} answers but got {len(answers)} answers."

    # Make sample submission
    sample_submission = pd.DataFrame(
        {
            "id": [i for i in range(1, len(test_images) + 1)],
            "label": [0.5 for _ in range(1, len(test_images) + 1)],
        }
    )
    sample_submission.to_csv(public / "sample_submission.csv", index=False)
    assert len(sample_submission) == len(
        test_images
    ), f"Expected {len(test_images)} sample submission rows but got {len(sample_submission)} rows."
