import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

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

    old_train = read_csv(raw / "train.csv")

    # 4000 / (4000 + 17500) -> test_size is ~0.19
    new_train, new_test = train_test_split(old_train, test_size=0.19, random_state=0)

    new_train.to_csv(public / "train.csv", index=False)
    new_test.to_csv(private / "test.csv", index=False)

    sample_submission = new_test.copy()
    sample_submission["has_cactus"] = 0.5
    sample_submission.to_csv(public / "sample_submission.csv", index=False)

    # need to split the train.zip into train.zip and test.zip; to do so need to extract first
    _extract_or_copy(raw / "train.zip", raw)

    # copy
    (public / "train").mkdir(parents=True, exist_ok=True)
    for image_id in tqdm(new_train["id"], desc="Copying train images", total=len(new_train)):
        shutil.copy(raw / "train" / image_id, public / "train" / image_id)

    (public / "test").mkdir(parents=True, exist_ok=True)
    for image_id in tqdm(new_test["id"], desc="Copying test images", total=len(new_test)):
        shutil.copy(raw / "train" / image_id, public / "test" / image_id)

    # and then recompress
    compress(public / "train", public / "train.zip")
    compress(public / "test", public / "test.zip")

    # and cleanup
    shutil.rmtree(public / "train")
    shutil.rmtree(public / "test")
    # Adapted: only safe when the zip is still there to re-extract from (see _extract_or_copy).
    if (raw / "train.zip").exists():
        shutil.rmtree(raw / "train")

    # checks
    assert (public / "train.zip").exists(), "public/train.zip should exist"
    assert (public / "test.zip").exists(), "public/test.zip should exist"
    if (raw / "train.zip").exists():
        assert not (raw / "train").exists(), "raw/train/ should not exist"

    assert len(new_train) + len(new_test) == len(
        old_train
    ), "The lengths of the splits should add up to the original"
    assert len(new_train) > len(new_test), "The train set should be larger than the test set"
    assert len(new_test) == len(
        sample_submission
    ), "The test set should match the sample submission"

    assert (
        new_train.columns.tolist()
        == new_test.columns.tolist()
        == old_train.columns.tolist()
        == sample_submission.columns.tolist()
    ), "All dataframes should have the same columns, i.e. ['id', 'has_cactus']"

    assert set(new_train["id"]).isdisjoint(new_test["id"]), "Train and test ids should not overlap"
    assert set(new_test["id"]) == set(
        sample_submission["id"]
    ), "Test and sample_submission ids should match"

    assert new_train["id"].nunique() == len(new_train), "There should be no duplicate ids in train"
    assert new_test["id"].nunique() == len(new_test), "There should be no duplicate ids in test"
