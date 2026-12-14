import shutil
import importlib.util
from pathlib import Path

from mlebench.utils import extract, read_csv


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



def _load_classes() -> list[str]:
    """Adapted for this repo: recipes load by file path, so the upstream relative import
    (from .classes import CLASSES) has no package to resolve against."""
    path = Path(__file__).with_name("classes.py")
    spec = importlib.util.spec_from_file_location("_jigsaw_toxic_comment_classification_challenge_classes", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load classes from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, "CLASSES")


CLASSES = _load_classes()



def prepare(raw: Path, public: Path, private: Path):
    # extract only what is needed
    _extract_or_copy(raw / "train.csv.zip", raw)
    _extract_or_copy(raw / "test.csv.zip", raw)
    _extract_or_copy(raw / "test_labels.csv.zip", raw)
    _extract_or_copy(raw / "sample_submission.csv.zip", raw)

    # the test set is provided, so we dont have to split the train set nor form the sample submission
    train_with_labels = read_csv(raw / "train.csv")
    test_without_labels = read_csv(raw / "test.csv")
    answers = read_csv(raw / "test_labels.csv")
    sample_submission = read_csv(raw / "sample_submission.csv")
    sample_submission[CLASSES] = 0.5

    # save to public
    train_with_labels.to_csv(public / "train.csv", index=False)
    test_without_labels.to_csv(public / "test.csv", index=False)
    sample_submission.to_csv(public / "sample_submission.csv", index=False)

    # save to private
    answers.to_csv(private / "test.csv", index=False)

    assert len(answers) == len(
        sample_submission
    ), "Private test set and sample submission should be of the same length"

    assert sorted(answers["id"]) == sorted(
        test_without_labels["id"]
    ), "Private and Public test IDs should match"
    assert sorted(sample_submission["id"]) == sorted(
        test_without_labels["id"]
    ), "Public test and sample submission IDs should match"
    assert (
        len(set(train_with_labels["id"]) & set(test_without_labels["id"])) == 0
    ), "Train and test IDs should not overlap"
