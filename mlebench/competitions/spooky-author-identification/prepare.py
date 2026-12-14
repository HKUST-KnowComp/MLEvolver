import importlib.util
from pathlib import Path

from sklearn.model_selection import train_test_split

from mlebench.competitions.utils import df_to_one_hot
from mlebench.utils import extract, read_csv


def _load_classes() -> list[str]:
    classes_py = Path(__file__).with_name("classes.py")
    spec = importlib.util.spec_from_file_location("_spooky_classes", classes_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load classes from {classes_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = getattr(module, "CLASSES", None)
    if not isinstance(classes, list):
        raise ImportError(f"CLASSES not found in {classes_py}")
    return classes


def prepare(raw: Path, public: Path, private: Path):
    classes = _load_classes()
    target_col = "author"
    id_col = "id"

    # Support both zipped Kaggle bundles and already-extracted files.
    train_zip = raw / "train.zip"
    train_csv = raw / "train.csv"
    if train_zip.is_file():
        extract(train_zip, raw)
    elif not train_csv.is_file():
        raise FileNotFoundError(f"Missing train data: expected {train_zip} or {train_csv}")

    # Create train, test from train split
    old_train = read_csv(raw / "train.csv")
    new_train, new_test = train_test_split(old_train, test_size=0.1, random_state=0)
    new_test_without_labels = new_test.drop(columns=[target_col])

    # private test matches the format of sample submission
    one_hot_new_test = df_to_one_hot(
        new_test.drop(columns=["text"]),
        id_column=id_col,
        target_column=target_col,
        classes=classes,
    )
    # fill the sample submission with arbitrary values (matching kaggle.com)
    sample_submission = one_hot_new_test.copy()
    sample_submission["EAP"] = 0.403493538995863
    sample_submission["HPL"] = 0.287808366106543
    sample_submission["MWS"] = 0.308698094897594

    # save files
    new_train.to_csv(public / "train.csv", index=False)
    new_test_without_labels.to_csv(public / "test.csv", index=False)
    sample_submission.to_csv(public / "sample_submission.csv", index=False)
    one_hot_new_test.to_csv(private / "test.csv", index=False)
