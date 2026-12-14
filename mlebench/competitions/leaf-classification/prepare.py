import shutil
import importlib.util
from pathlib import Path

from sklearn.model_selection import train_test_split

from mlebench.competitions.utils import df_to_one_hot
from mlebench.utils import extract, read_csv

def _load_classes() -> list[str]:
    classes_py = Path(__file__).with_name("classes.py")
    spec = importlib.util.spec_from_file_location("_leaf_classes", classes_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load classes module from {classes_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    classes = getattr(mod, "CLASSES", None)
    if not isinstance(classes, list):
        raise ImportError("CLASSES not found in leaf-classification/classes.py")
    return classes


CLASSES = _load_classes()


def prepare(raw: Path, public: Path, private: Path):
    """
    Splits the data in raw into public and private datasets with appropriate test/train splits.
    """
    # Support both zipped Kaggle downloads and already-extracted files.
    train_zip = raw / "train.csv.zip"
    images_zip = raw / "images.zip"
    train_csv = raw / "train.csv"
    images_dir = raw / "images"

    if train_zip.is_file():
        extract(train_zip, raw)
    elif not train_csv.is_file():
        raise FileNotFoundError(
            f"Missing train data: expected {train_zip} or {train_csv}"
        )

    if images_zip.is_file():
        extract(images_zip, raw)
    elif not images_dir.is_dir():
        raise FileNotFoundError(
            f"Missing images data: expected {images_zip} or {images_dir}"
        )

    # Create train, test from train split
    old_train = read_csv(raw / "train.csv")
    new_train, new_test = train_test_split(old_train, test_size=0.1, random_state=0)
    new_test_without_labels = new_test.drop(columns=["species"])

    # match the format of the sample submission
    new_test = new_test[["id", "species"]]
    new_test = df_to_one_hot(new_test, "id", "species", classes=CLASSES)

    (public / "images").mkdir(exist_ok=True)
    (private / "images").mkdir(exist_ok=True)

    for file_id in new_train["id"]:
        shutil.copyfile(
            src=raw / "images" / f"{file_id}.jpg",
            dst=public / "images" / f"{file_id}.jpg",
        )

    for file_id in new_test_without_labels["id"]:
        shutil.copyfile(
            src=raw / "images" / f"{file_id}.jpg",
            dst=public / "images" / f"{file_id}.jpg",
        )

    # Check integrity of the files copied
    assert len(new_test_without_labels) == len(
        new_test
    ), "Public and Private tests should have equal length"
    assert len(list(public.glob("images/*.jpg"))) == len(new_train) + len(
        new_test_without_labels
    ), "Public images should have the same number of images as the sum of train and test"

    # Create a sample submission file
    submission_df = new_test.copy()
    submission_df[CLASSES] = 1 / len(CLASSES)

    # Copy over files
    new_train.to_csv(public / "train.csv", index=False)
    new_test.to_csv(private / "test.csv", index=False)
    new_test_without_labels.to_csv(public / "test.csv", index=False)
    submission_df.to_csv(public / "sample_submission.csv", index=False)
