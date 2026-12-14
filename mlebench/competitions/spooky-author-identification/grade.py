import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from mlebench.competitions.utils import one_hot_dfs_to_log_loss_inputs
from mlebench.grade_helpers import InvalidSubmissionError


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

tolerance = 1e-6


def prepare_for_metric(submission: pd.DataFrame, answers: pd.DataFrame) -> dict:
    classes = _load_classes()
    id_col = "id"

    if submission.shape != (len(answers), len(classes) + 1):
        raise InvalidSubmissionError(
            f"Submission shape {submission.shape} does not match answers shape {answers.shape}."
        )

    # assert that each row in submission sums to one, accounting for floating point errors
    if not np.all(np.isclose(submission.iloc[:, 1:].sum(axis=1), 1, atol=tolerance)):
        raise InvalidSubmissionError("Each row in submission should sum to one, as probabilities.")
    if not ((submission.iloc[:, 1:] >= 0) & (submission.iloc[:, 1:] <= 1)).all().all():
        raise InvalidSubmissionError(
            "All probabilities in submission DataFrame must be between 0 and 1."
        )

    log_loss_inputs = one_hot_dfs_to_log_loss_inputs(
        submission, answers, id_column=id_col, apply_softmax=False
    )

    return log_loss_inputs


def grade(submission: pd.DataFrame, answers: pd.DataFrame) -> float:
    log_loss_inputs = prepare_for_metric(submission, answers)
    return log_loss(**log_loss_inputs)
