"""Minimal grading helpers (upstream MLE-Bench compatibility)."""


class InvalidSubmissionError(Exception):
    """Raised when a submission fails validation before scoring."""
