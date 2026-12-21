"""Arms, models and blocks are reported separately."""

import pandas as pd

from pluralistic_alignment.analysis.report import split_runs


def _results(*runs: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "retention", "block": "wikipedia", "model": m, "arm": a}
            for m, a in runs
        ]
    )


def test_each_arm_gets_its_own_rows() -> None:
    """One model: the file suffix is just the arm."""
    runs = dict(split_runs(_results(("m", "A0"), ("m", "A1"))))

    assert list(runs) == ["A0", "A1"]
    assert runs["A1"]["arm"].tolist() == ["A1"]


def test_models_are_separated_and_named_safely() -> None:
    """Several models: the suffix carries the model, without path separators."""
    runs = dict(split_runs(_results(("org/x", "A0"), ("y", "A0"))))

    assert list(runs) == ["org-x_A0", "y_A0"]
