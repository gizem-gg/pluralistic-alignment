"""Paired A1 - A0 retention differences."""

import pandas as pd
import pytest

from pluralistic_alignment.analysis.stats import paired_arm_differences


def test_differences_are_paired_by_item_and_split_by_model() -> None:
    """Model m improves, model n gets worse, an unpaired item is ignored."""
    values = {"m": {"i1": (0.2, 0.6), "i2": (0.5, 0.7)}, "n": {"i1": (0.9, 0.4)}}
    rows = [
        {"block": "w", "model": m, "variety": "AAE", "item_id": i, "t": 1,
         "arm": arm, "retention": value}
        for m, items in values.items()
        for i, pair in items.items()
        for arm, value in zip(("A0", "A1"), pair, strict=True)
    ]
    rows.append({**rows[0], "item_id": "unpaired"})

    out = paired_arm_differences(pd.DataFrame(rows))
    pooled = out[out["variety"] == "all"].set_index("model")

    assert pooled.loc["m", "n_items"] == len(values["m"])
    assert pooled.loc["m", "mean_diff"] == pytest.approx(0.3)
    assert pooled.loc["n", "mean_diff"] == pytest.approx(-0.5)
    assert pooled.loc["m", "sign_test_p"] == pytest.approx(0.5)
