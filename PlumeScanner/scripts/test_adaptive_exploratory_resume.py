"""Regression checks for the Windows exploratory queue and paired estimates."""

from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pytest

from adaptive_exploratory_analysis import paired_ratio


def test_paired_ratio_resamples_worlds_with_shared_indices():
    fixed = np.array([1.0, 4.0, 7.0])
    adaptive = np.array([2.0, 3.0, 5.0])
    draws = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    expected_interval = np.quantile(adaptive / fixed, [0.025, 0.975])
    assert paired_ratio(fixed, adaptive, draws, .95) == pytest.approx(
        (adaptive.sum() / fixed.sum(), *expected_interval)
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows worker locks")
def test_queue_skips_published_cases_and_reclaims_an_unfinished_world(tmp_path: Path):
    elastic = import_module("run-adaptive-exploratory-elastic")
    one = elastic.base.world("r400", "drift", 0, 60.0, ("P0", "P3"), category="E3")
    two = elastic.base.world("r400", "drift", 1, 60.0, ("P0", "P3"), category="E3")
    (tmp_path / "cases").mkdir()
    first = elastic.case_paths(tmp_path, one)
    first[0].write_text("completed P0", encoding="utf-8")
    worker = elastic.claims(tmp_path, [one, two], lambda: None)
    assert next(worker) == one
    worker.close()
    replacement = elastic.claims(tmp_path, [one, two], lambda: None)
    assert next(replacement) == one
    assert first[0].read_text(encoding="utf-8") == "completed P0"
    first[1].write_text("completed P3", encoding="utf-8")
    assert next(replacement) == two
    for path in elastic.case_paths(tmp_path, two):
        path.write_text("completed arm", encoding="utf-8")
    with pytest.raises(StopIteration):
        next(replacement)
