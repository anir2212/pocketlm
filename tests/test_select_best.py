"""Adapter selection uses validation loss only and refuses unusable runs."""

import json

import pytest

from train.select_best import select


def _run(root, name, metrics):
    run = root / name
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps(metrics))
    return run


def test_selects_lowest_validation_loss(tmp_path):
    runs = [_run(tmp_path, "r8", {"eval_loss": 0.41}), _run(tmp_path, "r16", {"eval_loss": 0.37})]
    output = tmp_path / "out" / "best.txt"
    assert select(runs, output) == runs[1] / "adapter"
    assert output.read_text() == f"{runs[1] / 'adapter'}\n"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "NaN"])
def test_refuses_non_finite_validation_loss(tmp_path, bad):
    # A diverged run listed first must not be chosen because NaN never compares lower.
    runs = [_run(tmp_path, "diverged", {"eval_loss": bad}),
            _run(tmp_path, "ok", {"eval_loss": 0.4})]
    output = tmp_path / "best.txt"
    with pytest.raises(ValueError, match="non-finite"):
        select(runs, output)
    assert not output.exists()


def test_refuses_missing_loss_and_empty_candidates(tmp_path):
    with pytest.raises(ValueError, match="missing evaluation loss"):
        select([_run(tmp_path, "r", {"train_loss": 0.3})], tmp_path / "best.txt")
    with pytest.raises(ValueError, match="no candidate runs"):
        select([], tmp_path / "best.txt")
