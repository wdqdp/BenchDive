import json

import pytest

from mybench.metrics import reports, summarize
from mybench.protocol import schedule


def outcomes(task, passes, seed=0):
    return [{"seed": seed, "case": s.case.key, "success": passes(s.case)}
            for s in schedule(task, seed)]


def test_fixed_orientation_can_pass_four_singles_but_no_matched_pairs():
    metrics = summarize(outcomes("eval", lambda c: not c.turn))
    assert metrics["eval"] == {"passed": 6, "total": 10}
    assert metrics["eval_center"] == {"passed": 2, "total": 2}
    assert metrics["eval_offset"] == {"passed": 4, "total": 8}
    assert metrics["eval_both_goals"] == {"passed": 0, "total": 4}
    assert metrics["eval_drop_all_four"] == {"passed": 0, "total": 1}
    for name in ("eval_both_supports", "eval_both_offsets"):
        assert metrics[name] == {"passed": 0, "total": 2}
    assert metrics["eval_all_four"] == {"passed": 0, "total": 1}


def test_interventions_and_center_exclusion():
    # A command conditioned on the offset alone can succeed on both
    # off-centre loads for one shelf, but fails on the opposite shelf.
    metrics = summarize(outcomes("eval", lambda c: c.side == 1 or c.com == 0))
    assert metrics["eval_both_supports"]["passed"] == 0
    assert metrics["eval_both_offsets"]["passed"] == 1
    complete = summarize(outcomes("all", lambda c: True))
    assert complete["B_both_goals"] == {"passed": 4, "total": 4}
    assert complete["eval_all_four"] == {"passed": 1, "total": 1}
    assert complete["B_stable"] == {"passed": 6, "total": 6}
    assert complete["B_drop"] == {"passed": 4, "total": 4}
    assert complete["eval_both_goals"] == {"passed": 4, "total": 4}
    assert complete["overall"] == {"passed": 23, "total": 23}


def test_different_layouts_are_never_paired():
    rows = outcomes("eval", lambda c: True)
    other = outcomes("eval", lambda c: True, 1)
    assert "eval_both_supports" not in summarize(rows[:1]+other[1:2])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + rows)
    with pytest.raises(ValueError, match="Invalid"):
        summarize([{**rows[0], "success": "false"}])
    with pytest.raises(ValueError, match="No evaluation"):
        summarize([])


def test_offline_report_merge_is_order_independent(tmp_path):
    rows = outcomes("eval", lambda c: c.com != 0)
    paths = [tmp_path / f"part{i}.json" for i in range(2)]
    for i, path in enumerate(paths):
        path.write_text(json.dumps({"policy": "example", "results": rows[i::2]}))
    assert reports(paths)["metrics"] == summarize(rows)
    assert reports(paths[::-1]) == reports(paths)
    paths[0].write_text(json.dumps({"policy": "another", "results": rows[::2]}))
    with pytest.raises(ValueError, match="same policy"):
        reports(paths)
