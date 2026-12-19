"""Matched physical outcomes for the shelf task, grouped within a layout seed."""
import json
from collections import defaultdict
from pathlib import Path

from .protocol import DATA_VERSION, SIDES, TASKS, Case, cases


def summarize(results):
    """Count complete pairs only. A pair passes if both physical trials pass."""
    lookup = {case.key: case for task in TASKS for case in cases(task)}
    groups = defaultdict(dict)
    counts = {}

    def tally(name, success):
        entry = counts.setdefault(name, {"passed": 0, "total": 0})
        entry["passed"] += int(success)
        entry["total"] += 1

    for row in results:
        seed, key, ok = row["seed"], row["case"], row["success"]
        if key not in lookup or type(seed) is not int or seed < 0 or type(ok) is not bool:
            raise ValueError("Invalid evaluation row")
        case = lookup[key]
        if case in groups[seed]:
            raise ValueError(f"Duplicate result for seed {seed} and {key}")
        groups[seed][case] = ok
        tally("overall", ok)
        tally(case.task, ok)
        if case.task == "eval":
            tally("eval_offset" if case.com else "eval_center", ok)
            tally("eval_drop" if case.drop else "eval_stable", ok)
        elif case.task == "B":
            tally("B_drop" if case.drop else "B_stable", ok)

    if not groups:
        raise ValueError("No evaluation results")
    for trials in groups.values():
        def matched(name, required):
            if all(c in trials for c in required):
                tally(name, all(trials[c] for c in required))

        for com in (-1, 1):
            matched("eval_both_supports", [Case("eval", com, s) for s in SIDES])
            if DATA_VERSION == 3:
                matched("eval_drop_both_supports", [Case("eval", com, s, True) for s in SIDES])
            for side in SIDES:
                matched("B_both_goals", [Case("B", com, side, d) for d in (False, True)])
                if DATA_VERSION == 3:
                    matched("eval_both_goals", [Case("eval", com, side, d) for d in (False, True)])
        for side in SIDES:
            matched("eval_both_offsets", [Case("eval", c, side) for c in (-1, 1)])
            if DATA_VERSION == 3:
                matched("eval_drop_both_offsets", [Case("eval", c, side, True) for c in (-1, 1)])
        matched("eval_all_four", [c for c in cases("eval") if c.com and not c.drop])
        if DATA_VERSION == 3:
            matched("eval_drop_all_four", [c for c in cases("eval") if c.drop])
    return counts


def reports(paths):
    """Combine disjoint report shards before counting cross-shard pairs."""
    data = [json.loads(Path(path).read_text()) for path in paths]
    if len({report["policy"] for report in data}) != 1:
        raise ValueError("All reports must belong to the same policy")
    results = [row for report in data for row in report["results"]]
    return {"policy": data[0]["policy"], "metrics": summarize(results)}
