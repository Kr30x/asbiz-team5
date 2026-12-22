import json

import pytest

from .compare import run_suite, write_suite
from .replay import audit, check_votes
from .scenarios import CASES, SUITES


def test_recompute_and_reject_wrong_totals(tmp_path):
    for suite, cases in SUITES.items():
        write_suite(tmp_path / suite, cases, run_suite(cases), "fakellm")
    report = audit(tmp_path)
    assert report["stress"]["unanimous"] == 10
    assert report["original"]["individual_replay"]["risk"]["successes"] == 8
    path = tmp_path / "stress/comparison.json"
    changed = json.loads(path.read_text())
    changed["modes"]["consortium"]["successes"] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Сводка"):
        audit(tmp_path)


def test_one_dissenting_vote_and_wrong_majority():
    rows = run_suite(CASES)["consortium"]
    match = next(r for r in rows if r["scenario_id"] == "two_signals")
    match["handoffs"][0]["payload"]["event_id"] = "D8"
    report = check_votes(CASES, rows)
    assert report["split"] == 1
    assert report["individual_replay"]["evidence"]["successes"] == 5
    match["handoffs"][1]["payload"]["event_id"] = "D8"
    with pytest.raises(ValueError, match="большинству"):
        check_votes(CASES, rows)
