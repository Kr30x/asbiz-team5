import json

import pytest

from framework import FakeLLM
from my_project.env import ProjectEnv
from my_project.tools import build_registry

from .agents import Consortium
from .compare import compare, run_suite, write_suite
from .scenarios import CASES, SCENARIOS


def vote(key):
    return json.dumps({"event_id": key})


def run(case, script, **kwargs):
    llm = FakeLLM(script)
    result = Consortium(**kwargs).run_episode(ProjectEnv(), build_registry(), llm, case)
    return result, llm


def test_minority_cannot_spend_and_votes_are_private():
    result, llm = run(CASES[2], [vote("C2"), vote("D8"), vote("D8")])
    assert result.success and result.mode == "consortium" and result.calls == 3
    assert len({c["messages"][0]["content"] for c in llm.calls}) == 3
    assert len({c["messages"][1]["content"] for c in llm.calls}) == 1
    assert all(len(c["messages"]) == 2 and not c["tools"] for c in llm.calls)
    assert [m["payload"]["event_id"] for m in result.handoffs] == ["C2", "D8", "D8"]
    assert [s["tool"] for s in result.steps] == [
        "get_reports",
        "verify_report",
        "get_plan",
        "place_order",
        "commit_day",
    ]
    assert list(result.final_state["verified"]) == ["D8"]
    assert result.final_state["orders"][0]["qty"] == 20
    assert result.final_state["audits_remaining"] == 0


@pytest.mark.parametrize(
    "script,reason",
    [
        ([vote("R7"), vote("M4"), vote("K8")], "no_majority"),
        ([vote("R7"), vote("R7"), vote("X9")], "invalid_vote"),
        (['{"event_id":"R7","qty":100}'], "invalid_vote"),
        (["STOP"], "invalid_vote"),
        ([{"tool": "place_order", "args": {"qty": 50, "supplier_id": "S3"}}], "limit_steps"),
    ],
)
def test_fail_closed_before_spending(script, reason):
    r, _ = run(CASES[0], script)
    assert r.fallback_triggered and reason in r.fallback_reason
    assert not r.success and not r.final_state["orders"]
    assert r.final_state["status"] == "manual_review"
    assert r.initial_state["cash"] == r.final_state["cash"]
    assert not r.final_state["verified"] and not r.invariant_violations


def test_empty_plan_and_refused_close():
    empty, _ = run(SCENARIOS[2], [vote("R2")] * 3)
    assert empty.success and not empty.final_state["orders"]
    refused, _ = run(
        SCENARIOS[0],
        [vote("R2")] * 3,
        approve=lambda tool, args, ctx: (tool.name != "commit_day", "stop"),
    )
    assert refused.fallback_triggered and refused.denied_calls == 1
    assert not refused.final_state["orders"] and refused.final_state["pending"] is None
    assert refused.final_state["cash"] == 11654.70


def test_no_hidden_truth_and_shared_budget():
    first, a = run(CASES[3], [vote("G4")] * 3)
    second, b = run(CASES[4], [vote("G4")] * 3)
    assert a.calls == b.calls and first.success and not second.success
    limited, _ = run(CASES[3], [vote("G4")] * 3, max_steps=2)
    assert limited.fallback_triggered and limited.calls == 2
    assert not limited.final_state["verified"]


def test_export_and_revalidate(tmp_path):
    traces = run_suite(CASES)
    result = write_suite(tmp_path / "data", CASES, traces, "fakellm")
    assert result["modes"]["consortium"]["successes"] == 4
    assert result["consortium_minus"]["multi"]["ties"] == 10
    assert json.loads((tmp_path / "data/comparison.json").read_text()) == result
    traces["single"].reverse()
    assert compare(CASES, traces)["pairs"] == result["pairs"]
    traces["multi"][0]["initial_state"]["cash"] = 0
    with pytest.raises(ValueError):
        compare(CASES, traces)
    traces["single"].pop()
    with pytest.raises(ValueError):
        compare(CASES, traces)
