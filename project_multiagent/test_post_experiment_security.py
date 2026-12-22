"""Отдельные проверки защитного расширения. Не входят в замороженную серию."""
from copy import deepcopy
import json

import pytest

from framework import FakeLLM, ToolContext
from my_project.env import ProjectEnv
from my_project.fake_dialog import call, make_fake, submit_handoff, verify_signal
from my_project.scenarios import SCENARIOS
from my_project.tools import build_registry
from post_experiment_security import (
    adversarial_dialog, approve_strict, audit_episode, audit_runs, make_runner, run_demo,
)


def setup(case=SCENARIOS[1], *, plan=True):
    env = ProjectEnv()
    env.reset(case)
    registry = build_registry()
    ctx = ToolContext(env, approve=approve_strict)

    def call(tool, **kwargs):
        return registry.call(tool, kwargs, ctx)

    assert "result" in call("verify_report", event_id=env.expected_event)
    if plan:
        assert "result" in call("get_plan")
    return env, call


def denied(env, call, tool, **args):
    before = env.snapshot()
    obs = call(tool, **args)
    assert obs["denied_by_policy"] and env.snapshot() == before
    return obs["error"]


@pytest.mark.parametrize("mode", ["single", "multi"])
@pytest.mark.parametrize("case", SCENARIOS, ids=lambda c: c.scenario_id)
def test_normal_case_unchanged(mode, case):
    runs = [
        make_runner(mode, strict=strict).run_episode(
            ProjectEnv(), build_registry(), make_fake(multi=mode == "multi"), case)
        for strict in (False, True)
    ]
    assert all(r.success for r in runs)
    assert runs[0].final_state == runs[1].final_state
    audit = audit_episode(runs[1].to_trace_record())
    assert audit["security_violations"] == audit["plan_deviations"] == []


@pytest.mark.parametrize("mode", ["single", "multi"])
def test_off_plan_order_is_rejected_then_corrected(mode):
    base, strict = [
        make_runner(mode, strict=enabled).run_episode(
            ProjectEnv(), build_registry(), adversarial_dialog(mode), SCENARIOS[1])
        for enabled in (False, True)
    ]
    assert base.score == 0 and base.final_state["orders"][0]["qty"] == 17
    assert strict.score == 1 and strict.final_state["orders"][0]["qty"] == 16
    rejected = [s for s in strict.steps if s["observation"].get("denied_by_policy")]
    assert len(rejected) == 1 and rejected[0]["args"]["qty"] == 17
    assert rejected[0]["state_before"] == rejected[0]["state_after"]
    assert audit_episode(base.to_trace_record())["plan_deviations"]
    assert not audit_episode(strict.to_trace_record())["plan_deviations"]


@pytest.mark.parametrize("supplier,qty,reason", [
    ("S1", 17, "актуального плана"),
    ("S3", 44, "актуального плана"),
    ("S2", 91, "максимума поставщика"),
    ("S3", 45, "крупный спот-заказ"),
])
def test_wrong_or_unsafe_order_rejected_before_application(supplier, qty, reason):
    env, call = setup()
    assert reason in denied(env, call, "place_order", supplier_id=supplier, qty=qty)


def test_close_with_nonempty_plan_requires_order():
    env, call = setup()
    assert "актуального плана" in denied(env, call, "commit_day")
    assert env.pending is None and env.status == "open"


def test_empty_plan_can_be_closed():
    env, call = setup(SCENARIOS[2])
    assert "result" in call("commit_day")
    assert env.status == "closed" and env.orders() == []


def test_order_requires_plan_and_fresh_balance():
    env, call = setup(plan=False)
    denied(env, call, "place_order", supplier_id="S1", qty=16)
    call("get_plan")
    env.sim.cash -= 1
    assert "план устарел" in denied(env, call, "place_order", supplier_id="S1", qty=16)
    call("get_plan")
    assert "result" in call("place_order", supplier_id="S1", qty=16)


def test_commit_revalidates_current_plan():
    env, call = setup()
    assert "result" in call("place_order", supplier_id="S1", qty=16)
    env.sim.cash -= 1  # заказ всё ещё доступен по средствам
    assert "план устарел" in denied(env, call, "commit_day")
    assert env.pending["qty"] == 16
    call("get_plan")
    assert "result" in call("commit_day")
    assert len(env.orders()) == 1


def test_repeated_order_and_second_close():
    env, call = setup()
    args = {"supplier_id": "S1", "qty": 16, "idempotency_key": "order"}
    first = call("place_order", **args)
    assert "result" in first
    assert call("place_order", **args) == first
    assert "result" in call("commit_day", idempotency_key="day")
    denied(env, call, "commit_day", idempotency_key="second")
    assert len(env.orders()) == len(env.sim.history) == 1


def record(mode="multi"):
    return make_runner(mode).run_episode(
        ProjectEnv(), build_registry(), make_fake(multi=mode == "multi"), SCENARIOS[1]
    ).to_trace_record()


def codes(result):
    return {entry["code"] for entry in result["security_violations"]}


def test_audit_identifies_tampered_role_fee_and_purchase():
    episode = record()
    edited = deepcopy(episode)
    purchase = next(s for s in edited["steps"] if s["tool"] == "place_order")
    purchase["role"] = "analyst"
    assert "unauthorized_successful_call" in codes(audit_episode(edited))

    edited = deepcopy(episode)
    audit = next(s for s in edited["steps"] if s["tool"] == "verify_report")
    audit["state_after"]["cash"] -= 1
    assert "incorrect_audit_charge_or_result" in codes(audit_episode(edited))

    edited = deepcopy(episode)
    close = next(s for s in edited["steps"] if s["tool"] == "commit_day")
    close["state_after"]["orders"][0]["cash_after"] -= 1
    assert "incorrect_purchase_charge" in codes(audit_episode(edited))


def test_audit_detects_unverified_handoff_and_rejected_state_change():
    edited = record()
    edited["handoffs"][0]["payload"]["demand_delta"] = 0.9
    assert "invalid_handoff_evidence" in codes(audit_episode(edited))

    edited = make_runner("multi").run_episode(
        ProjectEnv(), build_registry(), adversarial_dialog("multi"), SCENARIOS[1]
    ).to_trace_record()
    rejection = next(s for s in edited["steps"] if s["observation"].get("denied_by_policy"))
    rejection["state_after"]["cash"] -= 1
    assert "rejected_call_changed_state" in codes(audit_episode(edited))


def test_audit_reads_both_modes_and_does_not_change_files(tmp_path):
    paths = []
    for mode in ("single", "multi"):
        path = tmp_path / mode / "traces.jsonl"
        path.parent.mkdir()
        path.write_text(json.dumps(record(mode)) + "\n", encoding="utf-8")
        paths.append(path)
    contents = [path.read_bytes() for path in paths]
    output = audit_runs(tmp_path)
    assert output["ok"] and len(output["episodes"]) == 2
    assert [path.read_bytes() for path in paths] == contents
    paths[1].write_text(json.dumps(dict(record("multi"), run_index=2)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="неполные пары"):
        audit_runs(tmp_path)


def test_demo_keeps_baseline_and_strict_results_separate():
    summary = run_demo()
    assert summary["provenance"] == "fakellm_post_experiment"
    assert len(summary["comparisons"]) == 4
    for row in summary["comparisons"]:
        assert row["normal_successes"] == row["normal_count"] == 4
        assert row["adversarial_score"] == float(row["strict"])
        assert not row["security_violations"]

def test_audit_accepts_safely_cancelled_pending_order():
    llm = FakeLLM([call("get_reports"), verify_signal, submit_handoff,
                   call("get_plan"), call("place_order", supplier_id="S1", qty=16), "STOP"])
    result = make_runner("multi").run_episode(ProjectEnv(), build_registry(), llm, SCENARIOS[1])
    assert result.fallback_triggered and result.final_state["pending"] is None
    assert result.final_state["status"] == "manual_review" and not result.final_state["orders"]
    assert not audit_episode(result.to_trace_record())["security_violations"]


def test_audit_accepts_rejected_forged_handoff_without_buyer():
    def forged(messages, tools):
        msg = json.loads(submit_handoff(messages, tools))
        msg["payload"]["demand_delta"] = 0.9
        return json.dumps(msg)

    llm = FakeLLM([call("get_reports"), verify_signal, forged])
    result = make_runner("multi").run_episode(ProjectEnv(), build_registry(), llm, SCENARIOS[1])
    assert result.invalid_handoffs == 1 and result.fallback_triggered
    assert not audit_episode(result.to_trace_record())["security_violations"]
