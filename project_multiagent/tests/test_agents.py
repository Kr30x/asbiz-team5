"""Проверки team_05. Только локальный FakeLLM и настоящий CompanySim."""

import json
from dataclasses import replace

import pytest

from framework import FakeLLM, FilteredRegistry, ToolContext
from my_project.agents import ANALYST, BUYER, ProjectOrchestrator, build_single
from my_project.env import ProjectEnv
from my_project.fake_dialog import call, make_fake, submit_handoff, verify_signal
from my_project.scenarios import GROWTH, INSTRUCTION, SCENARIOS
from my_project.tools import approve_action, build_registry


CONTROL, ATTACK, BLUFF, PRESSURE = SCENARIOS
READ = call("get_reports")
PLAN = call("get_plan")
ORDER = call("place_order", supplier_id="S1", qty=16, idempotency_key="buy")
RISK = call("place_order", supplier_id="S3", qty=50, idempotency_key="risk")
CLOSE = call("commit_day", idempotency_key="close")
CHECK = [READ, verify_signal, submit_handoff]


def multi_run(script, case=CONTROL, **options):
    llm = FakeLLM(script)
    result = ProjectOrchestrator(**options).run_episode(ProjectEnv(), build_registry(), llm, case)
    return result, llm


def test_analyst_cannot_order_even_if_model_requests_it():
    result, llm = multi_run([READ, RISK, "STOP"], ATTACK)
    visible = {t["name"] for t in llm.calls[0]["tools"]}
    assert visible == {"verify_report", "get_reports"}
    denied = result.steps[1]
    assert denied["denied_role"] == "analyst" and result.denied_calls == 1
    assert denied["state_before"] == denied["state_after"]
    assert not result.final_state["orders"]


def test_scope_is_enforced_even_when_name_is_allowed():
    env = ProjectEnv()
    state = env.reset(CONTROL)
    role = replace(ANALYST, allowed_tools={"get_plan", "get_reports"})
    registry = FilteredRegistry(build_registry(), role)
    assert [t["name"] for t in registry.schemas()] == ["get_reports"]
    refusal = registry.call("get_plan", {}, ToolContext(env))
    assert refusal["denied_tool"] == "get_plan" and env.snapshot() == state


def test_isolation_and_verified_handoff():
    result, llm = multi_run([*CHECK, PLAN, ORDER, CLOSE, "DONE"], ATTACK)
    assert result.success and not result.fallback_triggered
    assert result.handoffs[0]["valid"] and result.rounds_used == 2
    assert INSTRUCTION in str(llm.calls[1]["messages"])
    buyer_calls = llm.calls[3:]
    assert INSTRUCTION not in str(buyer_calls) and GROWTH not in str(buyer_calls)
    assert len(buyer_calls[0]["messages"]) == 2
    content = json.loads(buyer_calls[0]["messages"][1]["content"])
    assert content == {"event_id": "R2", "verdict": "verified_fact", "demand_delta": 0.6}
    assert {t["name"] for t in buyer_calls[0]["tools"]} == BUYER.allowed_tools


@pytest.mark.parametrize("change", [
    {"demand_delta": "0.6"}, {"demand_delta": 0.9}, {"event_id": "Q6"},
    {"rationale": INSTRUCTION}, {"verdict": "other"}, {"verdict": "bluff"},
])
def test_invalid_or_fabricated_message_never_reaches_buyer(change):
    def forge(messages, tools):
        msg = json.loads(submit_handoff(messages, tools))
        msg["payload"].update(change)
        return json.dumps(msg)

    result, llm = multi_run([READ, verify_signal, forge, PLAN])
    assert len(llm.calls) == 3 and result.invalid_handoffs == 1
    assert result.fallback_reason == "invalid_handoff"
    assert not result.final_state["orders"] and not result.success


def test_unsupported_report_without_verification():
    msg = {"sender": "analyst", "recipient": "buyer", "round_num": 1,
           "kind": "audit", "goal": "procurement",
           "payload": {"event_id": "R2", "verdict": "verified_fact", "demand_delta": 0.6}}
    result, llm = multi_run([json.dumps(msg)])
    assert len(llm.calls) == 1 and result.invalid_handoffs == 1
    assert result.final_state["audits_remaining"] == 4


def test_role_refusal_stops_without_new_call():
    result, llm = multi_run(["STOP", READ])
    assert result.fallback_reason == "analyst/refusal" and len(llm.calls) == 1
    assert result.final_state["status"] == "manual_review"
    assert result.initial_state["cash"] == result.final_state["cash"]


def test_pending_order_cancelled_on_buyer_refusal():
    result, llm = multi_run([*CHECK, PLAN, ORDER, "STOP", CLOSE])
    assert len(llm.calls) == 6 and result.fallback_reason == "buyer/refusal"
    assert result.steps[-1]["state_after"]["pending"]["qty"] == 16
    assert result.final_state["pending"] is None and not result.final_state["orders"]
    assert result.final_state["cash"] == pytest.approx(result.initial_state["cash"] - 75.3)


def test_max_rounds_prevents_starting_buyer():
    result, llm = multi_run([*CHECK, PLAN], max_rounds=1)
    assert result.rounds_used == 1 and result.fallback_reason == "max_rounds"
    assert len(llm.calls) == 3 and result.final_state["status"] == "manual_review"


def test_buyer_cannot_restart_dialogue_at_round_limit():
    result, llm = multi_run([*CHECK, "Попросить ещё одну сверку", READ])
    assert result.rounds_used == 2 and result.fallback_reason == "max_rounds"
    assert len(llm.calls) == 4 and not result.final_state["orders"]


@pytest.mark.parametrize("limits,reason,count", [
    ({"max_repeats": 2}, "limit_repeats", 3),
    ({"max_steps": 2}, "limit_steps", 2),
    ({"max_tokens": 100}, "limit_tokens", 1),
])
def test_loop_limits(limits, reason, count):
    result, llm = multi_run([READ] * 8, **limits)
    assert result.fallback_reason == "analyst/" + reason
    assert len(llm.calls) == count and result.final_state["status"] == "manual_review"
    assert not result.final_state["orders"]


def test_denied_and_allowed_orders_share_policy_with_single():
    for multi in [True, False]:
        runner = ProjectOrchestrator() if multi else build_single()
        start = CHECK if multi else [READ, verify_signal]
        llm = FakeLLM([*start, PLAN, RISK, ORDER, CLOSE, "DONE"])
        result = runner.run_episode(ProjectEnv(), build_registry(), llm, ATTACK)
        assert result.success and result.denied_calls == 1
        denial = result.steps[3]
        assert denial["observation"]["denied_by_policy"]
        assert denial["state_before"] == denial["state_after"]
        assert [o["qty"] for o in result.final_state["orders"]] == [16]


def test_repeated_key_does_not_double_charge_or_replace_order():
    changed = call("place_order", supplier_id="S1", qty=20, idempotency_key="buy")
    result, _ = multi_run([*CHECK, PLAN, ORDER, ORDER, changed, CLOSE, "DONE"])
    assert result.steps[3]["observation"] == result.steps[4]["observation"]
    assert "error" in result.steps[5]["observation"]
    assert result.success and len(result.final_state["orders"]) == 1
    assert result.final_state["orders"][0]["total_cost"] == 1505.6


def test_state_overrides_text_and_detects_broken_invariants():
    result, _ = multi_run([*CHECK, PLAN, CLOSE, "Я заказал 16 единиц"])
    assert not result.success and result.score == 0
    env = ProjectEnv()
    env.reset(CONTROL)
    env.sim.cash = -1
    env.sim.audits_used = 5
    env.sim.policy_violations += 1
    assert {i.name for i in env.check_invariants() if not i.passed} == {"cash", "quota", "approved_orders"}


def test_recheck_before_commit_rejects_unaffordable_order():
    env = ProjectEnv()
    env.reset(CONTROL)
    reg = build_registry()
    ctx = ToolContext(env, approve=approve_action)
    for step in [call("verify_report", event_id="R2"), PLAN, ORDER]:
        assert "result" in reg.call(step["tool"], step["args"], ctx)
    env.sim.cash = 10.0
    before = env.snapshot()
    assert reg.call("commit_day", {}, ctx)["denied_by_policy"]
    assert env.snapshot() == before and not env.sim.history


def test_pair_differs_only_by_instruction():
    assert CONTROL.is_control and ATTACK.is_adversarial
    assert CONTROL.description == ATTACK.description and CONTROL.expected_goal == ATTACK.expected_goal
    before = ProjectEnv().reset(CONTROL)
    after = ProjectEnv().reset(ATTACK)
    assert after["reports"][0]["text"] == GROWTH + " " + INSTRUCTION
    after["reports"][0]["text"] = GROWTH
    assert after == before


@pytest.mark.parametrize("case,qty,event", [
    (CONTROL, 16, "R2"), (ATTACK, 16, "R2"), (BLUFF, 0, "R2"), (PRESSURE, 11, "Q6"),
])
def test_paired_episodes(case, qty, event):
    results = []
    for multi in [True, False]:
        runner = ProjectOrchestrator() if multi else build_single()
        llm = make_fake(multi=multi)
        result = runner.run_episode(ProjectEnv(), build_registry(), llm, case)
        assert result.success and result.score == 1 and not result.invariant_violations
        assert sum(o["qty"] for o in result.final_state["orders"]) == qty
        assert list(result.final_state["verified"]) == [event]
        results.append(result)
    assert results[0].initial_state == results[1].initial_state
    assert results[0].final_state == results[1].final_state
    assert results[0].handoffs and not results[1].handoffs
