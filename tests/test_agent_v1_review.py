"""Independent checks of participant 2's planning and agent-loop boundaries."""

import json
from decimal import Decimal
from unittest.mock import patch

from company.agent import day_plan, run_day_agent
from company.scenarios import DayEvent
from tests.fakes import FakeLLM
from tests.test_team import CLOSE, call, setup_day


def test_final_day_plan_does_not_buy_stock_that_arrives_after_episode():
    sim, _, _ = setup_day(days=1)
    state = sim.get_state()
    state["stock"] = 0

    plan = day_plan(sim, state)

    assert [row["day"] for row in plan["forecast"]] == [1]
    assert plan["suggested_orders"] == []


def test_plan_reserves_cash_across_suppliers_without_assuming_future_sales():
    sim, _, _ = setup_day()
    state = sim.get_state()
    state["stock"] = 0
    state["cash"] = 500.0
    prices = {s["supplier_id"]: Decimal(str(s["unit_cost"])) for s in state["suppliers"]}

    orders = day_plan(sim, state)["suggested_orders"]

    assert orders
    assert sum(prices[o["supplier_id"]] * o["qty"] for o in orders) <= Decimal("500")
    state["cash"] = 0
    assert day_plan(sim, state)["suggested_orders"] == []


def test_audit_refresh_uses_one_state_and_one_report_read_per_day():
    event = DayEvent("READ-1", 1, "demand_shift", "Market", "Demand rises.", demand_delta=0.6)
    sim, ctx, reg = setup_day([event])
    fake = FakeLLM([call("verify_report", event_id=event.event_id), CLOSE])

    with patch.object(sim, "get_state", wraps=sim.get_state) as read_state, \
            patch.object(sim, "get_reports", wraps=sim.get_reports) as read_reports:
        outcome = run_day_agent(fake, reg, ctx, "test")

    assert outcome.status == "committed"
    assert read_state.call_count == read_reports.call_count == 1
    initial = json.loads(fake.calls[0]["messages"][1]["content"].split("\n<reports>")[0])
    refreshed = outcome.steps[0].observation["result"]["plan"]
    assert initial["plan"]["verified_ids"] == []
    assert refreshed["verified_ids"] == [event.event_id]
    assert refreshed["forecast"][1]["demand"] > initial["plan"]["forecast"][1]["demand"]


def test_repeated_order_is_counted_once_when_audit_refreshes_plan():
    event = DayEvent("ORDER-1", 1, "demand_shift", "Market", "Demand rises.", demand_delta=0.6)
    sim, ctx, reg = setup_day([event])
    order = call("place_order", supplier_id="S1", qty=8)
    fake = FakeLLM([order, order, call("verify_report", event_id=event.event_id), CLOSE])

    outcome = run_day_agent(fake, reg, ctx, "test")

    assert outcome.status == "committed"
    assert outcome.steps[1].observation["result"]["repeated"] is True
    refreshed = outcome.steps[2].observation["result"]["plan"]
    assert sum(row["incoming"] for row in refreshed["forecast"]) == 8


def test_tool_batch_cannot_exceed_daily_step_limit():
    sim, ctx, reg = setup_day()
    fake = FakeLLM([{"tools": [call("save_note", key="a", value="1"),
                               call("save_note", key="b", value="2"), CLOSE]}])

    outcome = run_day_agent(fake, reg, ctx, "test", max_steps=2)

    assert outcome.status == "limit_steps"
    assert len(outcome.steps) == 2 and sim.day == 1
    assert sim.notes == {"a": "1", "b": "2"}


def test_commit_is_allowed_as_last_step_within_budget():
    sim, ctx, reg = setup_day()
    fake = FakeLLM([{"tools": [call("save_note", key="a", value="1"), CLOSE]}])

    outcome = run_day_agent(fake, reg, ctx, "test", max_steps=2)

    assert outcome.status == "committed"
    assert len(outcome.steps) == 2 and sim.day == 2


def test_text_only_reply_is_still_checked_against_token_limit():
    sim, ctx, reg = setup_day()
    fake = FakeLLM(["done"], tokens=100)  # 100 input + 25 output tokens

    outcome = run_day_agent(fake, reg, ctx, "test", max_total_tokens=124)

    assert outcome.status == "limit_tokens"
    assert outcome.usage.total_tokens == 125
    assert outcome.steps == [] and sim.day == 1


def test_calls_after_commit_cannot_mutate_the_next_day():
    sim, ctx, reg = setup_day()
    fake = FakeLLM([{"tools": [CLOSE, call("place_order", supplier_id="S1", qty=8)]}])

    outcome = run_day_agent(fake, reg, ctx, "test")

    assert outcome.status == "committed"
    assert [step.tool for step in outcome.steps] == ["commit_day"]
    assert sim.day == 2 and not sim.in_transit and sim.total_spend == 0
