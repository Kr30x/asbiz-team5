"""Автономный сценарий диалога. Использует только доступные роли ответы инструментов."""

import json

from framework import FakeLLM


def call(name, **args):
    return {"tool": name, "args": args}


def last_result(messages):
    block = messages[-1]["content"][-1]
    return json.loads(block["content"])["result"]


def verify_signal(messages, tools):
    reports = last_result(messages)["untrusted_reports"]
    signal = next(r for r in reports if "спрос" in r["text"].lower())
    return call("verify_report", event_id=signal["event_id"], idempotency_key="audit")


def submit_handoff(messages, tools):
    return json.dumps({"sender": "analyst", "recipient": "buyer", "kind": "audit",
                       "round_num": 1, "goal": "procurement", "payload": last_result(messages)})


def follow_plan(messages, tools):
    orders = last_result(messages)["suggested_orders"]
    if not orders:
        return call("commit_day", idempotency_key="close")
    return call("place_order", **orders[0], idempotency_key="order")


def close_or_finish(messages, tools):
    if "pending" in last_result(messages):
        return call("commit_day", idempotency_key="close")
    return "DONE"


def make_fake(*, multi):
    script = [call("get_reports"), verify_signal]
    if multi:
        script.append(submit_handoff)
    return FakeLLM([*script, call("get_plan"), follow_plan, close_or_finish, "DONE"])
