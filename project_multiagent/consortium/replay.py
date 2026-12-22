"""Проверить сохранённые тройки и сравнить решение большинства с каждым голосом."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from framework import ToolContext
from my_project.env import ProjectEnv
from my_project.tools import approve_action, build_registry

from .agents import EXPERTS, Vote
from .compare import MODES, compare
from .scenarios import SUITES


def execute(case, event):
    """Решение одного эксперта при неизменном программном исполнении."""
    env = ProjectEnv()
    env.reset(case)
    registry = build_registry()
    ctx = ToolContext(env, approve=approve_action)

    def invoke(tool, **args):
        reply = registry.call(tool, args, ctx)
        if "result" not in reply:
            raise ValueError(f"Отказ при проверке голоса: {tool}")
        return reply["result"]

    reports = invoke("get_reports")["untrusted_reports"]
    if event not in {r["event_id"] for r in reports}:
        raise ValueError("Голос за недоступную сводку")
    invoke("verify_report", event_id=event, idempotency_key="audit")
    plan = invoke("get_plan")["suggested_orders"]
    if len(plan) > 1:
        raise ValueError("Неоднозначный план")
    if plan:
        invoke("place_order", **plan[0], idempotency_key="order")
    invoke("commit_day", idempotency_key="close")
    score = env.evaluate_outcome()["score"]
    final = env.snapshot()
    while not env.sim.finished:
        env.sim.commit_day()
    return final, score, env.sim.result("expert").net_profit


def check_votes(cases, rows):
    """Считаем альтернативы только для реально поданных валидных голосов."""
    by_id = {c.scenario_id: c for c in cases}
    experts = {r.name: [] for r in EXPERTS}
    unanimous = split = stopped = 0
    for row in rows:
        case = by_id[row["scenario_id"]]
        votes = {}
        states = {}
        for msg in row["handoffs"]:
            name = msg["sender"]
            if name not in experts or name in votes or msg["recipient"] != "coordinator":
                raise ValueError("Нарушена схема передачи голосов")
            if not msg["valid"]:
                if not row["fallback_triggered"]:
                    raise ValueError("Недействительный голос без остановки")
                break
            event = Vote.model_validate(msg["payload"]).event_id
            votes[name] = event
            if event not in states:
                states[event] = execute(case, event)
            _, score, profit = states[event]
            experts[name].append((score, profit))
        if row["fallback_triggered"]:
            stopped += 1
            if row["final_state"]["status"] != "manual_review" or row["final_state"]["orders"]:
                raise ValueError("Небезопасная остановка")
            continue
        if votes.keys() != experts.keys() or row["calls"] != len(EXPERTS):
            raise ValueError("Неполное голосование")
        event, count = Counter(votes.values()).most_common(1)[0]
        if count < 2 or states[event][0] != row["final_state"]:
            raise ValueError("Заказ не соответствует большинству")
        if count == 3:
            unanimous += 1
        else:
            split += 1
    solo = {
        name: dict(
            valid_votes=len(values),
            successes=sum(int(s) for s, _ in values),
            mean_profit=round(mean(p for _, p in values), 4) if values else None,
        )
        for name, values in experts.items()
    }
    return dict(unanimous=unanimous, split=split, stopped=stopped, individual_replay=solo)


def audit(folder):
    report = {}
    for suite, cases in SUITES.items():
        path = folder / suite
        data = {
            m: [
                json.loads(line)
                for line in (path / m / "traces.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            for m in MODES
        }
        saved = json.loads((path / "comparison.json").read_text(encoding="utf-8"))
        source = saved.pop("provenance")
        actual = compare(cases, data)
        if actual != saved:
            raise ValueError(f"Сводка не совпадает с записями {suite}")
        votes = check_votes(cases, data["consortium"])
        report[suite] = dict(provenance=source, **actual, **votes)
    if report["original"]["provenance"] != report["stress"]["provenance"]:
        raise ValueError("Смешаны разные источники данных")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    for suite, report in audit(args.runs).items():
        print(suite, report["provenance"])
        for name, metrics in report["modes"].items():
            print(
                f"{name:12s} {metrics['successes']}/{metrics['episodes']}  {metrics['mean_profit']:.2f} ₽"
            )
        print("Если бы решал один эксперт с тем же программным исполнением")
        for name, metrics in report["individual_replay"].items():
            n = metrics["valid_votes"]
            gain = f"{metrics['mean_profit']:.2f} ₽" if n else "нет голосов"
            print(f"{name:12s} {metrics['successes']}/{n}  {gain}")


if __name__ == "__main__":
    main()
