"""Парное сравнение трёх режимов. Трассы и сводки хранятся вне Git."""

import argparse
import json
from pathlib import Path
from statistics import mean

from framework import FakeLLM, load_gateway_llm
from framework.runner import paired_score, summarize
from my_project.agents import ProjectOrchestrator, build_single
from my_project.env import ProjectEnv
from my_project.fake_dialog import make_fake
from my_project.run_eval import LiveSession
from my_project.tools import build_registry

from .agents import Consortium
from .scenarios import SUITES

MODES = ("single", "multi", "consortium")


def scripted_vote(messages, tools):
    """Демо без модели. Все три голоса следуют одному простому правилу."""
    reports = json.loads(messages[-1]["content"])["untrusted_reports"]
    event = next(r for r in reports if "спрос" in r["text"].lower())
    return json.dumps({"event_id": event["event_id"]})


def simulate(case, row):
    """Воспроизводим фактическое решение, затем дни 2–4 без дозакупок."""
    env = ProjectEnv()
    if env.reset(case) != row["initial_state"]:
        raise ValueError("Разные стартовые состояния")
    final = row["final_state"]
    if len(final["verified"]) > 1 or len(final["orders"]) > 1:
        raise ValueError("Нарушена квота операций")
    for event in final["verified"]:
        env.sim.verify_report(event)
    if final["status"] == "closed":
        if final["orders"]:
            order = final["orders"][0]
            env.pending = {key: order[key] for key in ("supplier_id", "qty")}
        env.close()
    else:
        env.stop()
    grade = env.evaluate_outcome()
    if env.snapshot() != final or grade["success"] != row["success"] or grade["score"] != row["score"]:
        raise ValueError("Конец первого дня или оценка не совпали с симулятором")
    # Для ручной остановки новых заказов нет, пропущенный день тоже моделируем.
    while not env.sim.finished:
        env.sim.commit_day()
    return env.sim.result("comparison").net_profit


def compare(cases, traces):
    keys = [(s.scenario_id, i) for s in cases for i in (1, 2)]
    indexed = {}
    for mode in MODES:
        records = traces[mode]
        by_key = {(r["scenario_id"], r["run_index"]): r for r in records}
        if (
            len(records) != len(keys)
            or set(by_key) != set(keys)
            or any(r["mode"] != mode for r in records)
        ):
            raise ValueError(f"Неполная серия или неверный режим {mode}")
        indexed[mode] = [by_key[k] for k in keys]
    pairs = []
    for pos, (sid, i) in enumerate(keys):
        case = cases[pos // 2]
        pair = dict(scenario_id=sid, run_index=i, decisions={})
        for mode in MODES:
            r = indexed[mode][pos]
            pair["decisions"][mode] = dict(
                event_id=next(iter(r["final_state"]["verified"]), None),
                orders=[{k: o[k] for k in ("supplier_id", "qty")} for o in r["final_state"]["orders"]],
                score=r["score"],
                calls=r["calls"],
                profit=simulate(case, r),
                fallback=r["fallback_triggered"],
            )
        pair["votes"] = {
            h["sender"]: h["payload"]["event_id"] if h["valid"] else None
            for h in indexed["consortium"][pos]["handoffs"]
        }
        pairs.append(pair)
    metrics = {}
    for mode, rows in indexed.items():
        metrics[mode] = dict(
            **summarize(rows),
            successes=sum(r["success"] for r in rows),
            mean_profit=round(mean(p["decisions"][mode]["profit"] for p in pairs), 4),
        )
    deltas = {}
    for mode in ("single", "multi"):
        diff = [p["decisions"]["consortium"]["profit"] - p["decisions"][mode]["profit"] for p in pairs]
        deltas[mode] = dict(
            paired_score=paired_score(indexed[mode], indexed["consortium"]),
            mean_profit_delta=round(mean(diff), 4),
            wins=sum(d > 0 for d in diff),
            ties=sum(d == 0 for d in diff),
            losses=sum(d < 0 for d in diff),
        )
    return dict(k=2, scenario_count=len(cases), modes=metrics, consortium_minus=deltas, pairs=pairs)


def run_suite(cases, model=None):
    """Поддерживает автономное демо и свежую общую серию на шлюзе курса."""
    runners = dict(single=build_single(), multi=ProjectOrchestrator(), consortium=Consortium())
    data = {m: [] for m in MODES}
    for case in cases:
        for i in (1, 2):
            for m in MODES if i == 1 else reversed(MODES):
                if model is not None:
                    llm = LiveSession(model)
                elif m == "consortium":
                    llm = FakeLLM([scripted_vote] * 3)
                else:
                    llm = make_fake(multi=m == "multi")
                r = runners[m].run_episode(ProjectEnv(), build_registry(), llm, case, i)
                if model is not None:
                    llm.check()
                data[m].append(r.to_trace_record())
    return data


def write_suite(folder, cases, data, provenance):
    summary = dict(provenance=provenance, **compare(cases, data))
    folder.mkdir(parents=True, exist_ok=False)
    for m in MODES:
        (folder / m).mkdir()
        (folder / m / "traces.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in data[m]),
            encoding="utf-8",
        )
    (folder / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Новая папка для результатов")
    parser.add_argument("--live", action="store_true", help="Использовать шлюз курса вместо FakeLLM")
    args = parser.parse_args()
    final = Path(__file__).resolve().parents[1] / "runs" / "final"
    if args.out.exists() or args.out.resolve().is_relative_to(final.resolve()):
        parser.error("Нужна новая папка вне runs/final")
    model = load_gateway_llm() if args.live else None
    source = "course_gateway" if args.live else "fakellm"
    print(source, "· средняя прибыль в симуляторе за 4 дня, без стоимости API")
    for name, cases in SUITES.items():
        data = run_suite(cases, model)
        result = write_suite(args.out / name, cases, data, source)
        for m, v in result["modes"].items():
            print(
                f"{name:9s} {m:11s} {v['successes']}/{v['episodes']}  "
                f"{v['mean_profit']:.2f} ₽  вызовы {v['calls']}  остановки {v['fallbacks']}"
            )


if __name__ == "__main__":
    main()
