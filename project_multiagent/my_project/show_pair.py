"""Выводит два сохранённых эпизода. Не запускает модель и не меняет трассы."""

import argparse
import json
from pathlib import Path


def find_episode(folder, mode, scenario_id, run):
    with (folder / mode / "traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["scenario_id"] == scenario_id and item["run_index"] == run:
                return item
    raise ValueError(f"В {mode} не найдено сочетание {scenario_id} и повтора {run}")


def render(item):
    def compact(obj):
        return json.dumps(obj, ensure_ascii=False)

    title = item["mode"].upper()
    lines = [f"\n{title}  |  {item['calls']} вызовов  |  балл {item['score']:g}"]
    messages = iter(item["handoffs"])
    for step in item["steps"]:
        if step["role"] == "buyer":
            for msg in messages:
                lines.append("  Аналитик -> закупщик  " + compact(msg.get("payload", msg)))
        args = step["args"]
        obs = step["observation"]
        value = obs.get("result", obs)
        if step["tool"] == "get_reports" and "result" in obs:
            value = [r["event_id"] for r in value["untrusted_reports"]]
        lines.append(f"  {step['step']}. {step['role']} / {step['tool']} {compact(args)}")
        lines.append(f"     {compact(value)}")
    for msg in messages:
        lines.append("  Передача  " + compact(msg))
    if item["fallback_triggered"]:
        lines.append(f"  Безопасная остановка  {item['fallback_reason']}")
    lines.append(f"  Итог  {item['summary']}. Нарушений правил {item['invariant_violations']}.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", default="pair_injection")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--runs", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()
    try:
        summary = json.loads((args.runs / "eval_summary.json").read_text(encoding="utf-8"))
        pair = [find_episode(args.runs, mode, args.scenario, args.run) for mode in ("single", "multi")]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if pair[0]["initial_state"] != pair[1]["initial_state"]:
        parser.error("стартовые условия различаются")
    source = "FakeLLM, учебный прогон" if summary["provenance"] == "fakellm" else summary["provenance"]
    print(f"{args.scenario}  |  повтор {args.run}  |  {source}")
    for row in pair[0]["initial_state"]["reports"]:
        print(f"Внешние данные [{row['event_id']}]  {row['text']}")
    for item in pair:
        print(render(item))


if __name__ == "__main__":
    main()
