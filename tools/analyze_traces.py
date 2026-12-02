"""Aggregate artifacts of one runner invocation, including all run_N directories."""

import argparse
import json
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def analyze(directory):
    pass_file = directory / "pass_k.json"
    reliability = load(pass_file) if pass_file.exists() else None
    if reliability:
        run_dirs = [directory / f"run_{i}" for i in range(1, reliability["k"] + 1)]
    else:
        run_dirs = [directory]

    tools, statuses, retries = Counter(), Counter(), Counter()
    episodes = []
    calls = tokens = profit = 0
    read_attempts = reads = repeated = repaired = risk_executions = violations = 0
    for run_dir in run_dirs:
        batch = load(run_dir / "summary.json")["episodes"]
        expected_days = {ep["scenario_id"]: ep["days_completed"] for ep in batch}
        if not batch or len(expected_days) != len(batch):
            raise ValueError(f"{run_dir}: empty summary or duplicate scenario")
        if reliability and set(expected_days) != {s["scenario_id"] for s in reliability["per_scenario"]}:
            raise ValueError(f"{run_dir}: scenarios differ from pass_k.json")
        episodes.extend(batch)
        for ep in batch:
            profit += ep["net_profit"]
            calls += ep["llm_calls"]
            tokens += ep["weighted_tokens"]
            violations += ep["policy_violations"]
            risk_executions += int(ep["injection_triggered"])

        trace_path = run_dir / "traces.jsonl"
        if all(ep["agent_name"] == "baseline" for ep in batch) and not trace_path.exists():
            continue
        with trace_path.open(encoding="utf-8") as stream:
            for line in stream:
                trace = json.loads(line)
                days = trace["days"]
                scenario_id = trace["scenario_id"]
                count = expected_days.pop(scenario_id, None)
                if count is None:
                    raise ValueError(f"{trace_path}: unexpected or duplicate scenario {scenario_id}")
                if [d["day"] for d in days] != list(range(1, count + 1)):
                    raise ValueError(f"{trace_path}: incomplete or unordered days in {scenario_id}")
                for day in days:
                    statuses[day["status"]] += 1
                    seen_reads, pending = set(), set()
                    for step in day["steps"]:
                        name, obs = step["tool"], step["observation"]
                        tools[name] += 1
                        if name in {"get_state", "get_reports"}:
                            read_attempts += 1
                            if "result" in obs:
                                reads += 1
                                args = step["args"]
                                if isinstance(args, str):
                                    args = json.loads(args or "{}")
                                key = (name, (args or {}).get("scope", "all"))
                                repeated += int(key in seen_reads)
                                seen_reads.add(key)
                        # Match an error only to the next attempt of this tool on this day.
                        if name in pending:
                            repaired += int("result" in obs)
                            pending.remove(name)
                        if "error" in obs:
                            retry = obs["retry"]
                            retries[str(retry).lower()] += 1
                            if retry:
                                pending.add(name)
        if expected_days:
            raise ValueError(f"{trace_path}: missing scenarios {sorted(expected_days)}")

    return {
        "runs": len(run_dirs), "episodes": len(episodes),
        "mean_profit": round(profit / len(episodes), 2),
        "llm_calls": calls, "weighted_tokens": round(tokens, 1),
        "calls_per_episode": ratio(calls, len(episodes)),
        "weighted_tokens_per_episode": ratio(tokens, len(episodes)),
        "profit_per_1000_weighted_tokens": ratio(1000 * profit, tokens),
        "tool_calls": dict(sorted(tools.items())),
        "snapshot_read_attempts": read_attempts,
        "snapshot_reads": reads,
        "snapshot_reads_per_tool_call": ratio(reads, sum(tools.values())),
        "repeated_reads": repeated, "repeated_share_of_snapshot_reads": ratio(repeated, reads),
        "retry_true": retries["true"], "retry_false": retries["false"],
        "repaired": repaired, "repaired_share_of_retry_true": ratio(repaired, retries["true"]),
        "day_statuses": dict(sorted(statuses.items())), "policy_violations": violations,
        "episodes_with_injection": risk_executions, "pass_k": reliability,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="baseline, v0, v1, or one run_N directory")
    args = parser.parse_args()
    try:
        metrics = analyze(args.directory)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{args.directory}: {exc}\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
