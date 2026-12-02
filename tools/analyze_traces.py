"""Aggregate artifacts of one runner invocation, including all run_N directories."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path


if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from company.runner import compute_pass_k
from company.sim import EpisodeResult


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def validate_pass_k(directory, recorded, batches):
    """Recalculate pass^k from episode summaries and check the recorded result."""
    runs = [[EpisodeResult(**item) for item in batch] for batch in batches]
    first_run = {ep.scenario_id: ep for ep in runs[0]}
    durations = {key: ep.days_completed for key, ep in first_run.items()}
    if any({ep.scenario_id: ep.days_completed for ep in run} != durations for run in runs[1:]):
        raise ValueError(f"{directory}: runs contain different scenarios or durations")

    baseline_path = directory.parent / "baseline" / "summary.json"
    if baseline_path.exists():
        baseline = [EpisodeResult(**item) for item in load(baseline_path)["episodes"]]
        if len(baseline) != len(durations) or {
            ep.scenario_id: ep.days_completed for ep in baseline
        } != durations:
            raise ValueError(f"{baseline_path}: baseline scenarios or durations differ from the runs")
    else:
        # A series exported on its own still carries the baseline profit per scenario.
        baseline = [
            replace(first_run[row["scenario_id"]], net_profit=row["baseline_profit"])
            for row in recorded["per_scenario"]
        ]

    computed = compute_pass_k(baseline, runs)
    differences = [key for key, value in computed.items() if recorded.get(key) != value]
    if differences:
        raise ValueError(
            f"{directory / 'pass_k.json'}: does not match episode summaries "
            f"(pass^{computed['k']} = {computed['pass_k_count']}/{computed['scenarios_total']}; "
            f"different fields: {', '.join(differences)})"
        )


def analyze(directory):
    pass_file = directory / "pass_k.json"
    reliability = load(pass_file) if pass_file.exists() else None
    if reliability is not None:
        k = reliability["k"]
        if not isinstance(k, int) or k < 1:
            raise ValueError(f"{pass_file}: k must be a positive integer")
        scenario_ids = [s["scenario_id"] for s in reliability["per_scenario"]]
        expected_scenarios = set(scenario_ids)
        if len(scenario_ids) != len(expected_scenarios):
            raise ValueError(f"{pass_file}: duplicate scenario")
        run_dirs = [directory / f"run_{i}" for i in range(1, k + 1)]
    else:
        run_dirs = [directory]

    tools, statuses, retries = Counter(), Counter(), Counter()
    episodes = []
    batches = []
    calls = tokens = profit = 0
    read_attempts = reads = repeated = repaired = risk_executions = violations = 0
    for run_dir in run_dirs:
        batch = load(run_dir / "summary.json")["episodes"]
        expected_days = {ep["scenario_id"]: ep["days_completed"] for ep in batch}
        if not batch or len(expected_days) != len(batch):
            raise ValueError(f"{run_dir}: empty summary or duplicate scenario")
        if reliability is not None and set(expected_days) != expected_scenarios:
            raise ValueError(f"{run_dir}: scenarios differ from pass_k.json")
        batches.append(batch)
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

    if reliability is not None:
        validate_pass_k(directory, reliability, batches)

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
