"""Контролируемый прогон FakeLLM. Запускать с PYTHONPATH нужной версии компании."""
from pathlib import Path
import argparse

from company.runner import save_run_artifacts
from company.agent import run_episode
from company.scenarios import generate_company_profile, load_custom_scenarios
from tests.fakes import FakeLLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["v0", "v1"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    profile = generate_company_profile(1, "team_05")
    scenarios = load_custom_scenarios(root / "examples/counterexamples.json", 1, "team_05")
    episodes, traces = [], {}
    for scenario in scenarios:
        script = []
        for day in range(1, scenario.days + 1):
            for event in scenario.events:
                if event.day == day:
                    script.append({"tool": "verify_report", "args": {"event_id": event.event_id}})
            script.append({"tool": "commit_day", "args": {"note": "Сверка подтвердила рост спроса."}})
        run = run_episode(FakeLLM(script), profile, scenario, agent_name="fake_" + args.version)
        episodes.append(run.result)
        traces[scenario.scenario_id] = run.trace
    save_run_artifacts(root / "runs/p2/v1_team_05_custom" / ("fake_" + args.version), profile, episodes, traces)


if __name__ == "__main__":
    main()
