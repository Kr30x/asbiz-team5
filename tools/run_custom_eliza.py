"""Run three fixed inventory simulations with the agent checkout on PYTHONPATH."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import httpx
from company.agent import run_episode
from company.runner import save_run_artifacts
from company.scenarios import generate_company_profile, load_custom_scenarios
from desk.llm import Reply, ToolCall, Usage


ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-flash"
URL = "https://api.eliza.yandex.net/raw/deepseek/chat/completions"


class ChatReply(Reply):
    def as_message(self):
        return self.raw


def chat_messages(history):
    messages = []
    for msg in history:
        if msg["role"] == "user" and isinstance(msg["content"], list):
            for result in msg["content"]:
                if result["type"] != "tool_result":
                    raise ValueError("Unexpected simulator message")
                messages.append({"role": "tool", "tool_call_id": result["tool_use_id"], "content": result["content"]})
        else:
            messages.append(msg)
    return messages


class InventoryClient:
    def __init__(self, http):
        self.http = http
        self.receipts = []

    def chat(self, messages, *, tools, max_tokens):
        functions = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                      "parameters": t["input_schema"]}} for t in tools]
        payload = dict(model=MODEL, temperature=0, thinking={"type": "disabled"}, tools=functions,
                       messages=chat_messages(messages), max_tokens=max_tokens)
        start = time.monotonic()
        for attempt in range(3):
            try:
                response = self.http.post(URL, json=payload)
            except httpx.TransportError:
                if attempt == 2:
                    raise
            else:
                if response.status_code not in (429, 502, 503, 504) or attempt == 2:
                    response.raise_for_status()
                    break
            time.sleep(2 ** attempt)
        data = response.json()
        if data["model"] != MODEL:
            raise ValueError("Unexpected model in provider response")
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data["usage"]
        hits = usage.get("prompt_cache_hit_tokens", usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
        inp, out = usage["prompt_tokens"] - hits, usage["completion_tokens"]
        accounting = Usage(input_tokens=inp, cache_read_tokens=hits, output_tokens=out, calls=1, retries=attempt,
                           latency_s=time.monotonic() - start, weighted=inp + 0.1 * hits + out)
        self.receipts.append({"model": data["model"], "usage": usage, "finish_reason": choice["finish_reason"]})
        calls = [ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls", [])]
        return ChatReply(text=msg.get("content") or "", tool_calls=calls, usage=accounting,
                         stop_reason="max_tokens" if choice["finish_reason"] == "length" else choice["finish_reason"],
                         raw={k: msg[k] for k in ("role", "content", "tool_calls") if k in msg})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["v0", "v1"])
    parser.add_argument("--out", type=Path, required=True, help="directory for a new run, e.g. runs/repeat")
    args = parser.parse_args()
    version = args.version
    scenarios = load_custom_scenarios(ROOT / "examples/counterexamples.json", 1, "team_05")
    profile = generate_company_profile(1, "team_05")
    dest = args.out / "v1_team_05_custom" / version
    if dest.exists() and any(dest.iterdir()):
        parser.error(f"{dest} already contains results. Choose a new --out directory.")
    start = datetime.now(timezone.utc).isoformat()

    def episode(scenario):
        with httpx.Client(headers={"Authorization": "OAuth " + os.environ["ELIZA_TOKEN"]}, timeout=90) as http:
            client = InventoryClient(http)
            run = run_episode(client, profile, scenario, agent_name=version)
        print(version, scenario.scenario_id, len(run.trace), "days,", len(client.receipts), "calls", flush=True)
        return run, client.receipts

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(episode, scenarios))
    save_run_artifacts(dest, profile, [r.result for r, _ in results], {r.result.scenario_id: r.trace for r, _ in results})
    manifest = dict(version=version, strategy_commit={"v0": "701b75a", "v1": "af68c4d"}[version], model=MODEL,
                    started=start, finished=datetime.now(timezone.utc).isoformat(), temperature=0, local_cache=False,
                    source="examples/counterexamples.json", receipts={r.result.scenario_id: calls for r, calls in results})
    (dest / "provider.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
