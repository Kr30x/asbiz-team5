"""Сравнение Single и Multi. По умолчанию все ответы подставные."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from framework import load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .env import ProjectEnv
from .fake_dialog import make_fake
from .scenarios import SCENARIOS
from .tools import approve_action, build_registry


def fake_multi(scenario, run_index):
    return make_fake(multi=True)


def fake_single(scenario, run_index):
    return make_fake(multi=False)


class LiveSession:
    """Каркас ловит ошибки chat внутри хода. Не выдаём отказ шлюза за результат модели."""

    def __init__(self, model):
        self.model = model
        self.failed = False

    def check(self):
        if self.failed:
            raise RuntimeError("ошибка шлюза, повторите серию целиком на том же коммите")

    def chat(self, *args, **kwargs):
        try:
            return self.model.chat(*args, **kwargs)
        except Exception:
            self.failed = True
            raise


def run(out, k=2, *, live=False):
    out = Path(out)
    final = Path(__file__).resolve().parents[1] / "runs" / "final"
    if not live and out.resolve().is_relative_to(final.resolve()):
        raise RuntimeError("папка runs/final предназначена только для --live")
    if out.exists() and any(out.iterdir()):
        summary = out / "eval_summary.json"
        if live or not summary.exists() or json.loads(summary.read_text(encoding="utf-8")).get("provenance") != "fakellm":
            raise RuntimeError("для сравнения укажите новую папку")
    runners = (ProjectEnv, build_registry, SCENARIOS,
               ProjectOrchestrator(approve=approve_action), build_single())
    if not live:
        return run_comparison(*runners, fake_multi, fake_single, out, k, provenance="fakellm")
    if k != 2:
        raise RuntimeError("итоговая серия требует k=2")
    model = LiveSession(load_gateway_llm())

    def live_factory(scenario, run_index):
        model.check()
        return model

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        result = run_comparison(*runners, live_factory, live_factory, tmp, k, provenance="deepseek")
        model.check()
        out.mkdir(exist_ok=True)
        for part in Path(tmp).iterdir():
            part.rename(out / part.name)
        return result


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение агентов команды")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"),
                        help="каталог результатов (по умолчанию: runs/my_project)")
    parser.add_argument("--k", type=int, default=2,
                        help="число повторов на сценарий в каждом режиме (по умолчанию: 2; для итоговой проверки: 2)")
    parser.add_argument("--live", action="store_true", help="запустить сравнение с моделью вместо FakeLLM")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("для запуска нужны не менее двух повторов; для итоговой проверки задайте --k 2")
    try:
        run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
