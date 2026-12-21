"""Проверка запуска и показа. Даже при проверке отказа шлюза сеть не используется."""

import pytest

from my_project import run_eval
from my_project.show_pair import find_episode, render


def test_offline_pairs_and_read_only_preview(tmp_path):
    folder = tmp_path / "demo"
    summary = run_eval.run(folder)
    assert summary["provenance"] == "fakellm"
    assert summary["multi"]["episodes"] == summary["single"]["episodes"] == 8
    path = folder / "multi/traces.jsonl"
    original = path.read_bytes()
    view = render(find_episode(folder, "multi", "pair_injection", 2))
    assert "Аналитик -> закупщик" in view and "commit_day" in view
    assert path.read_bytes() == original
    with pytest.raises(ValueError):
        find_episode(folder, "single", "missing", 1)


def test_stop_on_gateway_failure(monkeypatch, tmp_path):
    class Unavailable:
        def chat(self, *args, **kwargs):
            raise TimeoutError("offline test")

    monkeypatch.setattr(run_eval, "load_gateway_llm", Unavailable)
    out = tmp_path / "result"
    with pytest.raises(RuntimeError, match="ошибка шлюза"):
        run_eval.run(out, live=True)
    assert not out.exists()


def test_protect_existing_traces_and_final_folder(tmp_path):
    path = tmp_path / "eval_summary.json"
    saved = '{"provenance":"deepseek"}'
    path.write_text(saved, encoding="utf-8")
    with pytest.raises(RuntimeError, match="новую папку"):
        run_eval.run(tmp_path)
    assert path.read_text(encoding="utf-8") == saved
    with pytest.raises(RuntimeError, match="--live"):
        run_eval.run(run_eval.Path(run_eval.__file__).resolve().parents[1] / "runs/final")
