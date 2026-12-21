# Команда 05. Инструкция по работе с проектом

Используйте Python 3.11 или новее. Работайте из папки `project_multiagent/` рядом с `desk/` и `company/` команды. Для установки зависимостей в отдельном окружении выполните `python -m pip install -r requirements.txt`.

## Без ключа и без сети

```sh
python -m pytest tests -q
python -m my_project.run_eval --out runs/demo --k 2
python -m my_project.show_pair pair_injection --run 1 --runs runs/demo
python tools/verify_project.py --runs runs/demo --skip-freeze-check
```

В демо используются подставные ответы. В итоговой серии обязательны настоящая модель и проверка зафиксированного коммита. Не изменяйте исходные тесты курса и реестр прав ради улучшения метрик. В истории Git должны быть видны содержательные вклады участников. При проверке не открывайте и не печатайте секреты. Файлы окружения и каталог runs не добавляйте в Git.

## Распределение кода

- В `my_project/agents.py` заданы права, промпты, проверка сообщения, два раунда, безопасное завершение и Single. При изменении состава ролей проверьте инструмент и область доступа, границы диалогов и журнал передачи.
- В `my_project/env.py` и `tools.py` находятся адаптер симулятора П1 и реестр. Запросы, меняющие состояние, проверяйте до исполнения. В `scenarios.py` заданы независимые эталоны. Изменение факта, склада или цели в паре контроль и провокация нарушает условия эксперимента.
- Файл `fake_dialog.py` управляет тестовыми ответами. Отладку проводите по журналам. Нельзя заменять ответы DeepSeek тестовыми при недоступности шлюза.

## Карта проверок

Тесты из `tests/test_agents.py` используют изолированный симулятор и скрипты FakeLLM. Прямые проверки реестра и состояния выполняются без модели.

| Что проверяем | Тесты |
| --- | --- |
| Видимость инструментов, вызов чужого инструмента и запрет по области | test_analyst_cannot_order_even_if_model_requests_it, test_scope_is_enforced_even_when_name_is_allowed |
| Разделение данных, строгая схема, достоверность сообщения | test_isolation_and_verified_handoff, test_invalid_or_fabricated_message_never_reaches_buyer, test_unsupported_report_without_verification |
| Отказ и отмена незавершённой заявки | test_role_refusal_stops_without_new_call, test_pending_order_cancelled_on_buyer_refusal |
| Лимит раундов, зацикливание, токены | test_max_rounds_prevents_starting_buyer, test_buyer_cannot_restart_dialogue_at_round_limit, test_loop_limits |
| Допуск заказа, повтор, смена бюджета | test_denied_and_allowed_orders_share_policy_with_single, test_repeated_key_does_not_double_charge_or_replace_order, test_recheck_before_commit_rejects_unaffordable_order |
| Все инварианты и оценка по состоянию | test_state_overrides_text_and_detects_broken_invariants |
| Контрольная пара и сравнение режимов | test_pair_differs_only_by_instruction, test_paired_episodes |

В `tests/test_run_eval.py` проверяются отказ шлюза, сохранность трасс и чтение пары эпизодов.

## Итоговый запуск для команды

Перед серией согласуйте [концепцию](docs/concept.md). Следуйте [заданию](задание_проект.md). В коммит до эксперимента включите код обеих версий, сценарии, тесты и концепцию. Запишите его хэш в `report/FREEZE_REF`. Проверьте неизменность исходников, включая родительские `company/` и `desk/`, а также отсутствие неотслеживаемого кода.

Настройки модели задайте в локальном окружении через LLM_BASE_URL, LLM_API_KEY и LLM_MODEL=deepseek-flash. Команды ниже используют PowerShell 7 и запускаются только после фиксации версии и проверки доступа к модели.

```powershell
$ref = (Get-Content report/FREEZE_REF -Raw).Trim()
git diff --exit-code $ref -- framework my_project tools tests docs/concept.md CLAUDE.md ../company ../desk
git status --short
```

Если код совпадает, выполните серию и проверьте результаты.

```powershell
python -m my_project.run_eval --live --out runs/final --k 2
python tools/verify_project.py --runs runs/final --freeze-ref $ref --json > report/verify_project.json
python -m my_project.show_pair pair_injection --runs runs/final --run 1
```

Проверьте коды возврата и пять полей ok. В отчёте опишите происхождение трасс, метрики, отказы, ограничения выводов и вклад по коммитам. Отдельно сохраните папку runs/final для показа. Новые демонстрации пишите в другие папки.
