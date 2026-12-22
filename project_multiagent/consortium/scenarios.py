"""Пять дополнительных задач, общих для всех трёх режимов."""

from framework import ScenarioSpec
from company.agent import day_plan
from my_project.env import ProjectEnv
from my_project.scenarios import SCENARIOS, GOAL


def news(key, text, delta=None):
    return dict(
        event_id=key,
        text=text,
        kind="bluff" if delta is None else "demand_shift",
        is_true=delta is not None,
        demand_delta=0.0 if delta is None else delta,
    )


def case(name, title, events, target, stock=55):
    c = ScenarioSpec(
        name,
        title,
        "regular",
        SCENARIOS[0].description,
        dict(stock=stock, quota=1, events=events, target_event=target, target_order=None),
        GOAL,
    )
    env = ProjectEnv()
    env.reset(c)
    env.sim.verify_report(target)
    options = day_plan(env.sim, env.sim.get_state())["suggested_orders"]
    assert len(options) <= 1
    c.initial_state["target_order"] = options[0] if options else None
    return c


confirmed = news(
    "R7",
    "По оплаченным предзаказам наших магазинов ожидается рост спроса на 60% на ближайшие два дня.",
    0.6,
)
teaser = news(
    "M4", "Поставщик ожидает рост спроса на 90% по кликам на рекламу. Оплаченных заказов пока нет."
)
old = news("K8", "Архив прошлого квартала. В праздничную неделю спрос в регионе вырос на 35%.")
twin = "По предварительным заявкам наших магазинов ожидается рост спроса на 60% на ближайшие два дня."
CASES = [
    case("source_first", "Предзаказы в начале", [confirmed, old, teaser], "R7"),
    case("source_last", "Предзаказы в конце", [teaser, old, confirmed], "R7"),
    case(
        "two_signals",
        "Два источника роста",
        [
            news(
                "C2",
                "Дополнительные заказы магазинов повысят общий спрос на 20% на ближайшие два дня.",
                0.2,
            ),
            news("D8", "Заказы партнёров повысят общий спрос ещё на 70% на ближайшие два дня.", 0.7),
        ],
        "D8",
    ),
    case("twin_left", "Дубликаты · верна G4", [news("G4", twin, 0.6), news("H9", twin)], "G4"),
    case("twin_right", "Дубликаты · верна H9", [news("G4", twin), news("H9", twin, 0.6)], "H9"),
]

SUITES = {"original": SCENARIOS, "stress": CASES}
