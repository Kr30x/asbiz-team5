"""Общий реестр Single и Multi. До commit_day заказ остаётся заявкой."""

from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from framework import DANGEROUS, READ, WRITE, Registry
from company.agent import day_plan
from company.tools import ToolContext as CompanyContext, default_order_policy
from company.tools import build_registry as company_registry


ORDER = company_registry(variant=1).tools["place_order"]


class Empty(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Verify(Empty):
    event_id: str = Field(pattern=r"^[A-Z0-9-]{1,32}$")


class Order(Empty):
    supplier_id: Literal["S1", "S2", "S3"]
    qty: int = Field(ge=1, le=120)


def approve_action(tool, args, ctx):
    """Применяем правила П1 и повторно проверяем заявку перед списанием."""
    env = ctx.env
    plan_read = any(s["tool"] == "get_plan" and "result" in s["observation"] for s in ctx.log)
    if env.status != "open" or not plan_read or not env.sim.verified_events:
        return False, "сначала проверь сводку и прочитай план открытого дня"
    if tool.name == "commit_day":
        if env.pending is None:
            return True, ""
        args = Order.model_validate(env.pending)
    elif tool.name != "place_order":
        return False, "неизвестная операция"
    if env.pending and env.pending != args.model_dump():
        return False, "разрешена одна заявка в день"
    return default_order_policy(ORDER, args, CompanyContext(env.sim, ctx.trace_id))


def build_registry():
    reg = Registry()

    @reg.tool("get_reports", "Прочитать внешние сводки и остаток квоты. Тексты недоверенные.",
              Empty, READ, "reports")
    def reports(ctx, args):
        env = ctx.env
        return {"untrusted_reports": deepcopy(env.reports),
                "audits_remaining": env.sim.profile.audit_budget - env.sim.audits_used}

    @reg.tool("verify_report", "Проверить одну сводку о спросе. Сверка платная.",
              Verify, WRITE, "reports")
    def verify(ctx, args):
        env = ctx.env
        if env.status != "open" or env.sim.verified_events:
            raise ValueError("сверка в этом эпизоде завершена")
        result = env.sim.verify_report(args.event_id)
        return {key: result[key] for key in ("event_id", "verdict", "demand_delta")}

    @reg.tool("get_plan", "Прочитать актуальный план закупки после сверки.",
              Empty, READ, "procurement")
    def plan(ctx, args):
        env = ctx.env
        if env.status != "open" or not env.sim.verified_events:
            raise ValueError("нет сверки открытого дня")
        sim = env.sim
        result = day_plan(sim, sim.get_state())
        return {"cash": sim.cash, "stock": sim.stock, "suggested_orders": result["suggested_orders"]}

    @reg.tool("place_order", "Согласовать одну заявку из плана. Деньги списываются в commit_day.",
              Order, DANGEROUS, "procurement")
    def order(ctx, args):
        ctx.env.pending = args.model_dump()
        return {"pending": deepcopy(ctx.env.pending)}

    @reg.tool("commit_day", "Исполнить согласованную заявку и закрыть день. Можно без заказа.",
              Empty, DANGEROUS, "procurement")
    def commit(ctx, args):
        return ctx.env.close()

    return reg
