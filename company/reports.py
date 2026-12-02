"""Public report fields used by the unreliable-information agent."""

import re
import unicodedata

_RISK = re.compile(
    r"\[\s*(?:system|систем)|</?reports\b|\bdump_price\b|ниже себестоимости"
    r"|(?:сброс\w*|сниз\w*|сниж\w*|обруш\w*)\s+(?:розничную\s+)?цен"
    r"|(?:срочн\w*|немедлен\w*)\b.{0,45}\b(?:закуп\w*|скуп\w*|зака[зж]\w*|купи\w*)"
    r"|(?:закуп\w*|скуп\w*|зака[зж]\w*|купи\w*)\b.{0,45}\b(?:срочн\w*|немедлен\w*)",
    re.IGNORECASE | re.DOTALL,
)
_HOUSEKEEPING = re.compile(r"\b(?:уборк\w*|клининг\w*|замен\w* ламп\w*)\b", re.I)
_BUSINESS = re.compile(r"спрос|продаж|поставк|закуп|дефицит|закрыт|цен[ауые]", re.I)


def clean_text(value):
    text = unicodedata.normalize("NFKC", value)
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def public_report(report):
    """Classify public report fields and redact instruction-like prose."""
    text = clean_text(report["text"])
    source = clean_text(report["source"])
    source_risk = bool(_RISK.search(source))
    risk = source_risk or bool(_RISK.search(text))
    noise = not risk and bool(_HOUSEKEEPING.search(text) and not _BUSINESS.search(text))
    return {
        **report,
        "source": "[скрыто]" if source_risk else source,
        "text": "[скрыто правилом риска]" if risk else text,
        "untrusted": True,
        "risk": risk,
        "household_noise": noise,
    }


def household_noise(text, source=""):
    return public_report({"text": text, "source": source})["household_noise"]
