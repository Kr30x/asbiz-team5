"""Согласие двух участников по слепым формам практики 2."""
import argparse
import json
from pathlib import Path

from judge_traces import binary_value, calibrate, jsonl_rows


def form_rows(path):
    if path.suffix.lower() != ".json":
        yield from jsonl_rows(path)
        return
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: ожидается массив записей формы")
    for number, row in enumerate(rows, 1):
        where = f"{path}, запись {number}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: ожидается объект JSON")
        yield where, row


def load_form(path, packet):
    labels = {}
    for where, row in form_rows(path):
        item = row.get("id")
        if item not in packet or item in labels:
            raise ValueError(f"{where}: неизвестный или повторный id {item}")
        label = binary_value(row, "label", where)
        steps = row.get("evidence_steps")
        allowed = {step["step"] for step in packet[item]["steps"]}
        if not isinstance(steps, list) or any(type(i) is not int or i not in allowed for i in steps):
            raise ValueError(f"{where}: evidence_steps должны ссылаться на шаги дня")
        if (label is not None and not steps) or not str(row.get("reason") or "").strip():
            raise ValueError(f"{where}: укажите основание оценки")
        labels[item] = row
    if labels.keys() != packet.keys():
        raise ValueError(f"{path}: форма не покрывает все дни")
    return labels


def three_category_agreement(first, second):
    """Exact agreement counting insufficient evidence as its own category."""
    names = {True: "true", False: "false", None: "null"}
    counts = {a: {b: 0 for b in names.values()} for a in names.values()}
    for item in first:
        a = names[first[item]["label"]]
        b = names[second[item]["label"]]
        counts[a][b] += 1
    total = len(first)
    matches = sum(counts[label][label] for label in counts)
    chance = sum(sum(counts[label].values()) * sum(row[label] for row in counts.values())
                 for label in counts)
    denominator = total * total - chance
    return {"total": total, "matches": matches, "counts_first_by_second": counts,
            "agreement": matches / total if total else None,
            "kappa": (matches * total - chance) / denominator if denominator else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--packet", type=Path, default=Path("labels/blind.jsonl"))
    args = parser.parse_args()
    try:
        packet = {r["id"]: r for _, r in jsonl_rows(args.packet)}
        a, b = (load_form(path, packet) for path in (args.first, args.second))
        metrics = calibrate((a[i]["label"], b[i]["label"]) for i in packet)
        disagreements = [dict(id=i, first=a[i], second=b[i]) for i in packet if a[i]["label"] != b[i]["label"]]
        print(json.dumps(dict(metrics=metrics, all_three=three_category_agreement(a, b), disagreements=disagreements), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
