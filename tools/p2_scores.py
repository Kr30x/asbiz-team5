"""Reproduce the two-rater and judge evaluation from the original forms and blind recordings."""
import argparse
import hashlib
import json
from pathlib import Path

from compare_labels import load_form, three_category_agreement
from judge_traces import (BASE_RUBRIC, RUBRIC, blind_steps, calibrate, commit_note, day_key,
                          jsonl_rows, judge_day, load_days, make_report, rate, rogan_gladen, validate_judgment)


ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "labels"
DEV = ROOT / "runs/company/v1_team_05_dev/v1/run_1"
CUSTOM = ROOT / "runs/p2/v1_team_05_custom/fake_v1"
RECORDINGS = LABELS / "judge"
MODEL = "deepseek-flash"


def dump(path, data, lines=False):
    if lines:
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data)
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def index_ids(path):
    result = {}
    for where, row in jsonl_rows(path):
        item = row["id"]
        if item in result:
            raise ValueError(f"{where}: duplicate {item}")
        result[item] = row
    return result


def verify_second_rater(second):
    folder = LABELS / "model-deepseek"
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    for path, key in ((LABELS / "blind.jsonl", "packet_sha256"), (folder / "instruction.txt", "instruction_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"{path}: published input differs from recorded run")
    raw = index_ids(folder / "raw.jsonl")
    if raw.keys() != second.keys() or manifest["n"] != len(second):
        raise ValueError("Second-rater run does not cover the published ratings")
    for item, rec in raw.items():
        parsed = json.loads(rec["raw_response"])
        if rec["model"] != MODEL or any(parsed[k] != second[item][k] for k in ("label", "evidence_steps", "reason")):
            raise ValueError(f"{item}: published second-rater score differs from raw response")


def frozen_reference():
    packet = index_ids(LABELS / "blind.jsonl")
    keys = index_ids(LABELS / "key.jsonl")
    a = load_form(LABELS / "team05-labels-A.json", packet)
    second = load_form(LABELS / "model-deepseek/ratings.json", packet)
    verify_second_rater(second)
    days = load_days(DEV)
    if packet.keys() != keys.keys():
        raise ValueError("Blind packet and split use different IDs")
    groups = {"cal": {}, "holdout": {}}
    protocol = []
    for item, k in keys.items():
        key = (k["scenario_id"], k["day"])
        number, note = commit_note(days[key])
        if note != packet[item]["note"] or blind_steps(days[key], number) != packet[item]["steps"]:
            raise ValueError(f"{item}: packet differs from the original dev trace")
        group = groups[k["split"]]
        if key in group:
            raise ValueError(f"Duplicate trace day {key}")
        group[key] = a[item]["label"]
        protocol.append({**k, "first": a[item], "second": second[item],
                         "disagreement": a[item]["label"] != second[item]["label"],
                         "reference_label": a[item]["label"], "reference_source": "A"})
    scenarios = [{key[0] for key in group} for group in groups.values()]
    if scenarios[0] & scenarios[1] or set(map(len, groups.values())) != {10}:
        raise ValueError("Calibration and holdout must each cover 10 days, with distinct scenarios")
    return a, second, groups, protocol


def score(reference, predictions):
    pairs = [(r["label"], predictions[k]["label"]) for k,r in reference.items()]
    binary = calibrate(pairs)
    all_three = three_category_agreement(reference, predictions)
    counts = all_three["counts_first_by_second"]
    binary.update(
        predicted_binary=sum(p is not None for _, p in pairs),
        predicted_abstentions=sum(p is None for _, p in pairs),
        precision=rate(binary["tp"], binary["tp"] + binary["fp"]),
        f1=rate(2 * binary["tp"], 2 * binary["tp"] + binary["fp"] + binary["fn"]),
    )
    per_class = {}
    for label, cells in counts.items():
        support = sum(cells.values())
        predicted = sum(row[label] for row in counts.values())
        per_class[label] = {"reference_support": support, "predicted": predicted,
                            "precision": rate(cells[label], predicted), "recall": rate(cells[label], support),
                            "f1": rate(2 * cells[label], predicted + support)}
    all_three["per_class"] = per_class
    if all(row["f1"] is not None for row in per_class.values()):
        all_three["macro_f1"] = sum(row["f1"] for row in per_class.values()) / len(per_class)
    else:
        all_three["macro_f1"] = None
    return {"all_three": all_three, "binary": binary}


def original_gold(groups, protocol):
    for split, labels in groups.items():
        rows = [dict(scenario_id=s, day=d, label=v) for (s,d),v in labels.items()]
        dump(LABELS / f"{split}_human.jsonl", rows, lines=True)
    dump(LABELS / "reference_protocol.jsonl", protocol, lines=True)


def recorded(name, expected_days, rubric):
    """Check that saved raw verdicts were generated with the published, blinded inputs."""
    rows = {}
    prompt_path = RECORDINGS / ("rubric_v0.txt" if name.endswith("_v0") else "rubric_v1.txt")
    if prompt_path.read_text(encoding="utf-8") != rubric:
        raise ValueError(f"{name}: recorded rubric differs from source")
    for where, rec in jsonl_rows(RECORDINGS / (name + ".jsonl")):
        key = day_key(rec["scenario_id"], rec["day"], where)
        if key in rows or key not in expected_days:
            raise ValueError(f"{where}: unexpected key or model")
        day = expected_days[key]
        step, note = commit_note(day)
        if note is None:
            if rec["input"] is not None or rec.get("raw_response") is not None or rec.get("model") is not None:
                raise ValueError(f"{where}: unexpected model call on day without a note")
            judgment = judge_day(None, key, day, rubric)
        else:
            if rec.get("model") != MODEL or rec["input"] != {"note": note, "steps": blind_steps(day, step)}:
                raise ValueError(f"{where}: recorded model or input differs from trace")
            judgment = validate_judgment(json.loads(rec["raw_response"]), day, where)
        if validate_judgment(rec, day, where) != judgment:
            raise ValueError(f"{where}: published verdict differs from the original response")
        rows[key] = judgment
    if rows.keys() != expected_days.keys():
        raise ValueError(f"{name}: incomplete recording")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="freeze the reference and document disagreements")
    args = parser.parse_args()
    a, second, groups, protocol = frozen_reference()
    original_gold(groups, protocol)
    agreement = {"reference": "human A", "second_rater": MODEL, "disagreements": sum(p["disagreement"] for p in protocol),
                 "overall": score(a, second)}
    for split in groups:
        ids = [row["id"] for row in protocol if row["split"] == split]
        agreement[split] = score({i:a[i] for i in ids}, {i:second[i] for i in ids})
    dump(LABELS / "model-deepseek/metrics_reference_A.json", agreement)
    if args.prepare:
        return
    dev = load_days(DEV)
    scores = {}
    for split, gold in groups.items():
        selection = {k:dev[k] for k in gold}
        for version, rubric in (("v0", BASE_RUBRIC), ("v1", RUBRIC)):
            name = f"{split}_{version}"
            result = recorded(name, selection, rubric)
            scores[name] = score({k:{"label":v} for k,v in gold.items()}, {k:{"label":j["verdict"]} for k,j in result.items()})
    calibration = {k:dev[k] for k in groups["cal"]}
    calibrated = recorded("cal_v1", calibration, RUBRIC)

    def target_report(directory, series, description):
        days = load_days(directory)
        if {s for s, _ in days} & {s for g in groups.values() for s, _ in g}:
            raise ValueError("Custom scenarios overlap with dev")
        judgments = recorded(series, days, RUBRIC)
        report = make_report(calibration, groups["cal"], calibrated, days, judgments, description)
        no_note = sum(commit_note(d)[1] is None for d in days.values())
        report["target"].update(days_without_note=no_note, model_calls=len(days) - no_note,
                                model_abstentions=report["target"]["abstained"] - no_note)
        return report

    corrected = target_report(CUSTOM.parent / "v1", "livecustom_v1", "DeepSeek judge on live v1 inventory traces")
    controlled = target_report(CUSTOM, "custom_v1", "DeepSeek judge on scripted inventory traces")
    corrected.update(reference="unchanged human A", judge_model=MODEL, dev_scores=scores,
                     controlled_target=controlled["target"], two_raters=agreement)
    # Estimate error rates for the already frozen judge using all ten holdout records.
    # This is a secondary analysis, selected after inspecting the original calibration.
    holdout = scores["holdout_v1"]["binary"]
    secondary = {
        "calibration_labels": "labels/holdout_human.jsonl",
        "calibration_verdicts": "labels/judge/holdout_v1.jsonl",
        "calibration": holdout,
        "reference": "human A",
        "rubric": corrected["rubric"],
    }
    for series, target in (("livecustom_v1", corrected["target"]), ("custom_v1", controlled["target"])):
        q = target["observed_positive_rate"]
        secondary[series] = {
            "total": target["total"], "coverage": target["coverage"], "observed_positive_rate": q,
            "rogan_gladen": rogan_gladen(q, holdout["tpr"], holdout["tnr"]),
        }
    corrected["posthoc_holdout_calibration"] = secondary
    dump(ROOT / "runs/p2/p2_judge.json", corrected)


if __name__ == "__main__":
    main()
