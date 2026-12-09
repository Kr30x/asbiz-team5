import pytest
from tools.judge_traces import calibrate, load_labels, rogan_gladen


def test_unknown_is_excluded_from_confusion_matrix():
    result = calibrate([(True, True), (False, False), (False, None)])
    assert (result["tp"], result["tn"], result["coverage"], result["kappa"]) == (1, 1, 2/3, 1)


def test_correction_requires_informative_judge():
    assert rogan_gladen(.5, .5, .5)["estimate"] is None
    assert rogan_gladen(.5, .75, .75)["estimate"] == .5


def test_rejects_string_label(tmp_path):
    p = tmp_path / "labels.jsonl"
    p.write_text('{"scenario_id":"sample","day":1,"label":"false"}\n')
    with pytest.raises(ValueError, match="label"):
        load_labels(p, {("sample", 1): {}})
