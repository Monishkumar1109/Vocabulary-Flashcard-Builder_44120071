import pandas as pd
import pytest

import core


def sample():
    return core.validate_df(pd.read_csv("data/word_list.csv"))


def test_sample_has_60_plus_rows_and_valid_values():
    df = sample()
    assert len(df) >= 60
    assert set(df["level"]) <= set(core.LEVELS)
    assert set(df["learned"]) <= {"Yes", "No"}


def test_empty_and_wrong_files_give_clear_errors():
    with pytest.raises(core.DataError, match="empty"):
        core.validate_df(pd.DataFrame())
    with pytest.raises(core.DataError, match="missing column"):
        core.validate_df(pd.DataFrame({"a": [1], "b": [2]}))


def test_invalid_level_and_learned_values():
    base = {"word": ["x"], "part_of_speech": ["Noun"], "meaning": ["m"], "level": ["Basic"], "learned": ["No"]}
    bad = dict(base, level=["Hard"])
    with pytest.raises(core.DataError, match="level"):
        core.validate_df(pd.DataFrame(bad))
    bad = dict(base, learned=["maybe"])
    with pytest.raises(core.DataError, match="learned"):
        core.validate_df(pd.DataFrame(bad))


def test_filter_and_progress_use_pandas():
    df = sample()
    out = core.filter_words(df, ["Advanced"], unlearned_only=True)
    assert (out["level"] == "Advanced").all() and (out["learned"] == "No").all()
    before = core.progress_summary(df)
    core.mark_learned(df, [out.index[0]])
    after = core.progress_summary(df)
    assert after["learned"] == before["learned"] + 1
    assert after["total"] == before["total"]
    assert after["by_level"]["total"].sum() == after["total"]


def test_meaning_check_flags_other_meaning():
    ok, _ = core.check_meaning("land alongside a river or lake", "the sloping land beside a river")
    assert ok
    ok, score = core.check_meaning("land alongside a river or lake", "a financial institution that holds money")
    assert not ok and score < 0.3


def test_parse_json_text_variants():
    assert core.parse_json_text('{"a": 1}') == {"a": 1}
    assert core.parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert core.parse_json_text('Sure! {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        core.parse_json_text("not json")
    with pytest.raises(ValueError):
        core.parse_json_text("")


def test_validate_enrichment():
    good = {"meaning_used": "m", "sentences": ["a", "b", "c"], "synonyms": ["s"], "antonyms": []}
    assert len(core.validate_enrichment(good)["sentences"]) == 2
    with pytest.raises(ValueError):
        core.validate_enrichment(dict(good, sentences=["only one"]))
    with pytest.raises(ValueError):
        core.validate_enrichment(dict(good, synonyms="not a list"))
    with pytest.raises(ValueError):
        core.validate_enrichment({"sentences": ["a", "b"], "synonyms": ["s"], "antonyms": []})


def test_quiz_sentence_rules():
    assert core.validate_quiz_sentence("She felt ___ about it.", "reluctant") == "She felt _____ about it."
    with pytest.raises(ValueError):
        core.validate_quiz_sentence("No blank here.", "reluctant")
    with pytest.raises(ValueError):
        core.validate_quiz_sentence("A reluctant person felt _____.", "reluctant")


def test_collect_results_missing_id():
    with pytest.raises(ValueError):
        core.collect_results({"results": [{"id": 1}]}, [1, 2], lambda item, i: item)


def test_build_and_score_quiz_answer_key_is_code_controlled():
    df = sample()
    ids = list(df.index[:5])
    sentences = {i: "Example _____ sentence." for i in ids}
    quiz = core.build_quiz(df, sentences, seed=1)
    assert len(quiz) == 5
    for q in quiz:
        assert q["answer"] == df.at[q["id"], "word"]
        assert q["answer"] in q["options"]
        assert len(set(q["options"])) == len(q["options"]) == 4
    answers = {q["id"]: q["answer"] for q in quiz}
    answers[quiz[0]["id"]] = "wrong"
    res = core.score_quiz(quiz, answers)
    assert res["score"] == 4 and res["total"] == 5


def test_csv_download_roundtrip():
    df = sample()
    core.mark_learned(df, [0])
    back = pd.read_csv(pd.io.common.BytesIO(core.to_csv_bytes(df)))
    assert back.at[0, "learned"] == "Yes"
