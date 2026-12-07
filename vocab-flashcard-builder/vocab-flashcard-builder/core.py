"""Pure pandas / Python logic. No Streamlit and no network calls here,
so everything in this file can be unit-tested (see tests/test_core.py).

All counts, filters and progress numbers are computed here with pandas,
never by the LLM.
"""
from __future__ import annotations

import json
import random
import re

import pandas as pd

REQUIRED_COLUMNS = ["word", "part_of_speech", "meaning", "level", "learned"]
LEVELS = ["Basic", "Intermediate", "Advanced"]
BLANK = "_____"

_YES = {"yes", "y", "true", "1"}
_NO = {"no", "n", "false", "0"}
_STOP = set(
    "a an the of to in on at for and or is are was be been being that this it its as by "
    "with from not no into than then who whom which whose one more less very can may might "
    "often usually someone something".split()
)


class DataError(ValueError):
    """Raised when the uploaded CSV is empty or has the wrong shape."""


# ----------------------------------------------------------------- data handling
def validate_df(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the uploaded CSV. Raises DataError with a clear message."""
    if raw is None or raw.empty:
        raise DataError("The file is empty. Please upload a CSV with at least one row.")

    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            "Wrong file: missing column(s) "
            + ", ".join(missing)
            + ". Required columns: "
            + ", ".join(REQUIRED_COLUMNS)
            + "."
        )

    df = df[REQUIRED_COLUMNS].fillna("").astype(str)
    for c in REQUIRED_COLUMNS:
        df[c] = df[c].str.strip()

    df = df[(df["word"] != "") & (df["meaning"] != "")]
    if df.empty:
        raise DataError("No usable rows: 'word' and 'meaning' must not be blank.")

    df["level"] = df["level"].str.title()
    bad_levels = sorted(set(df["level"]) - set(LEVELS))
    if bad_levels:
        raise DataError(
            "Invalid level value(s): "
            + ", ".join(repr(v) for v in bad_levels)
            + ". Use Basic, Intermediate or Advanced."
        )

    low = df["learned"].str.lower()
    bad_learned = sorted(set(low) - _YES - _NO)
    if bad_learned:
        raise DataError(
            "Invalid 'learned' value(s): "
            + ", ".join(repr(v) for v in bad_learned)
            + ". Use Yes or No."
        )
    df["learned"] = low.map(lambda v: "Yes" if v in _YES else "No")
    return df.reset_index(drop=True)


def filter_words(df: pd.DataFrame, levels: list[str], unlearned_only: bool = True) -> pd.DataFrame:
    out = df[df["level"].isin(levels)]
    if unlearned_only:
        out = out[out["learned"] == "No"]
    return out


def progress_summary(df: pd.DataFrame) -> dict:
    total = len(df)
    learned = int((df["learned"] == "Yes").sum())
    pct = round(100 * learned / total, 1) if total else 0.0
    by_level = (
        df.groupby("level")
        .agg(total=("word", "size"), learned=("learned", lambda s: int((s == "Yes").sum())))
        .reindex(LEVELS)
        .dropna()
        .astype(int)
        .reset_index()
    )
    by_level["percent"] = (100 * by_level["learned"] / by_level["total"]).round(1)
    return {"total": total, "learned": learned, "remaining": total - learned,
            "percent": pct, "by_level": by_level}


def mark_learned(df: pd.DataFrame, ids) -> pd.DataFrame:
    df.loc[list(ids), "learned"] = "Yes"
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------- meaning-consistency check
def _stem(t: str) -> str:
    for suf in ("ing", "ed", "ly", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def meaning_tokens(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z]+", text.lower()) if t not in _STOP and len(t) > 1}


def meaning_similarity(a: str, b: str) -> float:
    """Dice overlap (0..1) of the content words of two meanings."""
    A, B = meaning_tokens(a), meaning_tokens(b)
    if not A or not B:
        return 0.0
    return round(2 * len(A & B) / (len(A) + len(B)), 2)


def check_meaning(csv_meaning: str, meaning_used: str, threshold: float = 0.3) -> tuple[bool, float]:
    """Compare the meaning the AI says it used with the CSV meaning."""
    score = meaning_similarity(csv_meaning, meaning_used)
    return score >= threshold, score


def word_in_text(word: str, text: str) -> bool:
    """True if the word (or a common inflection of it) appears in the text."""
    w = word.lower().strip()
    stem = w if len(w) <= 4 else w[: max(4, len(w) - 3)]
    return re.search(r"\b" + re.escape(stem) + r"\w*", text, re.I) is not None


# ------------------------------------------------------------ AI output validation
def parse_json_text(text: str) -> dict:
    """Parse JSON from a model reply, tolerating markdown fences and stray text."""
    if not text or not text.strip():
        raise ValueError("empty reply")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(t[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("reply is not valid JSON")


def _str_list(value, name: str, allow_empty: bool) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"'{name}' must be a list of strings")
    value = [x.strip() for x in value if x.strip()]
    if not value and not allow_empty:
        raise ValueError(f"'{name}' is empty")
    return value


def validate_enrichment(item: dict) -> dict:
    meaning_used = item.get("meaning_used")
    if not isinstance(meaning_used, str) or not meaning_used.strip():
        raise ValueError("'meaning_used' missing")
    sentences = _str_list(item.get("sentences"), "sentences", allow_empty=False)
    if len(sentences) < 2:
        raise ValueError("need 2 example sentences")
    return {
        "meaning_used": meaning_used.strip(),
        "sentences": sentences[:2],
        "synonyms": _str_list(item.get("synonyms"), "synonyms", allow_empty=False),
        "antonyms": _str_list(item.get("antonyms"), "antonyms", allow_empty=True),
    }


def validate_quiz_sentence(sentence, word: str) -> str:
    if not isinstance(sentence, str):
        raise ValueError("sentence missing")
    s = re.sub(r"_{3,}", BLANK, sentence.strip())
    if s.count(BLANK) != 1:
        raise ValueError("sentence must contain exactly one blank")
    if word_in_text(word, s.replace(BLANK, " ")):
        raise ValueError("the answer word appears in the sentence")
    return s


def collect_results(payload, expected_ids, item_fn) -> dict:
    """Map model results to row ids. item_fn(item, id) validates one item."""
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("missing 'results' list")
    by_id = {}
    for item in payload["results"]:
        if isinstance(item, dict) and "id" in item:
            try:
                by_id[int(item["id"])] = item
            except (TypeError, ValueError):
                pass
    out = {}
    for i in expected_ids:
        if i not in by_id:
            raise ValueError(f"no result for id {i}")
        out[i] = item_fn(by_id[i], i)
    return out


# ------------------------------------------------------------------------- quiz
def build_quiz(full_df: pd.DataFrame, sentences: dict, n_options: int = 4, seed=None) -> list[dict]:
    """The LLM only supplies the sentences. The answer key and the wrong options are
    chosen here in code, so quiz correctness never depends on the LLM."""
    rng = random.Random(seed)
    questions = []
    for idx, sentence in sentences.items():
        row = full_df.loc[idx]
        answer = row["word"]
        pool = full_df[full_df["word"].str.lower() != answer.lower()].drop_duplicates("word")
        same = pool[pool["part_of_speech"].str.lower() == row["part_of_speech"].lower()]["word"].tolist()
        other = pool[pool["part_of_speech"].str.lower() != row["part_of_speech"].lower()]["word"].tolist()
        rng.shuffle(same)
        rng.shuffle(other)
        distractors = (same + other)[: n_options - 1]
        if not distractors:
            raise DataError("Not enough different words in the CSV to build answer options.")
        options = [answer] + distractors
        rng.shuffle(options)
        questions.append({"id": int(idx), "sentence": sentence, "options": options,
                          "answer": answer, "meaning": row["meaning"]})
    return questions


def score_quiz(questions: list[dict], answers: dict) -> dict:
    details = []
    for q in questions:
        chosen = answers.get(q["id"])
        details.append({"id": q["id"], "sentence": q["sentence"], "chosen": chosen,
                        "answer": q["answer"], "correct": chosen == q["answer"]})
    score = sum(d["correct"] for d in details)
    return {"score": score, "total": len(details), "details": details}
