"""Vocabulary Flashcard Builder  |  Streamlit + Groq API + Pandas  (Mini-project AI-31)"""
import random
from pathlib import Path

import pandas as pd
import streamlit as st

import core
import llm

st.set_page_config(page_title="Vocabulary Flashcard Builder", page_icon="🃏", layout="wide")

SAMPLE_CSV = Path(__file__).parent / "data" / "word_list.csv"
BATCH_SIZE = 5

DEFAULTS = {"df": None, "source": None, "ai_cache": {}, "quiz": None,
            "quiz_result": None, "card_pos": 0, "flipped": False}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


# ------------------------------------------------------------------ state helpers
def reset_derived_state():
    st.session_state.ai_cache = {}
    st.session_state.quiz = None
    st.session_state.quiz_result = None
    st.session_state.card_pos = 0
    st.session_state.flipped = False
    for k in [k for k in st.session_state if str(k).startswith("q_")]:
        del st.session_state[k]


def load_dataframe(raw: pd.DataFrame, source) -> bool:
    try:
        st.session_state.df = core.validate_df(raw)
    except core.DataError as e:
        st.error(str(e))
        return False
    st.session_state.source = source
    reset_derived_state()
    return True


def go(delta: int):
    st.session_state.card_pos += delta
    st.session_state.flipped = False


def flip():
    st.session_state.flipped = not st.session_state.flipped


def mark_one(row_id: int):
    core.mark_learned(st.session_state.df, [row_id])
    st.session_state.flipped = False


def mark_quiz_correct():
    ids = [d["id"] for d in st.session_state.quiz_result["details"] if d["correct"]]
    core.mark_learned(st.session_state.df, ids)


def make_rows(df: pd.DataFrame, ids) -> list[dict]:
    return [{"id": int(i), "word": df.at[i, "word"],
             "part_of_speech": df.at[i, "part_of_speech"], "meaning": df.at[i, "meaning"]}
            for i in ids]


def chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


# ------------------------------------------------------------------- header + upload
st.title("🃏 Vocabulary Flashcard Builder")
st.caption("Upload a word list and get flashcards, example sentences and a revision quiz.")

uploaded = st.file_uploader("Upload word_list.csv", type=["csv"])
if uploaded is not None:
    sig = ("upload", uploaded.name, uploaded.size)
    if st.session_state.source != sig:
        try:
            raw = pd.read_csv(uploaded)
        except pd.errors.EmptyDataError:
            st.error("The file is empty. Please upload a CSV with a header row and data.")
            st.stop()
        except (pd.errors.ParserError, UnicodeDecodeError):
            st.error("Could not read this file as a CSV. Please check the format.")
            st.stop()
        if not load_dataframe(raw, sig):
            st.stop()
elif st.button("Use the sample CSV (data/word_list.csv)"):
    if SAMPLE_CSV.exists():
        load_dataframe(pd.read_csv(SAMPLE_CSV), ("sample",))
    else:
        st.error("Sample file data/word_list.csv was not found.")

if st.session_state.df is None:
    st.info("Upload a CSV with columns: " + ", ".join(core.REQUIRED_COLUMNS) + " - or use the sample file.")
    st.stop()

df: pd.DataFrame = st.session_state.df

# ------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    model = st.text_input("Groq model", value=llm.DEFAULT_MODEL)
    versions = llm.list_prompt_versions()
    prompt_file = st.selectbox("Sentence prompt version", versions, index=len(versions) - 1)
    threshold = st.slider("Meaning-match threshold", 0.1, 0.8, 0.3, 0.05,
                          help="Minimum word overlap between the CSV meaning and the meaning the AI says it used.")
    st.header("Filter words")
    levels = st.multiselect("Level", core.LEVELS, default=core.LEVELS)
    unlearned_only = st.checkbox("Unlearned words only", value=True)
    api_key = llm.get_api_key()
    if not api_key:
        st.warning("GROQ_API_KEY not found. Add it to .env (local) or app Secrets (cloud). AI buttons are disabled.")

deck = core.filter_words(df, levels, unlearned_only)
summary = core.progress_summary(df)

tab_data, tab_cards, tab_quiz, tab_progress = st.tabs(["📄 Data", "🃏 Flashcards", "📝 Quiz", "📈 Progress"])

# --------------------------------------------------------------------------- data
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total words", summary["total"])
    c2.metric("Learned", summary["learned"])
    c3.metric("In current filter", len(deck))
    st.dataframe(df)

# ---------------------------------------------------------------------- flashcards
with tab_cards:
    if deck.empty:
        st.info("No words match the current filter (or all of them are learned).")
    else:
        max_n = min(len(deck), 30)
        n_ai = st.number_input("Words to prepare with AI (taken from the top of the deck)",
                               1, max_n, min(max_n, 10))
        if st.button("✨ Generate sentences, synonyms and antonyms", disabled=not api_key):
            ids = [i for i in deck.index[: int(n_ai)] if i not in st.session_state.ai_cache]
            if not ids:
                st.info("These words are already prepared.")
            bar = st.progress(0.0)
            done = 0
            try:
                for batch in chunks(ids, BATCH_SIZE):
                    with st.spinner(f"Asking the AI for {len(batch)} word(s)..."):
                        result = llm.enrich_words(make_rows(df, batch), model, api_key, prompt_file)
                    st.session_state.ai_cache.update(result)
                    done += len(batch)
                    bar.progress(done / len(ids))
            except llm.LLMError as e:
                st.error(str(e))

        pos = max(0, min(st.session_state.card_pos, len(deck) - 1))
        st.session_state.card_pos = pos
        row_id = int(deck.index[pos])
        row = df.loc[row_id]
        st.caption(f"Card {pos + 1} of {len(deck)}")

        with st.container(border=True):
            st.markdown(f"## {row['word']}")
            st.caption(f"{row['part_of_speech']}  |  {row['level']}  |  learned: {row['learned']}")
            if not st.session_state.flipped:
                st.write("Think of the meaning, then press **Flip**.")
            else:
                st.markdown(f"**Meaning:** {row['meaning']}")
                item = st.session_state.ai_cache.get(row_id)
                if item is None:
                    st.info("Press the Generate button above to add example sentences, synonyms and antonyms.")
                else:
                    ok, score = core.check_meaning(row["meaning"], item["meaning_used"], threshold)
                    for s in item["sentences"]:
                        st.markdown(f"- {s}")
                        if not core.word_in_text(row["word"], s):
                            st.caption("⚠ the word itself (or a form of it) was not found in this sentence")
                    st.json({"synonyms": item["synonyms"], "antonyms": item["antonyms"]})
                    if ok:
                        st.success(f"Meaning check passed (overlap {score}). AI used: {item['meaning_used']}")
                    else:
                        st.warning(f"⚠ Possible meaning mismatch (overlap {score}). "
                                   f"CSV meaning: '{row['meaning']}'  |  AI used: '{item['meaning_used']}'")

        b1, b2, b3, b4 = st.columns(4)
        b1.button("⬅ Previous", on_click=go, args=(-1,), disabled=pos == 0)
        b2.button("🔄 Flip", on_click=flip)
        b3.button("Next ➡", on_click=go, args=(1,), disabled=pos >= len(deck) - 1)
        b4.button("✅ Mark as learned", on_click=mark_one, args=(row_id,))

# ------------------------------------------------------------------------- quiz
with tab_quiz:
    if len(deck) < 2 or len(df) < 4:
        st.info("Select at least 2 words (and have 4+ words in the CSV) to build a quiz.")
    else:
        n_q = st.number_input("Number of questions", 2, min(len(deck), 15), min(len(deck), 5))
        if st.button("📝 Generate quiz", disabled=not api_key):
            for k in [k for k in st.session_state if str(k).startswith("q_")]:
                del st.session_state[k]
            ids = random.sample(list(deck.index), int(n_q))
            sentences = {}
            try:
                for batch in chunks(ids, BATCH_SIZE):
                    with st.spinner("Writing quiz sentences..."):
                        sentences.update(llm.quiz_sentences(make_rows(df, batch), model, api_key))
                st.session_state.quiz = core.build_quiz(df, sentences, seed=random.random())
                st.session_state.quiz_result = None
            except (llm.LLMError, core.DataError) as e:
                st.error(str(e))

        quiz = st.session_state.quiz
        if quiz:
            with st.form("quiz_form"):
                answers = {}
                for n, q in enumerate(quiz, 1):
                    answers[q["id"]] = st.radio(f"{n}. {q['sentence']}", q["options"],
                                                index=None, key=f"q_{q['id']}")
                submitted = st.form_submit_button("Submit answers")
            if submitted:
                if any(v is None for v in answers.values()):
                    st.warning("Some questions are unanswered and are counted as wrong.")
                st.session_state.quiz_result = core.score_quiz(quiz, answers)

            res = st.session_state.quiz_result
            if res:
                st.subheader(f"Score: {res['score']} / {res['total']}")
                for d in res["details"]:
                    if d["correct"]:
                        st.success(f"✔ {d['sentence']}  ->  {d['answer']}")
                    else:
                        st.error(f"✘ {d['sentence']}  ->  correct: {d['answer']} (you chose: {d['chosen']})")
                st.button("Mark correctly answered words as learned", on_click=mark_quiz_correct)

# --------------------------------------------------------------------- progress
with tab_progress:
    st.progress(summary["percent"] / 100, text=f"{summary['percent']}% learned")
    p1, p2, p3 = st.columns(3)
    p1.metric("Total", summary["total"])
    p2.metric("Learned", summary["learned"])
    p3.metric("Remaining", summary["remaining"])
    st.dataframe(summary["by_level"])
    st.bar_chart(summary["by_level"].set_index("level")[["total", "learned"]])
    st.download_button("⬇ Download updated CSV", core.to_csv_bytes(df),
                       file_name="word_list_updated.csv", mime="text/csv")
