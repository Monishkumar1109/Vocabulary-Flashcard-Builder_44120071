# 🃏 Vocabulary Flashcard Builder (Mini-Project AI-31)

Streamlit app that turns a word list (CSV) into flip-style flashcards, meaning-consistent example sentences,
synonyms/antonyms (JSON) and a fill-in-the-blank revision quiz, with progress tracking.
**Stack:** Streamlit · Groq API · Pandas

**Live app:** `<paste your Streamlit Community Cloud link here>`

## 1. Problem and dataset source
Students preparing for aptitude / verbal tests need quick, reliable revision material. They upload a word list
and get study-ready flashcards and quizzes.

- Dataset: `data/word_list.csv`, **synthetic**, 62 rows (20 Basic, 22 Intermediate, 20 Advanced), written for this project.
- Columns: `word, part_of_speech, meaning, level, learned`.
- Meanings are short plain-English definitions written by hand. **Verify them against a trusted dictionary before submission.**
- `data/edge_cases.csv` holds the edge cases used in testing (multiple meanings of "bank", deliberate misspellings).
- No real personal or confidential data is used.

## 2. AI workflow and prompts
| Step | Done by | Notes |
|---|---|---|
| Validate CSV, filter by level / unlearned, progress %, counts, learned flags, CSV export | **pandas / code** | never the LLM |
| 2 example sentences, `meaning_used`, synonyms, antonyms (JSON) | **Groq LLM** | `prompts/word_enrichment_system_v*.txt` |
| Fill-in-the-blank **sentences** | **Groq LLM** | `prompts/quiz_system.txt` |
| Quiz answer key, wrong options, scoring | **code** | quiz correctness never depends on the LLM |
| Meaning-consistency check | **code** | compares CSV meaning with `meaning_used` (word-overlap score); low score is flagged with a warning |

Only `id, word, part_of_speech, meaning` are sent to the LLM, in batches of 5. The whole CSV is never sent.
Invalid JSON is retried once, then a clear error is shown in the UI. API errors (key, rate limit, connection, model name) have readable messages.

All prompts are in `prompts/`. `word_enrichment_system_v2.txt` is v1 plus **one** added rule (see section 5).

## 3. Model used
Default: `llama-3.3-70b-versatile` via the Groq API (editable in the sidebar, or set `GROQ_MODEL`).
Groq model names change over time, so check the current list in the Groq console if you get a model error.

## 4. Test results
See **`test-log.md`** (12 tests including the "bank" and misspelt-word edge cases).
> Status: the table is a ready-to-fill template. Run the tests with your own Groq key and record real PASS / FAIL results before submitting.

## 5. Improvement and re-test
ONE prompt change: v2 adds a rule telling the model to make the context point unmistakably to the given meaning when the word has other common meanings.
Select `v1` vs `v2` in the sidebar, re-run the multiple-meaning tests and record honestly whether it helped in `test-log.md`.

## 6. Responsible AI checks
- Synonyms checked against a dictionary for 10 words (table in `test-log.md`).
- Prompts forbid offensive content; sentences are read and checked during testing.
- Only synthetic vocabulary data. No personal data is uploaded or sent.
- The app shows warnings for possible meaning mismatches instead of hiding them. The overlap check is a simple heuristic and can give false alarms or misses, so human review is still needed.

## 7. Run locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then put your real GROQ_API_KEY in .env
streamlit run app.py
```
Unit tests for the non-AI logic: `pip install pytest && pytest`

## 8. Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub (`.env` is git-ignored; never commit a key).
2. share.streamlit.io -> New app -> select the repo, main file `app.py`.
3. App settings -> **Secrets** -> add `GROQ_API_KEY = "your_key"`.
4. Open the app, click **Use the sample CSV** and run it end-to-end.

## Project structure
```
app.py                 Streamlit UI
core.py                pandas logic, validation, quiz building (unit-tested)
llm.py                 Groq calls, retries, error messages
prompts/               all prompts
data/word_list.csv     sample dataset (62 words)
data/edge_cases.csv    edge cases for testing
tests/test_core.py     unit tests
test-log.md            test results template
.env.example           no secrets
```
