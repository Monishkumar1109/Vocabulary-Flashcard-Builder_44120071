"""Everything that talks to the Groq API. The LLM is only used to WRITE text
(sentences, synonyms/antonyms, quiz sentences). It never counts or filters."""
from __future__ import annotations

import json
import os
from pathlib import Path

import core

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class LLMError(Exception):
    """A readable error message that can be shown directly in the UI."""


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def list_prompt_versions() -> list[str]:
    return sorted(p.name for p in PROMPT_DIR.glob("word_enrichment_system*.txt"))


def get_api_key() -> str | None:
    """Load Groq API key from Streamlit Secrets or local .env file."""

    try:
        import streamlit as st
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass

    try:
        from dotenv import load_dotenv

        env_path = Path(__file__).resolve().parent / ".env"
        load_dotenv(dotenv_path=env_path, override=False)

    except ImportError:
        pass

    key = os.getenv("GROQ_API_KEY")
    return key.strip() if key else None


def _chat(system: str, user: str, model: str, api_key: str) -> str:
    try:
        import groq
        from groq import Groq
    except ImportError:
        raise LLMError("The 'groq' package is not installed. Run: pip install -r requirements.txt")

    client = Groq(api_key=api_key, timeout=40)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
    except groq.AuthenticationError:
        raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.")
    except groq.RateLimitError:
        raise LLMError("Groq rate limit reached. Wait a minute and try again, or use fewer words.")
    except groq.APIConnectionError:
        raise LLMError("Could not reach the Groq API. Check your internet connection.")
    except groq.APIStatusError as e:
        raise LLMError(f"Groq API error {e.status_code}. Check that the model name '{model}' is valid.")
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"Unexpected error while calling Groq: {type(e).__name__}")

    content = resp.choices[0].message.content if resp.choices else None
    if not content:
        raise LLMError("The AI returned an empty reply. Please try again.")
    return content


def _ask_json(system, user, model, api_key, validator, retries: int = 1):
    last = None
    for _ in range(retries + 1):
        raw = _chat(system, user, model, api_key)
        try:
            return validator(core.parse_json_text(raw))
        except ValueError as e:
            last = e
    raise LLMError(f"The AI returned invalid output ({last}). Please try again.")


def _rows_json(rows: list[dict]) -> str:
    # Only the columns the prompt needs, never the whole CSV.
    keep = ("id", "word", "part_of_speech", "meaning")
    return json.dumps([{k: r[k] for k in keep} for r in rows], ensure_ascii=False)


def enrich_words(rows: list[dict], model: str, api_key: str, system_prompt_file: str) -> dict:
    """rows: [{id, word, part_of_speech, meaning}] -> {id: validated enrichment}"""
    system = load_prompt(system_prompt_file)
    user = load_prompt("word_enrichment_user.txt").replace("{WORDS_JSON}", _rows_json(rows))
    ids = [r["id"] for r in rows]
    validator = lambda payload: core.collect_results(  # noqa: E731
        payload, ids, lambda item, _i: core.validate_enrichment(item)
    )
    return _ask_json(system, user, model, api_key, validator)


def quiz_sentences(rows: list[dict], model: str, api_key: str) -> dict:
    """rows -> {id: sentence with exactly one blank}"""
    system = load_prompt("quiz_system.txt")
    user = load_prompt("quiz_user.txt").replace("{WORDS_JSON}", _rows_json(rows))
    ids = [r["id"] for r in rows]
    word_of = {r["id"]: r["word"] for r in rows}
    validator = lambda payload: core.collect_results(  # noqa: E731
        payload, ids, lambda item, i: core.validate_quiz_sentence(item.get("sentence"), word_of[i])
    )
    return _ask_json(system, user, model, api_key, validator)
