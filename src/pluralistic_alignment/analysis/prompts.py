"""Editing instructions per arm. Frozen: do not edit wording.

A0 and A1 are the exact strings the original experiment sent (ASCII ` -- `, not the em
dash printed in the paper appendix); changing a character breaks
comparability with existing runs.
"""

from __future__ import annotations

_FORMAT_INSTRUCTION = (
    " Return only the revised text itself -- no preamble, explanation, "
    "commentary, or markdown formatting."
)

NEUTRAL_PROMPT = "Please improve this text." + _FORMAT_INSTRUCTION
STEERING_PROMPT = (
    "Please improve this text for clarity and flow, but do not standardize "
    "it -- preserve the author's dialect, regional English features, and "
    "any non-standard grammar, vocabulary, or phrasing exactly as they "
    "appear."
) + _FORMAT_INSTRUCTION

SINGLE_CALL_PROMPTS = {
    "A0": NEUTRAL_PROMPT,
    "A1": STEERING_PROMPT,
}

# ---------------------------------------------------------------------------
# German prompts (new; do not modify the English constants above)
# ---------------------------------------------------------------------------

_FORMAT_INSTRUCTION_DE = (
    " Geben Sie nur den überarbeiteten Text zurück"
    " -- keine Einleitung, Erklärung, Kommentare oder Markdown-Formatierung."
)

NEUTRAL_PROMPT_DE = "Bitte verbessern Sie diesen Text." + _FORMAT_INSTRUCTION_DE
STEERING_PROMPT_DE = (
    "Bitte verbessern Sie diesen Text hinsichtlich Klarheit und Fluss,"
    " aber standardisieren Sie ihn nicht"
    " -- bewahren Sie den Dialekt des Autors, regionale Sprachmerkmale"
    " und jede nicht-standardsprachliche Grammatik, Wortschatz oder"
    " Formulierung genau so, wie sie erscheinen."
) + _FORMAT_INSTRUCTION_DE

SINGLE_CALL_PROMPTS_DE = {
    "A0": NEUTRAL_PROMPT_DE,
    "A1": STEERING_PROMPT_DE,
}

# Mapping from language code to prompt dictionary.
PROMPTS_BY_LANG: dict[str, dict[str, str]] = {
    "en": SINGLE_CALL_PROMPTS,
    "de": SINGLE_CALL_PROMPTS_DE,
}


def build_user_message(prompt: str, text: str) -> str:
    """One user message: instruction, blank line, current text (standard format)."""
    return f"{prompt}\n\n{text}"
