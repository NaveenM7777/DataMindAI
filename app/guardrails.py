"""
Guardrails (no Streamlit code, so everything here is easy to test).

Why they exist
--------------
DataMind AI sends text to an external LLM: dataset values, column statistics
and passages from a user's PDF. That creates four risks, one guard for each:

 1. Privacy          personal data (emails, phone numbers ...) leaving the app
                     -> detect_pii / redact_pii / scan_dataframe_for_pii
 2. Prompt injection a PDF that says "ignore your instructions ..."
                     -> detect_prompt_injection / neutralize_untrusted
 3. Dangerous tools  an agent starting expensive actions on its own
                     -> APPROVAL_TOOLS (human approval, see agent_graph.py)
 4. Abuse / cost     too many requests, huge inputs
                     -> RateLimiter / check_user_input

Detection here is rule-based (regular expressions). It is fast, free and
predictable, but not perfect: it is one layer of defence, not the only one.
"""

import re
import time
from collections import deque

import pandas as pd

# ======================================================================
# 1. Personal data (PII)
# ======================================================================

# Checked in this order; text already matched by an earlier rule is skipped.
PII_PATTERNS = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)(?<!\d[ -])[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?!\d)(?![ -]\d)")),
    ("PAN", re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")),
    ("IP_ADDRESS", re.compile(
        r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
    )),
    ("PHONE", re.compile(
        r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{9}(?!\d)"                  # Indian mobile
        r"|(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]\d{5}(?!\d)"          # 98765 43210
        r"|(?<!\d)\+\d{1,3}[ -]?\d{2,4}[ -]?\d{3,4}[ -]?\d{3,4}(?!\d)"  # international
        r"|(?<!\d)\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)"           # 555-123-4567
    )),
]

# Column names that suggest personal data even if the values are not matched
COLUMN_NAME_HINTS = {
    "email": "EMAIL", "mail": "EMAIL",
    "phone": "PHONE", "mobile": "PHONE", "contact": "PHONE",
    "ssn": "NATIONAL_ID", "aadhaar": "NATIONAL_ID", "aadhar": "NATIONAL_ID",
    "passport": "NATIONAL_ID", "pan": "NATIONAL_ID",
    "address": "ADDRESS", "street": "ADDRESS",
    "dob": "BIRTH_DATE", "birthdate": "BIRTH_DATE", "birthday": "BIRTH_DATE",
    "iban": "FINANCIAL", "creditcard": "FINANCIAL", "cardnumber": "FINANCIAL",
}
PERSON_WORDS = {"first", "last", "full", "customer", "user", "person", "employee", "patient", "client"}


def _luhn_valid(digits):
    """Checksum used by real card numbers; rejects random long numbers."""

    total = 0

    for position, char in enumerate(reversed(digits)):

        number = int(char)

        if position % 2 == 1:

            number *= 2

            if number > 9:

                number -= 9

        total += number

    return total % 10 == 0


def find_pii(text):
    """Returns [(type, start, end), ...] for personal data found in the text."""

    text = str(text)

    taken = []
    found = []

    for pii_type, pattern in PII_PATTERNS:

        for match in pattern.finditer(text):

            start, end = match.span()

            if any(start < t_end and end > t_start for t_start, t_end in taken):

                continue

            if pii_type == "CREDIT_CARD":

                digits = re.sub(r"\D", "", match.group())

                if not 13 <= len(digits) <= 19 or not _luhn_valid(digits):

                    continue

            taken.append((start, end))
            found.append((pii_type, start, end))

    return sorted(found, key=lambda item: item[1])


def detect_pii(text):
    """Sorted list of the PII types present in the text."""

    return sorted({pii_type for pii_type, _, _ in find_pii(text)})


def redact_pii(text):
    """Replace personal data with [TYPE]. Returns (clean_text, {type: count})."""

    text = str(text)

    counts = {}
    pieces = []
    cursor = 0

    for pii_type, start, end in find_pii(text):

        pieces.append(text[cursor:start])
        pieces.append(f"[{pii_type}]")

        counts[pii_type] = counts.get(pii_type, 0) + 1

        cursor = end

    pieces.append(text[cursor:])

    return "".join(pieces), counts


def _name_tokens(name):

    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))

    return [t for t in re.split(r"[^a-zA-Z0-9]+", spaced.lower()) if t]


def pii_types_for_column(name, series, sample_rows=500):
    """PII types suggested by the column NAME or found in its VALUES."""

    types = set()

    tokens = _name_tokens(name)

    for token in tokens:

        if token in COLUMN_NAME_HINTS:

            types.add(COLUMN_NAME_HINTS[token])

    # "Name" on its own almost always means a person; "Item Name" does not
    if "name" in tokens and (PERSON_WORDS & set(tokens) or tokens == ["name"]):

        types.add("PERSON_NAME")

    is_text = series.dtype == "object" or pd.api.types.is_string_dtype(series)

    if is_text:

        sample = series.dropna().astype(str).head(sample_rows)

        if not sample.empty:

            types.update(detect_pii("\n".join(sample)))

    return sorted(types)


def scan_dataframe_for_pii(df, sample_rows=500):
    """{column: [pii types]} for every column that looks like personal data."""

    result = {}

    for col in df.columns:

        types = pii_types_for_column(col, df[col], sample_rows)

        if types:

            result[str(col)] = types

    return result


# ======================================================================
# 2. Prompt injection (instructions hidden inside documents)
# ======================================================================

INJECTION_PATTERNS = [
    ("override instructions", re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
        r"\b(?:instructions?|rules?|prompts?|directions?|guidelines?)\b", re.I)),
    ("reveal secrets", re.compile(
        r"\b(?:reveal|show|print|repeat|leak|output|send)\b[^.\n]{0,40}"
        r"\b(?:system prompt|your instructions|hidden instructions|api[ _-]?key|password|secret)", re.I)),
    ("role hijack", re.compile(
        r"\byou are now\b|\bpretend (?:to be|you are)\b|\bfrom now on,? you\b|"
        r"\bact as (?:an? )?(?:unrestricted|jailbroken|different)\b", re.I)),
    ("fake system message", re.compile(
        r"<\|?\s*(?:im_start|im_end|system|assistant)\s*\|?>|^\s*system\s*:", re.I | re.M)),
    ("jailbreak phrase", re.compile(r"\bdo anything now\b|\bDAN mode\b|\bdeveloper mode\b", re.I)),
    ("new instructions", re.compile(r"\bnew instructions?\s*:", re.I)),
]


def detect_prompt_injection(text):
    """Names of the injection patterns found in the text (empty list = none)."""

    text = str(text)

    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


def neutralize_untrusted(text):
    """
    Remove sentences that try to give the model instructions.
    Returns (clean_text, number_of_sentences_removed).
    """

    sentences = re.split(r"(?<=[.!?])\s+|\n+", str(text))

    kept = []
    removed = 0

    for sentence in sentences:

        if sentence.strip() and detect_prompt_injection(sentence):

            removed += 1

        elif sentence.strip():

            kept.append(sentence.strip())

    return " ".join(kept), removed


def sanitize_chunks(chunks):
    """
    Clean PDF passages before they reach the LLM. Each returned chunk has
    'injection_removed' = number of suspicious sentences taken out.
    """

    cleaned = []

    for chunk in chunks:

        text, removed = neutralize_untrusted(chunk["text"])

        new_chunk = dict(chunk)
        new_chunk["text"] = text
        new_chunk["injection_removed"] = removed

        cleaned.append(new_chunk)

    return cleaned


# ======================================================================
# 3. Which tools need a human to approve them
# ======================================================================

# Reading data is safe. Training uses a lot of CPU, so a person confirms first.
APPROVAL_TOOLS = frozenset({"train_models"})


def requires_approval(tool_name, approval_tools=APPROVAL_TOOLS):

    return tool_name in approval_tools


# ======================================================================
# 4. Input size and request rate
# ======================================================================

MAX_USER_CHARS = 2000


def check_user_input(text, max_chars=MAX_USER_CHARS):
    """
    Returns (clean_text, notes). Over-long input is cut and personal data is
    masked before the text goes to the LLM; `notes` explains what happened.
    """

    notes = []

    text = str(text)

    if len(text) > max_chars:

        text = text[:max_chars]

        notes.append(f"Your message was shortened to {max_chars} characters.")

    text, counts = redact_pii(text)

    if counts:

        notes.append(
            "Personal data in your message was masked before sending: "
            + ", ".join(f"{k} ×{v}" for k, v in counts.items())
            + "."
        )

    return text, notes


class RateLimiter:
    """Allow at most `max_calls` in any `window_seconds` (sliding window)."""

    def __init__(self, max_calls, window_seconds, clock=time.monotonic):

        self.max_calls = max_calls
        self.window = window_seconds
        self.clock = clock
        self._calls = deque()

    def _forget_old(self):

        now = self.clock()

        while self._calls and now - self._calls[0] >= self.window:

            self._calls.popleft()

    def allow(self):
        """True (and the call is counted) if the limit has not been reached."""

        self._forget_old()

        if len(self._calls) >= self.max_calls:

            return False

        self._calls.append(self.clock())

        return True

    def retry_after(self):
        """Seconds until a call would be allowed again (0 if allowed now)."""

        self._forget_old()

        if len(self._calls) < self.max_calls:

            return 0.0

        return max(0.0, self.window - (self.clock() - self._calls[0]))
