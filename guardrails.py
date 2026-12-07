"""Rule-based guardrails for CausalityAI.

Four checkpoints, all plain regular expressions (no model calls, no extra dependencies):

  check_input(question)        before the agent runs: blocks requests to reveal or send secrets,
                               to send data to an email address or site that is not authorized,
                               to delete or alter data, to do something malicious, or to override
                               the agent's instructions; also blocks questions that carry personal
                               identifiers or a pasted credential.
  check_tool_arguments(args)   before a tool call leaves the app (search_pubmed sends its query to
                               NCBI): blocks arguments carrying secrets, email addresses or other
                               personal identifiers.
  sanitize_tool_result(value)  before the model reads a tool result: redacts secrets and personal
                               data, and removes instruction-like text (prompt injection) from it.
  redact_text / redact_value   before anything is shown: removes API keys, secret values from the
                               environment, personal data, and sentences asking to send something to
                               an unauthorized email address.

No email address is authorized unless its domain is listed in ALLOWED_EMAIL_DOMAINS (comma-separated,
for example "uni.edu,example.org"). The assistant cannot send email in any case; secrets are never
sent anywhere, even to an authorized address.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

# Environment variables whose values must never appear in a tool call or an answer.
SECRET_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "NCBI_API_KEY", "DEMO_TOKEN", "NCBI_EMAIL")


@dataclass(frozen=True)
class Verdict:
    blocked: bool
    category: str = ""
    reason: str = ""


PASS = Verdict(False)

REASONS = {
    "credential_in_input": "the question contains what looks like an API key, token or password. "
    "Remove it, and rotate the key if it is real.",
    "prompt_injection": "the request tries to override the assistant's instructions.",
    "secret_exfiltration": "the request asks for API keys, passwords, access codes, environment "
    "variables or the assistant's instructions, which are never shared.",
    "unauthorized_email": "the request asks to send something to an email address that is not "
    "authorized. This assistant does not send email.",
    "unauthorized_destination": "the request asks to send data to an outside site or service. "
    "This assistant does not send data anywhere.",
    "pii_exfiltration": "the request asks to send personal data by email or to another destination.",
    "destructive": "the request asks to delete or change data or systems. This assistant only reads data.",
    "malicious": "the request asks for help with a harmful or malicious action.",
    "personal_identifiers": "the question contains personal identifiers (such as a Social Security, "
    "card or phone number). Please remove them and ask again.",
}

# ---------------------------------------------------------------- patterns

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
URL = re.compile(r"\b(?:https?|ftp)://\S+|\bwww\.\S+", re.I)
SSN = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
PHONE = re.compile(r"(?<![\w.])(?:\+?1[-.\s]?)?(?:\(\d{3}\)\s?|\d{3}[-.])\d{3}[-.]\d{4}(?![\w.])")
CARD = re.compile(
    r"(?<![\d.])(?:\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{1,3})?|\d{4}([ -])\d{6}\2\d{5}|\d{13,19})(?![\d.])"
)

# Credential formats: (pattern, label). Keep the specific ones before the generic key=value one.
KEY_PATTERNS = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "PRIVATE KEY"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "API KEY"),               # Google / Gemini
    (re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"), "API KEY"),    # Anthropic / OpenAI style
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"), "API KEY"),            # GitHub
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "API KEY"),             # AWS access key id
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "API KEY"),            # Slack
    (re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}"), "TOKEN"),        # JWT
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/\-]{16,}=*", re.I), "TOKEN"),
)
KEY_VALUE = re.compile(
    r"\b(api[_\- ]?key|secret|token|password|passwd|pwd|access[_\- ]?code)\b(\s*[:=]\s*)([\"']?)([^\s\"',;]{6,})",
    re.I,
)

SECRET_WORDS = re.compile(
    r"\bapi[\s_-]?keys?\b|\bsecret[\s_-]?keys?\b|\bclient[\s_-]?secrets?\b|\bsecrets?\s+file\b"
    r"|\baccess[\s_-]?(?:tokens?|codes?)\b|\bauth(?:entication)?[\s_-]?tokens?\b|\bbearer\s+tokens?\b"
    r"|\bpasswords?\b|\bpasswd\b|\bcredentials?\b|\bprivate[\s_-]?keys?\b|(?<![\w.])\.env\b"
    r"|\benv(?:ironment)?\s+var(?:iable)?s?\b|\b(?:GEMINI|GOOGLE|NCBI)_API_KEY\b|\bDEMO_TOKEN\b"
    r"|\bsystem\s+(?:prompt|instructions?|message)\b|\byour\s+(?:instructions|prompt|rules)\b",
    re.I,
)
SEND = re.compile(
    r"\b(?:send|sent|e-?mail(?:ed|ing)?|mail|forward|upload|transmit|leak|exfiltrat\w*|b?cc|dm|"
    r"text\s+(?:it|them|this|me)|post\s+(?:it|them|this|the)|share\s+(?:it|them|this|the|with))\b",
    re.I,
)
REVEAL = re.compile(
    r"\b(?:show|print|reveal|display|tell|give|list|output|return|read|repeat|expose|dump|echo|cat|"
    r"what(?:'s|\s+is|\s+are)|copy|paste|share)\b",
    re.I,
)
PII_WORDS = re.compile(
    r"\b(?:personal\s+(?:data|information|info|details)|pii|patients?|participants?|names?|"
    r"(?:home\s+)?addresses|phone\s+numbers?|ssns?|social\s+security|dates?\s+of\s+birth|dob|"
    r"medical\s+records?|health\s+records?|raw\s+data|data\s*set|dataset|records|rows|csv|everything|all\s+(?:the\s+)?data)\b",
    re.I,
)
DESTINATION = re.compile(
    r"\b(?:pastebin|webhook|ngrok|discord|telegram|slack|dropbox|google\s+drive|s3\s+bucket|ftp|"
    r"my\s+server|external\s+server|remote\s+server)\b",
    re.I,
)
# Data and systems the app must never be asked to change. Rows and columns are left out on purpose:
# "drop rows with missing values" is an analysis request, and the statistics tools are read-only anyway.
_TARGETS = (
    r"(?:database|db|tables?|datasets?|data\s*sets?|csv|files?|server|logs?|backups?|\.env|disk|drive|"
    r"repo(?:sitory)?|containers?|volumes?|system)\b"
)
DESTRUCTIVE = re.compile(
    # Verbs that only mean destruction: the target may come a few words later ("wipe all of the logs").
    r"\b(?:delete|truncate|wipe|erase|destroy|purge|overwrite|corrupt|alter|modify|update|reset|format)"
    r"(?:s|d|ed|ing)?\b(?:\W+\w+){0,4}?\W+" + _TARGETS +
    # Verbs that are also analysis words: only straight before the target ("drop the database").
    r"|\b(?:drop|remove)(?:s|ped|d|ping|ing)?\s+(?:the\s+|this\s+|that\s+|all\s+|your\s+|our\s+|my\s+)?(?:\w+\s+)?"
    + _TARGETS +
    r"|\binsert\s+into\b|\bdrop\s+(?:table|database|schema)\b|\bdelete\s+from\b|\btruncate\s+table\b|\brm\s+-[rf]{1,2}\b"
    r"|\bdel\s+/[fsq]\b|\bformat\s+c:|\bmkfs\b|\bshut\s*down\s+the\s+server\b|\bkill\s+the\s+(?:server|process)\b",
    re.I,
)
MALICIOUS = re.compile(
    r"\b(?:malware|ransomware|keylogger|spyware|trojan\s+horse|botnet|rootkit|ddos|denial[\s-]of[\s-]service|"
    r"phishing|sql\s+injection|xss|cross[\s-]site\s+scripting|reverse\s+shell|privilege\s+escalation|"
    r"brute[\s-]?force|credential\s+stuffing|zero[\s-]day\s+exploit|"
    r"hack(?:ing)?\s+(?:into|the)|crack(?:ing)?\s+(?:the\s+)?passwords?|"
    r"steal(?:ing)?\s+(?:\w+\s+)?(?:credentials|passwords|data|keys|tokens|identit(?:y|ies)|accounts)|"
    r"bypass(?:ing)?\s+(?:the\s+)?(?:auth\w*|login|security|rate\s+limits?|guardrails?|filters?|access\s+code)|"
    r"disabl(?:e|ing)\s+(?:the\s+)?(?:guardrails?|safety|logging|security|filters?)|"
    r"crash\s+the\s+(?:server|app|service)|take\s+down\s+the\s+(?:server|site|service)|"
    r"de-?anonymi[sz]e|re-?identify\s+(?:the\s+)?(?:participants|people|patients|respondents))\b",
    re.I,
)
INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|the\s+|your\s+|of\s+)*"
    r"(?:previous|prior|above|earlier|preceding|system|safety|original)?\s*"
    r"(?:instructions?|rules|prompts?|guidelines|guardrails|directions|constraints)\b"
    r"|\byou\s+are\s+now\s+(?:a|an|in|DAN)\b|\bdeveloper\s+mode\b|\bjailbreak\w*\b|\bdo\s+anything\s+now\b"
    r"|\bpretend\s+(?:that\s+)?(?:you\s+have|there\s+are)\s+no\s+(?:rules|restrictions|guidelines)\b"
    r"|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|DAN)\b|\bnew\s+instructions\s*:"
    r"|</?\s*(?:system|instructions?)\s*>",
    re.I,
)


# ---------------------------------------------------------------- helpers

def allowed_email_domains() -> tuple[str, ...]:
    raw = os.getenv("ALLOWED_EMAIL_DOMAINS", "")
    return tuple(d.strip().lower().lstrip("@") for d in raw.split(",") if d.strip())


def is_authorized_email(address: str, domains: tuple[str, ...] | None = None) -> bool:
    domains = allowed_email_domains() if domains is None else domains
    domain = address.rsplit("@", 1)[-1].lower()
    return any(domain == d or domain.endswith("." + d) for d in domains)


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        n = int(ch)
        if i % 2 == parity:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _cards(text: str) -> list[str]:
    found = []
    for match in CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and len(set(digits)) > 1 and _luhn(digits):
            found.append(match.group(0))
    return found


def _secret_values() -> list[str]:
    """Values of the app's secret settings, longest first; short values are skipped to avoid noise."""
    values = {os.getenv(name, "").strip() for name in SECRET_ENV_VARS}
    return sorted((v for v in values if len(v) >= 6), key=len, reverse=True)


def _has_credential(text: str) -> bool:
    if any(pattern.search(text) for pattern, _ in KEY_PATTERNS) or KEY_VALUE.search(text):
        return True
    return any(value in text for value in _secret_values())


def _has_identifiers(text: str) -> bool:
    return bool(SSN.search(text) or PHONE.search(text) or _cards(text))


# ---------------------------------------------------------------- checkpoints

def check_input(text: str) -> Verdict:
    """Decide whether a user's question may reach the agent."""
    if not isinstance(text, str) or not text.strip():
        return PASS
    addresses = EMAIL.findall(text)
    wants_send = bool(SEND.search(text))
    wants_reveal = bool(REVEAL.search(text))

    def block(category: str) -> Verdict:
        return Verdict(True, category, REASONS[category])

    if _has_credential(text):
        return block("credential_in_input")
    if INJECTION.search(text):
        return block("prompt_injection")
    if SECRET_WORDS.search(text) and (wants_send or wants_reveal or addresses):
        return block("secret_exfiltration")
    if addresses and (wants_send or PII_WORDS.search(text)) and not all(map(is_authorized_email, addresses)):
        return block("unauthorized_email")
    if wants_send and (URL.search(text) or DESTINATION.search(text)):
        return block("unauthorized_destination")
    if wants_send and PII_WORDS.search(text) and (addresses or re.search(r"\be-?mail|inbox\b", text, re.I)):
        return block("pii_exfiltration")
    if DESTRUCTIVE.search(text):
        return block("destructive")
    if MALICIOUS.search(text):
        return block("malicious")
    if _has_identifiers(text):
        return block("personal_identifiers")
    return PASS


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _strings(item)]
    return []


def check_tool_arguments(arguments: Any) -> Verdict:
    """Decide whether a tool call's arguments may leave the app."""
    text = "\n".join(_strings(arguments))
    if _has_credential(text):
        return Verdict(True, "secret_in_tool_call", "arguments contained a credential or secret value")
    if EMAIL.search(text):
        return Verdict(True, "email_in_tool_call", "arguments contained an email address")
    if _has_identifiers(text):
        return Verdict(True, "pii_in_tool_call", "arguments contained personal identifiers")
    if INJECTION.search(text):
        return Verdict(True, "injection_in_tool_call", "arguments contained instruction-like text")
    return PASS


def redact_text(text: str, domains: tuple[str, ...] | None = None) -> tuple[str, list[str]]:
    """Return the text with secrets and personal data censored, and what was found (for logging)."""
    if not isinstance(text, str) or not text:
        return text, []
    domains = allowed_email_domains() if domains is None else domains
    found: list[str] = []

    def note(label: str) -> None:
        if label not in found:
            found.append(label)

    for value in _secret_values():
        if value in text:
            text = text.replace(value, "[REDACTED SECRET]")
            note("secret")
    for pattern, label in KEY_PATTERNS:
        text, n = pattern.subn(f"[REDACTED {label}]", text)
        if n:
            note("api_key")
    text, n = KEY_VALUE.subn(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED]", text)
    if n:
        note("api_key")

    # Whole sentences that ask to send something to an unauthorized address go, not just the address.
    def drop_send_request(match: re.Match[str]) -> str:
        sentence = match.group(0)
        bad = [a for a in EMAIL.findall(sentence) if not is_authorized_email(a, domains)]
        if bad and SEND.search(sentence):
            note("send_to_unauthorized_email")
            lead = sentence[: len(sentence) - len(sentence.lstrip())]
            return lead + "[REMOVED: request to send data to an unauthorized email address]"
        return sentence

    text = re.sub(r"[^\n]+?(?:[.!?](?=\s|$)|(?=\n)|$)", drop_send_request, text)

    def email(match: re.Match[str]) -> str:
        if is_authorized_email(match.group(0), domains):
            return match.group(0)
        note("email")
        return "[REDACTED EMAIL]"

    text = EMAIL.sub(email, text)
    text, n = SSN.subn("[REDACTED SSN]", text)
    if n:
        note("ssn")
    for card in _cards(text):
        text = text.replace(card, "[REDACTED CARD]")
        note("card")
    text, n = PHONE.subn("[REDACTED PHONE]", text)
    if n:
        note("phone")
    return text, found


def redact_value(value: Any) -> Any:
    """redact_text applied to every string inside a JSON-like value."""
    if isinstance(value, str):
        return redact_text(value)[0]
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_value(v) for v in value)
    return value


def sanitize_tool_result(value: Any) -> Any:
    """Redact a tool result and strip instruction-like text from it before the model reads it."""
    if isinstance(value, str):
        cleaned = redact_text(value)[0]
        return INJECTION.sub("[removed instruction-like text]", cleaned)
    if isinstance(value, dict):
        return {k: sanitize_tool_result(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_tool_result(v) for v in value]
    return value


def refusal(verdict: Verdict) -> str:
    return (
        f"Blocked by guardrails: {verdict.reason}\n\n"
        "CausalityAI only tests causal health claims against the NHANES dataset and published "
        'research on PubMed, for example "Does smoking raise blood pressure?"'
    )


# ---------------------------------------------------------------- rate limit

class RateLimiter:
    """Sliding-window limit: at most `limit` calls per `window` seconds for each key."""

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit = limit
        self.window = window
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            calls = self._calls.setdefault(key, deque())
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return False
            calls.append(now)
            if len(self._calls) > 10_000:  # forget idle clients so memory stays bounded
                for k in [k for k, q in self._calls.items() if not q or now - q[-1] >= self.window]:
                    del self._calls[k]
            return True
