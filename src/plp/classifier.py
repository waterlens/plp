"""GPT-compatible classifier.

Calls any OpenAI-compatible ``/chat/completions`` endpoint and classifies
a paper against the configured taxonomy. Output is validated locally
(we never mark a paper as successfully classified unless the JSON
payload passes the rules). On invalid output we retry once with a
stricter "repair" prompt, then record a recoverable failure.

Cache invalidation works by computing a SHA-256 over every input that
affects the classifier's answer: normalized title, abstract, venue,
year, the taxonomy (label + description, in order), the prompt version,
and the model name. If any of these change, the stored hash stops
matching the freshly-computed hash and the paper is reclassified.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from plp.config import ClassifierConfig
from plp.models import Classification
from plp.normalize import normalize_title


log = logging.getLogger("plp.classifier")


CLASSIFIER_SYSTEM_PROMPT = """\
You classify Programming Languages (PL) research papers. Programming
Languages is the computer-science research area covering topics such
as type systems, semantics, verification, compilers, program analysis,
concurrency, language design, and related subfields.

You will be given a paper's title, abstract, venue, and year. You must
pick exactly one primary topic and up to three secondary topics from
the provided list of allowed labels. You must not invent labels.

Classify by the paper's main technical contribution. Title and
abstract are primary evidence; venue is only weak evidence. If the
paper is not clearly PL-related, or information is insufficient to
decide, return the primary topic "uncategorized".

Return ONLY a single JSON object with EXACTLY these fields and no
prose before or after:

{
  "topic": "<one allowed label>",
  "secondary_topics": ["<allowed label>", ...],
  "confidence": <number between 0 and 1>,
  "reason": "<one concise sentence>",
  "keywords": ["<string>", ...]
}

Rules:
- "topic" must be exactly one label from the allowed list.
- "secondary_topics" may be empty; at most 3 labels; must not contain
  the primary "topic".
- "confidence" is a number in [0, 1].
- "reason" is a single concise sentence explaining the primary topic.
- "keywords" is an array of short string keywords (may be empty).
- Use only labels from the allowed list; never invent new labels.
"""


CLASSIFIER_REPAIR_PROMPT = """\
Your previous response was not valid. Return ONLY a single JSON object
with EXACTLY these fields and no prose before or after:

{
  "topic": "<one allowed label>",
  "secondary_topics": ["<allowed label>", ...],
  "confidence": <number between 0 and 1>,
  "reason": "<one concise sentence>",
  "keywords": ["<string>", ...]
}

Use only labels from the allowed list. secondary_topics may be empty
but must not contain the primary topic or more than 3 labels.
"""


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)
_FIRST_OBJECT_RE = re.compile(r"\{[\s\S]*\}")


@dataclass
class ClassifierInputs:
    """All inputs used to classify a paper and to compute its hash."""

    normalized_title: str
    abstract: str
    venue: str
    year: str  # empty string if unknown


def taxonomy_hash(taxonomy: list[dict[str, str]]) -> str:
    """Hash the taxonomy in label order, including descriptions."""
    material = json.dumps(
        [(t.get("label", ""), t.get("description", "")) for t in taxonomy],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def compute_input_hash(
    *,
    inputs: ClassifierInputs,
    prompt_version: str,
    model: str,
    taxonomy_hash_value: str,
) -> str:
    """Stable hash covering every field that affects classifier output."""
    material = json.dumps(
        {
            "t": inputs.normalized_title,
            "a": inputs.abstract or "",
            "v": inputs.venue or "",
            "y": inputs.year or "",
            "p": prompt_version,
            "m": model,
            "x": taxonomy_hash_value,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def paper_inputs_from_row(row: Any) -> ClassifierInputs:
    """Extract classification inputs from a SQLite row (or dict-like)."""
    title = row["title"] if "title" in row.keys() else row.get("title", "")
    abstract = (
        row["abstract"] if "abstract" in row.keys() else row.get("abstract", "")
    ) or ""
    venue = (row["venue"] if "venue" in row.keys() else row.get("venue", "")) or ""
    year = row["year"] if "year" in row.keys() else row.get("year", None)
    return ClassifierInputs(
        normalized_title=normalize_title(title),
        abstract=abstract,
        venue=venue,
        year=str(year) if year is not None else "",
    )


def _build_user_message(
    inputs: ClassifierInputs, taxonomy: list[dict[str, str]]
) -> str:
    label_lines = "\n".join(
        f"- {t['label']}: {t.get('description', '')}" for t in taxonomy
    )
    return (
        f"Allowed topic labels (use only these, copy them verbatim):\n"
        f"{label_lines}\n\n"
        f"Paper metadata:\n"
        f"- title: {inputs.normalized_title or '(unknown)'}\n"
        f"- venue: {inputs.venue or '(unknown)'}\n"
        f"- year: {inputs.year or '(unknown)'}\n"
        f"- abstract: {inputs.abstract or '(not available)'}\n\n"
        "Return the JSON object described in the system prompt."
    )


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    """Best-effort JSON extraction from a chat completion string."""
    if not text:
        return None
    # 1) Raw parse.
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    # 2) Fenced code block.
    m = _JSON_FENCE_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # 3) First balanced {...} substring.
    m = _FIRST_OBJECT_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


def validate_classification(
    data: Any, allowed_labels: list[str]
) -> tuple[Optional[Classification], Optional[str]]:
    """Validate a classifier payload. Returns ``(Classification, None)`` on
    success, ``(None, reason)`` on failure.

    Accepts either ``topic`` or ``primary_topic`` and canonicalizes to
    ``topic``.
    """
    if not isinstance(data, dict):
        return None, "not a JSON object"

    topic = data.get("topic")
    if topic is None:
        topic = data.get("primary_topic")
    if not isinstance(topic, str) or not topic.strip():
        return None, "missing primary topic"
    topic = topic.strip()
    if topic not in allowed_labels:
        return None, f"unknown primary topic {topic!r}"

    secondary_raw = data.get("secondary_topics", [])
    if secondary_raw is None:
        secondary_raw = []
    if not isinstance(secondary_raw, list):
        return None, "secondary_topics must be a list"
    secondary: list[str] = []
    for s in secondary_raw:
        if not isinstance(s, str):
            return None, "secondary_topics entries must be strings"
        s = s.strip()
        if not s:
            continue
        if s not in allowed_labels:
            return None, f"unknown secondary topic {s!r}"
        if s == topic:
            return None, "secondary_topics must not include primary topic"
        if s not in secondary:
            secondary.append(s)
    if len(secondary) > 3:
        return None, "secondary_topics must contain at most 3 labels"

    confidence = data.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None, "confidence must be numeric"
    confidence = float(confidence)
    if not (0.0 <= confidence <= 1.0):
        return None, "confidence must be in [0, 1]"

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, "reason must be a non-empty string"

    keywords_raw = data.get("keywords", [])
    if keywords_raw is None:
        keywords_raw = []
    if not isinstance(keywords_raw, list):
        return None, "keywords must be a list"
    keywords: list[str] = []
    for k in keywords_raw:
        if not isinstance(k, str):
            return None, "keywords entries must be strings"
        k = k.strip()
        if k:
            keywords.append(k)

    return (
        Classification(
            topic=topic,
            secondary_topics=secondary,
            confidence=confidence,
            reason=reason.strip(),
            keywords=keywords,
        ),
        None,
    )


class ClassifierError(Exception):
    """Raised for classifier network/validation failures."""


class Classifier:
    """Simple OpenAI-compatible chat-completions client."""

    def __init__(
        self,
        cfg: ClassifierConfig,
        *,
        taxonomy: list[dict[str, str]],
        api_key: Optional[str],
        http_client: Optional[httpx.Client] = None,
    ):
        self.cfg = cfg
        self.taxonomy = taxonomy
        self.allowed_labels = [t["label"] for t in taxonomy]
        self.api_key = api_key
        self._own_client = http_client is None
        self._client = http_client or httpx.Client(timeout=cfg.timeout_seconds)

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "Classifier":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------

    def _post_chat(self, messages: list[dict[str, str]]) -> str:
        """POST to ``/chat/completions`` and return the raw message text."""
        if not self.api_key:
            raise ClassifierError(
                "classifier API key not set (set GPT_API_KEY or config.classifier.api_key)"
            )
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
        }
        if self.cfg.structured_json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                try:
                    return data["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError, TypeError) as e:
                    raise ClassifierError(f"unexpected response shape: {e}") from e
            except httpx.HTTPError as e:
                last_error = e
                log.warning("classifier request failed (attempt %d): %s", attempt, e)
                continue
        raise ClassifierError(f"classifier request failed: {last_error}")

    def classify(
        self, inputs: ClassifierInputs
    ) -> tuple[Optional[Classification], Optional[str]]:
        """Classify one paper. Returns ``(Classification, None)`` or ``(None, error)``."""
        user = _build_user_message(inputs, self.taxonomy)
        messages = [
            {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            text = self._post_chat(messages)
        except ClassifierError as e:
            return None, str(e)

        data = _extract_json(text)
        result, err = validate_classification(data, self.allowed_labels)
        if result is not None:
            return result, None

        # Repair attempt: one more shot with a stricter prompt.
        log.info("classifier output invalid (%s); retrying with repair prompt", err)
        repair_messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": CLASSIFIER_REPAIR_PROMPT},
        ]
        try:
            text2 = self._post_chat(repair_messages)
        except ClassifierError as e:
            return None, f"repair failed: {e}"
        data2 = _extract_json(text2)
        result2, err2 = validate_classification(data2, self.allowed_labels)
        if result2 is not None:
            return result2, None
        return None, f"invalid response after repair: {err2 or err}"
