import json

import pytest

from plp.classifier import (
    CLASSIFIER_SYSTEM_PROMPT,
    ClassifierInputs,
    compute_input_hash,
    taxonomy_hash,
    validate_classification,
)
from plp.config import DEFAULT_TAXONOMY


ALLOWED = [t["label"] for t in DEFAULT_TAXONOMY]


def test_system_prompt_contains_explicit_schema():
    """The first-attempt system prompt must carry the same schema
    block the repair prompt uses, so a well-behaved model gets a
    fully-specified contract on the first call and doesn't have to
    wait for the repair retry to see the shape."""
    p = CLASSIFIER_SYSTEM_PROMPT
    # Schema body
    assert '"topic"' in p
    assert '"secondary_topics"' in p
    assert '"confidence"' in p
    assert '"reason"' in p
    assert '"keywords"' in p
    # Hard constraints expressed as prose rules
    assert "at most 3" in p
    assert "[0, 1]" in p
    assert "never invent new labels" in p or "not invent labels" in p


def test_validate_accepts_minimal_valid_payload():
    payload = {
        "topic": "type-systems",
        "secondary_topics": ["semantics"],
        "confidence": 0.7,
        "reason": "It is about linear type systems.",
        "keywords": ["linear types"],
    }
    result, err = validate_classification(payload, ALLOWED)
    assert err is None
    assert result is not None
    assert result.topic == "type-systems"
    assert result.secondary_topics == ["semantics"]
    assert result.confidence == 0.7


def test_validate_accepts_primary_topic_alias():
    payload = {
        "primary_topic": "compilers",
        "secondary_topics": [],
        "confidence": 1.0,
        "reason": "It is a compiler.",
        "keywords": [],
    }
    result, err = validate_classification(payload, ALLOWED)
    assert err is None
    assert result.topic == "compilers"


def test_validate_rejects_incomplete():
    payload = {"topic": "compilers"}  # missing required fields
    result, err = validate_classification(payload, ALLOWED)
    assert result is None
    assert err is not None


def test_validate_rejects_unknown_label():
    payload = {
        "topic": "cats",
        "secondary_topics": [],
        "confidence": 0.5,
        "reason": "x",
        "keywords": [],
    }
    result, err = validate_classification(payload, ALLOWED)
    assert result is None
    assert "unknown primary" in err


def test_validate_rejects_duplicate_primary_in_secondary():
    payload = {
        "topic": "type-systems",
        "secondary_topics": ["type-systems"],
        "confidence": 0.5,
        "reason": "x",
        "keywords": [],
    }
    result, err = validate_classification(payload, ALLOWED)
    assert result is None


def test_validate_rejects_too_many_secondaries():
    payload = {
        "topic": "type-systems",
        "secondary_topics": ["semantics", "compilers", "verification", "program-logics"],
        "confidence": 0.5,
        "reason": "x",
        "keywords": [],
    }
    result, err = validate_classification(payload, ALLOWED)
    assert result is None


def test_validate_rejects_bad_confidence():
    for bad in (-0.1, 1.1, "0.5", True):
        payload = {
            "topic": "compilers",
            "secondary_topics": [],
            "confidence": bad,
            "reason": "x",
            "keywords": [],
        }
        result, err = validate_classification(payload, ALLOWED)
        assert result is None, f"expected rejection for confidence={bad!r}"


def test_hashes_are_stable_and_change_with_inputs():
    inputs = ClassifierInputs(
        normalized_title="linear types for foo",
        abstract="abstract",
        venue="POPL",
        year="2023",
    )
    tax = taxonomy_hash(DEFAULT_TAXONOMY)
    h1 = compute_input_hash(
        inputs=inputs, prompt_version="v1", model="gpt-4o-mini", taxonomy_hash_value=tax
    )
    h2 = compute_input_hash(
        inputs=inputs, prompt_version="v1", model="gpt-4o-mini", taxonomy_hash_value=tax
    )
    assert h1 == h2

    h3 = compute_input_hash(
        inputs=inputs, prompt_version="v2", model="gpt-4o-mini", taxonomy_hash_value=tax
    )
    assert h1 != h3  # prompt version change

    inputs2 = ClassifierInputs(
        normalized_title="linear types for foo",
        abstract="different abstract",
        venue="POPL",
        year="2023",
    )
    h4 = compute_input_hash(
        inputs=inputs2, prompt_version="v1", model="gpt-4o-mini", taxonomy_hash_value=tax
    )
    assert h1 != h4  # abstract change


def test_taxonomy_hash_depends_on_descriptions():
    a = [{"label": "x", "description": "d1"}]
    b = [{"label": "x", "description": "d2"}]
    assert taxonomy_hash(a) != taxonomy_hash(b)


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status
        self.request = None

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"status {self.status_code}")

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None):
        self.calls.append((url, json))
        return self._responses.pop(0)

    def close(self):
        pass


def _chat_response(content: str) -> _FakeResponse:
    return _FakeResponse(
        {
            "choices": [
                {"message": {"content": content}},
            ]
        }
    )


def test_classifier_repair_path(monkeypatch):
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    # First response: invalid. Second response: valid.
    bad = _chat_response("not json at all")
    good = _chat_response(
        json.dumps(
            {
                "topic": "type-systems",
                "secondary_topics": [],
                "confidence": 0.8,
                "reason": "ok",
                "keywords": [],
            }
        )
    )
    fake = _FakeClient([bad, good])

    clf = Classifier(
        ClassifierConfig(api_style="chat_completions"),
        taxonomy=DEFAULT_TAXONOMY,
        api_key="test-key",
        http_client=fake,
    )
    result, err = clf.classify(
        ClassifierInputs(
            normalized_title="t", abstract="a", venue="v", year="2024"
        )
    )
    assert err is None
    assert result is not None
    assert result.topic == "type-systems"
    assert len(fake.calls) == 2  # main + repair


def test_classifier_reports_failure_on_two_invalid():
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    bad = _chat_response("blah")
    worse = _chat_response("still bad")
    fake = _FakeClient([bad, worse])
    clf = Classifier(
        ClassifierConfig(api_style="chat_completions"),
        taxonomy=DEFAULT_TAXONOMY,
        api_key="test-key",
        http_client=fake,
    )
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert result is None
    assert err is not None


# ---------------------------------------------------------------------------
# api_style switch + empty-content retry


_VALID_JSON = json.dumps(
    {
        "topic": "type-systems",
        "secondary_topics": [],
        "confidence": 0.8,
        "reason": "ok",
        "keywords": [],
    }
)


def _responses_body(text: str) -> _FakeResponse:
    """A Responses API shaped body with ``output_text`` populated."""
    return _FakeResponse(
        {
            "id": "resp_fake",
            "output_text": text,
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        }
    )


def _empty_chat() -> _FakeResponse:
    """A Chat Completions body whose ``content`` is the empty string."""
    return _chat_response("")


def _empty_responses() -> _FakeResponse:
    """A Responses body whose text fields are all empty/missing."""
    return _FakeResponse(
        {"id": "resp_fake", "output_text": "", "output": []}
    )


def test_default_api_style_is_responses():
    from plp.config import ClassifierConfig

    assert ClassifierConfig().api_style == "responses"


def test_api_style_chat_completions_posts_to_correct_url():
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    fake = _FakeClient([_chat_response(_VALID_JSON)])
    cfg = ClassifierConfig(api_style="chat_completions")
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert err is None and result.topic == "type-systems"
    url, payload = fake.calls[0]
    assert url.endswith("/chat/completions")
    assert "messages" in payload
    assert "input" not in payload
    # JSON mode is emitted as response_format
    assert payload.get("response_format") == {"type": "json_object"}


def test_api_style_responses_posts_to_correct_url_and_shape():
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    fake = _FakeClient([_responses_body(_VALID_JSON)])
    cfg = ClassifierConfig(api_style="responses")
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert err is None and result.topic == "type-systems"
    url, payload = fake.calls[0]
    assert url.endswith("/responses")
    # Responses API uses ``input`` (not ``messages``)
    assert "input" in payload
    assert "messages" not in payload
    # JSON mode is nested under ``text``
    assert payload.get("text") == {"format": {"type": "json_object"}}


def test_api_style_responses_walks_output_content_when_output_text_missing():
    """Some providers don't emit the convenience ``output_text`` field.
    The extractor has to walk ``output[*].content[*].text`` instead."""
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    body = _FakeResponse(
        {
            "id": "resp_fake",
            # no "output_text"
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": _VALID_JSON},
                    ],
                }
            ],
        }
    )
    fake = _FakeClient([body])
    cfg = ClassifierConfig(api_style="responses")
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert err is None and result.topic == "type-systems"


def test_unknown_api_style_raises():
    from plp.classifier import Classifier, ClassifierError
    from plp.config import ClassifierConfig

    cfg = ClassifierConfig(api_style="bogus")
    clf = Classifier(
        cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=_FakeClient([])
    )
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    # Returned cleanly as an error rather than crashing.
    assert result is None
    assert err is not None
    assert "bogus" in err


def test_empty_content_triggers_retry_chat_completions():
    """First call returns 200 + empty content; second call returns
    a real response. The classifier should retry and succeed on the
    second try without ever entering the repair path."""
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    fake = _FakeClient([_empty_chat(), _chat_response(_VALID_JSON)])
    cfg = ClassifierConfig(api_style="chat_completions", max_retries=2)
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert err is None
    assert result.topic == "type-systems"
    # Two posts total: the empty one + the successful retry.
    # No repair prompt was needed.
    assert len(fake.calls) == 2


def test_empty_content_triggers_retry_responses_api():
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    fake = _FakeClient([_empty_responses(), _responses_body(_VALID_JSON)])
    cfg = ClassifierConfig(api_style="responses", max_retries=2)
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert err is None
    assert result.topic == "type-systems"
    assert len(fake.calls) == 2


def test_empty_content_exhausts_retries_then_enters_repair():
    """All retries return empty, so the first classify call yields
    an empty text. The repair prompt then fires and returns a valid
    response. The classifier should ultimately succeed."""
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    # ``max_retries=1`` → 2 attempts per _post_chat call.
    # First classify _post_chat: 2 empty responses → returns "".
    # Validator rejects empty text → repair prompt fires.
    # Repair _post_chat: returns valid JSON on first attempt.
    fake = _FakeClient([
        _empty_chat(),
        _empty_chat(),
        _chat_response(_VALID_JSON),
    ])
    cfg = ClassifierConfig(api_style="chat_completions", max_retries=1)
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert err is None
    assert result.topic == "type-systems"
    assert len(fake.calls) == 3  # 2 empty + 1 repair success


def test_empty_content_retry_counts_toward_max_retries():
    """If every attempt returns empty, the classifier should not loop
    forever — it gives up after ``max_retries + 1`` attempts per call."""
    from plp.classifier import Classifier
    from plp.config import ClassifierConfig

    # First _post_chat uses all 3 attempts, all empty.
    # Then the repair prompt gets called, which uses 3 more empty attempts.
    # Total: 6 posts, all empty. Classifier gives up.
    fake = _FakeClient([_empty_chat() for _ in range(6)])
    cfg = ClassifierConfig(api_style="chat_completions", max_retries=2)
    clf = Classifier(cfg, taxonomy=DEFAULT_TAXONOMY, api_key="k", http_client=fake)
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert result is None
    assert err is not None
    assert len(fake.calls) == 6  # 3 + 3, not an infinite loop
