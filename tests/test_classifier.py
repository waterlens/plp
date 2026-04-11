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
        ClassifierConfig(),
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
        ClassifierConfig(),
        taxonomy=DEFAULT_TAXONOMY,
        api_key="test-key",
        http_client=fake,
    )
    result, err = clf.classify(
        ClassifierInputs(normalized_title="t", abstract="a", venue="v", year="2024")
    )
    assert result is None
    assert err is not None
