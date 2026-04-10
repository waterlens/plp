"""End-to-end-ish check of the classification cache behavior.

We don't actually call the API — we swap the ``Classifier`` class in
the pipeline with a fake that counts calls and returns a fixed
response.
"""

from __future__ import annotations

import pytest

from plp import db, pipeline
from plp.classifier import ClassifierInputs
from plp.config import Config
from plp.models import Classification, PaperRecord


class _FakeClassifier:
    instances: list["_FakeClassifier"] = []

    def __init__(self, cfg, *, taxonomy, api_key, http_client=None):
        self.cfg = cfg
        self.taxonomy = taxonomy
        self.api_key = api_key
        self.calls = 0
        _FakeClassifier.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def close(self):
        pass

    def classify(self, inputs: ClassifierInputs):
        self.calls += 1
        return (
            Classification(
                topic="type-systems",
                secondary_topics=[],
                confidence=0.9,
                reason="fake",
                keywords=[],
            ),
            None,
        )


@pytest.fixture()
def conn(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    yield c
    c.close()


def test_classification_cache_hits_on_second_run(conn, monkeypatch):
    cfg = Config()
    cfg.classifier.api_key = "fake"
    # Stub out the real classifier class used by the pipeline.
    _FakeClassifier.instances.clear()
    monkeypatch.setattr(pipeline, "Classifier", _FakeClassifier)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="Linear Types for Foo",
            abstract="An abstract about linear types.",
            year=2023,
            venue="POPL",
            doi="10.1/x",
            sources=["test"],
        ),
    )

    # First run classifies.
    out1 = pipeline.run_classify(conn, cfg)
    assert out1["classified"] == 1
    first_fake = _FakeClassifier.instances[-1]
    assert first_fake.calls == 1

    # Second run with unchanged inputs must not call the classifier at all.
    out2 = pipeline.run_classify(conn, cfg)
    assert out2["classified"] == 0
    # Either no new instance was created (iterator was empty), or it
    # was created but saw 0 calls.
    if len(_FakeClassifier.instances) > 1:
        assert _FakeClassifier.instances[-1].calls == 0


def test_classification_becomes_stale_when_abstract_changes(conn, monkeypatch):
    cfg = Config()
    cfg.classifier.api_key = "fake"
    _FakeClassifier.instances.clear()
    monkeypatch.setattr(pipeline, "Classifier", _FakeClassifier)

    db.upsert_paper(
        conn,
        PaperRecord(
            title="Linear Types",
            abstract="original abstract",
            year=2023,
            venue="POPL",
            doi="10.1/y",
            sources=["test"],
        ),
    )
    pipeline.run_classify(conn, cfg)

    # Now enrich the abstract.
    db.upsert_paper(
        conn,
        PaperRecord(
            title="Linear Types",
            abstract="A much more detailed abstract about linear types.",
            year=2023,
            venue="POPL",
            doi="10.1/y",
            sources=["enrich"],
        ),
    )

    out = pipeline.run_classify(conn, cfg)
    assert out["classified"] == 1  # re-classified due to abstract change


def test_force_reclassifies_everything(conn, monkeypatch):
    cfg = Config()
    cfg.classifier.api_key = "fake"
    _FakeClassifier.instances.clear()
    monkeypatch.setattr(pipeline, "Classifier", _FakeClassifier)

    db.upsert_paper(
        conn,
        PaperRecord(title="A", year=2023, doi="10/a", sources=["t"]),
    )
    pipeline.run_classify(conn, cfg)
    out = pipeline.run_classify(conn, cfg, force=True)
    assert out["classified"] == 1
