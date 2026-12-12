"""Tests for the verified references registry.

Covers: canonical schema (research/references.json), DOI/arXiv/URL formats,
registry/generated-artifact sync (references.bib, REFERENCES.md,
PAPER_DATABASE.md), CITATION.cff validity, and the /api/references endpoints.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from sync_references import (  # noqa: E402
    REGISTRY, generate, load_registry, validate_registry,
)

DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s]+$")
ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}$")
REQUIRED = ("id", "category", "authors", "year", "title", "venue", "doi",
            "arxiv", "url", "license", "used_in", "summary", "bibtex")


@pytest.fixture(scope="module")
def registry():
    return load_registry()


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def test_registry_validates_clean(registry):
    assert validate_registry(registry) == []


def test_registry_schema_fields(registry):
    cats = {c["id"] for c in registry["categories"]}
    assert len(cats) == 6
    assert len(registry["references"]) >= 40
    ids = [r["id"] for r in registry["references"]]
    assert len(ids) == len(set(ids)), "duplicate reference ids"
    for ref in registry["references"]:
        for field in REQUIRED:
            assert field in ref, f"{ref['id']}: missing {field}"
        assert ref["category"] in cats
        assert isinstance(ref["authors"], list) and ref["authors"]
        assert isinstance(ref["year"], int)
        assert ref["used_in"].strip(), f"{ref['id']}: used_in must state a location"
        assert ref["bibtex"].strip()
        if ref["doi"] is not None:
            assert DOI_RE.match(ref["doi"]), f"{ref['id']}: bad DOI {ref['doi']}"
        if ref["arxiv"] is not None:
            assert ARXIV_RE.match(ref["arxiv"]), f"{ref['id']}: bad arXiv {ref['arxiv']}"
        assert ref["url"].startswith(("https://", "http://"))


def test_generated_artifacts_in_sync(registry):
    expected = generate(registry)
    for name, content in expected.items():
        path = os.path.join(REPO, "research", name)
        assert os.path.exists(path), f"missing generated artifact {name}"
        with open(path, encoding="utf-8") as fh:
            assert fh.read() == content, f"{name} out of sync - run scripts/sync_references.py"


def test_bib_contains_every_key(registry):
    with open(os.path.join(REPO, "research", "references.bib"), encoding="utf-8") as fh:
        bib = fh.read()
    for ref in registry["references"]:
        assert f"{{{ref['id']}," in bib.replace(" ", "")


def test_citation_cff_valid(registry):
    import yaml
    with open(os.path.join(REPO, "CITATION.cff"), encoding="utf-8") as fh:
        cff = yaml.safe_load(fh)
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"]
    refs = cff.get("references") or []
    assert len(refs) >= 8
    for entry in refs:
        assert entry.get("title")
        assert entry.get("authors")
        assert entry.get("year")


def test_api_references_endpoint(client, registry):
    r = client.get("/api/references")
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == len(registry["references"])
    assert len(data["categories"]) == 6
    assert len(data["references"]) == data["count"]
    first = data["references"][0]
    for field in REQUIRED:
        assert field in first


def test_api_references_bibtex_endpoint(client, registry):
    r = client.get("/api/references/bibtex")
    assert r.status_code == 200
    assert "attachment" in r.headers.get("content-disposition", "")
    body = r.text
    for ref in registry["references"][:5]:
        assert ref["id"] in body
