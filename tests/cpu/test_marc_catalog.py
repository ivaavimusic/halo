"""CPU unit tests for MARC catalog parsers."""

import json

import pytest

from marc.catalog_builder import (
    curated_foundation_catalog,
    parse_apis_guru_catalog,
    parse_awesome_mcp_markdown,
    parse_public_apis_markdown,
)
from marc.review_enricher import expanded_anchor_services, run_enrichment
from marc.schema import ServiceCandidate

pytestmark = pytest.mark.cpu


def test_parse_public_apis_markdown():
    md = """
### Weather
| API | Description | Auth | HTTPS | CORS |
|---|---|---|---|---|
| [Open-Meteo](https://open-meteo.com/) | Free weather forecast REST API | No | Yes | Yes |
"""
    items = parse_public_apis_markdown(md)
    assert len(items) == 1
    assert items[0].protocol == "rest"
    assert items[0].auth["type"] == "none"
    assert items[0].categories == ["Weather"]


def test_parse_awesome_mcp_markdown():
    md = """
### Databases
- [modelcontextprotocol/server-postgres](https://github.com/modelcontextprotocol/servers) - Read-only PostgreSQL access for MCP clients.
"""
    items = parse_awesome_mcp_markdown(md)
    assert len(items) == 1
    assert items[0].protocol == "mcp"
    assert items[0].categories == ["Databases"]


def test_parse_apis_guru_and_foundation():
    sample = {
        "stripe.com": {
            "preferred": "2024",
            "versions": {
                "2024": {
                    "openapiVer": "3.0.0",
                    "swaggerUrl": "https://api.apis.guru/v2/specs/stripe.com/2024/openapi.json",
                    "info": {
                        "title": "Stripe API",
                        "description": "Payments infrastructure for internet businesses.",
                        "x-providerName": "stripe.com",
                        "x-apisguru-categories": ["payment"],
                    },
                }
            },
        }
    }
    guru = parse_apis_guru_catalog(sample)
    assert len(guru) == 1
    assert guru[0].provider == "stripe.com"
    assert len(curated_foundation_catalog()) >= 10


def test_enrichment_never_reads_its_own_output_back(tmp_path):
    # The old run_enrichment merged out_path into the catalog, so rows from stale raw catalogs
    # survived every rebuild. Only services in the raw catalog (plus the fixed anchors) may remain,
    # and profiles reused from an older file must keep only services still in the raw catalog.
    def svc(sid, profile=None):
        return ServiceCandidate(
            service_id=sid, name=sid, provider=sid, protocol="rest", endpoint_or_command="u", description="d",
            real_world_profile=profile or {},
        ).to_dict()

    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps(svc("keep_me")) + "\n")
    out = tmp_path / "enriched.jsonl"
    out.write_text(json.dumps(svc("stale_row")) + "\n")
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps(svc("keep_me", {"best_for": ["x"]})) + "\n" + json.dumps(svc("gone", {"best_for": ["y"]})) + "\n")

    stats = run_enrichment(raw, out, max_anchors=0, reuse_profiles_from=old)
    ids = [json.loads(line)["service_id"] for line in out.open()]
    assert "stale_row" not in ids and "gone" not in ids
    assert len(ids) == 1 + len(expanded_anchor_services())
    assert stats["profiles_reused"] == 1
