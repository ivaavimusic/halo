"""CPU unit tests for MARC catalog parsers."""

import pytest

from marc.catalog_builder import (
    curated_foundation_catalog,
    parse_apis_guru_catalog,
    parse_awesome_mcp_markdown,
    parse_public_apis_markdown,
)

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
