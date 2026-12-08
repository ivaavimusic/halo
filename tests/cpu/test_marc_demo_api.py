"""The MARC demo API's rate limit: keyed on the caller Modal reports, never on a client-supplied header, and refused
or malformed requests use none of the shared budget."""

import pytest

pytest.importorskip("modal")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import marc.demo_modal as demo  # noqa: E402

pytestmark = pytest.mark.cpu

GOOD = {"intent": "pick one", "candidates": [{"service_id": "a"}, {"service_id": "b"}]}


def _app(proxy_key=""):
    limiter = demo.RateLimiter()
    calls = []
    api = demo.make_api(limiter, lambda req: calls.append(req) or {"decision": None}, [], {}, proxy_key)
    return limiter, calls, TestClient(api)


def test_spoofed_forwarded_for_does_not_change_the_rate_key():
    limiter, _, client = _app()
    for i in range(demo.RATE_PER_MINUTE):
        assert client.post("/decide", json=GOOD, headers={"x-forwarded-for": f"10.0.0.{i}"}).status_code == 200
    refused = client.post("/decide", json=GOOD, headers={"x-forwarded-for": "10.9.9.9"})
    assert refused.status_code == 429
    assert list(limiter.by_client) == ["testclient"]


def test_invalid_and_oversized_requests_use_no_global_budget():
    limiter, calls, client = _app()
    for _ in range(3 * demo.GLOBAL_RATE_PER_MINUTE):
        assert client.post("/decide", json={"intent": "x"}).status_code == 400
    assert client.post("/decide", json={"intent": "x" * 300_000, "candidates": []}).status_code == 413
    assert len(limiter.all_calls) == 0
    assert calls == []  # nothing refused ever reached the GPU
    assert client.post("/decide", json=GOOD).status_code == 200
    assert len(calls) == 1


def test_read_routes_and_preflight_never_call_the_gpu():
    _, calls, client = _app()
    assert client.get("/health").json()["ok"] is True
    assert client.get("/samples").status_code == 200
    assert client.get("/benchmarks").status_code == 200
    pre = client.options(
        "/decide",
        headers={"Origin": "https://studio.x402layer.cc", "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type"},
    )
    assert pre.headers["access-control-allow-origin"] == "https://studio.x402layer.cc"
    evil = client.options(
        "/decide", headers={"Origin": "https://x402layer.cc.evil.example", "Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in evil.headers
    assert calls == []


def test_forwarded_client_ip_counts_only_with_the_proxy_key():
    limiter, _, client = _app(proxy_key="k" * 64)
    assert client.post("/decide", json=GOOD, headers={"x-marc-client-ip": "1.1.1.1"}).status_code == 200
    assert client.post("/decide", json=GOOD, headers={"x-marc-client-ip": "2.2.2.2",
                                                     "x-marc-proxy-key": "wrong"}).status_code == 200
    assert client.post("/decide", json=GOOD, headers={"x-marc-client-ip": "3.3.3.3",
                                                     "x-marc-proxy-key": "k" * 64}).status_code == 200
    assert sorted(limiter.by_client) == ["3.3.3.3", "testclient"]


def test_no_configured_key_ignores_forwarded_headers():
    limiter, _, client = _app(proxy_key="")
    client.post("/decide", json=GOOD, headers={"x-marc-client-ip": "3.3.3.3", "x-marc-proxy-key": ""})
    assert list(limiter.by_client) == ["testclient"]


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        ("https://marc.singularitylayer.cc", True),
        ("https://singularitylayer.cc", True),
        ("https://studio.x402layer.cc", True),
        ("https://marc.singularitylayer.cc.evil.example", False),
        ("https://evilsingularitylayer.cc", False),
        ("http://marc.singularitylayer.cc", False),
    ],
)
def test_cors_origins(origin, allowed):
    _, _, client = _app()
    pre = client.options("/decide", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    assert (pre.headers.get("access-control-allow-origin") == origin) is allowed
