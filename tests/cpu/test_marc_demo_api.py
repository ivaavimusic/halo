"""The MARC demo API's rate limit: keyed on the caller Modal reports, never on a client-supplied header, and refused
or malformed requests use none of the shared budget."""

import threading
from collections import deque

import pytest

pytest.importorskip("modal")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import marc.demo_modal as demo  # noqa: E402

pytestmark = pytest.mark.cpu

GOOD = {"intent": "pick one", "candidates": [{"service_id": "a"}, {"service_id": "b"}]}


def _app():
    cls = demo.MarcAPI._get_user_cls()
    api = object.__new__(cls)
    api.rate_lock, api.by_client, api.all_calls = threading.Lock(), {}, deque()
    api.samples, api.benchmarks, api.logged_first_caller = [], {}, True
    api.decide = lambda req: {"decision": None}
    return api, TestClient(cls.__dict__["web"]._get_raw_f()(api))


def test_spoofed_forwarded_for_does_not_change_the_rate_key():
    api, client = _app()
    for i in range(demo.RATE_PER_MINUTE):
        assert client.post("/decide", json=GOOD, headers={"x-forwarded-for": f"10.0.0.{i}"}).status_code == 200
    refused = client.post("/decide", json=GOOD, headers={"x-forwarded-for": "10.9.9.9"})
    assert refused.status_code == 429
    assert list(api.by_client) == ["testclient"]


def test_invalid_and_oversized_requests_use_no_global_budget():
    api, client = _app()
    for _ in range(3 * demo.GLOBAL_RATE_PER_MINUTE):
        assert client.post("/decide", json={"intent": "x"}).status_code == 400
    assert client.post("/decide", json={"intent": "x" * 300_000, "candidates": []}).status_code == 413
    assert len(api.all_calls) == 0
    assert client.post("/decide", json=GOOD).status_code == 200
