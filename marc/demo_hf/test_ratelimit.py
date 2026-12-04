"""python3 -m pytest marc/demo_hf/test_ratelimit.py  (no GPU, no framework imports)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ratelimit import RateLimiter, caller_address  # noqa: E402


def test_spoofed_xff_uses_proxy_entry():
    # The client sends a forged entry; the proxy appends the real address on the right.
    assert caller_address("6.6.6.6", None) == "6.6.6.6"  # single entry: it is the proxy's
    assert caller_address("1.1.1.1, 2.2.2.2, 9.9.9.9", "10.0.0.1") == "9.9.9.9"
    assert caller_address(None, "10.0.0.1") == "10.0.0.1"
    assert caller_address("", None) == "unknown"


def test_rotating_spoofed_ips_cannot_bypass_per_caller_limit():
    rl = RateLimiter(per_client=6, per_global=60, clock=lambda: 1000.0)
    admitted = sum(rl.check(caller_address(f"{i}.0.0.1, 9.9.9.9", None)) is None for i in range(50))
    assert admitted == 6
    assert list(rl.by_client) == ["9.9.9.9"]


def test_refused_callers_store_nothing_and_table_is_bounded():
    t = [1000.0]
    rl = RateLimiter(per_client=6, per_global=10, max_clients=20, clock=lambda: t[0])
    for i in range(10):
        assert rl.check(f"a{i}") is None
    for i in range(1000):  # global window full: nothing may be stored for these callers
        assert rl.check(f"b{i}") is not None
    assert len(rl.by_client) == 10
    t[0] += 61  # old windows expire; new callers evict stale keys once the table is full
    for i in range(200):
        rl.check(f"c{i}")
        t[0] += 7
    assert len(rl.by_client) <= 20


def test_extra_header_lines_cannot_win():
    # A client-sent extra XFF line arrives before the proxy's line; joined, the proxy's entry is still rightmost.
    assert caller_address(["6.6.6.6", "1.2.3.4, 9.9.9.9"], None) == "9.9.9.9"
    assert caller_address(["1.2.3.4, 9.9.9.9", "6.6.6.6"], None, hops=2) == "9.9.9.9"


def test_trusted_hops_skips_internal_proxy():
    # user 9.9.9.9, then HF's internal proxy 10.0.0.5 appends: hops=2 picks the user, not the shared proxy.
    assert caller_address("6.6.6.6, 9.9.9.9, 10.0.0.5", None, hops=2) == "9.9.9.9"
    assert caller_address("6.6.6.6, 8.8.8.8, 10.0.0.5", None, hops=2) == "8.8.8.8"
    assert caller_address("10.0.0.5", "172.16.0.1", hops=2) == "172.16.0.1"  # too few entries: connection address
