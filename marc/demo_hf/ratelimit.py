"""Caller identity and sliding-window rate limits for the MARC demo API (no framework imports, testable alone)."""

import threading
import time
from collections import deque


def caller_address(xff_lines: list[str] | str | None, client_host: str | None, hops: int = 1) -> str:
    """The caller as our trusted proxies saw it: the entry ``hops`` places from the RIGHT of X-Forwarded-For.

    Every header line is joined first (a client cannot add a second line that wins). Entries left of the trusted hops
    come from the client and are never used. ``hops`` is how many proxies in front of the app append an entry
    (TRUSTED_PROXY_HOPS; confirm it from the logged header at deploy time)."""
    if isinstance(xff_lines, str):
        xff_lines = [xff_lines]
    entries = [e.strip() for e in ",".join(xff_lines or []).split(",") if e.strip()]
    hops = max(1, hops)
    if len(entries) >= hops:
        return entries[-hops]
    return client_host or "unknown"


class RateLimiter:
    """Per-caller and global sliding 60 s windows.

    Nothing is stored for a caller until its request is admitted: the per-caller window is read without inserting,
    the global window is checked next, and only then are both charged. Refused callers therefore cost no memory and
    no share of the global budget, and the caller table is bounded by the admitted calls of the last minute
    (at most ``per_global`` keys) and pruned past ``max_clients``."""

    def __init__(self, per_client: int, per_global: int, max_clients: int = 10_000, clock=time.time):
        self.per_client, self.per_global, self.max_clients, self.clock = per_client, per_global, max_clients, clock
        self.lock = threading.Lock()
        self.by_client: dict[str, deque] = {}
        self.all_calls: deque = deque()

    def check(self, client: str) -> str | None:
        """None when the call may run (and charges it), else the reason it may not."""
        now = self.clock()
        with self.lock:
            while self.all_calls and now - self.all_calls[0] > 60:
                self.all_calls.popleft()
            window = self.by_client.get(client)
            if window is not None:
                while window and now - window[0] > 60:
                    window.popleft()
                if len(window) >= self.per_client:
                    return f"rate limit: {self.per_client} decisions a minute"
            if len(self.all_calls) >= self.per_global:
                return f"the demo is busy: {self.per_global} decisions a minute in total, try again shortly"
            if window is None:
                if len(self.by_client) >= self.max_clients:
                    self.by_client = {k: v for k, v in self.by_client.items() if v and now - v[-1] <= 60}
                window = self.by_client[client] = deque()
            window.append(now)
            self.all_calls.append(now)
        return None
