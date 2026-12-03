"""CPU tests for the evidence grounding checks: a number survives only in the form its snippet uses."""

import socket

import pytest

from marc.evidence_enricher import (
    _price_in,
    _rating_in,
    brand_key,
    domain_matches_brand,
    ground_profile,
    is_public_host,
    source_type,
    statuspage_lookup,
)

pytestmark = pytest.mark.cpu


def test_price_must_be_a_dollar_amount_not_a_percentage():
    text = "Pricing # Custom **5.99% + 30¢** $5.00 cap $0.0025 per call"
    assert not _price_in(text, 5.99)
    assert _price_in(text, 5.0)
    assert _price_in(text, 0.0025)


def test_rating_must_be_an_aggregate_not_one_reviewers_stars():
    trustpilot = "TwilioReviews 1,001 ![Rated 1 out of 5 stars](https://cdn.trustpilot.net/stars-1.svg) Total garbage"
    assert not _rating_in(trustpilot, 1.0, 5.0)
    assert _rating_in("Twilio Reviews 4.2/5(404) 4.4/5(504)", 4.2, 5.0)
    assert _rating_in("Resend has been rated 4.8 stars by 9 verified reviews on G2.", 4.8, 5.0)
    assert not _rating_in("Resend has been rated 4.8 stars", 4.5, 5.0)
    assert _rating_in("FFmpeg $0 4.8 (4) Based on 4 reviews", 4.8, 5.0)
    assert _rating_in("Modal Reviews (2026) features, pros, cons. 5.0•67 reviews•", 5.0, 5.0)
    assert _rating_in("[5.0](https://www.producthunt.com/products/d/reviews)• [3 reviews](https://x)", 5.0, 5.0)
    assert _rating_in("Do you agree with Ffmpeg's 4-star rating? 2 people", 4.0, 5.0)


def test_ground_profile_drops_ungrounded_fields_and_keeps_one_rating_per_page():
    hits = [
        {"url": "https://www.g2.com/products/x/reviews", "title": "X Reviews", "description": "4.2/5(404) 4.4/5(504)"},
        {"url": "https://x.com/pricing", "title": "Pricing", "description": "Free tier, then 5.99% + 30c"},
    ]
    extracted = {
        "pricing": {"lowest_listed_price_usd": 5.99, "free_tier": True, "source_url": "https://x.com/pricing"},
        "reviews": [
            {"platform": "g2", "score": 4.2, "scale_max": 5, "count": 404, "url": "https://www.g2.com/products/x/reviews"},
            {"platform": "g2", "score": 4.4, "scale_max": 5, "count": 504, "url": "https://www.g2.com/products/x/reviews"},
            {"platform": "g2", "score": 4.9, "scale_max": 5, "count": 10, "url": "https://made.up/review"},
        ],
        "known_limitations": [{"text": "Rate limited to 5 rps for everyone", "source_url": "https://www.g2.com/products/x/reviews"}],
    }
    profile, dropped = ground_profile(extracted, hits, "2026-12-04T00:00:00+00:00", "example.org")
    assert [(r["score"], r["count"]) for r in profile["reviews"]] == [(4.2, 404)]
    assert profile["pricing"]["lowest_listed_price_usd"] is None and profile["pricing"]["free_tier"] is True
    assert profile["reported_issues"] == []
    assert dropped == {"reviews": 2, "price": 1, "issues": 1}


def test_source_types_and_brand_keys():
    assert source_type("https://status.stripe.com/x", "stripe.com") == "official"
    assert source_type("https://www.trustpilot.com/review/a", "a.com") == "review_platform"
    assert source_type("https://www.reddit.com/r/a", "a.com") == "forum"
    assert brand_key("Vast.ai") == "vastai"


def test_parent_company_domains_give_no_brand_signals():
    assert domain_matches_brand("cloudflare.com", "Cloudflare Workers")
    assert domain_matches_brand("stripe.com", "Stripe")
    assert domain_matches_brand("vast.ai", "Vast.ai")
    assert not domain_matches_brand("google.com", "Firebase")
    assert not domain_matches_brand("amazon.com", "AWS Lambda")


def test_status_probe_refuses_internal_and_malformed_hosts(monkeypatch):
    def fake_dns(host, *args, **kwargs):
        table = {"internal.example.com": "10.0.0.5", "meta.example.com": "169.254.169.254", "ok.example.com": "93.184.216.34"}
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table.get(host, "127.0.0.1"), 443))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    for bad in ("localhost", "127.0.0.1", "10.0.0.5", "internal.example.com", "meta.example.com", "a.local",
                "evil.com/x?y=", "evil.com:8080", "foo.internal", "", "nodot"):
        assert not is_public_host(bad), bad
    assert is_public_host("ok.example.com")
    # A malformed catalog domain never reaches a fetch.
    assert statuspage_lookup("evil.com/../x", "Evil") is None
