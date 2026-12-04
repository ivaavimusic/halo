---
title: MARC decision API
sdk: docker
app_port: 7860
license: apache-2.0
---

The decision API behind the MARC demo (Singularity-MARC-0.8B, round-3 weights). Endpoints: `GET /health`,
`GET /samples`, `GET /benchmarks`, `POST /decide`. Only the Lovable app origins and localhost may call it from a browser.
