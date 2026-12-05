# MARC-realworld v2 key (2026-12-05, $0, no model calls)

The v1 key (`~/wt/marc-rw/realworld.jsonl`, unchanged; also in `key_v2.json` as `v1_key`) has one answer per row,
picked by two labelling models. v2 lists every answer that validly satisfies the ask, after a hand review of every
candidate on all 53 rows. A pick is valid when the candidate's own description or capabilities state the core
capability the ask needs and no explicit limit in the ask rules it out. 20 rows changed (reason per row in
`key_v2.json`); 7 of them are marked ambiguous (both abstain and a pick are accepted). No row's v1 answer was
removed: v2 only adds accepted answers (e.g. the geocoding ask keyed to the weather server now also accepts the geocoding API).

Scoring (`python3 -m marc.realworld_v2_report`): right when the decision is one the key accepts (single = exactly
one accepted service; workflow = an accepted service set, edges ignored). Rescored from saved outputs only.

| Model | v1 EM | v2 EM | v2 on 46 clear rows | picked when only abstain fits | gave up when a pick is required |
|---|---:|---:|---:|---:|---:|
| GPT-6.1-Terra | 0.755 | **0.849** | 0.848 | 0/25 | 7/22 |
| MARC r3 (Hub main) | 0.585 | 0.679 | 0.652 | 7/25 | 5/22 |
| MARC r1 | 0.509 | 0.585 | 0.565 | 10/25 | 3/22 |
| MARC r4 (rejected) | 0.453 | 0.509 | 0.478 | 13/25 | 4/22 |
| MARC r5a (rejected) | 0.453 | 0.491 | 0.457 | 16/25 | 3/22 |
| xMESH (typed: mode + pick) | 0.340 | 0.396 | 0.413 | 11/25 | 8/22 |
| Qwen3.5-0.8B base | 0.113 | 0.245 | 0.196 | 20/25 | 0/22 |

Reading: the fixed key lifts everyone by about 6-10 points but the gap stays (GPT 45/53 vs r3 36/53). r3's 17
misses split into 7 false picks where nothing fits (invented capability: Qwen3-ASR word confidence, whisper.cpp
diarization, CoinCap stocks, AlloyDB hosting ArangoDB, Google Calendar "open source", whisper.cpp dialling a phone),
5 give-ups where a pick is required (DigitalOcean/Hetzner hosting, Short.io, OSM residential lookup, prayer-times
sunrise API, ffmpeg -> clarify) and 5 wrong picks or wrong shape. GPT never false-picks but gives up on 7 asks
where one service clearly fits. n = 53, so one row is 1.9 points: diagnostic only, not for model selection.
