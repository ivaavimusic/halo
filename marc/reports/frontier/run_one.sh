#!/bin/bash
# usage: run_one.sh <name> <provider> <model> <sets: rw,ho,main> <cap_usd_per_set> [limit]
set -u
NAME=$1; PROV=$2; MODEL=$3; SETS=$4; CAP=$5; LIMIT=${6:-0}
cd /Users/avigaba/Documents/Development/Halo/halo-private && set -a && . ./.env && set +a
export PYTHONPATH=$PWD
EXTRA='{}'
[ "$PROV" = openrouter ] && EXTRA='{"reasoning": {"effort": "low"}}'
[ "$PROV" = mistral ] && EXTRA='{"reasoning_effort": "low"}'
F=~/wt/marc-frontier
for s in ${SETS//,/ }; do
  case $s in rw) EF=$F/rw53.jsonl;; ho) EF=$F/holdout49.jsonl;; main) EF=$F/main150_s0.jsonl;; esac
  OUT=$F/runs/$NAME/$s; [ "$LIMIT" != 0 ] && OUT=$F/runs/pilot/$NAME/$s
  mkdir -p $OUT; python3 -m marc.api_baseline --provider $PROV --model "$MODEL" --eval-file $EF --out-dir $OUT --cap-usd $CAP \
    --schema-hint --max-tokens 4096 --timeout 240 --workers 6 --limit $LIMIT --extra-json "$EXTRA" > $OUT.log 2>&1
  python3 -c "import json;d=json.load(open('$OUT/report.json'));print('$NAME','$s','EM',d['marc']['exact_match'],'err',d['errors'],'usd',d['spend'])"
done
