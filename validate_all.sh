#!/bin/bash
for d in 20110303 20110306 20110309 20110322 20110325 20110403 20110409 20110411 20110412 20110420; do
 for p in "thr 0.8" "mad 2.5" "iqr 1.5" "lr 1.2" "lrr 1.2"; do set -- $p
  grep -q "\"day\": \"$d\", \"kind\": \"$1\"" val_ours.jsonl 2>/dev/null && continue
  python3 validate.py $d $1 $2 | tail -1 >> val_ours.jsonl
 done; done
