#!/bin/zsh
# Records batch by batch; stops cleanly when the battery is low. Safe to re-run.
cd "${0:A:h}"
caffeinate -u -t 5  # leave dark wake, where idle-sleep assertions are ignored
for n in 12 24 36 48; do
  b=$(pmset -g batt | grep -oE '[0-9]+%' | tr -d %)
  if pmset -g batt | grep -q 'Battery Power' && (( b < 10 )); then
    echo "STOPPED before limit $n: battery $b%"; exit 3
  fi
  echo "== limit $n battery $b%"
  caffeinate -i ../.venv/bin/python -u record.py --limit $n --tokens 192 --batch 12 --cache-gb 2.5 2>&1 || exit 1
done
