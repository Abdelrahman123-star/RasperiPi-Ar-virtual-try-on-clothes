#!/usr/bin/env bash
# Start the mirror and restart it if it crashes. Esc or Q exits cleanly and does not restart.
# NOT YET TESTED ON A RASPBERRY PI.
cd "$(dirname "$0")/.." || exit 1
while true; do
    .venv/bin/python -m tryon.app --profile pi && break
    echo "mirror stopped with an error, restarting in 5 s" >&2
    sleep 5
done
