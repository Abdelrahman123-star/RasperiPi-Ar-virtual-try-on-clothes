#!/usr/bin/env bash
# Start the mirror and restart it if it crashes. Esc or Q exits cleanly and does not restart.
#     bash deploy/run_mirror.sh          (by hand)
#     bash deploy/run_mirror.sh boot     (from autostart: waits a few seconds for the desktop first)
# Only one copy runs at a time. The output is also kept in data/debug/mirror.log.
# NOT YET TESTED ON A RASPBERRY PI.
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/debug
exec 9>/tmp/tryon-mirror.lock
flock -n 9 || { echo "the mirror is already running"; exit 0; }
[ "${1:-}" = "boot" ] && sleep 8
while true; do
    .venv/bin/python -m tryon.app --profile pi 2>&1 | tee -a data/debug/mirror.log
    [ "${PIPESTATUS[0]}" -eq 0 ] && break
    echo "mirror stopped with an error, restarting in 5 s" >&2
    sleep 5
done
