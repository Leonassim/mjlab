#!/usr/bin/env bash
# memgate.sh [free GB, 8] [s, 4]: returns when that much memory is free; starts are spaced by the second number, so that jobs launched together count each other.
# 2026-12-26: 6 probes + 6 benches at once made systemd-oomd kill another session's training and the user's browser.
exec 9> "${XDG_RUNTIME_DIR:-/tmp}/memgate.lock"; flock 9
while [ "$(awk '/MemAvailable/ {print int($2 / 1e6)}' /proc/meminfo)" -lt "${1:-8}" ]; do sleep 5; done; sleep "${2:-4}"
