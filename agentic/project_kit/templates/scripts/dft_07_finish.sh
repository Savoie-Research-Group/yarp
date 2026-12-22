#!/bin/bash
# Run with:  bash scripts/dft_07_finish.sh <dft_run_name> [max_wait_minutes]      (default 30)
# Closes what a FINISHED DFT run leaves running: the dispatcher's tmux session here and the agent's
# tmux session on the access point. dft_02_start.sh calls it by itself when the YARP driver ends, so
# normally you never run it; run it by hand for a run started before 2026-12-10.
#
# It closes nothing unless both are true:
#   1. the driver finished the run (yarp_loop.out ends with "Shutdown marker found"), and
#   2. every job is home and cleaned up on the access point (all dispatcher states are CLEANED).
# For 2 it waits up to max_wait_minutes, because the dispatcher needs a few passes after the last job.
# A run that stopped for another reason (crash, time limit) is left as it is, so that
# dft_02_start.sh can continue it.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" >/dev/null 2>&1 || { return 1 2>/dev/null || exit 1; }
RUN=${1:?dft run name}; WAIT_MIN=${2:-30}; RUN_DIR=$PROJECT_ROOT/dft/$RUN; S=${PROJECT}_dft_${RUN}
say() { echo "[$(date '+%F %T')] finish: $*"; }
tail -c 2000 "$RUN_DIR/yarp_loop.out" 2>/dev/null | grep -q "Shutdown marker found" \
  || { say "the driver did not finish this run (no 'Shutdown marker found'); nothing closed"; exit 1; }
open_jobs() {      # dispatcher jobs not yet CLEANED
  python - "$RUN_DIR/handoff/state" <<'PY'
import glob, json, sys
n = 0
for f in glob.glob(sys.argv[1] + "/*.json"):
    try:
        n += json.load(open(f)).get("state") != "CLEANED"
    except ValueError:
        n += 1
print(n)
PY
}
tmux has-session -t "${S}_dispatch" 2>/dev/null || say "note: the dispatcher session is not running, so open jobs cannot finish cleaning"
END=$(( $(date +%s) + WAIT_MIN * 60 ))
while N=$(open_jobs); [ "$N" != "0" ]; do
  [ "$(date +%s)" -ge "$END" ] && { say "$N job(s) still not cleaned after $WAIT_MIN min; nothing closed (see dft/$RUN/handoff/STATUS.md)"; exit 1; }
  sleep 60
done
tmux kill-session -t "${S}_dispatch" 2>/dev/null && say "closed tmux ${S}_dispatch"
bash "$PROJECT_ROOT/scripts/dft_08_ts_retry_watch.sh" "$RUN" once      # last look for rerun events
tmux kill-session -t "${S}_tsretry" 2>/dev/null && say "closed tmux ${S}_tsretry"
python "$OSG_DISPATCH/bin/crc_dispatch.py" "$RUN_DIR/handoff/dispatch.json" stop-remote
say "run $RUN is complete; dispatcher and access-point agent closed"
