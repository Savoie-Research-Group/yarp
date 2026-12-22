#!/bin/bash
# Run with:  bash scripts/dft_08_ts_retry_watch.sh <dft_run_name> [minutes_between_checks | once]   (default 10)
# Started by dft_02_start.sh in tmux session "<project>_dft_<run>_tsretry"; closed with the run.
#
# Watches one DFT run for RERUN EVENTS of TS optimizations: a job the pool removed, as reported by
# the job monitor on the OSG access point (the dispatcher's agent) and acted on by the YARP driver
# (automatic rerun, auto_rerun.md). For each new event it looks up whether the project's xTB runs
# hold an xTB-validated TS of that reaction that was never sent to DFT, and records the answer:
#
#   dft/<run>/ts_retry_events.tsv     one line per event: time, reaction, removed runs, who reported
#                                     the removal, rerun number, unused validated TSs (a number, or
#                                     "not available"), and the folder holding the start pickle
#   dft/<run>/ts_retry_events/<reaction>_<n>/   candidates.tsv and, if any, unused_ts_reactions.pkl
#
# It starts nothing and changes nothing in the run. When TSs are available:
#   bash scripts/ts_retry_01_prepare.sh <run> <name>    then dft_01_prepare.sh / dft_02_start.sh
# When none is available it says so, with the one remaining option (a new CREST and TS search with
# g-xTB; no container for that at this time). See lessons_learned.md.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" >/dev/null 2>&1 || { return 1 2>/dev/null || exit 1; }
RUN=${1:?dft run name}; EVERY=${2:-10}; RUN_DIR=$PROJECT_ROOT/dft/$RUN; S=${PROJECT}_dft_${RUN}
[ -e "$RUN_DIR/STATUS.json" ] || { echo "no DFT run $RUN_DIR"; exit 1; }
EVENTS=$RUN_DIR/ts_retry_events.tsv
[ -e "$EVENTS" ] || printf 'time\treaction\tremoved_runs\treported_by\tautomatic_rerun\tunused_validated_ts\tdetails\n' > "$EVENTS"

check_once() {
  # new events: TS-optimization tasks with more removal records than lines already written for them
  python - "$RUN_DIR" "$EVENTS" <<'PY' | while IFS=$'\t' read -r HASH N RUNS BY RERUN; do
import collections, json, sys
run, events = sys.argv[1], sys.argv[2]
seen = collections.Counter(line.split("\t")[1] for line in open(events).read().splitlines()[1:] if "\t" in line)
try:
    status = json.load(open(f"{run}/STATUS.json"))["reactions"]
except ValueError:              # the driver is writing the file right now; next check
    sys.exit(0)
for h, entry in status.items():
    for tid, meta in entry["tasks"].items():
        if not tid.endswith(".transition_state_optimization") or not tid.startswith("hl_"):
            continue
        records = meta.get("removed_runs") or []
        for n in range(seen[h] + 1, len(records) + 1):
            r = records[n - 1]
            rerun = n if n <= meta.get("auto_reruns", 0) else "none left"
            print(h, n, ",".join(r.get("runs", [])), r.get("reported_by", "unknown"), rerun, sep="\t")
PY
    OUT=$RUN_DIR/ts_retry_events/${HASH}_$N
    POOL=$(ls "$PROJECT_ROOT"/xtb/*/xtb.pkl 2>/dev/null)
    TEXT=$(python -m helper.ts_retry_candidates "$RUN_DIR" --pool $POOL --hashes "$HASH" --out "$OUT" 2>&1); RC=$?
    case $RC in
      0) AVAIL=$(awk -F'\t' -v h="$HASH" '$1==h{print $3}' "$OUT/candidates.tsv");  WHERE=$OUT ;;
      4) AVAIL="not available"; WHERE="option: new CREST and TS search with g-xTB (no container at this time)" ;;
      *) AVAIL="look-up failed (exit $RC)"; WHERE=$(echo "$TEXT" | tail -1) ;;
    esac
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$HASH" "$RUNS" "$BY" "$RERUN" "$AVAIL" "$WHERE" >> "$EVENTS"
    echo "[$(date '+%F %T')] rerun event: reaction $HASH, removed $RUNS (reported by: $BY; automatic rerun: $RERUN) -> unused validated xTB TS: $AVAIL"
    [ $RC -eq 4 ] && echo "$TEXT" | grep "Option:" | sed 's/^ */    /'
  done
}

if [ "$EVERY" = "once" ]; then check_once; exit 0; fi
echo "[$(date '+%F %T')] watching $RUN_DIR for rerun events of TS optimizations, every $EVERY min"
while true; do
  check_once
  # stop with the run: no driver session, and the run finished or the driver is simply gone
  tmux has-session -t "${S}_driver" 2>/dev/null || { check_once; echo "[$(date '+%F %T')] driver session ended; watcher stops"; break; }
  sleep $((EVERY * 60))
done
