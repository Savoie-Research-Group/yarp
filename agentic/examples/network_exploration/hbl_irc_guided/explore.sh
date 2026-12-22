#!/bin/bash
# Barrier-guided network exploration (see scripts/explore.py for what each step does).
# Run from the project folder, on the front end you will come back to:
#
#   bash scripts/explore.sh auto        everything, unattended, in tmux session "<project>_explore":
#                                       enumerate a depth -> 3 xTB replicas -> record -> next depth ...
#                                       until no new isomer. Log: record/auto.log
#   bash scripts/explore.sh status      progress of the current depth and the record totals
#   bash scripts/explore.sh stop        stop "auto" and the xTB drivers (queued SGE jobs keep running)
#
# Or one step at a time:
#   bash scripts/explore.sh prepare     collect the finished depth, enumerate the next, create xtb/d<N>_r<k>/
#   bash scripts/explore.sh start       start the xTB drivers of the current depth
#   (wait until "status" says every run is finished, then "prepare" again)
#   bash scripts/explore.sh redo        after "stop": throw away the current depth and build it again
#   bash scripts/explore.sh enumerate --dft dft/<run>     look ahead: enumerate the next depth only from isomers that DFT
#                                       has confirmed; creates no run (early_enumeration.md)
#
# Options go after the command, e.g.:  auto --max-barrier 80   prepare --force   auto --replicas 3
#   --max-reactions N   a depth with more new reactions than N (default 1000) is not started; "auto" stops there
#   --max-barrier X     explore only from isomers reached with an xTB barrier <= X kcal/mol (default: no limit)
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
CMD=${1:?command: auto | status | stop | prepare | start | collect | redo | enumerate}; shift || true
S="${PROJECT}_explore"
cd "$PROJECT_ROOT"
case "$CMD" in
  auto)
    tmux has-session -t "$S" 2>/dev/null && { echo "tmux session '$S' already running (tmux attach -t $S)"; exit 1; }
    mkdir -p record
    klist -s 2>/dev/null || { echo "No valid Kerberos ticket in this shell (KRB5CCNAME=${KRB5CCNAME:-unset}); SGE would refuse every job."; echo "Log in to crcfe01 again (or run kinit) and start from that shell, outside any old tmux session."; exit 1; }
    ARGS=""; [ $# -gt 0 ] && printf -v ARGS '%q ' "$@"     # with no options, printf would pass an empty argument
    tmux new-session -d -s "$S" "source $PROJECT_ROOT/env.sh; cd $PROJECT_ROOT; python scripts/explore.py auto $ARGS 2>&1 | tee -a record/auto.log; echo \"auto ended \$(date)\" >> record/auto.log"
    echo "started: tail -f $PROJECT_ROOT/record/auto.log   |   bash scripts/explore.sh status"
    ;;
  stop)
    for s in $(tmux ls -F '#S' 2>/dev/null | grep -E "^${PROJECT}_(explore|xtb_d[0-9]+_r[0-9]+)$" || true); do tmux kill-session -t "$s"; echo "stopped $s"; done
    echo "SGE jobs already submitted keep running (qstat -u $USER; qdel to remove them). Resume with: bash scripts/explore.sh auto"
    ;;
  prepare|start|status|collect|redo|enumerate)
    python scripts/explore.py "$CMD" "$@"
    ;;
  *) echo "unknown command '$CMD'"; exit 1 ;;
esac
