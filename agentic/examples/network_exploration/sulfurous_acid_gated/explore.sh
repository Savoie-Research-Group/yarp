#!/bin/bash
# Gated network exploration towards H2SO3 (what each step does: scripts/explore.py, PLAN.md).
# Run from a fresh login shell on the front end you will come back to (SGE needs a valid Kerberos ticket):
#
#   bash scripts/explore.sh pilot       reference reactions only (inputs/network.yaml), one replica; then "start"
#   bash scripts/explore.sh auto        everything, unattended, in tmux session "<project>_explore":
#                                       enumerate a depth -> gate -> xTB runs -> record -> next depth ...
#                                       Log: record/auto.log   State: record/STATUS.md   End marker: record/XTB_DONE
#   bash scripts/explore.sh status      rewrite and print record/STATUS.md
#   bash scripts/explore.sh stop        stop "auto" and the xTB drivers (queued SGE jobs keep running)
#
# One step at a time:  prepare | start | collect | redo      (redo: after "stop", discard the newest depth)
# Options go after the command:  --max-reactions N  --max-barrier X  --force  --replicas K  --max-depth D
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
CMD=${1:?command: pilot | auto | status | stop | prepare | start | collect | redo}; shift || true
S="${PROJECT}_explore"
cd "$PROJECT_ROOT"; mkdir -p record
case "$CMD" in
  auto)
    tmux has-session -t "$S" 2>/dev/null && { echo "tmux session '$S' already running (tmux attach -t $S)"; exit 1; }
    klist -s 2>/dev/null || { echo "No valid Kerberos ticket in this shell (KRB5CCNAME=${KRB5CCNAME:-unset}); SGE would refuse every job."; echo "Log in to the front end again (or run kinit) and start from that shell, outside any old tmux session."; exit 1; }
    ARGS=""; [ $# -gt 0 ] && printf -v ARGS '%q ' "$@"
    tmux new-session -d -s "$S" "source $PROJECT_ROOT/env.sh; cd $PROJECT_ROOT; python scripts/explore.py auto $ARGS 2>&1 | tee -a record/auto.log; echo \"auto ended (exit \${PIPESTATUS[0]}) \$(date)\" >> record/auto.log"
    echo "started: tail -f $PROJECT_ROOT/record/auto.log   |   bash scripts/explore.sh status"
    ;;
  pilot)
    python scripts/explore.py pilot "$@" 2>&1 | tee -a record/auto.log
    echo "next: bash scripts/explore.sh start   (then: bash scripts/explore.sh status)"
    ;;
  stop)
    for s in $(tmux ls -F '#S' 2>/dev/null | grep -E "^${PROJECT}_(explore|xtb_(d[0-9]+|pilot[0-9]*)_m[0-9]+_r[0-9]+)$" || true); do tmux kill-session -t "$s"; echo "stopped $s"; done
    echo "SGE jobs already submitted keep running (qstat -u $USER; qdel to remove them). Resume with: bash scripts/explore.sh auto"
    ;;
  prepare|start|collect|redo)
    python scripts/explore.py "$CMD" "$@" 2>&1 | tee -a record/auto.log; exit "${PIPESTATUS[0]}"
    ;;
  status)
    python scripts/explore.py status "$@"
    ;;
  *) echo "unknown command '$CMD'"; exit 1 ;;
esac
