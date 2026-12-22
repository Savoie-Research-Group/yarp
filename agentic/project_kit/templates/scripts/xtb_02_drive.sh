#!/bin/bash
# Run with:  bash scripts/xtb_02_drive.sh <run_name> [duration_minutes]     (default 2880 = 48 h)
# Starts (or restarts) the YARP driver for ONE xTB run in its own detached tmux session.
# The driver only submits and checks SGE jobs; all chemistry runs in the jobs. Run it on the front
# end you will come back to: tmux sessions live on the host that started them.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
RUN=${1:?run name}; RUN=${RUN%/}; DUR=${2:-2880}; RUN_DIR=$PROJECT_ROOT/xtb/$RUN; SESSION="${PROJECT}_xtb_${RUN}"
[ -e "$RUN_DIR/STATUS.json" ] || { echo "$RUN is not initialized (scripts/xtb_01_new_run.sh, then wait for init.out)"; exit 1; }
tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already running (tmux attach -t $SESSION)"; exit 1; }
[ -e "$RUN_DIR/.yarp_run.lock" ] && echo "WARNING: $RUN_DIR/.yarp_run.lock exists. If no yarp-progress is running, delete it or the loop exits on its first pass."
# The driver's working directory MUST be its own run folder: YARP writes a scratch file with a fixed
# relative name during conformer pair selection, so two drivers sharing a directory clobber each other.
tmux new-session -d -s "$SESSION" "source $PROJECT_ROOT/env.sh; cd $RUN_DIR; python -m yarp.run_yarp_loop -w $RUN_DIR -i 2 -d $DUR; echo LOOP_EXIT=\$? >> $RUN_DIR/driver.log; date >> $RUN_DIR/driver.log"
echo "started: tmux attach -t $SESSION   |   tail -f $RUN_DIR/yarp_loop.out"
