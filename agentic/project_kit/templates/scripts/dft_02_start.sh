#!/bin/bash
# Run with:  bash scripts/dft_02_start.sh <dft_run_name> [duration_minutes]      (default 2880 = 48 h)
# Starts (or restarts) everything for one DFT run. Safe to run again after any part has stopped.
#   1. copies the dispatcher agent and the YARP checkout to the access point, starts the agent's tmux there
#   2. tmux "<project>_dft_<run>_dispatch" here: the CRC side of the dispatcher
#   3. tmux "<project>_dft_<run>_driver"   here: the YARP driver, which writes job tickets and reads results
#   4. tmux "<project>_dft_<run>_tsretry"  here: on every TS-optimization job the pool removed (a rerun event), looks
#      up unused xTB-validated TSs for that reaction and records the answer (scripts/dft_08_ts_retry_watch.sh)
# When the driver has finished the run, it closes all of them by itself (scripts/dft_07_finish.sh):
# its own session ends, and the dispatcher session and the agent's session on the access point are
# closed once every job is home. After a crash or the time limit they are left running.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
RUN=${1:?dft run name}; DUR=${2:-2880}; RUN_DIR=$PROJECT_ROOT/dft/$RUN; S=${PROJECT}_dft_${RUN}
[ -e "$RUN_DIR/STATUS.json" ] || { echo "$RUN is not prepared (scripts/dft_01_prepare.sh)"; exit 1; }
D="python $OSG_DISPATCH/bin/crc_dispatch.py $RUN_DIR/handoff/dispatch.json"
$D deploy
$D start-remote
if tmux has-session -t "${S}_dispatch" 2>/dev/null; then echo "dispatcher already running"; else
  tmux new-session -d -s "${S}_dispatch" "source $PROJECT_ROOT/env.sh; $D loop 2>&1 | tee -a $RUN_DIR/dispatch.log"
  echo "started tmux ${S}_dispatch"
fi
if tmux has-session -t "${S}_driver" 2>/dev/null; then echo "driver already running"; else
  [ -e "$RUN_DIR/.yarp_run.lock" ] && echo "WARNING: $RUN_DIR/.yarp_run.lock exists. If no yarp-progress is running, delete it or the loop exits on its first pass."
  tmux new-session -d -s "${S}_driver" "source $PROJECT_ROOT/env.sh; cd $RUN_DIR; python -m yarp.run_yarp_loop -w $RUN_DIR -i 2 -d $DUR; echo LOOP_EXIT=\$? >> $RUN_DIR/driver.log; date >> $RUN_DIR/driver.log; bash $PROJECT_ROOT/scripts/dft_07_finish.sh $RUN >> $RUN_DIR/driver.log 2>&1"
  echo "started tmux ${S}_driver"
fi
if tmux has-session -t "${S}_tsretry" 2>/dev/null; then echo "TS retry watcher already running"; else
  tmux new-session -d -s "${S}_tsretry" "source $PROJECT_ROOT/env.sh; bash $PROJECT_ROOT/scripts/dft_08_ts_retry_watch.sh $RUN 2>&1 | tee -a $RUN_DIR/ts_retry_watch.log"
  echo "started tmux ${S}_tsretry"
fi
echo "status:  bash scripts/dft_03_status.sh $RUN"
