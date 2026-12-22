#!/bin/bash
# Run with:  bash scripts/dft_04_stop.sh <dft_run_name>
# Stops the driver, the dispatcher and the agent on the access point. Jobs already in the HTCondor
# queue keep running and their results stay there until dft_02_start.sh is run again. To cancel the
# jobs too:   ssh @@REMOTE_HOST@@ 'condor_rm -constraint "JobBatchName == \"<project>_dft\""'
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" >/dev/null 2>&1 || { return 1 2>/dev/null || exit 1; }
RUN=${1:?dft run name}; S=${PROJECT}_dft_${RUN}
tmux kill-session -t "${S}_driver" 2>/dev/null && echo "driver stopped"
tmux kill-session -t "${S}_dispatch" 2>/dev/null && echo "dispatcher stopped"
tmux kill-session -t "${S}_tsretry" 2>/dev/null && echo "TS retry watcher stopped"
python $OSG_DISPATCH/bin/crc_dispatch.py $PROJECT_ROOT/dft/$RUN/handoff/dispatch.json stop-remote
