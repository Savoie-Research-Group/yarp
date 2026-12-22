#!/bin/bash
# Run with:  bash scripts/dft_05_set_job_limit.sh <dft_run_name> <N>
# Changes how many YARP tasks of a run may be active at once (max_active_jobs), also for a run that
# is already going. Jobs in the HTCondor queue are not touched.
#
# Why a script: YARP reads the limit from the copy of the input stored inside STATUS.json, not from
# input.yaml, and it rewrites STATUS.json at the end of every pass. So the driver has to be stopped
# first. The dispatcher's own cap (max_outstanding, jobs on ap40 at once) is raised to match.
# Note: one IRC task is one HTCondor job per transition state, so N tasks can be up to about 3N jobs.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
RUN=${1:?run name}; N=${2:?new limit, e.g. 150}; RUN_DIR=$PROJECT_ROOT/dft/$RUN; S=${PROJECT}_dft_${RUN}
[[ "$N" =~ ^[0-9]+$ ]] || { echo "limit must be a number"; exit 1; }
tmux kill-session -t "${S}_driver" 2>/dev/null && echo "driver stopped" || echo "driver was not running"
for i in $(seq 1 60); do [ -e "$RUN_DIR/.yarp_run.lock" ] || break; sleep 5; done   # let a pass in progress finish
[ -e "$RUN_DIR/.yarp_run.lock" ] && { echo "$RUN_DIR/.yarp_run.lock is still there after 5 min; check that no yarp-progress is running, remove it, and run this again"; exit 1; }
tmux kill-session -t "${S}_dispatch" 2>/dev/null || true
cp "$RUN_DIR/STATUS.json" "$RUN_DIR/STATUS.json.before_limit_change"
python - "$RUN_DIR" "$N" <<'PY'
import json, re, sys
run, n = sys.argv[1], int(sys.argv[2])
p = f"{run}/STATUS.json"; s = json.load(open(p))
jm = s["input_config"]["initialize"]["job_manager"]
print("max_active_jobs:", jm["max_active_jobs"], "->", n); jm["max_active_jobs"] = n
json.dump(s, open(p, "w"), indent=4)
p = f"{run}/input.yaml"; t = open(p).read()                      # kept in step, for the record
open(p, "w").write(re.sub(r"(max_active_jobs:\s*)\d+", rf"\g<1>{n}", t, count=1))
p = f"{run}/handoff/dispatch.json"; d = json.load(open(p))
d["max_outstanding"] = max(d.get("max_outstanding", 0), n + 10)
json.dump(d, open(p, "w"), indent=1); print("dispatcher max_outstanding:", d["max_outstanding"])
PY
bash "$PROJECT_ROOT/scripts/dft_02_start.sh" "$RUN"
