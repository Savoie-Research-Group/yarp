#!/bin/bash
# Run with:  bash scripts/dft_01_prepare.sh <dft_run_name> <N|all|validated|hash1,hash2,...> <xtb_run_name> [input_template]
#   e.g.     bash scripts/dft_01_prepare.sh pilot 2 r1        (2 reactions, to test the route)
#            bash scripts/dft_01_prepare.sh full all r1
# Creates dft/<dft_run_name>/ : the starting pickle (from xtb/<xtb_run_name>/xtb.pkl), input.yaml,
# the dispatcher config, and the initialized YARP state. Submits nothing.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
RUN=${1:?dft run name, e.g. pilot}; N=${2:?number of reactions, all, validated, or a comma-separated list of hashes}; XTB=${3:?xtb run name, e.g. r1}
TEMPLATE=$(readlink -f "${4:-$PROJECT_ROOT/inputs/dft.template.yaml}"); [ -e "$TEMPLATE" ] || { echo "no input template $TEMPLATE"; exit 1; }
RUN_DIR=$PROJECT_ROOT/dft/$RUN; XTB_PKL=$PROJECT_ROOT/xtb/$XTB/xtb.pkl
[ -e "$RUN_DIR" ] && { echo "$RUN_DIR already exists; pick another name"; exit 1; }
[ -e "$XTB_PKL" ] || { echo "no $XTB_PKL"; exit 1; }
mkdir -p "$RUN_DIR/handoff"
python "$PROJECT_ROOT/scripts/select_reactions.py" "$XTB_PKL" "$RUN_DIR/xtb_start.pkl" "$N" | tee "$RUN_DIR/selection.txt"
sed -e "s|__PICKLE__|$RUN_DIR/xtb_start.pkl|" -e "s|__HANDOFF__|$RUN_DIR/handoff|" \
    "$TEMPLATE" > "$RUN_DIR/input.yaml"
# The dispatcher config must NOT sit directly in the run folder: YARP takes the first *.json it
# finds there for its STATUS file.
cat > "$RUN_DIR/handoff/dispatch.json" <<JSON
{
 "name": "${PROJECT}_dft_$RUN",
 "handoff_dir": "$RUN_DIR/handoff",
 "remote_host": "@@REMOTE_HOST@@",
 "remote_base": "yarp-explore/dispatch/${PROJECT}_dft_$RUN",
 "local_yarp": "$YARP_SRC",
 "max_outstanding": 60,
 "interval_s": 120,
 "remote_interval_s": 120,
 "agent_limits": {"max_dir_gb": 15, "max_resubmit": 1}
}
JSON
cd "$RUN_DIR"
python -c "import yarp; print('yarp from', yarp.__file__)" | tee init.out
git -C "$YARP_SRC" log -1 --oneline | tee -a init.out
python -m yarp.initialize_yarp input.yaml >> init.out 2>&1 || { tail -20 init.out; echo "yarp init FAILED (see $RUN_DIR/init.out)"; exit 1; }
tail -3 init.out
echo "prepared $RUN_DIR. Next:  bash scripts/dft_02_start.sh $RUN"
