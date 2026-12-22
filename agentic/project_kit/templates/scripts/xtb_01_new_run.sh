#!/bin/bash
# Run with:  bash scripts/xtb_01_new_run.sh <run_name> [input.yaml]
#   e.g.     bash scripts/xtb_01_new_run.sh r1
# Creates xtb/<run_name>/ with a copy of the input (default: inputs/xtb.yaml) and submits its
# enumeration (yarp init) as an SGE job. A replica is the same input run again under a new name:
# CREST has no seed, so each run samples different conformers.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
RUN=${1:?give a run name, e.g. r1}; RUN=${RUN%/}; SRC=${2:-$PROJECT_ROOT/inputs/xtb.yaml}
RUN_DIR=$PROJECT_ROOT/xtb/$RUN
[ -e "$RUN_DIR" ] && { echo "$RUN_DIR already exists; pick another name"; exit 1; }
mkdir -p "$RUN_DIR" "$PROJECT_ROOT/logs"; cp "$SRC" "$RUN_DIR/input.yaml"
echo "created $RUN_DIR (input from $SRC; sha256 $(sha256sum "$RUN_DIR/input.yaml" | cut -c1-12))"
cd "$PROJECT_ROOT" && qsub -N "init_${PROJECT}_$RUN" -v RUN_DIR="$RUN_DIR" scripts/xtb_init.qsub
echo "when $RUN_DIR/init.out ends with 'Initialized N reactions':  bash scripts/xtb_02_drive.sh $RUN"
