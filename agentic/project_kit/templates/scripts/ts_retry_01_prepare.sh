#!/bin/bash
# Run with:  bash scripts/ts_retry_01_prepare.sh <dft_run_name> <new_name> [threshold] [--force] [--hashes h1,h2] [--new-search]
#   e.g.     bash scripts/ts_retry_01_prepare.sh full unused1             (threshold 0.9)
#
# For the reactions of a DFT run whose TS optimization failed, had a job removed by the pool and
# rerun, or is still out when at least <threshold> of the run's TS optimizations have finished
# (lessons_learned.md): collect the xTB TSs that exist for them in the project's xTB runs
# (xtb/*/xtb.pkl), were validated by the xTB IRC (intended or inverse_intended), and were never
# sent to this DFT run. Writes them as xtb/<new_name>/xtb.pkl, a start pickle for a new DFT run.
#     Then:   bash scripts/dft_01_prepare.sh <new_dft_run> all <new_name>
#             bash scripts/dft_02_start.sh <new_dft_run>
#
# If no such TS exists it says "not available" (exit code 4) and names the one remaining option: a
# new CREST and TS search with g-xTB, which is not possible at this time (no container).
#
#   --hashes h1,h2   look at exactly these reactions, whatever the run's progress
#   --new-search     instead prepare a new xTB search at the SAME level (GFN2-xTB) as xTB run
#                    xtb/<new_name>/. Expect the same or similar TSs; kept for completeness.
#                    Then:   bash scripts/xtb_02_drive.sh <new_name>
#                            bash scripts/dft_01_prepare.sh <new_dft_run> validated <new_name>
#
# Submits nothing. The DFT run is only read and its jobs keep running.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" || { return 1 2>/dev/null || exit 1; }
set -euo pipefail
DFT=${1:?dft run name}; NEW=${2:?name for the new start pickle (or new xtb run), e.g. unused1}; THRESHOLD=0.9; FORCE=""; SEARCH=""; HASHES=""
shift 2
while [ $# -gt 0 ]; do case "$1" in --force) FORCE="--force";; --new-search) SEARCH=1;; --hashes) HASHES="--hashes $2"; shift;; *) THRESHOLD=$1;; esac; shift; done
DFT_DIR=$PROJECT_ROOT/dft/$DFT; RUN_DIR=$PROJECT_ROOT/xtb/$NEW; OUT=$DFT_DIR/ts_retry_$NEW
[ -e "$DFT_DIR/STATUS.json" ] || { echo "no DFT run $DFT_DIR"; exit 1; }
[ -e "$RUN_DIR" ] && { echo "$RUN_DIR already exists; pick another name"; exit 1; }
refused() { rc=$1; [ $rc -eq 3 ] && echo "Nothing prepared. Try again later, lower the threshold, or add --force."
            [ $rc -eq 4 ] && echo "Nothing prepared: no unused xTB-validated TS is available for these reactions (list: $OUT/candidates.tsv)."; exit $rc; }

if [ -z "$SEARCH" ]; then
  POOL=$(ls "$PROJECT_ROOT"/xtb/*/xtb.pkl 2>/dev/null || true); [ -n "$POOL" ] || { echo "no xtb/*/xtb.pkl to look in"; exit 1; }
  set +e
  python -m helper.ts_retry_candidates "$DFT_DIR" --pool $POOL --threshold "$THRESHOLD" $FORCE $HASHES --out "$OUT" | grep -v "is a duplicate of TS"
  rc=${PIPESTATUS[0]}; set -e
  [ $rc -eq 0 ] || refused $rc
  N=$(python -c "import pickle,sys; print(len(pickle.load(open(sys.argv[1],'rb'))))" "$OUT/unused_ts_reactions.pkl")
  mkdir -p "$RUN_DIR"; cp "$OUT/unused_ts_reactions.pkl" "$RUN_DIR/xtb.pkl"; cp "$OUT/candidates.tsv" "$RUN_DIR/"
  echo "wrote $RUN_DIR/xtb.pkl ($N reactions with unused xTB-validated TSs; list in candidates.tsv). Next:"
  echo "  bash scripts/dft_01_prepare.sh <new_dft_run> all $NEW   then   bash scripts/dft_02_start.sh <new_dft_run>"
  exit 0
fi

# --new-search: a new xTB run for the picked reactions
python -m helper.ts_retry_candidates "$DFT_DIR" --new-search --threshold "$THRESHOLD" $FORCE $HASHES --out "$OUT" || refused $?
N=$(python -c "import pickle,sys; print(len(pickle.load(open(sys.argv[1],'rb'))))" "$OUT/retry_reactions.pkl")
[ "$N" -gt 0 ] || { echo "no reaction needs a new TS search; nothing prepared"; exit 0; }
mkdir -p "$RUN_DIR"; cp "$OUT/retry_reactions.pkl" "$OUT/candidates.tsv" "$RUN_DIR/"
python - "$PROJECT_ROOT/inputs/xtb.yaml" "$RUN_DIR" <<'PY'
import sys, yaml
src, run = sys.argv[1], sys.argv[2]
inp = yaml.safe_load(open(src))
inp["initialize"].pop("enumeration", None)
inp["initialize"]["initial_structure"] = {"source": f"{run}/retry_reactions.pkl", "type": "yarp_pickle", "mode": "reaction"}
open(f"{run}/input.yaml", "w").write(yaml.safe_dump(inp, sort_keys=False))
PY
cd "$RUN_DIR"
python -c "import yarp; print('yarp from', yarp.__file__)" > init.out
python -m yarp.initialize_yarp input.yaml >> init.out 2>&1 || { tail -20 init.out; echo "yarp init FAILED (see $RUN_DIR/init.out)"; exit 1; }
grep "Initialized" init.out
echo "prepared xTB run $RUN_DIR ($N reactions; list in candidates.tsv), with the settings of inputs/xtb.yaml."
echo "NOTE: this search is at the same level as the first one (GFN2-xTB); expect the same or similar TSs."
echo "A search with g-xTB would be the real alternative; there is no container for CREST at g-xTB at this time. Next:"
echo "  bash scripts/xtb_02_drive.sh $NEW"
echo "  (when finished)  bash scripts/dft_01_prepare.sh <new_dft_run> validated $NEW   then   bash scripts/dft_02_start.sh <new_dft_run>"
