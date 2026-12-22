#!/bin/bash
# Read-only status of one DFT run:  bash scripts/dft_03_status.sh <dft_run_name>
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" >/dev/null 2>&1 || { return 1 2>/dev/null || exit 1; }
RUN=${1:?dft run name}; export RUN_DIR=$PROJECT_ROOT/dft/$RUN; S=${PROJECT}_dft_${RUN}
echo "### $PROJECT dft/$RUN"
for s in driver dispatch; do tmux has-session -t "${S}_$s" 2>/dev/null && echo "tmux ${S}_$s running" || echo "tmux ${S}_$s NOT running"; done
tail -2 "$RUN_DIR/driver.log" 2>/dev/null
echo "== last driver pass =="; grep -E "^\[20" "$RUN_DIR/yarp_loop.out" 2>/dev/null | tail -1
echo "== dispatcher (handoff/STATUS.md) =="; cat "$RUN_DIR/handoff/STATUS.md" 2>/dev/null || echo "no status yet"
echo "== tasks (STATUS.json) =="
python - <<'PY'
import json, collections, os
s = json.load(open(os.path.join(os.environ["RUN_DIR"], "STATUS.json"))); c = collections.Counter()
failed = sum(bool(v.get("failed")) for v in s["reactions"].values())
for v in s["reactions"].values():
    for t, d in v["tasks"].items():
        if t.startswith("hl_refine"): c[(t, d["status"])] += 1
print("reactions:", len(s["reactions"]), " marked failed:", failed)
for k in sorted(c): print(f"  {k[0]:45s} {k[1]:22s} {c[k]}")
auto = sum(bool(d.get("auto_reruns")) for v in s["reactions"].values() for d in v["tasks"].values())
lost = sum(bool(d.get("lost_runs")) for v in s["reactions"].values() for d in v["tasks"].values())
print(f"automatic reruns (jobs removed by the pool): {auto} tasks rerun, {lost} tasks with a run lost again   (auto_rerun.md)")
PY
if [ -e "$RUN_DIR/failed_status.json" ]; then echo "== failures =="; python - <<'PY'
import json, os
for h, v in json.load(open(os.path.join(os.environ["RUN_DIR"], "failed_status.json"))).items():
    for step, info in v.items(): print(" ", h, step, str(info.get("error_log", ""))[:100])
PY
fi
if [ -e "$RUN_DIR/ts_retry_events.tsv" ]; then
  echo "== TS optimization jobs removed by the pool (rerun events) and unused xTB-validated TSs =="
  tmux has-session -t "${PROJECT}_dft_${RUN}_tsretry" 2>/dev/null && echo "watcher running" || echo "watcher NOT running (bash scripts/dft_08_ts_retry_watch.sh $RUN once   checks now)"
  awk -F'\t' 'NR>1{n++; if($6=="not available") na++; else if($6+0>0) av++} END{printf "events: %d   with unused validated TS: %d   not available: %d\n", n, av, na}' "$RUN_DIR/ts_retry_events.tsv"
  tail -n +2 "$RUN_DIR/ts_retry_events.tsv" | tail -8 | awk -F'\t' '{printf "  %s  %s  removed %s  (reported by %s; rerun %s)  ->  %s\n", $1, $2, $3, $4, $5, $6}'
fi
echo "IRC labels and barriers:  source env.sh; python scripts/irc_report.py dft/$RUN"
