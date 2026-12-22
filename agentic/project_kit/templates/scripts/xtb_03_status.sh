#!/bin/bash
# Read-only status of one xTB run:  bash scripts/xtb_03_status.sh <run_name>
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" >/dev/null 2>&1 || { return 1 2>/dev/null || exit 1; }
RUN=${1:?run name}; RUN=${RUN%/}; export RUN_DIR=$PROJECT_ROOT/xtb/$RUN; SESSION="${PROJECT}_xtb_${RUN}"
echo "### $PROJECT xtb/$RUN"
echo "== driver ==";  tmux has-session -t "$SESSION" 2>/dev/null && echo "tmux '$SESSION' running" || echo "tmux '$SESSION' NOT running"; tail -2 "$RUN_DIR/driver.log" 2>/dev/null
echo "== queue ==";   qstat -u "$USER" | awk 'NR>2{c[$5]++} END{for(s in c) print s, c[s]}'
echo "== last pass =="; grep -E "^\[20" "$RUN_DIR/yarp_loop.out" 2>/dev/null | tail -1; tail -3 "$RUN_DIR/yarp_loop.out" 2>/dev/null
echo "== task tally (STATUS.json) =="
python - <<'PY'
import json, collections, os
p = os.path.join(os.environ["RUN_DIR"], "STATUS.json")
if not os.path.exists(p): raise SystemExit("  not initialized yet")
s = json.load(open(p)); c = collections.Counter()
failed = sum(bool(v.get("failed")) for v in s["reactions"].values())
for v in s["reactions"].values():
    for t, d in v["tasks"].items(): c[(t, d["status"])] += 1
print("reactions:", len(s["reactions"]), " marked failed:", failed)
for k in sorted(c): print(f"  {k[0]:45s} {k[1]:22s} {c[k]}")
PY
echo "== failures by step (failed_status.json) =="
python - <<'PY'
import json, collections, os
p = os.path.join(os.environ["RUN_DIR"], "failed_status.json")
if os.path.exists(p):
    d = json.load(open(p)); c = collections.Counter()
    for v in d.values():
        for step, info in v.items(): c[(step, str(info.get("error_log", ""))[:70])] += 1
    for k, n in c.most_common(): print(f"  {n:3d}  {k[0]:38s} {k[1]}")
else: print("  none yet")
PY
