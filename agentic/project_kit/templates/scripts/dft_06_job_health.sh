#!/bin/bash
# Run with:  bash scripts/dft_06_job_health.sh
# Read-only. One line per DFT job now in the HTCondor queue, for every run of this folder:
# which reaction and task it is, how long it has run, how much CPU it has used, and whether the CPU
# counter moved since the last time this script was run (run it again 15+ minutes later to see that).
#
# How to read it (numbers from the KHP runs, 4-core jobs):
#   CPU/wall   TS and R/P optimization: about 1.2 to 2.7     IRC: about 0.3 to 1.0
#              (an IRC spends most of its time starting short MPI programs, so a low value is normal)
#   since last check   the CPU counter grew: the job is working
#                      "NO CHANGE for N min": HTCondor refreshes the counter every few minutes, so
#                      20+ minutes without change means the job has stalled on its worker
#   A stalled job is removed by its max_runtime limit; to end it sooner:  ssh @@REMOTE_HOST@@ condor_rm <job>
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_common.sh" >/dev/null 2>&1 || { return 1 2>/dev/null || exit 1; }
SNAP=$PROJECT_ROOT/dft/.job_health_last.tsv
NOW=$(timeout 60 ssh -o ConnectTimeout=20 @@REMOTE_HOST@@ 'condor_q -af:j JobStatus "time()-JobCurrentStartDate" RemoteUserCpu NumJobStarts Iwd' </dev/null) || { echo "cannot reach @@REMOTE_HOST@@"; exit 1; }
NOW="$NOW" SNAP="$SNAP" python - <<'PY'
import glob, os, time
root, snap = os.environ["PROJECT_ROOT"] + "/dft", os.environ["SNAP"]
tasks = {}                                   # ticket -> "run: reaction task"
for ledger in glob.glob(f"{root}/*/handoff/ledger.tsv"):
    run = ledger.split("/")[-3]
    for line in open(ledger).read().splitlines()[1:]:
        f = line.split("\t")
        name = f[5].rsplit("/", 1)[-1]
        tasks[f[0]] = f"{run}: {name.split('_')[0]} {name.split('.')[-1]}"
last = {}
if os.path.exists(snap):
    for line in open(snap):
        job, cpu, when, changed = line.split("\t")
        last[job] = (float(cpu), float(when), float(changed))
status = {"1": "idle", "2": "running", "5": "HELD", "6": "transferring"}
rows, out, now = [], [], time.time()
for line in os.environ["NOW"].splitlines():
    f = line.split()
    if len(f) < 6 or "/dispatch/" not in f[5]:
        continue
    job, st, wall, cpu, starts, iwd = f[0], f[1], f[2], f[3], f[4], f[5]
    ticket = iwd.split("/jobs/")[1].split("/")[0] if "/jobs/" in iwd else "?"
    if ticket not in tasks:
        continue                             # a job of another project
    wall = float(wall) if wall.replace(".", "").isdigit() else 0.0
    cpu = float(cpu) if cpu.replace(".", "").isdigit() else 0.0
    prev = last.get(job)
    changed = now if (prev is None or cpu != prev[0]) else prev[2]      # when the counter last moved
    if st != "2":
        note = ""
    elif prev is None:
        note = "first check"
    elif cpu != prev[0]:
        note = f"+{(cpu - prev[0]) / 60:.0f} CPU-min in {(now - prev[1]) / 60:.0f} min"
    else:
        idle = (now - changed) / 60
        note = f"NO CHANGE for {idle:.0f} min" + ("  <-- stalled?" if idle >= 20 else "")
    ratio = f"{cpu / wall:.2f}" if st == "2" and wall > 300 else "-"
    rows.append((tasks[ticket], job, status.get(st, st), f"{wall / 60:.0f}", f"{cpu / 60:.0f}", ratio, starts, note))
    out.append(f"{job}\t{cpu}\t{now}\t{changed}\n")
open(snap, "w").writelines(out)
print(f"{'run: reaction task':<62} {'job':<12} {'state':<8} {'wall min':>8} {'CPU min':>8} {'CPU/wall':>8} {'starts':>6}  since last check")
for r in sorted(rows):
    print(f"{r[0]:<62} {r[1]:<12} {r[2]:<8} {r[3]:>8} {r[4]:>8} {r[5]:>8} {r[6]:>6}  {r[7]}")
if not rows:
    print("no jobs of this folder's runs in the queue")
PY
