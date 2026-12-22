> **Design record.** This is the plan the dispatcher was built from, with its change log. Some
> parts were built differently or not at all; `README.md` in this folder and `../README.md`
> describe the code as it is. Section and file names below (`crc_agent`, `ledger.sqlite`,
> `containers.tsv`) are the plan's. Paths written as `<projects>` and `<yarp>` stand for the
> folder holding the projects and the YARP checkout.

# osg_dispatch: CRC ⇄ OSG job dispatch and collection for YARP DFT

**Status: PLAN (v0.4, 2026-12-07). No dispatcher code yet; the YARP side of the hand-off is written.**
Items marked **[VERIFY]** are assumptions to settle with the smoke tests in §11;
record the answers in §12 and then tune the numbers in §6.

Scope: YARP reaction enumeration and xTB/CREST run on ND CRC. The DFT step
(ORCA 6.1.1) runs on the OSPool through `ap40.uw.osg-htc.org`, using the
existing `~/yarp-explore` templates (`orca_task.sub`, `run_orca_task.sh`).
This system moves inputs CRC → OSG, keeps jobs submitted and resubmitted on
OSG, brings results OSG → CRC, frees OSG disk, and keeps a ledger on CRC of
what is pending and what is safely home.

Two ways of using OSG are planned. They share the link (§3), the container
manifest (§14), the storage budget (§6) and the CRC-side tracking (§5).

| Mode | What runs on OSG | Sections | Ready to build? |
|---|---|---|---|
| **A. Task dispatch** | Only single ORCA jobs. CRC prepares each task folder; `osg_agent` submits it. | §4–§9 | Yes |
| **B. Driver on OSG** | The YARP driver itself (`yarp-loop`), as `scripts/02_drive.sh` does on CRC today, submitting to HTCondor instead of SGE. | §13 | Blocked: YARP has no HTCondor job manager yet |

### Direction agreed on 2026-12-07 (read this first)

- **CRC is the commander.** `yarp-init` and the YARP driver run on CRC. For each stage the user
  chooses where its jobs run: CRC (SGE, as in `test_KHP_fruitfly`) or OSG. For OSG stages this
  dispatcher moves the task folders to ap40, has them submitted there, and brings results back.
  This is mode A below, with YARP itself (not a separate exporter) writing the task folders.
- **An independent run on OSG stays possible** (mode B, §13): the driver on ap40 with
  `scheduler: htcondor`.
- **YARP now has an HTCondor scheduler in development**: branch `feature/htcondor-scheduler`,
  worktree `<yarp>`. Step 1 covers pre-optimization,
  conformer generation and R/P optimization. So the statement in §13.3 that no HTCondor job manager
  exists is being resolved; TS guess, TS optimization and IRC are still unsupported there.
- **Container path file**: `/ospool/ap40/data/<osg_user>/path_to_container` (created
  2026-12-07), one `<YARP image name> <path>` pair per line, read by YARP through
  `job_manager.htcondor_image_map`. It replaces the `containers.tsv` name used in §14; the
  check-and-pull script in §14 will read this file.
- **Decided 2026-12-07**: a stage selects OSG with `run_on: <profile>` in its block (default: CRC).
  YARP on CRC hands each OSG job over as a ticket `ready/<job_id>.json` in a handoff folder and waits
  for `done/<job_id>.json`. This dispatcher serves those tickets: copy the task folder to ap40,
  submit it there, copy it back, write the done ticket.

---

## 1. Constraints that shape the design

| # | Constraint | Consequence |
|---|---|---|
| C1 | OSG cannot reach CRC (no VPN). | Every connection is opened from CRC. OSG never pushes; it only leaves files for CRC to pick up. |
| C2 | Unattended `ssh osg '<cmd>'` works from `crcfe01` (tested 2026-12-07 with no terminal: returned `ospool-ap2140`). ap40 authenticates in two steps: the `~/.ssh/id_osg` key, then a `keyboard-interactive` step that passes without asking anything. **Never use `-o BatchMode=yes`**: it disables the second step and the login fails with `Permission denied (gssapi-with-mic,keyboard-interactive)`. | Scripts call plain `ssh osg`, `rsync -e ssh`, `scp`. No person is needed to open the link. If ap40 ever starts asking a real question in the second step, scripts will hang, so every call carries a timeout (§3). |
| C3 | The link can still be down (network, ap40 maintenance, `crcfe01` reboot). | OSG must keep working alone: submit, resubmit, and protect its quota without CRC. CRC catches up when the link returns. |
| C4 | OSG `/home` is 40 GB soft / 50 GB hard. `/ospool/ap40/data/<osg_user>` is 465 GB. `/tmp` is 128 MB. | Limit how many tasks are outstanding on OSG at once (§6). Delete on OSG only after CRC has verified its copy. |
| C5 | OSPool jobs get evicted, ORCA has no checkpoint, and `periodic_remove` kills jobs at 20 h. `run_orca_task.sh` always exits 0. | Three separate retry layers (§7). `status.json` is the only truth about ORCA success. |
| C6 | CRC `/groups` is 94% full (1.3 TB free of 20 TB, shared by the group). | CRC collector also has a free-space guard; decide what to keep from each tarball (§6.4). |
| C7 | tmux sessions live on one host. CRC has several front ends. | The CRC daemon is pinned to one named front end (`crcfe01`). |

---

## 2. Architecture

```
        ND CRC  (crcfe01)                                OSG  (ap40)
┌──────────────────────────────────┐          ┌──────────────────────────────────┐
│ YARP enumeration, xTB/CREST      │          │ ~/yarp-explore/                  │
│        │ writes task folders     │          │                                  │
│        ▼                         │  rsync   │  runs/<run>/staging/  (partial)  │
│ campaigns/<run>/outbox/<task>/   │ ───────▶ │  runs/<run>/tasks/<task>/input/  │
│                                  │  commit  │                  + READY marker  │
│ tmux "yarp-crc"                  │          │                                  │
│   crc_agent.py  (loop, 5 min)    │          │ tmux "yarp-osg"                  │
│   1 link check                   │  status  │   osg_agent.py  (loop, 5 min)    │
│   2 OSG agent watchdog           │ ◀─────── │   1 quota guard                  │
│   3 pull status.tsv              │          │   2 submit READY tasks           │
│   4 push new tasks (budgeted)    │ results  │   3 reconcile with condor_q /    │
│   5 pull finished results        │ ◀─────── │     condor_history, resubmit     │
│   6 verify, then send acks       │   acks   │   4 process acks → delete        │
│   7 update ledger + STATUS.md    │ ───────▶ │   5 write status.tsv, heartbeat  │
│                                  │          │            │ condor_submit       │
│ campaigns/<run>/results/<task>/  │          │            ▼                     │
│ ledger.sqlite, events.jsonl      │          │        OSPool workers            │
└──────────────────────────────────┘          └──────────────────────────────────┘
          all arrows are connections opened by CRC (plain `ssh osg` / rsync)
```

Design rules:

1. **The filesystem is the protocol.** The two agents never talk directly. CRC
   drops files (inputs, acks); OSG drops files (`status.tsv`, results,
   heartbeat). Every file is written to a temporary name and renamed, so a
   reader never sees a half-written file.
2. **Each side owns its own truth.** OSG owns HTCondor state. CRC owns the
   ledger. CRC's view of OSG is whatever the last `status.tsv` said.
3. **Every step is idempotent.** Each agent is a single "tick" (`--once`) that
   can be re-run or killed at any point. The tmux session is only
   `while true; do agent --once; sleep 300; done` under `flock`.
4. **Nothing is deleted on OSG until CRC has a verified copy** (checksum match
   and a readable tarball).
5. **Few SSH calls.** A fixed number of connections per cycle (about 5),
   never one per task.

Implementation language: Python 3 standard library only on both sides, plus
`rsync`, `ssh`, `tmux`, `flock`. All exist on both hosts (checked 2026-12-07).
ap40's system Python is **3.9.25**, so the OSG-side code must run on 3.9
(no `tomllib`, no `match`).

---

## 3. Cross-machine link (CRC → OSG)

The existing `Host osg` entry in `~/.ssh/config` already works unattended
(C2). Scripts use it as is, with these options on every call:

```
ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 osg '<cmd>'
```

and each call wrapped in `timeout`, so a stalled login or transfer cannot
freeze the loop. Do not add `BatchMode=yes` (C2).

Optional, to open fewer connections (each cycle makes about 5): add
connection sharing to the `Host osg` block. Not required and not yet applied.

```
    ControlMaster auto
    ControlPath /tmp/ssh-cm-%u-%C
    ControlPersist 10m
```

- Link check each cycle: `timeout 30 ssh osg true`.
- **[VERIFY]** ap40 does not rate-limit or block frequent logins (about 5 per
  5 minutes without sharing). If it does, turn on the sharing block above.
- **[VERIFY]** the unattended login keeps working over days (S2); the
  `keyboard-interactive` step could start asking a real question after a
  policy change on ap40.

When the link is down, `crc_agent` does nothing remote: it writes
`LINK_DOWN since <time>` at the top of `STATUS.md`, prints it in the tmux
pane, and optionally emails (`mail -s`, **[VERIFY]** available on CRC). It
retries the link check every cycle and resumes by itself.

Transfers use `rsync -a --partial --files-from=<list>` rather than `scp`:
one connection moves many tasks, an interrupted transfer resumes,
and a re-run copies nothing twice. `ssh osg '<command>'` is used only for
small fixed actions (commit a batch, start tmux).

---

## 4. Layout

### 4.1 CRC (`<yarp>/agentic/osg_dispatch/`)

```
osg_dispatch/
├── README.md                  this plan
├── config.ini                 hosts, paths, budgets, intervals, retry limits
├── bin/
│   ├── crc_agent.py           CRC tick (link, watchdog, push, pull, ack, ledger)
│   ├── osg_agent.py           OSG tick (deployed to OSG by rsync from here)
│   ├── yarpq                  CLI: add / status / show / retry / hold / pending
│   ├── start_crc_tmux.sh      starts tmux "yarp-crc" on crcfe01
│   ├── start_osg_tmux.sh      runs `ssh osg` to start tmux "yarp-osg"
│   ├── osg_containers.sh      check / pull the containers in the manifest (§14)
│   ├── osg_drive.sh           mode B: start a yarp-loop driver on OSG (§13)
│   └── osg_drive_status.sh    mode B: read-only status of a driver on OSG
├── containers.tsv             container manifest; source copy, deployed to OSG (§14)
└── campaigns/<run>/
    ├── outbox/<task>/input/   prepared inputs (job.inp, *.xyz, optional *.hess/*.gbw)
    ├── outbox/<task>/task.json  kind, charge/mult, YARP reaction id, parent task
    ├── results/<task>/        results.tar.gz, then unpacked files
    ├── ledger.sqlite          the tracking database (single writer: crc_agent)
    ├── events.jsonl           append-only log of every state change
    ├── STATUS.md              human-readable summary, rewritten every cycle
    ├── ledger.tsv             one line per task, rewritten every cycle
    └── logs/crc_agent.log
```

The OSG agent code lives on CRC and is copied to OSG by `start_osg_tmux.sh`,
so there is one source and code deployment also obeys C1.

### 4.2 OSG (extends the existing `~/yarp-explore/`)

```
~/yarp-explore/
├── templates/                 existing orca_task.sub, run_orca_task.sh
├── containers.tsv             container manifest, deployed from CRC (§14)
├── containers.lock            what is actually present: path, size, sha256, date
├── yarp/                      existing YARP clone (commit d75574d), used by mode B
├── yarp_runs/<run>/           mode B run folders (§13)
├── dispatch/osg_agent.py      deployed from CRC
└── runs/<run>/
    ├── staging/<batch>/       rsync lands here first (may be partial)
    ├── tasks/<attempt_id>/
    │   ├── input/             sent to the worker
    │   ├── READY              written by the CRC commit step
    │   ├── job.json           cluster.proc, submit time, condor retries (osg_agent)
    │   ├── results.tar.gz     written by HTCondor on completion
    │   └── DONE               size + sha256 of results.tar.gz (osg_agent)
    ├── acks/<batch>.txt       from CRC: attempt_ids safe to delete
    ├── logs/                  HTCondor .out/.err/.log
    └── state/
        ├── status.tsv         one line per attempt (the only file CRC polls)
        ├── heartbeat          timestamp of last completed tick
        ├── quota.json         home usage, outstanding count, submit paused?
        └── osg_agent.log      rotated at 10 MB
```

### 4.3 IDs

- `task_id`: one calculation the chemistry needs, e.g. `a_000123`. Assigned on
  CRC, never reused.
- `attempt_id`: `<task_id>__r<N>` (`a_000123__r0`, `__r1`, ...). This is the
  folder name on OSG and the value of `+YarpAttemptId`, which keeps the
  existing rule "never reuse an ID" even when a task is re-run with a changed
  input. A plain HTCondor re-queue after eviction keeps the same `attempt_id`.

---

## 5. Task lifecycle and the tracking system

### 5.1 States (CRC ledger)

```
PREPARED ──push──▶ UPLOADED ──▶ QUEUED ──▶ RUNNING ──▶ DONE_REMOTE
                                  ▲  │ held/vanished        │ pull + sha256 + tar check
                                  └──┘ (OSG resubmits)      ▼
                                                        RETRIEVED ──ack──▶ CLEANED
                                                            │
                         status.json ok ────────────────────┼──▶ final: OK
                         status.json failed, retry allowed ─┼──▶ new attempt __r(N+1) → PREPARED
                         status.json failed, retries used ──┼──▶ final: FAILED_CALC
                         OSG gave up (no results) ──────────┴──▶ final: FAILED_INFRA
```

| State | Meaning | Where the data is |
|---|---|---|
| `PREPARED` | Inputs exist in `outbox/`, not sent. | CRC |
| `UPLOADED` | Committed on OSG (`READY` exists), not yet submitted. | CRC + OSG |
| `QUEUED` / `RUNNING` / `HELD` | In the HTCondor queue (from `status.tsv`). | OSG |
| `DONE_REMOTE` | `results.tar.gz` + `DONE` exist on OSG. | OSG |
| `RETRIEVED` | Copied to CRC, checksum and tarball verified. | CRC + OSG |
| `CLEANED` | OSG copy deleted after ack. **Only now is the transfer "complete".** | CRC |

"Completed" in the user-facing summary means `CLEANED` or `RETRIEVED` with a
final verdict; "pending" is everything before `RETRIEVED`.

### 5.2 Ledger

`ledger.sqlite`, written only by `crc_agent` (one writer, so it is safe on
group storage). `events.jsonl` records every transition and is enough to
rebuild the database.

- `tasks(task_id, run, kind, yarp_ref, parent_task, final_verdict, current_attempt, created_at, updated_at)`
- `attempts(attempt_id, task_id, n, state, cluster_proc, condor_restarts, host, cores, orca_exit, orca_status, n_imaginary, wall_s, result_bytes, sha256, uploaded_at, submitted_at, done_at, retrieved_at, cleaned_at, fail_class, note)`
- `cycles(ts, link_ok, osg_heartbeat_age_s, osg_home_gb, outstanding, pushed, pulled, acked)`

`kind` is one of `opt`, `ts`, `irc`, `sp` (the four input types in the OSG README).

### 5.3 What the user looks at

- `STATUS.md` (rewritten every cycle): link state, OSG agent heartbeat age,
  OSG home usage vs budget, counts per state, the 20 most recent transitions,
  and a list of anything needing a person (link down, `FAILED_*`, held jobs
  the agent could not classify).
- `yarpq status [run]` prints the same counts; `yarpq pending` lists what is
  not home yet; `yarpq show <task>` gives the full history of one task;
  `yarpq retry <task>` and `yarpq hold <task>` are manual overrides.
- `ledger.tsv` for `grep`/`awk`/pandas.

---

## 6. Storage budget

### 6.1 The invariant

Results arrive in OSG `/home` whenever jobs finish, whether or not the link
is up. So the thing to limit is not "submissions per hour" but:

```
outstanding = attempts committed to OSG and not yet CLEANED
outstanding × E_max  +  fixed_overhead  ≤  HOME_BUDGET
```

`E_max` is the largest expected footprint of one attempt on OSG (input +
`results.tar.gz` + logs). Both agents enforce this:

- `crc_agent` does not push when `outstanding ≥ MAX_OUTSTANDING`.
- `osg_agent` does not submit when measured home usage is above the pause
  mark, even if CRC pushed more.

### 6.2 Starting numbers (tune after smoke test S3)

| Parameter | Start value | Basis |
|---|---|---|
| `HOME_BUDGET` | 25 GB | 40 GB soft quota, minus code, Apptainer caches, old workflows, margin |
| `E_max` | 150 MB | guess for a TS job returning `.gbw` + `.hess` at def2-TZVP; **[VERIFY]** measure |
| `MAX_OUTSTANDING` | 150 | 25 GB / 150 MB, rounded down |
| submit pause mark | home usage ≥ 30 GB | measured with `du`/`quota` each tick |
| emergency mark | home usage ≥ 36 GB | `osg_agent` puts idle jobs on hold; running jobs finish |
| `max_idle` in the submit file | 100 | avoids flooding the queue |

If measured tarballs are about 20 MB, `MAX_OUTSTANDING` can go to roughly 1000.

### 6.3 `/ospool/ap40/data` (465 GB)

Holds the `.sif` container and nothing per-job by default. It is the overflow
plan if `/home` turns out to be the bottleneck: have HTCondor deliver results
there with
`transfer_output_remaps = "results.tar.gz = osdf:///ospool/ap40/data/<osg_user>/yarp-results/<run>/$(task).tar.gz"`.
Not the default because it adds an OSDF dependency to every job. If used,
OSDF's cache-by-name behavior is harmless since `attempt_id` is never reused.
**[VERIFY]** in smoke test S7 only if needed.

### 6.4 Shrinking what comes back

- `.gbw` is usually the largest file. Keep it for `opt`/`ts` (needed to
  restart); consider dropping it for `sp` and `irc` by a `kind` switch in
  `run_orca_task.sh`.
- On CRC, after unpacking, `results.tar.gz` is redundant with the unpacked
  files: keep one form. `crc_agent` pauses pulling if `/groups` free space
  falls below 200 GB (C6).
- **[VERIFY]** whether `/home` on ap40 also has a file-count quota; each
  attempt leaves about 8 files until cleaned.

---

## 7. Failure handling and restart

Three layers, each handling what it can see.

### 7.1 HTCondor (automatic, already in the template)

- Eviction/pre-emption: HTCondor re-queues the job by itself; it restarts
  from zero. Same `attempt_id`.
- `max_retries = 2`: re-runs on non-zero exit. Today the wrapper always exits
  0, so this never fires. **Proposed wrapper change:** exit non-zero for
  infrastructure failures (ORCA binary missing, container broken, input files
  absent, no output produced at all) and keep exit 0 for chemistry failures
  that produced output. Then `max_retries` handles bad worker nodes.
- **Proposed wrapper change:** run ORCA under `timeout` at about 19 h so the
  wrapper, not `periodic_remove` at 20 h, ends long jobs. The wrapper can
  then still pack partial results (`status: "timeout"`, last geometry, `.gbw`),
  which makes a restart from the last geometry possible instead of losing
  20 h of work.

### 7.2 `osg_agent` (works with the link down)

Each tick compares `tasks/*/` with `condor_q -json` and `condor_history`
(matched by `YarpAttemptId`):

| Observation | Action |
|---|---|
| `READY`, no `job.json` | Submit (subject to §6 marks); write `job.json`. |
| In queue, idle or running | Record state. |
| Left the queue, `results.tar.gz` present and readable | Write `DONE` (size, sha256). |
| Left the queue, no `results.tar.gz` (removed at 20 h, `condor_rm`, schedd loss) | Resubmit, up to `MAX_INFRA_RESUBMIT = 2`; then mark `GAVE_UP`. |
| Held, memory exceeded | Raise `RequestMemory` ×1.5 (cap 32 GB) with `condor_qedit`, release. Note: `%maxcore` in `job.inp` must still fit. |
| Held, transfer or container error | Release, up to 3 times, at least 10 min apart; then `condor_rm` and mark `GAVE_UP` with the hold reason. |
| Held, other reason | Leave held; report in `status.tsv` for a person. |
| `job.json` exists but the cluster is in neither queue nor history | Treat as vanished: resubmit (counts toward the limit). |

A submit is recorded in two steps (intent file, then `job.json` with the
cluster id) and on restart the agent first looks in `condor_q` for the
`YarpAttemptId`, so a crash between submit and record cannot create a
duplicate job.

### 7.3 `crc_agent` (chemistry-aware, needs the link)

After retrieval it reads `status.json` and the ORCA output:

| Result | Action |
|---|---|
| `status: ok`, imaginary-frequency count matches `kind` (0 for `opt`, 1 for `ts`) | Final `OK`. |
| `status: ok`, wrong imaginary count | Final `FAILED_CALC` (`fail_class = wrong_nimag`). No automatic retry; this is a chemistry decision for YARP. |
| SCF not converged / geometry `MaxIter` reached / `timeout` | Build attempt `__r(N+1)` from the returned last geometry and `.gbw` (`! MORead`, `InitHess read` when a `.hess` came back), up to `MAX_CALC_RETRY = 2`. |
| Other ORCA error | Final `FAILED_CALC`, with the last 30 lines of output stored in `note`. |
| OSG reports `GAVE_UP` | Final `FAILED_INFRA`. `yarpq retry` re-queues by hand. |

### 7.4 The agents themselves

| Failure | Detection | Recovery |
|---|---|---|
| `osg_agent` tmux dies / ap40 reboots | `heartbeat` older than 3 ticks (seen by CRC) | `crc_agent` runs `ssh osg 'tmux has-session -t yarp-osg || <start command>'`. Jobs already in the queue are unaffected. |
| `crc_agent` tmux dies / `crcfe01` reboots | A person notices a stale `STATUS.md` timestamp | Re-run `start_crc_tmux.sh`. OSG keeps running; results wait there, bounded by §6. **[VERIFY]** whether a CRC cron job may restart it. |
| Link down or login starts prompting | `timeout 30 ssh osg true` fails | `LINK_DOWN` notice; retried every cycle. A person is needed only if the failure persists. |
| Transfer interrupted | rsync exit code; missing or mismatched sha256 | Next cycle repeats; `--partial` resumes. State changes only after verification. |
| Corrupt tarball on OSG | `tar -tzf` fails on OSG before `DONE` is written | Counted as "left the queue, no results" → resubmit. |
| Two agents on one side | `flock` on a lock file | Second instance exits immediately. |

### 7.5 What exists today: rerun on the agent's report, and unused TSs for slow TS optimizations (2026-12-10)

Sections 7.1 to 7.3 are the original plan. What runs today is simpler:

| Step | Where | What happens |
|---|---|---|
| 1. A job is removed by the pool (over `max_runtime`, or held for an hour); nothing comes back | `osg_agent` on ap40, the job monitor | when a task's jobs have left the queue it asks `condor_history` how each one left and writes that into `result.json`: `outcome` (`completed`, `removed`, `partly_removed`) and `history` with one record per job (`status` 3 = removed) |
| 2. The record reaches CRC | `crc_dispatch` | copies the task folder back and writes `done/<job_id>.json` with that same record |
| 3. The rerun | YARP driver on CRC | reads `history` in the done ticket, and submits the removed job(s) again, once (`htcondor_auto_rerun`, default 1), as a new ticket. In `STATUS.json` the removal is recorded with `reported_by: pool job monitor`. Only a ticket without a `history` record makes YARP fall back to `htcondor.log` |
| 4. For a TS optimization: the look-up | watcher on CRC (`yarp_project_kit`, `dft_08_ts_retry_watch.sh`) | for that reaction, are there xTB TSs that the xTB IRC validated and that were never sent to DFT? The answer (a number, or "not available") goes to `dft/<run>/ts_retry_events.tsv` |

So the rerun is triggered by what the job monitor on OSG reported, not by anything CRC works out
on its own. Checked on 637 finished tasks of HBL `d12` and KHP `full`: the agent's record and the
job log name the same removed jobs in every case.

Also still true: a job removed after a hold is resubmitted by `osg_agent` itself (`max_resubmit`)
before YARP hears of it.

What this asks of the dispatcher:

- **The `history` record is now load-bearing.** `osg_agent.history()` must keep returning `proc`
  and `status` per job (one dict for a single job, a `jobs` list for a cluster). YARP maps job
  number N to the N-th run folder of the submission.
- A rerun reuses the task folder. The folder then also holds the results of runs that finished and
  `htcondor.attempt<N>.log`; both travel to the access point with the upload. A finished run
  folder measured 0.2 to 0.6 MB after YARP's cleanup; its size before cleanup was not measured.
  YARP's submit file does not send the other run folders on to the worker, provided the copy of
  YARP on the access point is the current one (`deploy` refreshes it).
- Sending unused TSs is a normal dispatched DFT run with a different start pickle. It adds jobs
  while the first run's slow jobs are still out, so the two runs share the pool slots (each has
  its own `max_outstanding`).
- When no unused validated TS exists, nothing is dispatched. The option named then, a CREST and TS
  search with g-xTB, is not possible at this time (no container for CREST at g-xTB); if it becomes
  possible and is to run on OSG, YARP first needs the GSM TS guess under HTCondor, and the
  dispatcher would carry many more, much shorter jobs (`max_outstanding` and the pass interval
  would need new values).

Reasons, numbers and commands: `../HBL/lessons_learned.md`, `../HBL/auto_rerun.md`,
`../test_KHP_fruitfly/dft/rerun.md` section 8.

---

## 8. One cycle in detail

### 8.1 `osg_agent.py --once`

1. Take the lock. Measure home usage → `quota.json`.
2. Move complete batches from `staging/` into `tasks/` if CRC's commit was
   interrupted (a batch is complete when its manifest checksums match).
3. Process `acks/*.txt`: for each listed attempt, delete `input/` and
   `results.tar.gz`, keep a tiny `CLEANED` marker and `job.json`; delete the
   attempt's HTCondor logs unless it ended `GAVE_UP`.
4. Query HTCondor once (`condor_q -json`, `condor_history -json -since`) and
   apply the table in §7.2.
5. Submit `READY` attempts in one `condor_submit` using
   `queue task from <list>` (one cluster per tick, not one per task), limited
   by the §6 marks.
6. Write `status.tsv` (temporary file, then rename), then `heartbeat`.

### 8.2 `crc_agent.py --once`

1. Take the lock. `timeout 30 ssh osg true`; if it fails, write `LINK_DOWN` and stop.
2. Pull `state/` (one rsync): `status.tsv`, `heartbeat`, `quota.json`.
3. If the heartbeat is stale, restart the OSG tmux session.
4. Update the ledger from `status.tsv`.
5. **Pull:** rsync `results.tar.gz` for all `DONE_REMOTE` attempts
   (`--files-from`), verify sha256 against `status.tsv`, run `tar -tzf`,
   unpack, parse `status.json` → `RETRIEVED`; apply §7.3.
6. **Ack:** write the verified attempt IDs to one ack file and rsync it to
   `acks/`. An attempt becomes `CLEANED` when a later `status.tsv` shows it
   cleaned.
7. **Push:** choose `PREPARED` attempts up to
   `MAX_OUTSTANDING − outstanding`, rsync them into `staging/<batch>/` with a
   manifest, then one `ssh osg` command renames them into `tasks/` and writes
   `READY`.
8. Rewrite `STATUS.md` and `ledger.tsv`; append a row to `cycles`.

Pull comes before push so that disk on OSG is freed before more work is sent.

---

## 9. tmux sessions

| Session | Host | Started by | Runs |
|---|---|---|---|
| `yarp-crc` | `crcfe01` | `bin/start_crc_tmux.sh` | window 0: `crc_agent` loop; window 1: `watch -n 60 cat STATUS.md` |
| `yarp-osg` | `ap40` | `bin/start_osg_tmux.sh` (via `ssh osg` from CRC) | window 0: `osg_agent` loop; window 1: `watch -n 60 condor_q -totals` |

- Both loops are light (a few short commands every 5 minutes), which fits the
  "no computation on the access point" rule.
- **[VERIFY]** ap40 permits a long-lived tmux session and does not kill user
  processes at logout. Fallback if not: no daemon on OSG, and `crc_agent`
  calls `ssh osg 'osg_agent.py --once'` each cycle. That works unchanged
  because the agent is a single tick, but OSG then stops submitting and
  resubmitting whenever the link is down.
- **[VERIFY]** CRC policy on a persistent light process on a front end; the
  alternative is a small always-on host or a cron entry.

---

## 10. Build order

1. **Link:** confirm unattended `ssh osg` keeps working over several days (S2).
2. **OSG agent, submit + reconcile only**, run by hand with `--once` on a few tasks.
3. **CRC agent, pull + verify + ledger**, no deletion yet.
4. **Ack and cleanup**, then the quota guard.
5. **tmux loops and the heartbeat watchdog.**
6. **Wrapper changes** (exit codes, 19 h timeout with partial results).
7. **Chemistry retry rules** (§7.3), once real failures have been seen.
8. **Containers:** write `containers.tsv`, run `osg_containers.sh` (§14). This
   can be done first; it is independent of the rest.
9. **Mode B** (§13), only after YARP has an HTCondor job manager.
10. **Hook into YARP:** the xTB/CREST stage writes `outbox/<task>/`; the next
   YARP stage reads `results/<task>/` for tasks with final verdict `OK`.

---

## 11. Smoke tests (run from the OSG remote session and from CRC)

| ID | Test | Record |
|---|---|---|
| S0 | On ap40: `which python3 rsync tmux flock; python3 --version; quota -s; du -sh ~ ~/yarp-explore /ospool/ap40/data/$USER` | **Done 2026-12-07**, see Q3, Q5, Q6 |
| S1 | On CRC, inside tmux with no one typing: `ssh osg hostname </dev/null` | **Done 2026-12-07: works** (`ospool-ap2140`) |
| S2 | Run `timeout 30 ssh osg true` every 5 min for 2–3 days from tmux, log failures | failure rate; any rate limiting; does it ever prompt |
| S3 | Run one each of `opt`, `ts`, `irc`, `sp` on a real YARP glucose-size system | size of `results.tar.gz` and its largest members, wall time, memory used → `E_max` |
| S4 | rsync 50 dummy task folders CRC → OSG and 50 dummy 100 MB tarballs back | throughput (MB/s), any rate limiting, time per cycle |
| S5 | Start tmux on ap40 through `ssh osg`, log out, check the next day | session survives? |
| S6 | Failure drills: `condor_rm` a running job; `condor_hold` a job; request too little memory; submit a missing-input task; kill the OSG tmux; kill an rsync mid-transfer | each row of §7.2 and §7.4 behaves as planned; hold-reason strings and codes for the classifier |
| S7 | (only if `/home` is too small) one job with `transfer_output_remaps` to `osdf:///ospool/...` | works? readable from ap40 at the POSIX path? |
| S8 | `condor_q -json` and `condor_history -json` for a `YarpAttemptId` | attribute names used by the reconciler; how long history is kept |
| S9 | End-to-end: 20 real tasks through the full loop with the budget set to 5 outstanding | ledger matches reality; OSG usage returns to baseline |
| S10 | Containers: `sha256sum` the three `.sif` files on ap40 and the two on CRC; delete nothing; pull one small image with `apptainer pull` on ap40 using cache/tmp dirs in `/home` | are the OSG images the same files as CRC's? does pulling on the access point work and how long does it take? |
| S11 | Mode B dry run: on ap40, `micromamba run -n yarp yarp-init` on a 2-reaction input that starts from a CRC pickle (`initial_structure: {type: yarp_pickle, mode: reaction}`) | does init work from a transferred pickle? how heavy is it (must stay light on the access point)? |

---

## 12. Open questions and smoke-test results (fill in)

| # | Question | Answer | Date |
|---|---|---|---|
| Q1 | Does unattended `ssh osg` work? | Yes, without `BatchMode` (key + silent `keyboard-interactive`) | 2026-12-07 |
| Q2 | Reliability of unattended login over days; any login rate limit (S2) | | |
| Q3 | `python3` version and tools on ap40 (S0) | Python 3.9.25; `rsync`, `tmux`, `flock`, `apptainer`, `git` present. Also a YARP clone at `d75574d` in `~/yarp-explore/yarp` and a micromamba env `yarp` | 2026-12-07 |
| Q4 | Measured `E_max` per `kind` (S3) | | |
| Q5 | Baseline `/home` usage before any campaign (S0) | 8.3 GB of 40 GB, 466,000 files. `/ospool/ap40/data/<osg_user>`: about 7 GB (ORCA image 4.6 GB, `yarp_sif` 1.2 GB, `dft_energy_backups` 1.3 GB) | 2026-12-07 |
| Q6 | File-count quota on `/home` or `/ospool`? | `/home`: none reported by `quota -s` (file limit 0). `/ospool`: not checked | 2026-12-07 |
| Q7 | Is a persistent tmux allowed on ap40 (S5)? On a CRC front end? | | |
| Q8 | Transfer rate CRC ⇄ ap40 (S4) | | |
| Q9 | Hold-reason codes seen in practice (S6) | | |
| Q10 | How far back does `condor_history` reach on ap40 (S8)? | | |
| Q11 | Typical queue wait and eviction rate for 4-core / 8 GB jobs | | |
| Q12 | Expected campaign size (number of DFT tasks) and how much of each result to keep on CRC | | |
| Q13 | Is email (`mail`) usable from CRC for `LINK_DOWN` alerts? | | |
| Q14 | Where does the ORCA image come from (registry URI, or only a private file)? Needed for the manifest (§14) | | |
| Q15 | Are the OSG `pysis_xtb.sif` / `crest.sif` the same images as CRC's `erm42_yarp_*.sif` (S10)? | | |
| Q16 | Mode B: who writes the HTCondor job manager for YARP, and against which commit? | | |
| Q17 | Mode B: which image name does YARP request for ORCA stages (`hl_refine`)? | | |
| Q18 | Mode B: which stages run on OSG: DFT only, or xTB/CREST as well? | | |

## 13. Mode B: running the YARP driver on OSG (the `02_drive.sh` equivalent)

### 13.1 What `02_drive.sh` does on CRC today

`test_KHP_fruitfly/scripts/02_drive.sh <run_folder> [minutes]`:

1. Refuses to start if the run folder has no `STATUS.json` (not initialized)
   or if tmux session `khp_<run>` already exists; warns about a stale
   `.yarp_run.lock`.
2. Starts a detached tmux session `khp_<run>` whose working directory is the
   run folder (required: YARP writes `.tmp_joint.mol` with a relative name).
3. Runs `yarp-loop -w <run_dir> -i 2 -d <minutes>` there, and appends
   `LOOP_EXIT=<code>` and the date to `driver.log` when it ends.

The driver only submits and polls scheduler jobs; the chemistry runs in the jobs.

### 13.2 The OSG equivalent

Run from CRC; every action goes through `ssh osg` (C1):

| Command (on CRC) | Does on ap40 |
|---|---|
| `bin/osg_drive.sh push <run>` | rsync the hand-off files into `~/yarp-explore/yarp_runs/<run>/`: `input.yaml` (OSG version) and the xTB `cycle1.pkl` it starts from |
| `bin/osg_drive.sh init <run>` | `yarp-init input.yaml` in the run folder (see S11: it must be light enough for the access point, otherwise it becomes an HTCondor job) |
| `bin/osg_drive.sh start <run> [minutes]` | same checks as `02_drive.sh`, then `tmux new -d -s yarp_<run>` running `micromamba run -n yarp yarp-loop -w <run_dir> -i 2 -d <minutes>` with the run folder as working directory |
| `bin/osg_drive_status.sh <run>` | the `03_status.sh` report: tmux alive, `condor_q -totals`, last pass of `yarp_loop.out`, task tally from `STATUS.json` |
| `bin/osg_drive.sh pull <run>` | rsync `cycle1.pkl`, `failed_rxns.pkl`, `STATUS.json`, `failed_status.json`, `yarp_loop.out`, `driver.log` back to `campaigns/<run>/driver/` on CRC |
| `bin/osg_drive.sh stop <run>` | stop the tmux session; queued HTCondor jobs are left alone |

`crc_agent` then treats each mode B run as one more thing to watch in its
cycle: pull the small state files, record the tally in the ledger, and show
it in `STATUS.md` next to the mode A counts.

A run folder cannot simply be copied from CRC and resumed on OSG:
`STATUS.json` stores absolute paths. A mode B run is a **new** YARP run on
OSG that starts from the CRC pickle (`initial_structure: {type: yarp_pickle,
mode: reaction}`), as noted in `test_KHP_fruitfly/PLAN.md` §7. That route is
untested (S11), and reactions in `failed_rxns.pkl` are not picked up by it.

### 13.3 What blocks mode B today

YARP at `d75574d` has job managers for `local`, `slurm` and `sge` only
(`yarp/reaction/external/job_manager.py`), and its job scripts assume the
driver and the compute node share a filesystem. On OSG:

- `scheduler: local` would run the chemistry on the access point. Not allowed.
- There is no shared filesystem between ap40 and the workers.

So mode B needs an **HTCondor job manager in YARP** (route A in `PLAN.md` §7):

| Piece | Requirement |
|---|---|
| `submit` | write a submit file per task and call `condor_submit`; return `ClusterId.ProcId` |
| File transfer | send the task's working folder with `transfer_input_files`; bring outputs back into the same folder in `SCRATCH/` so YARP's parsers find them where they expect |
| Container | `+SingularityImage = "osdf:///ospool/ap40/data/<osg_user>/..."` taken from the manifest (§14), not `apptainer exec` inside the job script |
| Status | `condor_q` / `condor_history` for the job id; map idle, running, held, completed, removed onto YARP's states |
| Runtime | `max_runtime` → `periodic_remove`; OSPool practical limit about 20 h, so ORCA TS and IRC tasks at `23:59:00` need shortening or splitting |
| Not usable | `use_local_scratch` (SGE only; HTCondor jobs already run in node-local scratch) |

Until that exists, DFT on OSG goes through mode A. Mode A needs YARP (or a
small exporter on CRC) to write the ORCA task folders and to read the results
back, which is route C in `PLAN.md` §7.

### 13.4 Restarting the driver

`yarp-loop` stops on its own in ways already seen on CRC (`PLAN.md` §5, §8).
The CRC watchdog applies the same rules over `ssh osg`:

| Last line of `yarp_loop.out` | Action |
|---|---|
| "Shutdown marker found … exiting loop." | Finished. Final `pull`, mark the run done in the ledger. |
| "YARP total runtime reached. Shutting down." | Restart. |
| "progress_yarp.py failed with exit code N" | Restart, at most 3 times per hour. If the same traceback appears twice in a row, stop and flag for a person. |
| No closing line and tmux gone | If `.yarp_run.lock` names a PID that is no longer running, delete the lock, then restart. |

Known YARP issue to keep in mind: jobs submitted during a crashed pass may
not be recorded and could be submitted twice.

### 13.5 Storage in mode B

A YARP run folder is many small files: the xTB replica on CRC has about
39,000 files in `SCRATCH/`, and `/home` on ap40 already holds 466,000 files.
With DFT outputs (`.gbw`, `.hess`) the size per run is unknown **[VERIFY]**.

- Limit the number of mode B runs active on OSG at once (start with 1) and
  set `max_active_jobs` in `input.yaml` so that mode A and mode B together
  stay inside `HOME_BUDGET` (§6).
- During the run, CRC pulls only the small state files (§13.2).
- When a run finishes: on ap40 pack `SCRATCH/` into one tarball, pull and
  verify it on CRC, then delete the run folder on OSG. Same rule as mode A:
  nothing is deleted before CRC has a verified copy.

---

## 14. Containers on OSG: one manifest, checked before any submission

Today the image path is written directly inside `orca_task.sub`. Replace that
with one file that names every container the workflow needs, and one script
that makes sure each of them is present.

### 14.1 The manifest

`containers.tsv`, kept on CRC in `osg_dispatch/` and copied to
`~/yarp-explore/containers.tsv` on ap40 (CRC-initiated, like all code).
One line per image:

| Column | Meaning |
|---|---|
| `key` | short name used by the agents and submit files (`orca`, `pysis_xtb`, `crest`, ...) |
| `file` | path under `/ospool/ap40/data/<osg_user>/` |
| `source` | where to get it if missing: `docker://...` for a registry, or `crc:<path>` for an image that exists only as a file on CRC |
| `sha256` | checksum of the `.sif`; empty until first recorded |
| `yarp_name` | file name YARP expects in `sif_location` (mode B only) |
| `used_by` | which task kinds or YARP stages need it |

Starting content, from what is on ap40 and CRC on 2026-12-07:

| key | file (under `/ospool/ap40/data/<osg_user>/`) | present | source | yarp_name |
|---|---|---|---|---|
| `orca` | `orca_6_1_1-zip-multiwfn-2.sif` (4.6 GB) | yes | **[FILL IN, Q14]** ORCA is licensed, so probably a private file, not a public registry | **[VERIFY, Q17]** |
| `pysis_xtb` | `yarp_sif/pysis_xtb.sif` (714 MB) | yes | `docker://erm42/yarp:pysis_xtb` | `erm42_yarp_pysis_xtb.sif` |
| `crest` | `yarp_sif/crest.sif` (490 MB) | yes | `docker://erm42/yarp@sha256:953321ed7c7f9c79218d5ff7362ee1b4fd34fdf377c8e45677111981e78f13bc` | `erm42_yarp@sha256_953321ed7c7f9c79218d5ff7362ee1b4fd34fdf377c8e45677111981e78f13bc.sif` |
| `gxtb` | `yarp_sif/gxtb_v1.sif` | no | `docker://erm42/yarp_gxtb:v1` | `erm42_yarp_gxtb_v1.sif` (optional; only for `lot: gxtb`) |

The sources for the three YARP images are the names in the YARP code at
`d75574d` (`pysis.py`, `conf_gen.py`). The two images on ap40 have the same
sizes as CRC's copies in `test_KHP_fruitfly/sif/`, so they are probably the
same files under shorter names **[VERIFY, S10]**.

### 14.2 `osg_containers.sh` (runs on ap40, started from CRC by `ssh osg`)

For each line of the manifest:

1. If `file` exists and its sha256 matches: nothing to do.
2. If `file` is missing and `source` is `docker://...`: `apptainer pull <file> <source>` on ap40.
3. If `file` is missing and `source` is `crc:<path>`: report it; the CRC side
   then pushes the file with rsync (OSG cannot fetch from CRC, C1).
4. If the sha256 does not match: stop and report. Never overwrite silently.
5. Write `containers.lock` (path, size, sha256, date checked).

Rules:

- **No submission without the container.** `osg_agent` reads
  `containers.lock` each tick and leaves a task un-submitted, with the reason
  in `status.tsv`, if the image its `kind` needs is not listed there.
- **Pulling on the access point.** `/tmp` is 128 MB, so set
  `APPTAINER_CACHEDIR=~/.apptainer_cachedir` and
  `APPTAINER_TMPDIR=~/.apptainer_cache` (both must exist) and run
  `apptainer cache clean -f` afterwards, as the OSG README already says.
  The pull temporarily needs a few GB in `/home`; the script checks free
  quota first. **[VERIFY, S10]** that pulling on ap40 is acceptable and how
  long it takes.
- **New version = new file name.** OSDF caches by name. Never replace an
  image under the same name; add a line with a new `file` and switch `key`
  to it. Tags such as `erm42/yarp:pysis_xtb` can change on the registry, so
  the recorded sha256 is what identifies the image actually used.
- **Submit files take the image from the manifest.** `orca_task.sub` gets
  `+SingularityImage = "$(sif)"` and the agent passes `sif=osdf:///ospool/...`
  from the manifest at submit time.
- **Mode B names.** YARP looks in `sif_location` for its own file names and
  pulls from Docker Hub by itself if they are missing. To stop a second copy
  being pulled, `osg_containers.sh` also creates a folder of links
  `yarp_sif/by_yarp_name/<yarp_name>` → the real file, and the OSG
  `input.yaml` sets `sif_location` to that folder. Whether the HTCondor job
  manager can hand a link's target to `+SingularityImage` is part of its
  design (§13.3).
- Each attempt records the image sha256 it ran with in the ledger, so results
  stay traceable to an exact container.

---

## 15. What the earlier OSG workflow teaches (`~/DFT-Energy-Workflow-Automated` on ap40)

Read on 2026-12-07 (scripts, `WORKFLOW.md`, logs). It ran ORCA single points plus Multiwfn bond
orders for a large geometry set in early 2026, with three tmux monitors (submit, health, backup).

Worth reusing here:

| From | What | Where it goes |
|---|---|---|
| `monitor_health.sh` | Hold reasons sorted by text: `transfer`, `OSDF`, `.sif` → release; `memory`, `cpu` → raise the request with `condor_qedit` and release; `disk` → raise disk and release; anything else → log for a person | OSG-side agent (§7.2). YARP's submit rules already release transfer holds twice; memory escalation is not in YARP |
| `monitor_health.sh` | Escalation ladder (4 → 8 → 16 → 24 GB, CPUs raised with it); jobs at the top level are not released again | same |
| `held_jobs_unknown.log` | **The OSPool puts a job on hold after 20 h of execution** ("The job exceeded allowed execute duration of 20:00:00"). 119 jobs ended that way and stayed held until removed | Every task sent to OSG needs `max_runtime` under 20 h. The dev lead's DFT TS and IRC blocks use 23:59 |
| `run_orca_wbo.sh` | ORCA in this image is at `/opt/orca`; needs `OMPI_MCA_rmaps_base_oversubscribe=1` and `OMPI_MCA_hwloc_base_binding_policy=none` for multi-core runs | YARP's ORCA scripts call `which orca`; check the image's PATH before the first DFT job |
| `backup_results.sh` | Pack finished results into verified archives on `/ospool/ap40/data/$USER/`, delete originals only after verification | the overflow plan in §6.3 |
| `monitor_submit.sh` | Check the queue size before each submission | already covered by `max_active_jobs` |

Not reusable: the job itself (single points and bond orders, inputs named by charge and
multiplicity), and its image path (`/ospool/uw-shared/projects/ND_Savoie/...`).

Side effect still on disk: the workflow folder is 1.9 GB and its `logs/` holds one set of three
log files per job, which is a large share of the 466,000 files in `/home`. Deleting it is your
call; nothing here depends on it.

---

## 16. Change log

- 2026-12-10: v0.5. Added §7.5: the rerun of removed jobs is triggered by the agent's `history`
  record in the done ticket (now load-bearing); for a TS optimization it is followed by a look-up
  of unused xTB-validated TSs ("not available" otherwise; a g-xTB search is not possible at this
  time). No dispatcher code changed.

- 2026-12-07: v0.4. YARP side of the hand-off exists (branch `feature/htcondor-scheduler`):
  `job_manager.profiles` with `run_on`, and `htcondor_handoff_dir` with `ready/` and `done/`
  tickets. The dispatcher's job is now defined by those tickets (see the YARP README section
  "When the host running YARP cannot submit to the pool"). Added §15.
- 2026-12-07: v0.3. Recorded the agreed direction (CRC as commander with a per-stage choice of
  CRC or OSG; independent OSG runs kept) and the start of the YARP HTCondor scheduler.
- 2026-12-07: v0.2. Added mode B (YARP driver on OSG, §13) and the container
  manifest (§14). Filled in S0 results (Q3, Q5, Q6).
- 2026-12-07: v0.1. Corrected the SSH finding: unattended `ssh osg` works; only
  `BatchMode=yes` fails. ControlMaster is now optional, no manual login needed.
- 2026-12-07: v0 plan written. Known facts at this point: `tmux`, `rsync`, `flock`, `python3` exist on
  `crcfe01`; CRC `/groups` has 1.3 TB free.
